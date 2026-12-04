#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// Dense bf16 matvec: y[m,n] = sum_k x[m,k] * w[n,k]. One simdgroup per output row, 4 rows per threadgroup; 16-byte loads.
kernel void gemv_bf16(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                      device bfloat* y [[buffer(2)]], constant uint& N [[buffer(3)]], constant uint& K [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 4 + sg;
    if (n >= N) return;
    device const bfloat* xm = x + (ulong)tg.y * K;
    device const bfloat* wr = w + (ulong)n * K;
    float acc = 0;
    for (uint k = lane * 8; k < K; k += 256) {
        for (uint i = 0; i < 8; i++) acc += float(xm[k + i]) * float(wr[k + i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong)tg.y * N + n] = bfloat(acc);
}

// Router: softmax over E logits (fp32, rounded to bf16), top-k (ties -> lowest index), renormalized scores.
// One threadgroup of 512 threads per token (E <= 512). Selection is a barrier-free tournament: every simdgroup extracts its
// own top-10 with simd reductions, then simdgroup 0 merges the 16 x 10 candidates.
kernel void router_topk(device const bfloat* logits [[buffer(0)]], device int* inds [[buffer(1)]],
                        device bfloat* scores [[buffer(2)]], constant uint& E [[buffer(3)]],
                        constant uint& TOPK [[buffer(4)]],
                        uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float redf[16];
    threadgroup float cv[16 * 16];
    threadgroup uint ci[16 * 16];
    float l = tid < E ? float(logits[(ulong)m * E + tid]) : -INFINITY;
    float mx = simd_max(l);
    if (lane == 0) redf[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redf[0];
    for (uint i = 1; i < 16; i++) mx = max(mx, redf[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = tid < E ? exp(l - mx) : 0.0f;
    float sm = simd_sum(e);
    if (lane == 0) redf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 16; i++) tot += redf[i];
    float v = tid < E ? bfr(e / tot) : -1.0f;
    // phase 1: per-simdgroup top-TOPK
    for (uint r = 0; r < TOPK; r++) {
        float bv = simd_max(v);
        uint bi = simd_min((v == bv) ? tid : 0xFFFFFFFFu);
        if (lane == 0) { cv[sg * 16 + r] = bv; ci[sg * 16 + r] = bi; }
        if (tid == bi) v = -2.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2: simdgroup 0 merges 16*TOPK candidates (<= 160 -> 5 per lane)
    if (sg == 0) {
        float cvv[5]; uint cii[5];
        for (uint q = 0; q < 5; q++) {
            const uint c = lane + q * 32, g = c / TOPK, r = c % TOPK;
            const bool ok = c < 16 * TOPK;
            cvv[q] = ok ? cv[g * 16 + r] : -3.0f; cii[q] = ok ? ci[g * 16 + r] : 0xFFFFFFFFu;
        }
        float sel_p = 0; uint sel_i = 0; float psum = 0;
        float mine_p[16]; uint mine_i[16];
        for (uint r = 0; r < TOPK; r++) {
            float lv = -4.0f; uint li = 0xFFFFFFFFu; uint lq = 0;
            for (uint q = 0; q < 5; q++) if (cvv[q] > lv || (cvv[q] == lv && cii[q] < li)) { lv = cvv[q]; li = cii[q]; lq = q; }
            float bv = simd_max(lv);
            uint bi = simd_min((lv == bv) ? li : 0xFFFFFFFFu);
            if (lv == bv && li == bi) cvv[lq] = -4.0f;
            mine_p[r] = bv; mine_i[r] = bi; psum += bv;
        }
        (void)sel_p; (void)sel_i;
        if (lane == 0) {
            const float sb = bfr(psum);
            for (uint r = 0; r < TOPK; r++) {
                inds[(ulong)m * TOPK + r] = int(mine_i[r]);
                scores[(ulong)m * TOPK + r] = bfloat(mine_p[r] / sb);
            }
        }
    }
}

// out = silu(gate) * up
kernel void swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                   device bfloat* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float t = float(gate[i]);
    float sil = bfr(t * bfr(sigm(t)));
    out[i] = bfloat(sil * float(up[i]));
}

// out[m,n] = sum_s(scores[m,s] * down[m,s,n]) + sigmoid(sgate[m]) * shared[m,n]   (reference rounding order)
kernel void moe_combine(device const bfloat* down [[buffer(0)]], device const bfloat* scores [[buffer(1)]],
                        device const bfloat* shared [[buffer(2)]], device const bfloat* sgate [[buffer(3)]],
                        device bfloat* out [[buffer(4)]], constant uint& N [[buffer(5)]], constant uint& TOPK [[buffer(6)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.x, m = gid.y;
    if (n >= N) return;
    float acc = 0;
    for (uint s = 0; s < TOPK; s++)
        acc += bfr(float(scores[(ulong)m * TOPK + s]) * float(down[((ulong)m * TOPK + s) * N + n]));
    float y = bfr(acc);
    float sh = bfr(bfr(sigm(float(sgate[m]))) * float(shared[(ulong)m * N + n]));
    out[(ulong)m * N + n] = bfloat(y + sh);
}
