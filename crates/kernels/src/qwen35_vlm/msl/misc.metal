// Qwen3.5 embedding gather + greedy head.
#include <metal_stdlib>
using namespace metal;
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }

// 4-bit (group GS) embedding row gather: out[t, j] = dequant(W[ids[t], j]). One thread per 8 values.
// grid: (H/8, T). W row = H*4/32 words.
kernel void embed_q4(device const uint* ids [[buffer(0)]], device const uint* w [[buffer(1)]],
                     device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                     device bfloat* out [[buffer(4)]], constant uint& H [[buffer(5)]],
                     constant uint& GS [[buffer(6)]], constant uint& wsh [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= H / 8) return;
    const ulong tok = ids[t];
    const uint v = ldw(w + tok * (H / 8), j, wsh);
    const uint g = (j * 8) / GS;
    const float sc = float(scales[tok * (H / GS) + g]), bi = float(biases[tok * (H / GS) + g]);
    device bfloat* o = out + (ulong)t * H + j * 8;
    for (uint b = 0; b < 8; b++) o[b] = bfloat(sc * float((v >> (4 * b)) & 15u) + bi);
}

// Greedy argmax over `n` bf16 logits (one threadgroup of 1024 threads) -> out[0]
kernel void argmax_bf16(device const bfloat* x [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY; uint bi = 0;
    for (uint i = tid; i < n; i += 1024) { float v = float(x[i]); if (v > best) { best = v; bi = i; } }
    float gb = simd_max(best);
    uint cand = (best == gb) ? bi : 0xFFFFFFFFu;
    uint gi = simd_min(cand);
    threadgroup float rb[32]; threadgroup uint ri[32];
    if (lane == 0) { rb[sg] = gb; ri[sg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = rb[0]; uint i = ri[0];
        for (uint s = 1; s < 32; s++) if (rb[s] > b || (rb[s] == b && ri[s] < i)) { b = rb[s]; i = ri[s]; }
        out[0] = i;
    }
}

// Dense bf16 matvec (the MTP head is not quantized): y[m,n] = x[m,:] . w[n,:]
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

// Multi-row bf16 matvec: each weight row is loaded ONCE (vectorized, 8 bf16 per lane per step) and applied to up to 8 input rows
// (grid.y = row chunks of 8), so an m-row pass streams the weights ceil(m/8) times instead of m times. Same fp32 accumulation
// order per row as gemv_bf16 (lane-strided 8-element blocks, then simd_sum), so results are bit-identical to it.
kernel void gemv_bf16_mr(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                         device bfloat* y [[buffer(2)]], constant uint& N [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& M [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 4 + sg;
    if (n >= N) return;
    const uint m0 = tg.y * 8, mr = min(8u, M - m0);
    device const bfloat* wr = w + (ulong)n * K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = lane * 8; k < K; k += 256) {
        const bfloat4 w0 = *(device const bfloat4*)(wr + k), w1 = *(device const bfloat4*)(wr + k + 4);
        const float wv[8] = {float(w0.x), float(w0.y), float(w0.z), float(w0.w), float(w1.x), float(w1.y), float(w1.z), float(w1.w)};
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) {
            if (r < mr) {
                device const bfloat* xm = x + (ulong)(m0 + r) * K + k;
                const bfloat4 x0 = *(device const bfloat4*)xm, x1 = *(device const bfloat4*)(xm + 4);
                float a = acc[r];
                a += float(x0.x) * wv[0]; a += float(x0.y) * wv[1]; a += float(x0.z) * wv[2]; a += float(x0.w) * wv[3];
                a += float(x1.x) * wv[4]; a += float(x1.y) * wv[5]; a += float(x1.z) * wv[6]; a += float(x1.w) * wv[7];
                acc[r] = a;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 8; r++) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && r < mr) y[(ulong)(m0 + r) * N + n] = bfloat(s);
    }
}

// out[t, 2D] = a[t, 0..D) | b[t, 0..D)   (the MTP head's input fusion feeds fc with cat(norm_embed, norm_hidden))
kernel void concat2(device const bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]], device bfloat* out [[buffer(2)]],
                    constant uint& D [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y, i = gid.x;
    out[(ulong)t * 2 * D + i] = a[(ulong)t * D + i];
    out[(ulong)t * 2 * D + D + i] = b[(ulong)t * D + i];
}

// words[0..n) = src[0..n)  (rollback of the GDN state snapshots)
kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// ---------------- speculative sampling (copied from qwen4_exp; qwen35-owned) ----------------
// Top-K (K <= 64) logits of each row (radix select on order-preserving keys, 3 passes of 11/11/10 bits), sorted descending.
// Grid (R) threadgroups of 1024 threads. cidx [R][64] token ids, cval [R][64] logits.
inline uint okey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void logits_topk(device const bfloat* x [[buffer(0)]], device uint* cidx [[buffer(1)]], device float* cval [[buffer(2)]],
                        constant uint& n [[buffer(3)]], constant uint& K [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const bfloat* xr = x + (ulong)row * n;
    threadgroup atomic_uint hist[2048]; threadgroup uint sgt[64]; threadgroup uint st[2];
    threadgroup uint selk[64]; threadgroup uint seli[64];
    if (tid == 0) { st[0] = 0; st[1] = K; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 3; pass++) {
        const uint nbits = pass == 2 ? 10u : 11u, shift = pass == 0 ? 21u : (pass == 1 ? 10u : 0u), mask = (1u << nbits) - 1u;
        for (uint i = tid; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = st[0];
        for (uint i = tid; i < n; i += 1024) {
            const uint key = okey(float(xr[i]));
            if (pass == 0 || (key >> (shift + nbits)) == pre) atomic_fetch_add_explicit(&hist[(key >> shift) & mask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rem = st[1];
        const uint d0 = mask - 2 * tid, d1 = d0 - 1;
        const uint h0 = 2 * tid <= mask ? atomic_load_explicit(&hist[d0], memory_order_relaxed) : 0u;
        const uint h1 = 2 * tid + 1 <= mask ? atomic_load_explicit(&hist[d1], memory_order_relaxed) : 0u;
        const uint loc = h0 + h1, ex = simd_prefix_exclusive_sum(loc), tot = simd_sum(loc);
        if (lane == 0) sgt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cum = ex;
        for (uint k = 0; k < sg; k++) cum += sgt[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cum < rem && cum + loc >= rem) {
            const bool first = cum + h0 >= rem;
            st[0] = (pass == 0 ? 0u : (pre << nbits)) | (first ? d0 : d1);
            st[1] = rem - cum - (first ? 0u : h0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = st[0], take_eq = st[1];
    // gather in index order: (#greater before) + min(#equal before, take_eq)
    const uint B = (n + 1023) / 1024, lo = min(tid * B, n), hi = min(lo + B, n);
    uint ce = 0, cg = 0;
    for (uint i = lo; i < hi; i++) { const uint key = okey(float(xr[i])); ce += key == thr; cg += key > thr; }
    const uint ex_e = simd_prefix_exclusive_sum(ce), tot_e = simd_sum(ce), ex_g = simd_prefix_exclusive_sum(cg), tot_g = simd_sum(cg);
    if (lane == 0) { sgt[sg] = tot_e; sgt[32 + sg] = tot_g; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = ex_e, gb = ex_g;
    for (uint k = 0; k < sg; k++) { rank += sgt[k]; gb += sgt[32 + k]; }
    for (uint i = lo; i < hi; i++) {
        const uint key = okey(float(xr[i]));
        if (key > thr) { const uint sl = gb + min(rank, take_eq); if (sl < 64) { selk[sl] = key; seli[sl] = i; } gb++; }
        else if (key == thr) { if (rank < take_eq) { const uint sl = gb + rank; if (sl < 64) { selk[sl] = key; seli[sl] = i; } } rank++; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {   // insertion sort, descending key (stable: lower index first among equals)
        for (uint a = 1; a < K; a++) { const uint k = selk[a], v = seli[a]; int b = int(a) - 1;
            while (b >= 0 && selk[b] < k) { selk[b + 1] = selk[b]; seli[b + 1] = seli[b]; b--; }
            selk[b + 1] = k; seli[b + 1] = v; }
        for (uint a = 0; a < K; a++) { cidx[row * 64 + a] = seli[a]; cval[row * 64 + a] = float(xr[seli[a]]); }
    }
}


// ---- GPU draft sampling for the one-command-buffer speculative round (qwen35-owned; same math as qwen4_exp's) ----
inline float urand35(uint seed, uint ctr, uint i, uint purpose) {
    uint h = seed ^ (ctr * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu) ^ (purpose * 0xC2B2AE35u);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float cw35(device const float* cv, uint j, float temp) { return exp((cv[j] - cv[0]) / temp); }
// Sample one draft from the filtered (top-K candidates, temperature, top-p) distribution of `logits_topk`'s row 0 and
// record that distribution exactly: qid/qp [64] (unused slots: id 0xFFFFFFFF, p 0). out_tok[0] = the draft.
kernel void draft_pick(device const uint* ci [[buffer(0)]], device const float* cv [[buffer(1)]], device uint* out_tok [[buffer(2)]],
                       device uint* qid [[buffer(3)]], device float* qp [[buffer(4)]], constant uint& K [[buffer(5)]],
                       constant float& temp [[buffer(6)]], constant float& top_p [[buffer(7)]], constant uint& seed [[buffer(8)]],
                       constant uint& ctr [[buffer(9)]], device const uint* map [[buffer(10)]], constant uint& use_map [[buffer(11)]],
                       uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    float z = 0; for (uint j = 0; j < K; j++) z += cw35(cv, j, temp);
    float acc = 0; uint keep = K; bool done = false;
    for (uint j = 0; j < K; j++) { if (!done) { acc += cw35(cv, j, temp) / z; if (acc >= top_p) { keep = j + 1; done = true; } } }
    float z2 = 0; for (uint j = 0; j < keep; j++) z2 += cw35(cv, j, temp);
    float r = urand35(seed, ctr, 0, 7) * z2; uint pick = 0; done = false;
    for (uint j = 0; j < keep; j++) { if (done) continue; pick = j; r -= cw35(cv, j, temp); if (r <= 0) done = true; }
    // candidates index the reduced draft vocabulary when use_map: map row -> token id (q is recorded over token ids)
    for (uint j = 0; j < 64; j++) { qid[j] = j < keep ? (use_map ? map[ci[j]] : ci[j]) : 0xFFFFFFFFu; qp[j] = j < keep ? cw35(cv, j, temp) / z2 : 0.0f; }
    out_tok[0] = use_map ? map[ci[pick]] : ci[pick];
}
// greedy draft from a reduced-vocabulary head: out = map[top-1 candidate]
kernel void cand_map(device const uint* ci [[buffer(0)]], device const uint* map [[buffer(1)]], device uint* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) out[0] = map[ci[0]];
}


// Image features replace the embedded pad tokens: hidden[pos[i] - base][s][:] = feat[i][:] for each of HCS streams.
kernel void vision_scatter(device const bfloat* feat [[buffer(0)]], device const uint* pos [[buffer(1)]], device bfloat* hidden [[buffer(2)]],
                           constant uint& H [[buffer(3)]], constant uint& HCS [[buffer(4)]], constant uint& base [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, i = gid.y;
    if (d >= H) return;
    const bfloat v = feat[(ulong)i * H + d];
    for (uint s = 0; s < HCS; s++) hidden[((ulong)(pos[i] - base) * HCS + s) * H + d] = v;
}
