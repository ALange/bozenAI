// Qwen3.5 full attention: GQA 24 query / 4 kv heads, head_dim 256, plain-w q/k RMSNorm,
// half-split RoPE on dims 0..63 (pairs j, j+32; partial_rotary_factor 0.25), sigmoid output gate.
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }
// MLX's bf16 sigmoid: a fused unary kernel that runs the whole expression in bf16
// (metal::precise::exp, then bf16 add / divide / subtract) with a sign branch.
inline float sigm(float x) {
    const float y = float(bfloat(1.0f / float(bfloat(1.0f + float(bfloat(precise::exp(fabs(x))))))));
    return x < 0.0f ? y : float(bfloat(1.0f - y));
}

#define HD 256
#define NQ 24
#define NKV 4
#define NGT (NQ / NKV)   // 6 q heads per kv head
#define ROT 64

// q/k: plain-w RMSNorm per head + RoPE on dims 0..63; v: copy. K/V go straight into the cache [NKV][CAP][HD].
// q_proj output is 24 heads x 512 = [256 query | 256 gate]; the gate stays in qproj for attn_gate.
// Grid: (NQ + 2*NKV, T); one simdgroup (32 lanes x 8 dims) per slot.

// ---- M-RoPE (vision requests): (t, h, w) position of cache slot `s` for rotary frequency pair `j` (of 32).
// Interleaved sections [11, 11, 10]: j % 3 == 1 (j < 33) -> h, j % 3 == 2 (j < 30) -> w, otherwise t. Slots past the
// prompt table use slot + delta on all three axes.
inline float mrope_pos(uint s, uint j, device const int* tab, device const int* meta) {
    const int tlen = meta[0], delta = meta[1];
    if (int(s) >= tlen) return float(int(s) + delta);
    const uint axis = (j % 3 == 1 && j < 33) ? 1u : ((j % 3 == 2 && j < 30) ? 2u : 0u);
    return float(tab[s * 3 + axis]);
}

kernel void attn_prep(device const bfloat* qproj [[buffer(0)]], device const bfloat* kproj [[buffer(1)]],
                      device const bfloat* vproj [[buffer(2)]], device const bfloat* qw [[buffer(3)]],
                      device const bfloat* kw [[buffer(4)]], device bfloat* qout [[buffer(5)]],
                      device bfloat* kcache [[buffer(6)]], device bfloat* vcache [[buffer(7)]],
                      constant uint& CAP [[buffer(8)]], constant uint& pos0 [[buffer(9)]],
                      constant float& rope_theta [[buffer(10)]], constant float& eps [[buffer(11)]], constant uint& T [[buffer(12)]],
                      device const int* rtab [[buffer(20)]], device const int* rmeta [[buffer(21)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x, t = tg.y;
    device const bfloat* src; device const bfloat* w = nullptr; device bfloat* dst; bool norm = true;
    if (slot < NQ)            { src = qproj + (ulong)t * (NQ * 2 * HD) + slot * 2 * HD; w = qw; dst = qout + ((ulong)slot * T + t) * HD; }
    else if (slot < NQ + NKV) { const uint h = slot - NQ; src = kproj + (ulong)t * (NKV * HD) + h * HD; w = kw; dst = kcache + ((ulong)h * CAP + pos0 + t) * HD; }
    else                      { const uint h = slot - NQ - NKV; src = vproj + (ulong)t * (NKV * HD) + h * HD; dst = vcache + ((ulong)h * CAP + pos0 + t) * HD; norm = false; }
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = float(src[lane * 8 + i]);
    if (!norm) { for (int i = 0; i < 8; i++) dst[lane * 8 + i] = bfloat(x[i]); return; }
    float ss = 0;
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(HD) + eps);
    float y[8];
    for (int i = 0; i < 8; i++) y[i] = bfr(bfr(x[i] * r) * float(w[lane * 8 + i]));
    // RoPE: dims j and j+32 (j < 32) rotate together; lanes 0..3 hold the first halves, lanes 4..7 the second halves.
    float p[8];
    for (int i = 0; i < 8; i++) p[i] = simd_shuffle_xor(y[i], 4);
    if (lane < 8) {
        for (int i = 0; i < 8; i++) {
            const uint j = (lane & 3) * 8 + i;
            // reference: inv_freq[i] = 1 / theta ** (2i/64); the angle is pos * inv_freq[i] in fp32
            const float ang = mrope_pos(pos0 + t, j, rtab, rmeta) * (1.0f / precise::pow(rope_theta, float(j) / 32.0f));
            const float c = precise::cos(ang), s = precise::sin(ang);
            y[i] = lane < 4 ? (y[i] * c - p[i] * s) : (y[i] * c + p[i] * s);
        }
    }
    for (int i = 0; i < 8; i++) dst[lane * 8 + i] = bfloat(y[i]);
}

// Reference-correct causal attention: one simdgroup per (q head, token), online softmax over cached keys.
// q: [NQ][T][HD]; cache [NKV][CAP][HD]; out: [T][NQ*HD]. Token t attends to positions 0 .. pos0+t.
kernel void attn_simple(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                        device const bfloat* vc [[buffer(2)]], device bfloat* out [[buffer(3)]],
                        constant uint& CAP [[buffer(4)]], constant uint& pos0 [[buffer(5)]], constant float& scale [[buffer(6)]], constant uint& T [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y, kvh = h / NGT;
    const uint L = pos0 + t + 1;
    float qf[8], acc[8];
    for (int i = 0; i < 8; i++) { qf[i] = float(q[((ulong)h * T + t) * HD + lane * 8 + i]); acc[i] = 0; }
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + lane * 8;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + lane * 8;
    float m = -INFINITY, l = 0;
    for (uint j = 0; j < L; j++) {
        float d = 0;
        for (int i = 0; i < 8; i++) d += qf[i] * float(kb[(ulong)j * HD + i]);
        // mlx's steel attention works in log2 space: scores scaled by scale*log2(e), softmax via fast::exp2
        const float s = simd_sum(d) * scale;
        const float mn = max(m, s);
        const float corr = fast::exp2(m - mn), pj = fast::exp2(s - mn);
        l = l * corr + pj;
        // the P operand of the P.V matmul is bf16
        const float pb = float(bfloat(pj));
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * corr + pb * float(vb[(ulong)j * HD + i]);
        m = mn;
    }
    for (int i = 0; i < 8; i++) out[((ulong)t * NQ + h) * HD + lane * 8 + i] = bfloat(acc[i] / l);
}

// out[t, h*256+i] = bf16(attn * bf16(sigmoid(gate))), gate from the second half of each head's 512 q_proj columns.
kernel void attn_gate(device const bfloat* attn [[buffer(0)]], device const bfloat* qproj [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    const uint h = i / HD, d = i % HD;
    const float g = bfr(sigm(float(qproj[(ulong)t * (NQ * 2 * HD) + h * 2 * HD + HD + d])));
    out[(ulong)t * (NQ * HD) + i] = bfloat(float(attn[(ulong)t * (NQ * HD) + i]) * g);
}

// ---------------- split-K decode attention (single query row; QS assumes the q view is row-offset per call) ----------------
// Pass A: grid (chunks, NKV), 8 simdgroups; simdgroup `sg` takes every 8th key of its 128-key chunk. One K/V row read
// serves all NGT q heads of the kv head. Online softmax in registers (log2 space, as mlx's steel attention).
// Partial layout: part[(kvh*nchunks + chunk)*NGT + g] = { acc[HD], m, l } (fp32).
#define CH2 128
kernel void attn_decode_partial(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                                device const bfloat* vc [[buffer(2)]], device float* part [[buffer(3)]],
                                constant uint& CAP [[buffer(4)]], constant uint& L [[buffer(5)]],
                                constant float& scale [[buffer(6)]], constant uint& nchunks [[buffer(7)]],
                                constant uint& QS [[buffer(8)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint chunk = tg.x, kvh = tg.y;
    // QS = rows per head: q is head-major, so head h of the row being computed starts at h*QS*HD
    float qf[NGT][8];
    for (uint g = 0; g < NGT; g++)
        for (int i = 0; i < 8; i++) qf[g][i] = float(q[(ulong)(kvh * NGT + g) * QS * HD + lane * 8 + i]) * scale;
    float m[NGT], l[NGT], acc[NGT][8];
    for (uint g = 0; g < NGT; g++) { m[g] = -INFINITY; l[g] = 0; for (int i = 0; i < 8; i++) acc[g][i] = 0; }
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + lane * 8;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + lane * 8;
    for (uint jj = 0; jj < CH2 / 8; jj++) {
        const uint j = chunk * CH2 + sg + jj * 8;
        if (j >= L) break;
        float kf[8], vf[8];
        for (int i = 0; i < 8; i++) { kf[i] = float(kb[(ulong)j * HD + i]); vf[i] = float(vb[(ulong)j * HD + i]); }
        float s[NGT];
        for (uint g = 0; g < NGT; g++) { float d = 0; for (int i = 0; i < 8; i++) d += qf[g][i] * kf[i]; s[g] = d; }
        for (uint g = 0; g < NGT; g++) s[g] = simd_sum(s[g]);
        for (uint g = 0; g < NGT; g++) {
            const float mn = max(m[g], s[g]);
            const float corr = fast::exp2(m[g] - mn), p = fast::exp2(s[g] - mn);
            l[g] = l[g] * corr + p;
            const float pb = float(bfloat(p));       // the P.V product takes bf16 P
            for (int i = 0; i < 8; i++) acc[g][i] = acc[g][i] * corr + pb * vf[i];
            m[g] = mn;
        }
    }
    // merge the 8 simdgroups
    threadgroup float tm[8 * NGT], tl[8 * NGT], tacc[NGT * HD];
    if (lane == 0) for (uint g = 0; g < NGT; g++) { tm[sg * NGT + g] = m[g]; tl[sg * NGT + g] = l[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 8; r++) {
        if (sg == r) {
            for (uint g = 0; g < NGT; g++) {
                const float w = (m[g] == -INFINITY) ? 0.0f : fast::exp2(m[g] - tm[g]);
                for (int i = 0; i < 8; i++) {
                    const uint d = lane * 8 + i;
                    tacc[g * HD + d] = (r == 0 ? 0.0f : tacc[g * HD + d]) + w * acc[g][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = part + (((ulong)kvh * nchunks + chunk) * NGT) * (HD + 2);
    // NGT = 6: two simdgroups of three heads each write the merged accumulators
    if (sg < 2) {
        for (uint gi = 0; gi < 3; gi++) {
            const uint g = sg * 3 + gi;
            device float* o = out + g * (HD + 2);
            for (int i = 0; i < 8; i++) o[lane * 8 + i] = tacc[g * HD + lane * 8 + i];
            if (lane == 0) {
                float ls = 0;
                for (uint s2 = 0; s2 < 8; s2++) ls += (tm[s2 * NGT + g] == -INFINITY) ? 0.0f : tl[s2 * NGT + g] * fast::exp2(tm[s2 * NGT + g] - tm[g]);
                o[HD] = tm[g]; o[HD + 1] = ls;
            }
        }
    }
}

// ---------------- multi-row split-K decode attention (speculative verify: 2..=8 rows) ----------------
// One threadgroup per (128-key chunk, kv head); simdgroup r computes query ROW r over the whole chunk, so every
// K/V line is fetched once and serves all rows (the per-row dispatches re-read the whole KV R times — that is
// what capped speculative decoding at ~16k context, and their q view also never carried the row offset, so rows
// >= 1 silently attended with row 0's queries). Row r attends positions 0 .. POS0+r.
// Partial layout: part[(((kvh*nchunks + chunk)*R + r)*NGT + g) * (HD+2)] = { acc[HD], m, l } (fp32).
kernel void attn_rows_partial(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                              device const bfloat* vc [[buffer(2)]], device float* part [[buffer(3)]],
                              constant uint& CAP [[buffer(4)]], constant uint& POS0 [[buffer(5)]],
                              constant float& scale [[buffer(6)]], constant uint& nchunks [[buffer(7)]],
                              constant uint& R [[buffer(8)]], constant uint& QS [[buffer(9)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint chunk = tg.x, kvh = tg.y, r = sg;
    const uint L = POS0 + r + 1;
    // head h's row r of the head-major q [NQ][QS][HD] — THE row fix
    float qf[NGT][8];
    for (uint g = 0; g < NGT; g++)
        for (int i = 0; i < 8; i++) qf[g][i] = float(q[((ulong)(kvh * NGT + g) * QS + r) * HD + lane * 8 + i]) * scale;
    float m[NGT], l[NGT], acc[NGT][8];
    for (uint g = 0; g < NGT; g++) { m[g] = -INFINITY; l[g] = 0; for (int i = 0; i < 8; i++) acc[g][i] = 0; }
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + lane * 8;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + lane * 8;
    const uint jend = min((chunk + 1) * CH2, L);
    for (uint j = chunk * CH2; j < jend; j++) {
        float kf[8], vf[8];
        for (int i = 0; i < 8; i++) { kf[i] = float(kb[(ulong)j * HD + i]); vf[i] = float(vb[(ulong)j * HD + i]); }
        for (uint g = 0; g < NGT; g++) {
            float d = 0;
            for (int i = 0; i < 8; i++) d += qf[g][i] * kf[i];
            const float s = simd_sum(d);
            const float mn = max(m[g], s);
            const float corr = fast::exp2(m[g] - mn), p = fast::exp2(s - mn);
            l[g] = l[g] * corr + p;
            const float pb = float(bfloat(p));       // the P.V product takes bf16 P
            for (int i = 0; i < 8; i++) acc[g][i] = acc[g][i] * corr + pb * vf[i];
            m[g] = mn;
        }
    }
    device float* out = part + ((((ulong)kvh * nchunks + chunk) * R + r) * NGT) * (HD + 2);
    for (uint g = 0; g < NGT; g++) {
        device float* o = out + g * (HD + 2);
        for (int i = 0; i < 8; i++) o[lane * 8 + i] = acc[g][i];
        if (lane == 0) { o[HD] = m[g]; o[HD + 1] = l[g]; }
    }
}

// Merge the per-chunk partials for every row at once. Grid (NQ, R); one thread per value dim.
kernel void attn_rows_combine(device const float* part [[buffer(0)]], device bfloat* out [[buffer(1)]],
                              constant uint& nchunks [[buffer(2)]], constant uint& R [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, r = tg.y, kvh = h / NGT, g = h % NGT;
    float M = -INFINITY;
    for (uint c = 0; c < nchunks; c++) M = max(M, part[((((ulong)kvh * nchunks + c) * R + r) * NGT + g) * (HD + 2) + HD]);
    float num = 0, den = 0;
    for (uint c = 0; c < nchunks; c++) {
        device const float* o = part + ((((ulong)kvh * nchunks + c) * R + r) * NGT + g) * (HD + 2);
        const float w = (o[HD] == -INFINITY) ? 0.0f : fast::exp2(o[HD] - M);
        num += w * o[d]; den += w * o[HD + 1];
    }
    out[(ulong)(r * NQ + h) * HD + d] = bfloat(den > 0.0f ? num / den : 0.0f);
}

// Pass B: merge the per-chunk partials. Grid (NQ); one thread per value dim.
kernel void attn_decode_combine(device const float* part [[buffer(0)]], device bfloat* out [[buffer(1)]],
                                constant uint& nchunks [[buffer(2)]], uint h [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint kvh = h / NGT, g = h % NGT;
    float M = -INFINITY;
    for (uint c = 0; c < nchunks; c++) M = max(M, part[(((ulong)kvh * nchunks + c) * NGT + g) * (HD + 2) + HD]);
    float num = 0, den = 0;
    for (uint c = 0; c < nchunks; c++) {
        device const float* o = part + (((ulong)kvh * nchunks + c) * NGT + g) * (HD + 2);
        const float w = (o[HD] == -INFINITY) ? 0.0f : fast::exp2(o[HD] - M);
        num += w * o[d]; den += w * o[HD + 1];
    }
    out[(ulong)h * HD + d] = bfloat(den > 0.0f ? num / den : 0.0f);
}
