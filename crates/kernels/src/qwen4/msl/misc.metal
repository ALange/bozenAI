#include <metal_stdlib>
using namespace metal;
#ifndef GS
#define GS 64
#endif
#ifndef DIL
#define DIL 3
#endif
inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }

// Quantized (8-bit, group GS) embedding row gather, written HC times (hidden streams are tiled): out [T, HC*H].
// grid: (H/4 words, T). W row = H*8/32 words.
kernel void embed_tile(device const uint* ids [[buffer(0)]], device const uint* w [[buffer(1)]],
                       device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                       device bfloat* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& HC [[buffer(6)]],
                       constant uint& wsh [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= H / 4) return;
    const ulong tok = ids[t];
    const uint v = ldw(w + tok * (H / 4), j, wsh);
    const uint g = (j * 4) / GS;
    const float sc = float(scales[tok * (H / GS) + g]), bi = float(biases[tok * (H / GS) + g]);
    for (uint b = 0; b < 4; b++) {
        bfloat o = bfloat(sc * float((v >> (8 * b)) & 0xFF) + bi);
        for (uint s = 0; s < HC; s++) out[(ulong)t * HC * H + s * H + j * 4 + b] = o;
    }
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

// argmax over a reduced vocabulary: writes map[argmax] (the full-vocabulary id) instead of the index
kernel void argmax_map(device const bfloat* x [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]], device const uint* map [[buffer(3)]],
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
        out[0] = map[i];
    }
}







kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// conditional copy: only when the previous round REJECTED the draft (ctrl[1] == 0)
kernel void copy_u32_if_reject(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                               device const uint* ctrl [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (ctrl[1] == 0 && i < n) dst[i] = src[i];
}














// ---------------- speculative sampling ----------------
// Top-K (K <= 64) logits of each row (radix select on order-preserving keys, 3 passes of 11/11/10 bits), sorted descending.
// Grid (R) threadgroups of 1024 threads. cidx [R][64] token ids, cval [R][64] logits.
inline uint okey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

inline float urand(uint seed, uint round, uint i, uint purpose) {
    uint h = seed ^ (round * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu) ^ (purpose * 0xC2B2AE35u);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
// Filtered (temperature, top-k = K candidates, top-p) distribution of one candidate row, recomputed from the logits on demand
// (no private probability arrays: they miscompiled on this toolchain). prob(j) = w(j) / z2 for j < keep.
inline float cw(device const float* cv, uint j, float temp) { return exp((cv[j] - cv[0]) / temp); }
inline void cfilter(device const float* cv, uint K, float temp, float top_p, thread uint& keep, thread float& z2) {
    float z = 0; for (uint j = 0; j < K; j++) z += cw(cv, j, temp);
    float acc = 0; keep = K; bool done = false;
    for (uint j = 0; j < K; j++) { if (!done) { acc += cw(cv, j, temp) / z; if (acc >= top_p) { keep = j + 1; done = true; } } }
    z2 = 0; for (uint j = 0; j < keep; j++) z2 += cw(cv, j, temp);
}

inline float qof(device const uint* sid, device const float* sq, uint slot, uint id) { float q = 0; for (uint t = 0; t < 64; t++) if (sid[slot * 64 + t] == id) q = sq[slot * 64 + t]; return q; }

// out = silu(gate) * up
kernel void swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                   device bfloat* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float t = float(gate[i]);
    float sil = bfr(t * bfr(sigm(t)));
    out[i] = bfloat(sil * float(up[i]));
}
