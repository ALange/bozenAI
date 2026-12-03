// EmbeddingGemma 2 text tower elementwise / norm / attention kernels. All activations bf16, reductions in fp32.
// The rounding points follow the reference (mlx_vlm) op by op: every elementwise result is rounded to bf16 once.
#include <metal_stdlib>
using namespace metal;

inline uint ldw(device const uint* p, uint j, uint sh) {
    return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh)));
}
inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

#ifdef GS
// 8-bit quantized embedding gather * scale (sqrt(H) rounded to bf16): out[t, :] = bf16(bf16(dequant(W[ids[t]])) * scale).  grid (H/4, T)
kernel void embed_scaled(device const uint* ids [[buffer(0)]], device const uint* w [[buffer(1)]],
                         device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                         device bfloat* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& wsh [[buffer(6)]],
                         constant float& scale [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= H / 4) return;
    const ulong tok = ids[t];
    const uint v = ldw(w + tok * (H / 4), j, wsh);
    const uint g = (j * 4) / GS;
    const float sc = float(scales[tok * (H / GS) + g]), bi = float(biases[tok * (H / GS) + g]);
    for (uint b = 0; b < 4; b++) {
        const float e = float(bfloat(sc * float((v >> (8 * b)) & 0xFF) + bi));
        out[(ulong)t * H + j * 4 + b] = bfloat(e * scale);
    }
}

#endif  // GS

// y = bf16(x * rsqrt(mean(x^2) + eps) * w[i]) over groups of GROUP elements of each length-D row (w shared by all groups).
// grid (D/GROUP, M) threadgroups of 256 threads.
kernel void rmsnorm_w(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* y [[buffer(2)]],
                      constant uint& D [[buffer(3)]], constant uint& GROUP [[buffer(4)]], constant float& eps [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = (ulong)tg.y * D + (ulong)tg.x * GROUP;
    float ss = 0;
    for (uint i = tid; i < GROUP; i += 256) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float r = rsqrt(tot / float(GROUP) + eps);
    for (uint i = tid; i < GROUP; i += 256) y[base + i] = bfloat(float(x[base + i]) * r * float(w[i]));
}

// Residual update with a post-norm: x[t,:] = bf16(x + bf16(rmsnorm(b[t,:]) * w)), then (SCALE) x = bf16(x * scalar[0]).  grid (1, M), 256 threads
kernel void rmsnorm_add(device bfloat* x [[buffer(0)]], device const bfloat* b [[buffer(1)]], device const bfloat* w [[buffer(2)]],
                        constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]], device const bfloat* scalar [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = (ulong)tg.y * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 256) { float v = float(b[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float r = rsqrt(tot / float(D) + eps);
    for (uint i = tid; i < D; i += 256) {
        const float n = float(bfloat(float(b[base + i]) * r * float(w[i])));
        float o = float(bfloat(float(x[base + i]) + n));
#ifdef SCALE
        o = float(bfloat(o * float(scalar[0])));
#endif
        x[base + i] = bfloat(o);
    }
}

#ifdef GEOM
// q/k/v preparation: q,k heads: RMSNorm(head_dim) * weight, then split-half RoPE at position t (cos/sin rounded to bf16);
// v heads: RMSNorm without weight. Reads the token-major projections [T, heads*HD], writes head-major [heads][CAP][HD].
// One simdgroup per (head, token).  grid (NH + 2*NKV, T), 32 threads.
// Reference rounding: n = bf16(norm); out = bf16(bf16(n*cos) + bf16(rot*sin)).
kernel void qkv_prep(device const bfloat* q [[buffer(0)]], device const bfloat* k [[buffer(1)]], device const bfloat* v [[buffer(2)]],
                     device const bfloat* qw [[buffer(3)]], device const bfloat* kw [[buffer(4)]],
                     constant float& theta [[buffer(5)]], constant float& eps [[buffer(6)]],
                     device bfloat* qo [[buffer(7)]], device bfloat* ko [[buffer(8)]], device bfloat* vo [[buffer(9)]], constant uint& CAP [[buffer(10)]], device const uint2* seg [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y;
    device const bfloat* p; device bfloat* o; device const bfloat* w; bool rope = true;
    if (h < NH) { p = q + ((ulong)t * NH + h) * HD; o = qo + ((ulong)h * CAP + t) * HD; w = qw; }
    else if (h < NH + NKV) { const uint g = h - NH; p = k + ((ulong)t * NKV + g) * HD; o = ko + ((ulong)g * CAP + t) * HD; w = kw; }
    else { const uint g = h - NH - NKV; p = v + ((ulong)t * NKV + g) * HD; o = vo + ((ulong)g * CAP + t) * HD; w = qw; rope = false; }
    float ss = 0;
    for (uint i = lane; i < HD; i += 32) { float x = float(p[i]); ss += x * x; }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(HD) + eps);
    if (!rope) { for (uint i = lane; i < HD; i += 32) o[i] = bfloat(float(p[i]) * r); return; }
    const uint hh = HD / 2;
    for (uint i = lane; i < hh; i += 32) {
        const float lo = float(bfloat(float(p[i]) * r * float(w[i])));
        const float hi = float(bfloat(float(p[i + hh]) * r * float(w[i + hh])));
        const float freq = 1.0f / precise::pow(theta, float(2 * i) / float(HD));
        const float ang = float(t - seg[t].x) * freq;
        const float c = float(bfloat(precise::cos(ang))), s = float(bfloat(precise::sin(ang)));
        o[i] = bfloat(float(bfloat(lo * c)) + float(bfloat(-hi * s)));
        o[i + hh] = bfloat(float(bfloat(hi * c)) + float(bfloat(lo * s)));
    }
}

#endif  // GEOM

// out = bf16(bf16(gelu_tanh(gate)) * up)
kernel void gelu_mul(device const bfloat* g [[buffer(0)]], device const bfloat* u [[buffer(1)]], device bfloat* o [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    o[i] = bfloat(float(bfloat(gelu_tanh(float(g[i])))) * float(u[i]));
}

// per-layer-input gate: out[t, j] = bf16(bf16(gelu_tanh(g[t, j])) * pli[t * pstride + poff + j]).  grid (W, T)
kernel void ple_gate(device const bfloat* g [[buffer(0)]], device const bfloat* pli [[buffer(1)]], device bfloat* o [[buffer(2)]],
                     constant uint& W [[buffer(3)]], constant uint& pstride [[buffer(4)]], constant uint& poff [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= W) return;
    o[(ulong)gid.y * W + gid.x] = bfloat(float(bfloat(gelu_tanh(float(g[(ulong)gid.y * W + gid.x])))) * float(pli[(ulong)gid.y * pstride + poff + gid.x]));
}

// x = bf16(x * c) elementwise (c rounded to bf16 by the caller)
kernel void scale_bf16(device bfloat* x [[buffer(0)]], constant float& c [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    x[i] = bfloat(float(x[i]) * c);
}

// Mean pooling over the rows of x [*, D] of each segment (fp32 accumulation) followed by L2 normalisation -> out fp32 [nseg, D].
// One threadgroup of 256 threads per segment; segment s covers rows starts[s] .. starts[s+1]; D <= 1024.
kernel void pool_l2(device const bfloat* x [[buffer(0)]], device float* out [[buffer(1)]], device const uint* starts [[buffer(2)]], constant uint& D [[buffer(3)]],
                    uint seg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = starts[seg], r1 = starts[seg + 1], T = r1 - r0;
    float acc[4] = {0, 0, 0, 0};
    for (uint t = r0; t < r1; t++)
        for (uint r = 0; r < 4; r++) { uint c = tid + 256 * r; if (c < D) acc[r] += float(x[(ulong)t * D + c]); }
    float ss = 0;
    for (uint r = 0; r < 4; r++) { acc[r] /= float(T); ss += acc[r] * acc[r]; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float inv = 1.0f / max(sqrt(tot), 1e-9f);
    for (uint r = 0; r < 4; r++) { uint c = tid + 256 * r; if (c < D) out[(ulong)seg * D + c] = acc[r] * inv; }
}
