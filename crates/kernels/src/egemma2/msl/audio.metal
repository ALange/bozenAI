// EmbeddingGemma 2 audio tower kernels (Gemma 4 conformer): fp32 activations, bf16 weights (as the reference computes it).
#include <metal_stdlib>
using namespace metal;

#ifdef GEMM
// C[M,N] = clip_out( clip_in(A[M,K]) . W[N,K]^T + bias ); A, C fp32, W (and bias) bf16. 64x64 tile, 4 simdgroups of 32x32, K step 32.
// N % 64 == 0, K % 32 == 0. The clip bounds are scalar bf16 tensors (CLIP).
kernel void gemm_f32(device const float* A [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* C [[buffer(2)]],
                     constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                     device const bfloat* bias [[buffer(6)]], device const bfloat* cl_in_min [[buffer(7)]], device const bfloat* cl_in_max [[buffer(8)]],
                     device const bfloat* cl_out_min [[buffer(9)]], device const bfloat* cl_out_max [[buffer(10)]],
                     uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sA[64 * 32], sB[64 * 32];
    const uint m0 = tgid.y * 64, n0 = tgid.x * 64;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0);
#ifdef CLIP
    const float ilo = float(cl_in_min[0]), ihi = float(cl_in_max[0]);
#endif
    const uint wm = (sg >> 1) * 32, wn = (sg & 1) * 32;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        for (uint e = tid; e < 64 * 32; e += 128) {
            const uint r = e / 32, c = e % 32;
            float a = (m0 + r < M) ? A[(ulong)(m0 + r) * K + k0 + c] : 0.0f;
#ifdef CLIP
            a = clamp(a, ilo, ihi);
#endif
            sA[e] = a;
            sB[e] = float(W[(ulong)(n0 + r) * K + k0 + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], sA + (wm + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], sB + (wn + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // stage the accumulators through threadgroup memory for the guarded, clipped store
    threadgroup float sC[64 * 64];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], sC + (wm + i * 8) * 64 + wn + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef CLIP
    const float olo = float(cl_out_min[0]), ohi = float(cl_out_max[0]);
#endif
    for (uint e = tid; e < 64 * 64; e += 128) {
        const uint r = e / 64, c = e % 64;
        if (m0 + r >= M) continue;
        float v = sC[e];
#ifdef BIAS
        v += float(bias[n0 + c]);
#endif
#ifdef CLIP
        v = clamp(v, olo, ohi);
#endif
        C[(ulong)(m0 + r) * N + n0 + c] = v;
    }
}
#endif

// y = x * rsqrt(mean(x^2) + eps) * w  (fp32 rows of length D, bf16 weight; HAS_W=0: no weight).  grid (M), 256 threads
kernel void rmsnorm_f32(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* y [[buffer(2)]],
                        constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = (ulong)row * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 256) { float v = x[base + i]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float r = rsqrt(tot / float(D) + eps);
#ifdef HAS_W
    for (uint i = tid; i < D; i += 256) y[base + i] = x[base + i] * r * float(w[i]);
#else
    for (uint i = tid; i < D; i += 256) y[base + i] = x[base + i] * r;
#endif
}

// res = res + a * x (elementwise, fp32)
kernel void axpy_f32(device float* res [[buffer(0)]], device const float* x [[buffer(1)]], constant float& a [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) res[i] = res[i] + a * x[i];
}
kernel void silu_f32(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { float v = x[i]; x[i] = v / (1.0f + exp(-v)); }
}
// y[t, :D] = x[t, :D] * sigmoid(x[t, D:2D])
kernel void glu_f32(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& D [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D) return;
    const ulong b = (ulong)gid.y * 2 * D;
    y[(ulong)gid.y * D + gid.x] = x[b + gid.x] / (1.0f + exp(-x[b + D + gid.x]));
}
// zero the rows t where invalid[t] != 0
kernel void mask_rows(device float* x [[buffer(0)]], device const uchar* invalid [[buffer(1)]], constant uint& D [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < D && invalid[gid.y]) x[(ulong)gid.y * D + gid.x] = 0.0f;
}
// causal depthwise conv1d (kernel KS): y[t,c] = sum_k w[c,k] * x[t - (KS-1) + k, c]; w bf16 [C, KS]
kernel void dwconv_f32(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* y [[buffer(2)]],
                       constant uint& C [[buffer(3)]], constant uint& KS [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= C) return;
    float s = 0;
    for (uint k = 0; k < KS; k++) { const int t = int(gid.y) - int(KS - 1) + int(k); if (t >= 0) s += float(w[gid.x * KS + k]) * x[(ulong)t * C + gid.x]; }
    y[(ulong)gid.y * C + gid.x] = s;
}

#ifdef CONV
// SSCP convolution block, channels-last: input [T, F, CI] (rows of invalid[t] != 0 read as zero), 3x3 stride 2 pad 1, weight bf16 [CO, 3, 3, CI] -> out [T1, F1, CO]
kernel void sscp_conv(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* y [[buffer(2)]], device const uchar* invalid [[buffer(3)]],
                      constant uint& T [[buffer(4)]], constant uint& F [[buffer(5)]], constant uint& T1 [[buffer(6)]], constant uint& F1 [[buffer(7)]],
                      uint3 gid [[thread_position_in_grid]]) {
    const uint co = gid.x, f1 = gid.y, t1 = gid.z;
    if (co >= CO || f1 >= F1 || t1 >= T1) return;
    float s = 0;
    for (uint kh = 0; kh < 3; kh++) {
        const int t = int(2 * t1 + kh) - 1; if (t < 0 || t >= int(T) || invalid[t]) continue;
        for (uint kw = 0; kw < 3; kw++) {
            const int f = int(2 * f1 + kw) - 1; if (f < 0 || f >= int(F)) continue;
            device const float* xp = x + ((ulong)t * F + f) * CI;
            device const bfloat* wp = w + ((ulong)co * 9 + kh * 3 + kw) * CI;
            for (uint ci = 0; ci < CI; ci++) s += xp[ci] * float(wp[ci]);
        }
    }
    y[((ulong)t1 * F1 + f1) * CO + co] = s;
}
// LayerNorm (no bias) over the CO channels of each (t, f) row, then ReLU, in place.  grid (rows), 32 threads
kernel void ln_relu(device float* y [[buffer(0)]], device const bfloat* w [[buffer(1)]], constant float& eps [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float* p = y + (ulong)row * CO;
    float s = 0;
    for (uint c = lane; c < CO; c += 32) s += p[c];
    const float mean = simd_sum(s) / float(CO);
    float v = 0;
    for (uint c = lane; c < CO; c += 32) { const float d = p[c] - mean; v += d * d; }
    const float inv = rsqrt(simd_sum(v) / float(CO) + eps);
    for (uint c = lane; c < CO; c += 32) p[c] = max((p[c] - mean) * inv * float(w[c]), 0.0f);
}
#endif

#ifdef ATTN
// Chunked local attention with relative position bias (12-key causal window): logit(i, j = i - d) = softcap * tanh((q'_i . k'_j + q'_i . E[d]) / softcap), d in [0, WIN).
// q' = q * (QS * softplus(per_dim_scale)), k' = k * KS; E [WIN][NH][HD] (fp32, from the relative position projection); keys with invalid[j] are masked.
// One simdgroup per (token, head).  grid (T, NH), 32 threads. ctx [T, NH*HD].
kernel void local_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                       device const float* E [[buffer(3)]], device const bfloat* pds [[buffer(4)]], device float* ctx [[buffer(5)]],
                       device const uchar* invalid [[buffer(6)]], constant float& qscale [[buffer(7)]], constant float& kscale [[buffer(8)]],
                       constant float& cap [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint PER = HD / 32;
    const uint i = tg.x, h = tg.y;
    float qv[PER];
    for (uint r = 0; r < PER; r++) {
        const uint d = lane + 32 * r;
        const float x = float(pds[d]);
        const float sp = x > 20.0f ? x : log(1.0f + exp(x));
        qv[r] = q[((ulong)i * NH + h) * HD + d] * (qscale * sp);
    }
    float lg[WIN]; float mx = -INFINITY;
    for (uint dd = 0; dd < WIN; dd++) {
        float s = -1e9f;
        if (i >= dd && !invalid[i - dd]) {
            const uint j = i - dd;
            float a = 0;
            for (uint r = 0; r < PER; r++) { const uint d = lane + 32 * r; a += qv[r] * (k[((ulong)j * NH + h) * HD + d] * kscale + E[((ulong)dd * NH + h) * HD + d]); }
            a = simd_sum(a);
            s = cap * precise::tanh(a / cap);
        }
        lg[dd] = s; mx = max(mx, s);
    }
    float l = 0, acc[PER];
    for (uint r = 0; r < PER; r++) acc[r] = 0;
    for (uint dd = 0; dd < WIN; dd++) {
        const float p = exp(lg[dd] - mx);
        l += p;
        if (i >= dd) { const uint j = i - dd; for (uint r = 0; r < PER; r++) acc[r] += p * v[((ulong)j * NH + h) * HD + lane + 32 * r]; }
    }
    for (uint r = 0; r < PER; r++) ctx[((ulong)i * NH + h) * HD + lane + 32 * r] = acc[r] / l;
}
#endif

// fp32 -> bf16 rows (for the final quantized projection)
kernel void f32_to_bf16(device const float* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = bfloat(x[i]);
}

kernel void f32_copy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}
