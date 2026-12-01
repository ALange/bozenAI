// Inkling 2 vision tower kernels (inkling2_vision, Inkling-owned copy of the Qwen3-VL set): bf16 dense GEMM on the
// tensor units, bias / GELU / layer-scale epilogues, LayerNorm, interleaved-pair 2D rotary + head split, non-causal
// flash attention (16 heads x 64), feature scatter into the language model's rows.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef BM
#define BM 64
#define BN 64
#define SG 4
#endif

// C[M,N] = A[M,K] . B[N,K]^T (bf16 in, fp32 accumulate and fp32 out: the bias epilogue rounds once, like addmm)
kernel void vit_gemm(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* C [[buffer(2)]],
                     constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                     uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, tgid.y * BM);
    auto mB = tB.slice(0, tgid.x * BN);
    auto mC = tC.slice(tgid.x * BN, tgid.y * BM);
    op.run(mA, mB, mC);
}

// GELU as MLX evaluates it on bf16 arrays: every elementary op of the compiled graph rounds to bf16
inline float rb(float x) { return float(bfloat(x)); }
inline float gelu_tanh(float x) {   // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))
    const float x3 = rb(x * x * x);
    const float inner = rb(rb(x + rb(0.044715f * x3)) * 0.7978845608028654f);
    return rb(rb(0.5f * x) * rb(1.0f + rb(precise::tanh(inner))));
}
// erf by Abramowitz-Stegun 7.1.26 (|error| <= 1.5e-7, far below bf16 resolution)
inline float erf_f(float x) {
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-a * a);
    return x < 0 ? -y : y;
}
inline float gelu_erf(float x) {    // x * (1 + erf(x / sqrt(2))) / 2
    return rb(rb(x * rb(1.0f + rb(erf_f(rb(x * 0.7071067811865476f))))) * 0.5f);
}

// y[m, n] = act(x[m, n] + b[n]) (+ res[m, n]); ACT 0 none, 1 gelu tanh, 2 gelu erf. Roundings as MLX: linear output bf16,
// activation on the bf16 value, residual add in bf16.
// (Inkling: optional layer scale before the residual: res + bf16(gamma * v); b may be absent (has_bias = 0).)
kernel void vit_bias_act(device const float* x [[buffer(0)]], device const bfloat* b [[buffer(1)]], device const bfloat* res [[buffer(2)]],
                         device bfloat* y [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& act [[buffer(5)]], constant uint& has_res [[buffer(6)]],
                         device const bfloat* gamma [[buffer(7)]], constant uint& has_gamma [[buffer(8)]], constant uint& has_bias [[buffer(9)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, m = gid.y;
    if (n >= N) return;
    const ulong i = (ulong)m * N + n;
    float v = float(bfloat(float(x[i]) + (has_bias ? float(b[n]) : 0.0f)));
    if (act == 1) v = float(bfloat(gelu_tanh(v)));
    else if (act == 2) v = float(bfloat(gelu_erf(v)));
    if (has_gamma) v = float(bfloat(v * float(gamma[n])));
    if (has_res) v = float(res[i]) + v;
    y[i] = bfloat(v);
}

// LayerNorm over rows of D (weight + bias), fp32 statistics. One threadgroup (256 threads) per row.
kernel void vit_layernorm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device const bfloat* b [[buffer(2)]],
                          device bfloat* y [[buffer(3)]], constant uint& D [[buffer(4)]], constant float& eps [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][8];
    device const bfloat* xr = x + (ulong)row * D;
    float s = 0, s2 = 0;
    for (uint i = tid; i < D; i += 256) { const float v = float(xr[i]); s += v; s2 += v * v; }
    s = simd_sum(s); s2 = simd_sum(s2);
    if (lane == 0) { red[0][sg] = s; red[1][sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0; s2 = 0;
    for (uint i = 0; i < 8; i++) { s += red[0][i]; s2 += red[1][i]; }
    const float mean = s / float(D);
    const float var = max(s2 / float(D) - mean * mean, 0.0f);
    const float r = rsqrt(var + eps);
    for (uint i = tid; i < D; i += 256) y[(ulong)row * D + i] = bfloat((float(xr[i]) - mean) * r * float(w[i]) + float(b[i]));
}

#define VH 16
#define VD 64
#define VDP 64
// qkv [N][3][VH][VD] -> q, k (2D rotary, fp32 math, bf16 out) and v, head-major [VH][N][VD].
// tab: [N][32] fp32 angles, one per dim pair (pairs 0..15: column position x freqs, 16..31: row position y freqs);
// interleaved pairs (2j, 2j+1): out = x * cos + rotate_pairs(x) * sin with rotate_pairs(a, b) = (-b, a).
kernel void vit_rope_split(device const bfloat* qkv [[buffer(0)]], device const float* tab [[buffer(1)]],
                           device bfloat* q [[buffer(2)]], device bfloat* k [[buffer(3)]], device bfloat* v [[buffer(4)]],
                           constant uint& N [[buffer(5)]], uint3 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, h = gid.y, n = gid.z;
    if (n >= N) return;
    const ulong o = ((ulong)h * N + n) * VDP + d;
    device const bfloat* row = qkv + (ulong)n * 3 * VH * VD;
    const float a = tab[n * 32 + d / 2];
    const float c = precise::cos(a), s = precise::sin(a);
    const uint pd = d ^ 1u;
    const float sg = (d & 1u) ? 1.0f : -1.0f;
    const float qx = float(row[h * VD + d]), qp = float(row[h * VD + pd]);
    const float kx = float(row[VH * VD + h * VD + d]), kp = float(row[VH * VD + h * VD + pd]);
    q[o] = bfloat(qx * c + sg * qp * s);
    k[o] = bfloat(kx * c + sg * kp * s);
    v[o] = row[2 * VH * VD + h * VD + d];
}

// Non-causal flash attention over ONE image's tokens [0, N): q/k/v head-major [VH][N][VDP]; out [N][VH * VD].
// One threadgroup = (64 queries, 1 head), tensor-unit S = Q K^T and O += P V, online softmax in threadgroup memory.
#define FBQ 64
#define FBK 64
kernel void vit_flash(device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]], device bfloat* v [[buffer(2)]],
                      device bfloat* out [[buffer(3)]], constant uint& N [[buffer(4)]], constant float& scale [[buffer(5)]],
                      uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q0 = tgid.x * FBQ, h = tgid.y;
    threadgroup float sS[FBQ * FBK];
    threadgroup bfloat sP[FBQ * FBK];
    threadgroup float st_m[FBQ], st_l[FBQ], st_c[FBQ];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q + (ulong)h * N * VDP, dextents<int32_t, 2>(VDP, N));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(k + (ulong)h * N * VDP, dextents<int32_t, 2>(VDP, N));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(v + (ulong)h * N * VDP, dextents<int32_t, 2>(VDP, N));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(FBK, FBQ));
    constexpr auto descS = matmul2d_descriptor(FBQ, FBK, VDP, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descO = matmul2d_descriptor(FBQ, VDP, FBK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;
    auto mQ = tQ.slice<VDP, FBQ>(0, q0);
    auto mV0 = tV.slice<VDP, FBK>(0, 0);
    auto mP0 = tP.slice<FBK, FBQ>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP0), decltype(mV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    for (uint i = tid; i < FBQ; i += SG * 32) { st_m[i] = -INFINITY; st_l[i] = 0.0f; st_c[i] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kv0 = 0; kv0 < N; kv0 += FBK) {
        auto mK = tK.slice<VDP, FBK>(0, kv0);
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opS.run(mQ, mK, cS);
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);
            const uint col = idx[0], row = idx[1];
            sS[row * FBK + col] = (kv0 + col < N) ? cS[i] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < FBQ) {
            const uint r = tid;
            const float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = 0; c < FBK; c++) tmax = max(tmax, sS[r * FBK + c]);
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : exp(mx - mn);
            float l = st_l[r] * corr;
            for (uint c = 0; c < FBK; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : exp(sS[r * FBK + c] - mn);
                const bfloat pb = bfloat(p);
                sP[r * FBK + c] = pb;
                l += float(pb);
            }
            st_m[r] = mn; st_l[r] = l; st_c[r] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto idx = cO.get_multidimensional_index(i);
            cO[i] *= st_c[idx[1]];
        }
        auto mV = tV.slice<VDP, FBK>(0, kv0);
        auto mP = tP.slice<FBK, FBQ>(0, 0);
        opO.run(mP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);
        const uint row = idx[1], d = idx[0];
        if (q0 + row >= N || d >= VD) continue;
        out[(ulong)(q0 + row) * (VH * VD) + h * VD + d] = bfloat(cO[i] / st_l[row]);
    }
}

// hidden[rows[i]][:] = feat[fidx[i]][:] (image feature rows into a chunk's embedded rows)
kernel void vit_scatter_rows(device const bfloat* feat [[buffer(0)]], device const uint* fidx [[buffer(1)]], device const uint* rows [[buffer(2)]],
                             device bfloat* hidden [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, i = gid.y;
    if (d >= H) return;
    hidden[(ulong)rows[i] * H + d] = feat[(ulong)fidx[i] * H + d];
}
