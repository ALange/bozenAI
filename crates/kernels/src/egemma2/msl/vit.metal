// EmbeddingGemma 2 vision tower kernels (Gemma 4 vision encoder): dense bf16 GEMM, patch position embeddings, q/k/v prep with 2-D RoPE,
// 3x3 average pooling, row scatter. Rounding points follow the reference (mlx_vlm gemma4/vision.py).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifdef GEMM
// C[M,N] = A[M,K] . W[N,K]^T on the tensor units; bf16 in/out, fp32 accumulate. A rows padded to BM; N % BN == 0, K % BK == 0.
kernel void gemm_bf16(device bfloat* A [[buffer(0)]], device bfloat* W [[buffer(1)]], device bfloat* C [[buffer(2)]],
                      constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                      uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW(W, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto mA0 = tA.slice<BK, BM>(0, m0);
    auto mB0 = tW.slice<BK, BN>(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        auto mA = tA.slice<BK, BM>(k0, m0);
        auto mB = tW.slice<BK, BN>(k0, n0);
        op.run(mA, mB, cT);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const uint r = m0 + idx[1], c = n0 + idx[0];
        if (r < M) C[(ulong)r * N + c] = bfloat(cT[i]);
    }
}
#endif

// hidden[t,:] = bf16(h[t,:] + bf16(tab[0][x_t][:] + tab[1][y_t][:])); pos = int2 (x, y) per patch; tab [2][TABN][D].  grid (D, T)
kernel void vit_pos_add(device bfloat* h [[buffer(0)]], device const bfloat* tab [[buffer(1)]], device const int2* pos [[buffer(2)]],
                        constant uint& D [[buffer(3)]], constant uint& TABN [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D) return;
    const int2 p = pos[gid.y];
    const float a = float(tab[(ulong)p.x * D + gid.x]), b = float(tab[((ulong)TABN + p.y) * D + gid.x]);
    const ulong i = (ulong)gid.y * D + gid.x;
    h[i] = bfloat(float(h[i]) + float(bfloat(a + b)));
}

#ifdef GEOM
// q/k/v prep of the vision encoder: RMSNorm over head_dim (q, k with weight; v without), q/k 2-D RoPE (base 100: the head is split in two
// halves, x positions rotate the first, y positions the second, rotate_half inside each half). Token-major [T, NH*HD] -> head-major [NH][CAP][HD].
kernel void vit_prep(device const bfloat* q [[buffer(0)]], device const bfloat* k [[buffer(1)]], device const bfloat* v [[buffer(2)]],
                     device const bfloat* qw [[buffer(3)]], device const bfloat* kw [[buffer(4)]], device const int2* pos [[buffer(5)]],
                     constant float& eps [[buffer(6)]], constant float& base [[buffer(7)]],
                     device bfloat* qo [[buffer(8)]], device bfloat* ko [[buffer(9)]], device bfloat* vo [[buffer(10)]], constant uint& CAP [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg.x % NH, which = tg.x / NH, t = tg.y;
    device const bfloat* src = which == 0 ? q : (which == 1 ? k : v);
    device bfloat* dst = (which == 0 ? qo : (which == 1 ? ko : vo)) + ((ulong)hh * CAP + t) * HD;
    device const bfloat* p = src + ((ulong)t * NH + hh) * HD;
    device const bfloat* w = which == 0 ? qw : kw;
    float ss = 0;
    for (uint i = lane; i < HD; i += 32) { float x = float(p[i]); ss += x * x; }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(HD) + eps);
    if (which == 2) { for (uint i = lane; i < HD; i += 32) dst[i] = bfloat(float(p[i]) * r); return; }
    const int2 ps = pos[t];
    constexpr uint CH = HD / 2, HF = CH / 2;      // channels per spatial dim, half of them
    for (uint d = 0; d < 2; d++) {
        const float position = float(d == 0 ? ps.x : ps.y);
        for (uint i = lane; i < HF; i += 32) {
            const uint a = d * CH + i, b = a + HF;
            const float lo = float(bfloat(float(p[a]) * r * float(w[a])));
            const float hi = float(bfloat(float(p[b]) * r * float(w[b])));
            const float timescale = precise::pow(base, (2.0f / float(CH)) * float(i));
            const float ang = position / timescale;
            const float c = float(bfloat(precise::cos(ang))), s = float(bfloat(precise::sin(ang)));
            dst[a] = bfloat(float(bfloat(lo * c)) + float(bfloat(-hi * s)));
            dst[b] = bfloat(float(bfloat(hi * c)) + float(bfloat(lo * s)));
        }
    }
}
#endif

// RMSNorm without a learnable scale: y = bf16(x * rsqrt(mean(x^2) + eps)).  grid (M), 256 threads, row length D
kernel void rmsnorm_nw(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant uint& D [[buffer(2)]], constant float& eps [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = (ulong)row * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 256) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float r = rsqrt(tot / float(D) + eps);
    for (uint i = tid; i < D; i += 256) y[base + i] = bfloat(float(x[base + i]) * r);
}

// 3x3 average pooling of the (PH x PW) patch grid (row-major) into (PH/3 x PW/3) tokens, then * scale (bf16 value of sqrt(hidden)).
// out[(gy*GW + gx), :] = bf16( bf16(mean of the 9 patches) * scale ).  grid (D, tokens)
kernel void vit_pool(device const bfloat* x [[buffer(0)]], device bfloat* out [[buffer(1)]], constant uint& PW [[buffer(2)]], constant uint& D [[buffer(3)]],
                     constant float& scale [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D) return;
    const uint GW = PW / 3, gy = gid.y / GW, gx = gid.y % GW;
    float acc = 0;
    for (uint dy = 0; dy < 3; dy++) for (uint dx = 0; dx < 3; dx++) acc += float(x[((ulong)(gy * 3 + dy) * PW + gx * 3 + dx) * D + gid.x]);
    out[(ulong)gid.y * D + gid.x] = bfloat(float(bfloat(acc / 9.0f)) * scale);
}

// dst[pos[i], :] = src[i, :] for i < n rows of length D (bf16).  grid (D, n)
kernel void scatter_rows(device const bfloat* src [[buffer(0)]], device const uint* pos [[buffer(1)]], device bfloat* dst [[buffer(2)]],
                         constant uint& D [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D) return;
    dst[(ulong)pos[gid.y] * D + gid.x] = src[(ulong)gid.y * D + gid.x];
}
