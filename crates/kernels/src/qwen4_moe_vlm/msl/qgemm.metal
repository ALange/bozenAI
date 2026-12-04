// Prefill GEMM on the M5 tensor units: C[M,N] = A[M,K] * dequant(W[N,K])^T
// A, C bf16. W: MLX affine packed (BITS in {6,8}, group GS) at arbitrary byte alignment (wsh = residual shift in bits).
// Per K step the weight tile [BN x BK] is dequantized into threadgroup memory (bf16: fp32 scale*q+bias rounded once),
// then multiplied with the activation tile through matmul2d. BITS, GS, BM, BN, BK, SG injected via #define.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline uint ldw(device const uint* p, uint j, uint sh) {
    return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh)));
}

#define NT (SG * 32)
inline uint pack2(float a, float b) { return uint(as_type<ushort>(bfloat(a))) | (uint(as_type<ushort>(bfloat(b))) << 16); }

kernel void qgemm(
    device bfloat* A            [[buffer(0)]],
    device const uint* W        [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
#ifdef SPLITK
    device float* C             [[buffer(4)]],
#else
    device bfloat* C            [[buffer(4)]],
#endif
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& wsh          [[buffer(8)]],
#ifdef MIX
    device const bfloat* NRM    [[buffer(9)]],
    device bfloat* OUTM         [[buffer(10)]],
#endif
#ifdef SPLITK
    uint3 tgid [[threadgroup_position_in_grid]],
#else
    uint2 tgid [[threadgroup_position_in_grid]],
#endif
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup bfloat sB[BN * BK];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(BK, BN));

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;

#ifdef MIX
    // tile = 4 streams x 16 columns of the hyper-connection up projection: tile column c maps to weight row (c / 16) * HH + j0 + c % 16
    constexpr uint HH = 2048;
    const uint m0 = tgid.y * BM, n0 = 0, j0 = tgid.x * 16;
#else
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
#endif
    auto mA0 = tA.slice<BK, BM>(0, m0);
    auto mB0 = tB.slice<BK, BN>(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint wpr = K * BITS / 32, gpr = K / GS;
    constexpr uint PIECES = BK / 32;               // 32 values per job
    constexpr uint JOBS = BN * PIECES;

#ifdef SPLITK
    const uint kbeg = tgid.z * (K / SPLITK), kend = kbeg + K / SPLITK;
#else
    const uint kbeg = 0, kend = K;
#endif
    for (uint k0 = kbeg; k0 < kend; k0 += BK) {
#ifndef NODEQ
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / PIECES, piece = j % PIECES;
            const uint kk = k0 + piece * 32;
#ifdef MIX
            const ulong row = (ulong)(r / 16) * HH + j0 + (r % 16);
#else
            const ulong row = n0 + r;
#endif
            device const uint* wr = W + row * wpr + (kk * BITS / 32);
            const float sc = float(scales[row * gpr + kk / GS]);
            const float bi = float(biases[row * gpr + kk / GS]);
            threadgroup uint* dst = (threadgroup uint*)(sB + r * BK + piece * 32);
            if (BITS == 8) {
                for (uint w = 0; w < 8; w++) {
                    uint v = ldw(wr, w, wsh);
                    dst[w * 2]     = pack2(sc * float(v & 0xFF) + bi, sc * float((v >> 8) & 0xFF) + bi);
                    dst[w * 2 + 1] = pack2(sc * float((v >> 16) & 0xFF) + bi, sc * float(v >> 24) + bi);
                }
            } else if (BITS == 4) { // 32 values in 4 words
                for (uint w = 0; w < 4; w++) {
                    const uint v = ldw(wr, w, wsh);
                    dst[w * 4]     = pack2(sc * float(v & 15) + bi, sc * float((v >> 4) & 15) + bi);
                    dst[w * 4 + 1] = pack2(sc * float((v >> 8) & 15) + bi, sc * float((v >> 12) & 15) + bi);
                    dst[w * 4 + 2] = pack2(sc * float((v >> 16) & 15) + bi, sc * float((v >> 20) & 15) + bi);
                    dst[w * 4 + 3] = pack2(sc * float((v >> 24) & 15) + bi, sc * float(v >> 28) + bi);
                }
            } else { // 6 bit: 32 values in 6 words
                uint ww[7];
                for (uint w = 0; w < 6; w++) ww[w] = ldw(wr, w, wsh);
                ww[6] = 0;
                for (uint i = 0; i < 32; i += 2) {
                    float q[2];
                    for (uint t = 0; t < 2; t++) {
                        uint bit = (i + t) * 6, wi = bit >> 5, sh = bit & 31;
                        uint v = ww[wi] >> sh;
                        if (sh > 26) v |= ww[wi + 1] << (32 - sh);
                        q[t] = sc * float(v & 63) + bi;
                    }
                    dst[i >> 1] = pack2(q[0], q[1]);
                }
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice<BK, BM>(k0, m0);
        auto mB = tB.slice<BK, BN>(0, 0);
#ifndef NOMMA
        op.run(mA, mB, cT);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#ifdef MIX
    // epilogue: u = bf16(acc) -> out[m, j] = bf16( mean_s bf16( bf16(sigmoid(u_s)) * normed[m, s, j] ) )  (same rounding as hc_mix)
    threadgroup bfloat sU[BM * 64];
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        sU[idx[1] * 64 + idx[0]] = bfloat(cT[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < BM * 16; e += NT) {
        const uint r = e / 16, jj = e % 16, m = m0 + r;
        if (m >= M) continue;
        float acc = 0;
        for (uint s = 0; s < 4; s++) {
            const float u = float(sU[r * 64 + s * 16 + jj]);
            const float sg = float(bfloat(1.0f / (1.0f + exp(-u))));
            acc += float(bfloat(sg * float(NRM[(ulong)m * 4 * HH + s * HH + j0 + jj])));
        }
        OUTM[(ulong)m * HH + j0 + jj] = bfloat(acc / 4.0f);
    }
}
#else
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);   // (col, row) within the tile
        const uint r = m0 + idx[1], c = n0 + idx[0];
#ifdef SPLITK
        if (r < M) C[(ulong)tgid.z * M * N + (ulong)r * N + c] = cT[i];
#else
        if (r < M) C[(ulong)r * N + c] = bfloat(cT[i]);
#endif
    }
}
#endif
