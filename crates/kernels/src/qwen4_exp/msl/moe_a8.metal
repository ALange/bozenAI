// INT8-activation (A8) prefill kernels.
//  act_quant: x[M,K] bf16 -> Qa int8 with one scale Sa[m,g] = amax/127 per 64-group, Ra[m,g] = sum of the int8 codes of the group.
//  moe_gemm_a8: routed-expert gate+up(+SwiGLU) on int8 x int8 -> int32 tensor ops, one K group (BK = GS) per matmul,
//               out = sum_g Sa_g * (Sw_g * acc_g + Bw_g * Ra_g)     (weights are decoded to int8 codes, no bf16 dequant).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }

// One threadgroup per row, K/8 threads: 8 lanes per 64-group (8 elements per lane). Scale per (row, group).
kernel void act_quant(device const bfloat* X [[buffer(0)]], device int8_t* Q [[buffer(1)]], device float* Sa [[buffer(2)]], device float* Ra [[buffer(3)]],
                      constant uint& K [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    float v[8];
    float amax = 0.0f;
    uint4 raw = *(device const uint4*)(X + (ulong)row * K + tid * 8);
    thread const bfloat* b = (thread const bfloat*)&raw;
    for (uint i = 0; i < 8; i++) { v[i] = float(b[i]); amax = max(amax, fabs(v[i])); }
    amax = max(amax, simd_shuffle_xor(amax, 1)); amax = max(amax, simd_shuffle_xor(amax, 2)); amax = max(amax, simd_shuffle_xor(amax, 4));
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / scale;
    int s = 0;
    uint2 packed;
    thread char* o = (thread char*)&packed;
    for (uint i = 0; i < 8; i++) { int q = int(clamp(rint(v[i] * inv), -127.0f, 127.0f)); o[i] = (char)q; s += q; }
    *(device uint2*)(Q + (ulong)row * K + tid * 8) = packed;
    s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
    if ((tid & 7) == 0) { device float2* sr = (device float2*)Sa; sr[(ulong)row * (K / 64) + tid / 8] = float2(scale, float(s)); }   // (scale, code sum) interleaved; Ra unused
}

#define NT (SG * 32)

// Tiles come from moe_sort. W*: expert-stacked packed 6-bit weights [E, N, K], group size 64 (BK = 64).
// MODE 0: OUT[sorted_row, n] = swiglu(gate, up), activation rows gathered per token (sorted_pair / TOPK).
// MODE 1: OUT[pair, n] = down(act_sorted[row]) with the already-sorted int8 rows (row = start + r), scattered to pair rows.
kernel void moe_gemm_a8(device const int8_t* Qa [[buffer(0)]], device const float* Sa [[buffer(1)]], device const float* Ra [[buffer(2)]],
                        device const uint* W [[buffer(3)]], device const bfloat* Sc [[buffer(4)]], device const bfloat* Bi [[buffer(5)]],
                        device const uint* W2 [[buffer(6)]], device const bfloat* Sc2 [[buffer(7)]], device const bfloat* Bi2 [[buffer(8)]],
                        device bfloat* OUT [[buffer(9)]],
                        device const uint* sorted_pair [[buffer(10)]], device const uint4* tiles [[buffer(11)]], device const uint* ntiles [[buffer(12)]],
                        constant uint& N [[buffer(13)]], constant uint& K [[buffer(14)]], constant uint& wsh [[buffer(15)]], constant uint& wsh2 [[buffer(16)]],
                        uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint tile = tgid.y;
    if (tile >= ntiles[0]) return;
    const uint4 ti = tiles[tile];
    const uint e = ti.x, start = ti.y, nr = ti.z;
    const uint n0 = tgid.x * BN;
    constexpr uint NM = MODE == 0 ? 2 : 1;          // weight matrices per tile

    threadgroup int8_t sA[BM * BK];
    threadgroup int8_t sB[NM][BN * BK];
    threadgroup float sS[NM][BN], sBi[NM][BN], sR[BM], sQ[BM];
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(sB[0], dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tA.slice<BK, BM>(0, 0);
    auto mB0 = tB0.slice<BK, BN>(0, 0);
    auto cGi = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    auto cG = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
#if MODE == 0
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(sB[1], dextents<int32_t, 2>(BK, BN));
    auto cUi = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    auto cU = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
#endif
    constexpr uint CAPC = BM * BN / NT;            // elements per thread (== get_capacity())
    ushort ccol[CAPC], crow[CAPC];
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAPC; ++i) {
        cG[i] = 0.0f;
#if MODE == 0
        cU[i] = 0.0f;
#endif
        ccol[i] = 0; crow[i] = 0xFFFF;
        if (cG.is_valid_element(i)) { auto idx = cG.get_multidimensional_index(i); ccol[i] = idx[0]; crow[i] = idx[1]; }
    }
    const ulong wpr = (ulong)K * 6 / 32, gpr = K / 64;
    const ulong ebase_w = (ulong)e * N * wpr, ebase_s = (ulong)e * N * gpr;
    constexpr uint VPJ = 16;                       // 16 codes per job = 3 words
    constexpr uint JOBS = BN * (BK / VPJ);
    constexpr uint A_VECS = BM * (BK / 16);
    const uint g_total = K / 64;

    for (uint g = 0; g < g_total; g++) {
        const uint k0 = g * BK;
        // activation rows (int8), 16 codes per vector
        for (uint vi = tid; vi < A_VECS; vi += NT) {
            const uint r = vi / (BK / 16), c16 = vi % (BK / 16);
            uint4 val = uint4(0);
            if (r < nr) {
#if MODE == 0
                const ulong row = sorted_pair[start + r] / TOPK;
#else
                const ulong row = start + r;
#endif
                val = *(device const uint4*)(Qa + row * K + k0 + c16 * 16);
            }
            *(threadgroup uint4*)(sA + r * BK + c16 * 16) = val;
        }
        // per-group metadata
        for (uint j = tid; j < BN; j += NT) {
            const ulong si = ebase_s + (ulong)(n0 + j) * gpr + g;
            sS[0][j] = float(Sc[si]); sBi[0][j] = float(Bi[si]);
#if MODE == 0
            sS[1][j] = float(Sc2[si]); sBi[1][j] = float(Bi2[si]);
#endif
        }
        for (uint j = tid; j < BM; j += NT) {
#if MODE == 0
            const ulong row = sorted_pair[start + j] / TOPK;
#else
            const ulong row = start + j;
#endif
            sR[j] = j < nr ? Sa[(row * g_total + g) * 2 + 1] : 0.0f;
            sQ[j] = j < nr ? Sa[(row * g_total + g) * 2] : 0.0f;
        }
        // weight codes -> int8
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / (BK / VPJ), piece = j % (BK / VPJ);
            const uint kk = k0 + piece * VPJ;
            const ulong row = n0 + r;
            for (uint m = 0; m < NM; m++) {
                device const uint* wr = (m == 0 ? W : W2) + ebase_w + row * wpr + (kk * 6 / 32);
                const uint sh = m == 0 ? wsh : wsh2;
                uint ww[4];
                for (uint w = 0; w < 3; w++) ww[w] = ldw(wr, w, sh);
                ww[3] = 0;
                uint out[4] = {0, 0, 0, 0};
                for (uint i = 0; i < 16; i++) {
                    const uint bit = i * 6, wi = bit >> 5, s = bit & 31;
                    uint v = ww[wi] >> s;
                    if (s > 26) v |= ww[wi + 1] << (32 - s);
                    out[i >> 2] |= (v & 63) << ((i & 3) * 8);
                }
                threadgroup uint* dst = (threadgroup uint*)(sB[m] + r * BK + piece * VPJ);
                dst[0] = out[0]; dst[1] = out[1]; dst[2] = out[2]; dst[3] = out[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice<BK, BM>(0, 0);
        auto mB = tB0.slice<BK, BN>(0, 0);
        op.run(mA, mB, cGi);
#if MODE == 0
        auto mB1 = tB1.slice<BK, BN>(0, 0);
        op.run(mA, mB1, cUi);
#endif
#pragma clang loop unroll(full)
        for (uint i = 0; i < CAPC; ++i) {
            if (crow[i] == 0xFFFF) continue;
            const uint c = ccol[i], r = crow[i];
            const float ra = sR[r], sq = sQ[r];
            cG[i] += sq * (sS[0][c] * float(cGi[i]) + sBi[0][c] * ra);
#if MODE == 0
            cU[i] += sq * (sS[1][c] * float(cUi[i]) + sBi[1][c] * ra);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAPC; ++i) {
        if (crow[i] == 0xFFFF) continue;
        const uint r = crow[i], c = n0 + ccol[i];
        if (r >= nr) continue;
#if MODE == 0
        const float g = bfr(cG[i]), u = bfr(cU[i]);
        const float sil = bfr(g * bfr(sigm(g)));
        OUT[(ulong)(start + r) * N + c] = bfloat(sil * u);
#else
        OUT[(ulong)sorted_pair[start + r] * N + c] = bfloat(cG[i]);
#endif
    }
}
