// Prefill MoE on the tensor units: sort (token,slot) pairs by expert, then one tensor-op GEMM tile per (expert, <=BM rows).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }
inline uint pack2(float a, float b) { return uint(as_type<ushort>(bfloat(a))) | (uint(as_type<ushort>(bfloat(b))) << 16); }

// ---- counting sort + tile list (one threadgroup of 1024 threads) ----
// inds: [P] expert ids (P = T*TOPK pairs, pair = t*TOPK+s). Outputs: sorted_pair[P], tiles[], ntiles[0].
kernel void moe_sort(device const int* inds [[buffer(0)]], device uint* sorted_pair [[buffer(1)]], device uint4* tiles [[buffer(2)]],
                     device uint* ntiles [[buffer(3)]], constant uint& P [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[512];
    threadgroup atomic_uint cursor[512];
    threadgroup uint offs[513];
    if (tid < 512) { atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed); atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P; p += 1024) atomic_fetch_add_explicit(&hist[inds[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint run = 0, nt = 0;
        for (uint e = 0; e < 512; e++) {
            offs[e] = run;
            uint c = atomic_load_explicit(&hist[e], memory_order_relaxed);
            for (uint s = 0; s < c; s += BM) tiles[nt++] = uint4(e, run + s, min((uint)BM, c - s), 0);
            run += c;
        }
        offs[512] = run;
        ntiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P; p += 1024) {
        uint e = (uint)inds[p];
        uint pos = offs[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        sorted_pair[pos] = p;
    }
}

#define NT (SG * 32)


// MODE 0: act[sorted_row, n] = swiglu(gate, up) with A = x[token(row)]  (K = hidden, N = moe_intermediate)
// MODE 1: out[pair, n] = A(act_sorted[row]) @ Wdown^T                   (K = moe_intermediate, N = hidden)
// W*: expert-stacked packed weights [E, N, K]; BITS/GS (and BITS2/GS2 for the second matrix) injected.
kernel void moe_gemm(device const bfloat* X [[buffer(0)]],
                     device const uint* W [[buffer(1)]], device const bfloat* Sc [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
                     device const uint* W2 [[buffer(4)]], device const bfloat* Sc2 [[buffer(5)]], device const bfloat* Bi2 [[buffer(6)]],
                     device bfloat* OUT [[buffer(7)]],
                     device const uint* sorted_pair [[buffer(8)]], device const uint4* tiles [[buffer(9)]], device const uint* ntiles [[buffer(10)]],
                     constant uint& N [[buffer(11)]], constant uint& K [[buffer(12)]], constant uint& wsh [[buffer(13)]], constant uint& wsh2 [[buffer(14)]],
                     uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint tile = tgid.y;
    if (tile >= ntiles[0]) return;
    const uint4 ti = tiles[tile];
    const uint e = ti.x, start = ti.y, nr = ti.z;
    const uint n0 = tgid.x * BN;

    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];
#if MODE == 0
    threadgroup bfloat sB2[BN * BK];
#endif
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(BK, BM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tA.slice<BK, BM>(0, 0);
    auto mB0 = tB.slice<BK, BN>(0, 0);
    auto cG = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) cG[i] = 0.0f;
#if MODE == 0
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB2(sB2, dextents<int32_t, 2>(BK, BN));
    auto cU = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cU.get_capacity(); ++i) cU[i] = 0.0f;
#endif

    const ulong wpr = (ulong)K * BITS / 32, gpr = K / GS;
    const ulong ebase_w = (ulong)e * N * wpr, ebase_s = (ulong)e * N * gpr;
#if MODE == 0
    const ulong wpr2 = (ulong)K * BITS2 / 32, gpr2 = K / GS2;
    const ulong ebase_w2 = (ulong)e * N * wpr2, ebase_s2 = (ulong)e * N * gpr2;
#endif
    // weight tile jobs: 16 values each (3 words @6b / 4 words @8b, always word aligned), spread over all threads
    constexpr uint VPJ = 16;
    constexpr uint JOBS = BN * (BK / VPJ);
    constexpr uint A_VECS = BM * (BK / 8);
    constexpr uint WW = BITS * VPJ / 32, WW2 = BITS2 * VPJ / 32;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // activation tile (row gather), 8 bf16 per thread-iteration
        for (uint v = tid; v < A_VECS; v += NT) {
            const uint r = v / (BK / 8), c8 = v % (BK / 8);
            uint4 val = uint4(0);
            if (r < nr) {
#if MODE == 0
                const ulong row = sorted_pair[start + r] / TOPK;
#else
                const ulong row = start + r;
#endif
                val = *(device const uint4*)(X + row * K + k0 + c8 * 8);
            }
            *(threadgroup uint4*)(sA + r * BK + c8 * 8) = val;
        }
#ifndef NODEQ
#ifdef DEQ_ONCE
        if (k0 == 0)
#endif
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / (BK / VPJ), piece = j % (BK / VPJ);
            const uint kk = k0 + piece * VPJ;
            const ulong row = n0 + r;
            {
                device const uint* wr = W + ebase_w + row * wpr + (kk * BITS / 32);
                const float sc = float(Sc[ebase_s + row * gpr + kk / GS]), bi = float(Bi[ebase_s + row * gpr + kk / GS]);
                threadgroup uint* dst = (threadgroup uint*)(sB + r * BK + piece * VPJ);
                uint ww[WW + 1];
                for (uint w = 0; w < WW; w++) ww[w] = ldw(wr, w, wsh);
                ww[WW] = 0;
                if (BITS == 8) {
                    for (uint w = 0; w < 4; w++) { uint v = ww[w];
                        dst[w * 2] = pack2(sc * float(v & 0xFF) + bi, sc * float((v >> 8) & 0xFF) + bi);
                        dst[w * 2 + 1] = pack2(sc * float((v >> 16) & 0xFF) + bi, sc * float(v >> 24) + bi); }
                } else {
                    for (uint i = 0; i < 16; i += 2) { float qv[2];
                        for (uint t = 0; t < 2; t++) { uint bit = (i + t) * BITS, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - BITS) v |= ww[wi + 1] << (32 - sh); qv[t] = sc * float(v & ((1u << BITS) - 1u)) + bi; }
                        dst[i >> 1] = pack2(qv[0], qv[1]); }
                }
            }
#if MODE == 0
            {
                device const uint* wr = W2 + ebase_w2 + row * wpr2 + (kk * BITS2 / 32);
                const float sc = float(Sc2[ebase_s2 + row * gpr2 + kk / GS2]), bi = float(Bi2[ebase_s2 + row * gpr2 + kk / GS2]);
                threadgroup uint* dst = (threadgroup uint*)(sB2 + r * BK + piece * VPJ);
                uint ww[WW2 + 1];
                for (uint w = 0; w < WW2; w++) ww[w] = ldw(wr, w, wsh2);
                ww[WW2] = 0;
                if (BITS2 == 8) {
                    for (uint w = 0; w < 4; w++) { uint v = ww[w];
                        dst[w * 2] = pack2(sc * float(v & 0xFF) + bi, sc * float((v >> 8) & 0xFF) + bi);
                        dst[w * 2 + 1] = pack2(sc * float((v >> 16) & 0xFF) + bi, sc * float(v >> 24) + bi); }
                } else {
                    for (uint i = 0; i < 16; i += 2) { float qv[2];
                        for (uint t = 0; t < 2; t++) { uint bit = (i + t) * BITS2, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - BITS2) v |= ww[wi + 1] << (32 - sh); qv[t] = sc * float(v & ((1u << BITS2) - 1u)) + bi; }
                        dst[i >> 1] = pack2(qv[0], qv[1]); }
                }
            }
#endif
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef NOMMA
        auto mA = tA.slice<BK, BM>(0, 0);
        auto mB = tB.slice<BK, BN>(0, 0);
        op.run(mA, mB, cG);
#if MODE == 0
        auto mB2 = tB2.slice<BK, BN>(0, 0);
        op.run(mA, mB2, cU);
#endif
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (!cG.is_valid_element(i)) continue;
        auto idx = cG.get_multidimensional_index(i);   // (col, row)
        const uint r = idx[1], c = n0 + idx[0];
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
