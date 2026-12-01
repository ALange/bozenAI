// Concurrency kernel set: copy of the qwen3_5 tile GEMM (qmm_tgp, MLX qmm_t_nax_tgp design) for 9..32-row batched decode.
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
    constexpr uint HH = 2560;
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
#if defined(DBUF) && BITS == 4 && !defined(MIX)
    // double-buffered weight tile: the SIMT dequant of step k+1 is issued right after the tensor op of step k (one
    // barrier per step instead of two), so one threadgroup's dequant can overlap its own matmul
    threadgroup bfloat sB2[BN * BK];
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB2(sB2, dextents<int32_t, 2>(BK, BN));
    auto deq = [&](uint k0, threadgroup bfloat* buf) {
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / PIECES, piece = j % PIECES;
            const uint kk = k0 + piece * 32;
            const ulong row = n0 + r;
            device const uint* wr = W + row * wpr + (kk * BITS / 32);
            const float sc = float(scales[row * gpr + kk / GS]);
            const float bi = float(biases[row * gpr + kk / GS]);
            threadgroup uint* dst = (threadgroup uint*)(buf + r * BK + piece * 32);
            for (uint w = 0; w < 4; w++) {
                const uint v = ldw(wr, w, wsh);
                dst[w * 4]     = pack2(sc * float(v & 15) + bi, sc * float((v >> 4) & 15) + bi);
                dst[w * 4 + 1] = pack2(sc * float((v >> 8) & 15) + bi, sc * float((v >> 12) & 15) + bi);
                dst[w * 4 + 2] = pack2(sc * float((v >> 16) & 15) + bi, sc * float((v >> 20) & 15) + bi);
                dst[w * 4 + 3] = pack2(sc * float((v >> 24) & 15) + bi, sc * float(v >> 28) + bi);
            }
        }
    };
    deq(kbeg, sB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = kbeg, it = 0; k0 < kend; k0 += BK, it++) {
        auto mA = tA.slice<BK, BM>(k0, m0);
        if (it & 1) { auto mB = tB2.slice<BK, BN>(0, 0); op.run(mA, mB, cT); if (k0 + BK < kend) deq(k0 + BK, sB); }
        else        { auto mB = tB.slice<BK, BN>(0, 0);  op.run(mA, mB, cT); if (k0 + BK < kend) deq(k0 + BK, sB2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (false)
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


// ---- register-fragment NAX GEMM (MLX `qmm_t_nax_tgp_impl` design) ----
// Tile QT_BM x QT_BN per threadgroup of QT_WM x QT_WN simdgroups; each simdgroup owns (QT_BM/QT_WM) x (QT_BN/QT_WN)
// outputs as 16x16 fp32 fragments. Per K step (QT_BK) the weight tile is dequantized once into threadgroup memory
// (bf16(sc*q + bi), the same rounding as `qgemm`), the activation fragments are loaded straight from device memory,
// and the tensor units run 16x32x16 simdgroup ops (register layout = qverify's, verified by qverify-probe).
// Small threadgroup footprint (~9 KB) -> several threadgroups per core hide each other's dequant / barrier phases,
// which the one-big-matmul2d `qgemm` (32 KB, one threadgroup per core) cannot. 4-bit g64.
#ifdef QT_BM
inline short2 qt_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4), short((qid & 4) | ((lane >> 1) & 3)));
}
inline void qt_mma(thread float (&Cn0)[8], thread float (&Cn1)[8],
                   thread const bfloat (&A)[8], thread const bfloat (&Bn0)[8], thread const bfloat (&Bn1)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_a[i] = A[i]; ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
}
#define QT_SG (QT_WM * QT_WN)
#define QT_SM (QT_BM / QT_WM)
#define QT_SN (QT_BN / QT_WN)
#define QT_TM (QT_SM / 16)
#define QT_TN (QT_SN / 16)
#ifndef QT_PAD
#define QT_PAD 8
#endif
#define QT_BKP (QT_BK + QT_PAD)
static_assert(QT_TN % 2 == 0, "column fragments in pairs");
static_assert((QT_BN * QT_BK / 16) % (QT_SG * 32) == 0, "whole dequant jobs per thread");

kernel void qmm_tgp(
    device const bfloat* A      [[buffer(0)]],
    device const uint* W        [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat* C            [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& wsh          [[buffer(8)]],
    uint2 tgid0 [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
#ifdef QT_SWZ
    // row tiles fastest within bands of QT_SWZ row tiles: consecutive threadgroups share one weight tile (L2 reuse)
    uint2 tgid;
    {
        const uint id = tgid0.x + tgid0.y * ntg.x;
        const uint band = QT_SWZ * ntg.x;
        const uint b0 = id / band, rem = id % band;
        const uint rows = min((uint)QT_SWZ, ntg.y - b0 * QT_SWZ);
        tgid = uint2(rem / rows, b0 * QT_SWZ + rem % rows);
    }
#else
    const uint2 tgid = tgid0;
#endif
    threadgroup bfloat Ws[QT_BN * QT_BKP];
    const uint tid = sg * 32 + lane;
    const uint y_row = tgid.y * QT_BM, y_col = tgid.x * QT_BN;
    const uint tm = QT_SM * (sg / QT_WN), tn = QT_SN * (sg % QT_WN);
    const short2 sc = qt_coord(lane);
    const uint wpr = K * BITS / 32, gpr = K / GS;

    // activation row pointers of this lane's fragments (clamped; rows >= M are never stored)
    device const bfloat* ap[QT_TM][2];
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++)
            ap[mi][h] = A + (ulong)min(y_row + tm + 16 * mi + uint(sc.y) + 8 * h, M - 1) * K + sc.x;

    float D[QT_TM][QT_TN][8];
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short ni = 0; ni < QT_TN; ni++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) D[mi][ni][i] = 0.0f;

    // values dequantized per job: 32, or 16 when the tile has fewer than 32 values per thread (MLX's n_reads rule)
    constexpr uint VJ = (QT_BN * QT_BK / (QT_SG * 32)) >= 32 ? 32 : 16;
    constexpr uint PIECES = QT_BK / VJ, JOBS = QT_BN * PIECES;
#ifdef QT_PF
    // software-pipelined weight path (one 32-value job per thread, aligned rows): the NEXT K step's codes + scale/bias
    // are fetched into registers before this step's tensor ops, so their device latency hides behind the MMAs
    static_assert(JOBS == QT_SG * 32 && (VJ == 32 || VJ == 16), "QT_PF: one 16/32-value job per thread");
    constexpr uint NW = VJ / 8;
    const uint pr = tid / PIECES, ppc = tid % PIECES;
    const ulong prow = y_col + pr;
    device const uint* pw = W + prow * wpr + ppc * (VJ / 8);
    device const bfloat* psc = scales + prow * gpr + ppc * VJ / GS;
    device const bfloat* pbi = biases + prow * gpr + ppc * VJ / GS;
    threadgroup uint* pdst = (threadgroup uint*)(Ws + pr * QT_BKP + ppc * VJ);
    uint nq[NW];
#ifdef QT_V4
    if (NW == 4) { const uint4 t4 = *(device const uint4*)pw; nq[0] = t4.x; nq[1] = t4.y; nq[2] = t4.z; nq[3] = t4.w; } else
#endif
    { for (uint w = 0; w < NW; w++) nq[w] = ldw(pw, w, wsh); }
    float ns = float(psc[0]), nb = float(pbi[0]);
#endif
    for (uint k0 = 0; k0 < K; k0 += QT_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef QT_PF
        {
            float sc8[8];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) sc8[i] = ns * (1.0f / float(1u << (4 * i)));
            uint vw[NW];
            for (uint w = 0; w < NW; w++) vw[w] = nq[w];
            const float b = nb;
#ifdef QT_ST4
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; w++) {
                uint o4[4];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; i += 2)
                    o4[i / 2] = pack2(sc8[i] * float(vw[w] & (15u << (4 * i))) + b, sc8[i + 1] * float(vw[w] & (15u << (4 * i + 4))) + b);
                *(threadgroup uint4*)(pdst + w * 4) = uint4(o4[0], o4[1], o4[2], o4[3]);
            }
#else
            #pragma clang loop unroll(full)
            for (uint w = 0; w < NW; w++)
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; i += 2)
                    pdst[w * 4 + i / 2] = pack2(sc8[i] * float(vw[w] & (15u << (4 * i))) + b, sc8[i + 1] * float(vw[w] & (15u << (4 * i + 4))) + b);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + QT_BK < K) {
            const uint kn = k0 + QT_BK;
            device const uint* pn = pw + kn / 8;
#ifdef QT_V4
            if (NW == 4) { const uint4 t4 = *(device const uint4*)pn; nq[0] = t4.x; nq[1] = t4.y; nq[2] = t4.z; nq[3] = t4.w; } else
#endif
            { for (uint w = 0; w < NW; w++) nq[w] = ldw(pn, w, wsh); }
            ns = float(psc[kn / GS]); nb = float(pbi[kn / GS]);
        }
#else
        #pragma clang loop unroll(full)
        for (uint j = tid; j < JOBS; j += QT_SG * 32) {
            const uint r = j / PIECES, piece = j % PIECES;
            const uint kk = k0 + piece * VJ;
            const ulong row = y_col + r;
            device const uint* wr = W + row * wpr + kk * BITS / 32;
            const float s = float(scales[row * gpr + kk / GS]), b = float(biases[row * gpr + kk / GS]);
            threadgroup uint* dst = (threadgroup uint*)(Ws + r * QT_BKP + piece * VJ);
#ifdef QT_NODEQ
            if (k0 == 0)
#endif
#ifdef QT_SHIFT_DEQ
            #pragma clang loop unroll(full)
            for (uint w = 0; w < VJ / 8; w++) {
                const uint v = ldw(wr, w, wsh);
                dst[w * 4]     = pack2(s * float(v & 15) + b, s * float((v >> 4) & 15) + b);
                dst[w * 4 + 1] = pack2(s * float((v >> 8) & 15) + b, s * float((v >> 12) & 15) + b);
                dst[w * 4 + 2] = pack2(s * float((v >> 16) & 15) + b, s * float((v >> 20) & 15) + b);
                dst[w * 4 + 3] = pack2(s * float((v >> 24) & 15) + b, s * float(v >> 28) + b);
            }
#elif BITS != 4
            // 6 / 8-bit codes (batched decode of the attention projections and lm_head): funnel-shift unpack
            {
                constexpr uint NWB = VJ * BITS / 32;
                uint vw[NWB + 1];
                #pragma clang loop unroll(full)
                for (uint w = 0; w < NWB; w++) vw[w] = ldw(wr, w, wsh);
                vw[NWB] = 0;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < VJ; i += 2) {
                    float q2[2];
                    #pragma clang loop unroll(full)
                    for (uint e = 0; e < 2; e++) {
                        const uint bit = (i + e) * BITS, wi = bit >> 5, sh = bit & 31;
                        uint v = vw[wi] >> sh; if (sh > 32 - BITS) v |= vw[wi + 1] << (32 - sh);
                        q2[e] = float(v & ((1u << BITS) - 1u));
                    }
                    dst[i / 2] = pack2(s * q2[0] + b, s * q2[1] + b);
                }
            }
#else
            // MLX's dequant: mask each nibble in place and fold its 2^(4i) into the scale (exact: power-of-two scales,
            // the float of a 4-significant-bit integer is exact) -> no shifts; same bf16(s*q + b) rounding
            float sc8[8];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) sc8[i] = s * (1.0f / float(1u << (4 * i)));
            uint vw[VJ / 8];
#ifdef QT_V4
            #pragma clang loop unroll(full)
            for (uint w = 0; w < VJ / 8; w += 4) { const uint4 q4 = *(device const uint4*)(wr + w); vw[w] = q4.x; vw[w + 1] = q4.y; vw[w + 2] = q4.z; vw[w + 3] = q4.w; }
#else
            #pragma clang loop unroll(full)
            for (uint w = 0; w < VJ / 8; w++) vw[w] = ldw(wr, w, wsh);
#endif
            #pragma clang loop unroll(full)
            for (uint w = 0; w < VJ / 8; w++) {
                const uint v = vw[w];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; i += 2)
                    dst[w * 4 + i / 2] = pack2(sc8[i] * float(v & (15u << (4 * i))) + b, sc8[i + 1] * float(v & (15u << (4 * i + 4))) + b);
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        #pragma clang loop unroll(full)
        for (short kf = 0; kf < QT_BK / 16; kf++) {
            bfloat a[QT_TM][8];
            #pragma clang loop unroll(full)
            for (short mi = 0; mi < QT_TM; mi++) {
                const vec<bfloat, 4> u0 = *(const device vec<bfloat, 4>*)(ap[mi][0] + k0 + kf * 16);
                const vec<bfloat, 4> u1 = *(const device vec<bfloat, 4>*)(ap[mi][1] + k0 + kf * 16);
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) { a[mi][c] = u0[c]; a[mi][4 + c] = u1[c]; }
            }
            bfloat bq[QT_TN][8];
            #pragma clang loop unroll(full)
            for (short ni = 0; ni < QT_TN; ni++) {
                const threadgroup bfloat* p0 = Ws + (tn + 16 * ni + uint(sc.y)) * QT_BKP + kf * 16 + sc.x;
                const vec<bfloat, 4> u0 = *(const threadgroup vec<bfloat, 4>*)p0;
                const vec<bfloat, 4> u1 = *(const threadgroup vec<bfloat, 4>*)(p0 + 8 * QT_BKP);
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) { bq[ni][c] = u0[c]; bq[ni][4 + c] = u1[c]; }
            }
            #pragma clang loop unroll(full)
            for (short mi = 0; mi < QT_TM; mi++)
                #pragma clang loop unroll(full)
                for (short ni = 0; ni < QT_TN; ni += 2)
                    qt_mma(D[mi][ni], D[mi][ni + 1], a[mi], bq[ni], bq[ni + 1]);
        }
    }
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const uint r = y_row + tm + 16 * mi + uint(sc.y) + 8 * h;
            if (r >= M) continue;
            #pragma clang loop unroll(full)
            for (short ni = 0; ni < QT_TN; ni++)
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++)
                    C[(ulong)r * N + y_col + tn + 16 * ni + sc.x + c] = bfloat(D[mi][ni][h * 4 + c]);
        }
}

// ---- MLX `qmm_t_nax_staged_impl` port for prefill (qmm_stg): 64x64x64 tile, 4 simdgroups x (16 rows x 64 cols),
// weight tile double-buffered in TG memory (ONE barrier per K step), the next step's packed words + scale/bias and
// activation fragments fetched into registers before this step's MMAs, then dequantized into the other buffer.
// 4-bit g64; each of the 128 threads owns 32 values (4 words) of one tile row. Same bf16(s*q + b) rounding as qgemm.
kernel void qmm_stg(
    device const bfloat* A      [[buffer(0)]],
    device const uint* W        [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat* C            [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& wsh          [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint SBN = 64, SBK = 64, SBKP = SBK + 8, TILE = SBN * SBKP;
    threadgroup bfloat Wst[2 * TILE];
    const uint y_row = tgid.y * 64, y_col = tgid.x * SBN;
    const uint tid = sg * 32 + lane;
    const short2 sc = qt_coord(lane);
    const uint wpr = K / 8, gpr = K / GS;
    // loader: row bi of the tile, values bj*32 .. +31 of the K step
    const uint bi = tid >> 1, bj = tid & 1;
    device const uint* wp = W + (ulong)(y_col + bi) * wpr + bj * 4;
    device const bfloat* sp = scales + (ulong)(y_col + bi) * gpr;
    device const bfloat* bp = biases + (ulong)(y_col + bi) * gpr;
    threadgroup uint* dst0 = (threadgroup uint*)(Wst + bi * SBKP + bj * 32);
#ifdef QT_V4
#define QS_FETCH(KK) { device const uint* p_ = wp + (KK) / 8; const uint4 t4 = *(device const uint4*)p_; \
        r0 = t4.x; r1 = t4.y; r2 = t4.z; r3 = t4.w; rs = float(sp[(KK) / GS]); rb = float(bp[(KK) / GS]); }
#else
#define QS_FETCH(KK) { device const uint* p_ = wp + (KK) / 8; r0 = ldw(p_, 0, wsh); r1 = ldw(p_, 1, wsh); \
        r2 = ldw(p_, 2, wsh); r3 = ldw(p_, 3, wsh); rs = float(sp[(KK) / GS]); rb = float(bp[(KK) / GS]); }
#endif
#define QS_W4(V, OFF) { uint4 o_; \
        o_.x = pack2(sc8[0] * float((V) & 0xFu) + rb, sc8[1] * float((V) & 0xF0u) + rb); \
        o_.y = pack2(sc8[2] * float((V) & 0xF00u) + rb, sc8[3] * float((V) & 0xF000u) + rb); \
        o_.z = pack2(sc8[4] * float((V) & 0xF0000u) + rb, sc8[5] * float((V) & 0xF00000u) + rb); \
        o_.w = pack2(sc8[6] * float((V) & 0xF000000u) + rb, sc8[7] * float((V) & 0xF0000000u) + rb); \
        *(threadgroup uint4*)(d_ + (OFF)) = o_; }
#define QS_STORE(BUF) { float sc8[8]; \
        for (short i_ = 0; i_ < 8; i_++) sc8[i_] = rs * (1.0f / float(1u << (4 * i_))); \
        threadgroup uint* d_ = dst0 + (BUF) * (TILE / 2); \
        QS_W4(r0, 0) QS_W4(r1, 4) QS_W4(r2, 8) QS_W4(r3, 12) }
    uint r0, r1, r2, r3; float rs, rb;
    const uint sm = 16 * sg;
    device const bfloat* x0 = A + (ulong)min(y_row + sm + uint(sc.y), M - 1) * K + sc.x;
    device const bfloat* x1 = A + (ulong)min(y_row + sm + uint(sc.y) + 8, M - 1) * K + sc.x;
    vec<bfloat, 4> a_cur[4][2], a_next[4][2];
    float D[4][8];
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; j++)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) D[j][i] = 0.0f;
    QS_FETCH(0u) QS_STORE(0u)
    #pragma clang loop unroll(full)
    for (short s2 = 0; s2 < 4; s2++) { a_cur[s2][0] = *(const device vec<bfloat, 4>*)(x0 + s2 * 16); a_cur[s2][1] = *(const device vec<bfloat, 4>*)(x1 + s2 * 16); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0, it = 0; k < K; k += SBK, it++) {
        const bool more = k + SBK < K;
        if (more) QS_FETCH(k + SBK)
        const uint kn = more ? k + SBK : k;
        #pragma clang loop unroll(full)
        for (short s2 = 0; s2 < 4; s2++) { a_next[s2][0] = *(const device vec<bfloat, 4>*)(x0 + kn + s2 * 16); a_next[s2][1] = *(const device vec<bfloat, 4>*)(x1 + kn + s2 * 16); }
        const threadgroup bfloat* ws = Wst + (it & 1) * TILE + uint(sc.y) * SBKP + sc.x;
        #pragma clang loop unroll(full)
        for (short s2 = 0; s2 < 4; s2++) {
            bfloat a[8];
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) { a[c] = a_cur[s2][0][c]; a[4 + c] = a_cur[s2][1][c]; }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; j += 2) {
                const threadgroup bfloat* p0 = ws + (j * 16) * SBKP + s2 * 16;
                const threadgroup bfloat* p1 = p0 + 16 * SBKP;
                bfloat b0[8], b1[8];
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; h++) {
                    const vec<bfloat, 4> u0 = *(const threadgroup vec<bfloat, 4>*)(p0 + h * 8 * SBKP);
                    const vec<bfloat, 4> u1 = *(const threadgroup vec<bfloat, 4>*)(p1 + h * 8 * SBKP);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
                }
                qt_mma(D[j], D[j + 1], a, b0, b1);
            }
        }
        #pragma clang loop unroll(full)
        for (short s2 = 0; s2 < 4; s2++) { a_cur[s2][0] = a_next[s2][0]; a_cur[s2][1] = a_next[s2][1]; }
        if (more) QS_STORE((it + 1) & 1)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (short h = 0; h < 2; h++) {
        const uint r = y_row + sm + uint(sc.y) + 8 * h;
        if (r >= M) continue;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++)
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++)
                C[(ulong)r * N + y_col + 16 * j + sc.x + c] = bfloat(D[j][h * 4 + c]);
    }
}
#endif
