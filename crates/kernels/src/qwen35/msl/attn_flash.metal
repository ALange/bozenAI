// Causal flash attention for prefill on the tensor units (GQA 24:4, head_dim 256).
// q: head-major [NQ][T][HD]; K/V cache [NKV][CAP][HD]; out [T, NQ*HD]. One threadgroup = (64 query tokens, 1 q head).
//   S = Q K^T  (matmul2d 64x64x256) -> scaled + masked fp32 tile in threadgroup memory
//   online softmax per row in log2 space (mlx's steel attention: score *= scale*log2(e), fast::exp2), P as bf16
//   O = O*corr + P V (matmul2d 64x256x64, fp32 accumulator held in a cooperative tensor)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define HD 256
#define NQ 24
#define NKV 4
#define NGT (NQ / NKV)
#ifndef BQ
#define BQ 64
#endif
#ifndef BKV
#define BKV 64
#endif

kernel void attn_flash(device bfloat* q [[buffer(0)]], device bfloat* kc [[buffer(1)]], device bfloat* vc [[buffer(2)]],
                       device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                       constant uint& pos0 [[buffer(6)]], constant float& scale [[buffer(7)]],
                       uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q0 = tgid.x * BQ, h = tgid.y, kvh = h / NGT;
    // score rows padded by one float: a 64-float row stride maps every row to the same bank (8-way conflicts
    // on the softmax's row reads); SSTR = BKV + 1 spreads them over all banks
    constexpr uint SSTR = BKV + 1;
    threadgroup float sS[BQ * SSTR];
    threadgroup bfloat sP[BQ * BKV];
    threadgroup float st_m[BQ], st_l[BQ], st_c[BQ];
    threadgroup uint any_corr;   // some row's running max moved in this block -> the O accumulator needs rescaling

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q + (ulong)h * T * HD, dextents<int32_t, 2>(HD, T));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(kc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(vc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(BKV, BQ));

    constexpr auto descS = matmul2d_descriptor(BQ, BKV, HD, false, true, false, matmul2d_descriptor::mode::multiply);
#ifdef FLASH_HALF_O   // diagnostic only (wrong output): O over half the head dims, to test register pressure
    constexpr auto descO = matmul2d_descriptor(BQ, HD / 2, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
#else
    constexpr auto descO = matmul2d_descriptor(BQ, HD, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;

    auto mQ = tQ.slice<HD, BQ>(0, q0);
    auto mK0 = tK.slice<HD, BKV>(0, 0);
#ifdef FLASH_HALF_O
    auto mV0 = tV.slice<HD / 2, BKV>(0, 0);
#else
    auto mV0 = tV.slice<HD, BKV>(0, 0);
#endif
    auto mP0 = tP.slice<BKV, BQ>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP0), decltype(mV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    for (uint i = tid; i < BQ; i += SG * 32) { st_m[i] = -INFINITY; st_l[i] = 0.0f; st_c[i] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint len = pos0 + T;
    const uint kv_hi = min(pos0 + q0 + BQ, len);               // keys needed by the last query of this tile (exclusive)
    for (uint kv0 = 0; kv0 < kv_hi; kv0 += BKV) {
        auto mK = tK.slice<HD, BKV>(0, kv0);
        if (tid == 0) any_corr = 0;
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
#ifndef FLASH_NO_S
        opS.run(mQ, mK, cS);
#endif
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);        // (key col, query row)
            const uint col = idx[0], row = idx[1];
            const uint key = kv0 + col, qpos = pos0 + q0 + row;
            sS[row * SSTR + col] = (key <= qpos && key < len && q0 + row < T) ? cS[i] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(FLASH_NO_SM)
#elif defined(FLASH_SERIAL_SOFTMAX)
        if (tid < BQ) {
            const uint r = tid;
            const float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = 0; c < BKV; c++) tmax = max(tmax, sS[r * SSTR + c]);
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : fast::exp2(mx - mn);
            float l = st_l[r] * corr;
            for (uint c = 0; c < BKV; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : fast::exp2(sS[r * SSTR + c] - mn);
                const bfloat pb = bfloat(p);        // the P.V matmul takes bf16 P (as mlx does); the sum stays fp32
                sP[r * BKV + c] = pb;
                l += float(pb);
            }
            st_m[r] = mn; st_l[r] = l; st_c[r] = corr;
        }
#else
        // online softmax with TPR adjacent threads per row (all SG*32 threads busy instead of BQ of them; the row's
        // max / sum are reduced with in-simdgroup shuffles)
        {
            constexpr uint TPR = (SG * 32) / BQ, CPT = BKV / TPR;
            const uint r = tid / TPR, c0 = (tid % TPR) * CPT;
            const float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = c0; c < c0 + CPT; c++) tmax = max(tmax, sS[r * SSTR + c]);
            for (uint o = 1; o < TPR; o <<= 1) tmax = max(tmax, simd_shuffle_xor(tmax, o));
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : fast::exp2(mx - mn);
            float ls = 0;
            for (uint c = c0; c < c0 + CPT; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : fast::exp2(sS[r * SSTR + c] - mn);
                const bfloat pb = bfloat(p);        // the P.V matmul takes bf16 P (as mlx does); the sum stays fp32
                sP[r * BKV + c] = pb;
                ls += float(pb);
            }
            for (uint o = 1; o < TPR; o <<= 1) ls += simd_shuffle_xor(ls, o);
            simdgroup_barrier(mem_flags::mem_none);    // every lane has read st_m[r] before the row's lane 0 writes it
            if (tid % TPR == 0) { st_m[r] = mn; st_l[r] = st_l[r] * corr + ls; st_c[r] = corr; if (corr != 1.0f) any_corr = 1; }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_corr) {   // exact: when no row's max moved every correction factor is exactly 1
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (!cO.is_valid_element(i)) continue;
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= st_c[idx[1]];
            }
        }
#ifdef FLASH_HALF_O
        auto mV = tV.slice<HD / 2, BKV>(0, kv0);
#else
        auto mV = tV.slice<HD, BKV>(0, kv0);
#endif
        auto mP = tP.slice<BKV, BQ>(0, 0);
#ifndef FLASH_NO_O
        opO.run(mP, mV, cO);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);           // (dim col, query row)
        const uint row = idx[1];
        if (q0 + row >= T) continue;
        out[(ulong)(q0 + row) * (NQ * HD) + h * HD + idx[0]] = bfloat(cO[i] / st_l[row]);
    }
}

// ---------------- register-resident prefill flash attention (MLX steel-attention NAX style) ----------------
// One threadgroup = (64 query rows, 1 q head), 8 simdgroups: wm = sg/2 owns 16 query rows, wn = sg%2 owns 128 of the
// 256 head dims. Q (16 x 128) lives in registers; per 32-key block each simdgroup computes the partial S over its
// dim half (16x32x16 simdgroup ops, K loaded straight from the cache into fragments), the two halves swap partials
// through threadgroup memory, then both run the identical online softmax ON THE FRAGMENTS (row max / sum by lane
// shuffles; the destination layout of S is the left-operand layout of P, so P never leaves registers) and
// accumulate O (16 x 128 fp32 per simdgroup) += P V with V loaded as non-transposed fragments.
// Register layout (qverify-probe): lane coordinate sc = (x, y); C / A element h*4+c = (row y+8h, col x+c);
// right operand transposed: (n = y+8h, k = x+c); non-transposed: (k = y+8h, n = x+c); second 16-block +16.
inline short2 fa_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4), short((qid & 4) | ((lane >> 1) & 3)));
}
template <bool TR>
inline void fa_mma(thread float (&C0)[8], thread float (&C1)[8],
                   thread const bfloat (&A)[8], thread const bfloat (&B0)[8], thread const bfloat (&B1)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TR, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_a[i] = A[i]; ct_b[i] = B0[i]; ct_b[8 + i] = B1[i]; ct_c[i] = C0[i]; ct_c[8 + i] = C1[i]; }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { C0[i] = ct_c[i]; C1[i] = ct_c[8 + i]; }
}
inline void fa_ld8(thread bfloat (&d)[8], device const bfloat* p0, device const bfloat* p1) {
    const vec<bfloat, 4> u0 = *(const device vec<bfloat, 4>*)p0, u1 = *(const device vec<bfloat, 4>*)p1;
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; c++) { d[c] = u0[c]; d[4 + c] = u1[c]; }
}

#ifdef FA_MAXT
[[max_total_threads_per_threadgroup(256)]]
#endif
kernel void attn_fa(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                    device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                    constant uint& pos0 [[buffer(6)]], constant float& scale [[buffer(7)]],
                    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint q0 = tgid.x * 64, h = tgid.y, kvh = h / NGT;
    const uint wm = sg >> 1, wn = sg & 1, d0 = wn * 128;
    const short2 sc = fa_coord(lane);
#ifdef FA_DBUF
    threadgroup float xsb[2][16 * 256];       // double-buffered partial-S exchange: one barrier per block
#else
    threadgroup float xs[16 * 256];           // partial-S exchange: [element][thread]
#endif

    const uint r0 = q0 + 16 * wm + uint(sc.y);  // this lane's query rows r0, r0 + 8 (within the chunk)
    bfloat qa[8][8];
    {
        device const bfloat* qb = q + (ulong)h * T * HD + d0 + sc.x;
        device const bfloat* qp0 = qb + (ulong)min(r0, T - 1) * HD;
        device const bfloat* qp1 = qb + (ulong)min(r0 + 8, T - 1) * HD;
        #pragma clang loop unroll(full)
        for (short kf = 0; kf < 8; kf++) fa_ld8(qa[kf], qp0 + 16 * kf, qp1 + 16 * kf);
    }
    float O[8][8];
    #pragma clang loop unroll(full)
    for (short nf = 0; nf < 8; nf++)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) O[nf][i] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const uint len = pos0 + T;
    const uint qpos[2] = {pos0 + r0, pos0 + r0 + 8};
    const uint qmin = pos0 + q0 + 16 * wm;                   // first query position of this simdgroup
    const uint kv_hi = min(pos0 + q0 + 64, len);
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + d0 + sc.x;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + d0 + sc.x;
    const uint self_i = sg * 32 + lane, other_i = (sg ^ 1) * 32 + lane;

    for (uint kv0 = 0; kv0 < kv_hi; kv0 += 32) {
#ifdef FA_DBUF
        threadgroup float* xs = xsb[(kv0 >> 5) & 1];
#endif
        float S0[8], S1[8];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) { S0[i] = 0.0f; S1[i] = 0.0f; }
        {
#ifdef FA_NOK
            const uint kv0 = 0;   // diagnostic: every block re-reads block 0 (cache-resident K)
#endif
            device const bfloat* k0p = kb + (ulong)min(kv0 + uint(sc.y), CAP - 1) * HD;
            device const bfloat* k1p = kb + (ulong)min(kv0 + uint(sc.y) + 8, CAP - 1) * HD;
            device const bfloat* k2p = kb + (ulong)min(kv0 + uint(sc.y) + 16, CAP - 1) * HD;
            device const bfloat* k3p = kb + (ulong)min(kv0 + uint(sc.y) + 24, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short kf = 0; kf < 8; kf++) {
                bfloat B0[8], B1[8];
                fa_ld8(B0, k0p + 16 * kf, k1p + 16 * kf);
                fa_ld8(B1, k2p + 16 * kf, k3p + 16 * kf);
#ifdef FA_NOS
                if (kf == 0)
#endif
                fa_mma<true>(S0, S1, qa[kf], B0, B1);
            }
        }
        // the two head-dim halves swap partial scores (a + b == b + a: both halves hold the identical full S)
#ifndef FA_NOX
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) { xs[i * 256 + self_i] = S0[i]; xs[(8 + i) * 256 + self_i] = S1[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) { S0[i] += xs[i * 256 + other_i]; S1[i] += xs[(8 + i) * 256 + other_i]; }
#ifndef FA_DBUF
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#endif

#ifdef FA_VPF
        // V fragments of the first 16 keys issued before the softmax (their latency hides behind it)
        bfloat VB[4][2][8];
        {
            device const bfloat* v0p = vb + (ulong)min(kv0 + uint(sc.y), CAP - 1) * HD;
            device const bfloat* v1p = vb + (ulong)min(kv0 + uint(sc.y) + 8, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; np++) { fa_ld8(VB[np][0], v0p + 32 * np, v1p + 32 * np); fa_ld8(VB[np][1], v0p + 32 * np + 16, v1p + 32 * np + 16); }
        }
#endif
        const bool need_mask = kv0 + 31 > qmin || kv0 + 32 > len;
        bfloat P0[8], P1[8];
        float corr[2];
        #pragma clang loop unroll(full)
        for (short hh = 0; hh < 2; hh++) {
            float tmax = -INFINITY;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const uint i = hh * 4 + c;
                float a = S0[i] * scale, b = S1[i] * scale;
                if (need_mask) {
                    const uint ka = kv0 + uint(sc.x) + c, kb2 = ka + 16;
                    if (ka > qpos[hh] || ka >= len) a = -INFINITY;
                    if (kb2 > qpos[hh] || kb2 >= len) b = -INFINITY;
                }
                S0[i] = a; S1[i] = b;
                tmax = max(tmax, max(a, b));
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, 1));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8));
            const float mn = max(m[hh], tmax);
            corr[hh] = (mn == -INFINITY) ? 1.0f : fast::exp2(m[hh] - mn);
            float ls = 0.0f;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const uint i = hh * 4 + c;
#ifdef FA_NOEXP
                const bfloat pa = bfloat(S0[i] - mn), pb = bfloat(S1[i] - mn);
#else
                const bfloat pa = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S0[i] - mn));
                const bfloat pb = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S1[i] - mn));
#endif
                P0[i] = pa; P1[i] = pb;
                ls += float(pa) + float(pb);
            }
            ls += simd_shuffle_xor(ls, 1);
            ls += simd_shuffle_xor(ls, 8);
            l[hh] = l[hh] * corr[hh] + ls;
            m[hh] = mn;
        }
#ifdef FA_SKIPC
        if (!simd_all(corr[0] == 1.0f && corr[1] == 1.0f))
#endif
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 8; nf++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) O[nf][i] *= corr[i / 4];
        // O += P V: k-step 0 = keys kv0..+15 (P0), k-step 1 = keys +16..+31 (P1)
        #pragma clang loop unroll(full)
        for (short ks = 0; ks < 2; ks++) {
#ifdef FA_NOV
            const uint kv0 = 0;   // diagnostic: cache-resident V
#endif
            device const bfloat* v0p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y), CAP - 1) * HD;
            device const bfloat* v1p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y) + 8, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; np++) {
                bfloat B0[8], B1[8];
#ifdef FA_VPF
                if (ks == 0) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 8; c++) { B0[c] = VB[np][0][c]; B1[c] = VB[np][1][c]; }
                } else
#endif
                { fa_ld8(B0, v0p + 32 * np, v1p + 32 * np);
                  fa_ld8(B1, v0p + 32 * np + 16, v1p + 32 * np + 16); }
#ifdef FA_NOO
                if (np == 0)
#endif
                if (ks == 0) fa_mma<false>(O[2 * np], O[2 * np + 1], P0, B0, B1);
                else         fa_mma<false>(O[2 * np], O[2 * np + 1], P1, B0, B1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short hh = 0; hh < 2; hh++) {
        const uint row = r0 + 8 * hh;
        if (row >= T) continue;
        device bfloat* op = out + (ulong)row * (NQ * HD) + h * HD + d0 + sc.x;
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 8; nf++)
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) op[16 * nf + c] = bfloat(O[nf][hh * 4 + c] / l[hh]);
    }
}

// attn_fa1: MLX `attention_nax` structure for head dim 256 — 4 simdgroups, each 16 query rows x ALL 256 dims (O 16x256
// fp32 in registers), no partial-score exchange and no barriers; Q and K fragments re-read from device per op (L1),
// head-dim loop unrolled by FA1_UR so the next fragment loads interleave with the running MMA chain.
#ifndef FA1_UR
#define FA1_UR 4
#endif
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_fa1(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                     device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                     constant uint& pos0 [[buffer(6)]], constant float& scale [[buffer(7)]],
                     uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint q0 = tgid.x * 64, h = tgid.y, kvh = h / NGT;
    const short2 sc = fa_coord(lane);
    const uint r0 = q0 + 16 * sg + uint(sc.y);
    device const bfloat* qb = q + (ulong)h * T * HD + sc.x;
    device const bfloat* qp0 = qb + (ulong)min(r0, T - 1) * HD;
    device const bfloat* qp1 = qb + (ulong)min(r0 + 8, T - 1) * HD;
    float O[16][8];
    #pragma clang loop unroll(full)
    for (short nf = 0; nf < 16; nf++)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) O[nf][i] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const uint len = pos0 + T;
    const uint qpos[2] = {pos0 + r0, pos0 + r0 + 8};
    const uint qmin = pos0 + q0 + 16 * sg;
    const uint kv_hi = min(pos0 + q0 + 16 * sg + 16, len);   // per-simdgroup causal limit
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + sc.x;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + sc.x;

    for (uint kv0 = 0; kv0 < kv_hi; kv0 += 32) {
        float S0[8], S1[8];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) { S0[i] = 0.0f; S1[i] = 0.0f; }
        device const bfloat* k0p = kb + (ulong)min(kv0 + uint(sc.y), CAP - 1) * HD;
        device const bfloat* k1p = kb + (ulong)min(kv0 + uint(sc.y) + 8, CAP - 1) * HD;
        device const bfloat* k2p = kb + (ulong)min(kv0 + uint(sc.y) + 16, CAP - 1) * HD;
        device const bfloat* k3p = kb + (ulong)min(kv0 + uint(sc.y) + 24, CAP - 1) * HD;
        #pragma clang loop unroll_count(FA1_UR)
        for (short kf = 0; kf < 16; kf++) {
            bfloat A[8], B0[8], B1[8];
            fa_ld8(A, qp0 + 16 * kf, qp1 + 16 * kf);
            fa_ld8(B0, k0p + 16 * kf, k1p + 16 * kf);
            fa_ld8(B1, k2p + 16 * kf, k3p + 16 * kf);
            fa_mma<true>(S0, S1, A, B0, B1);
        }
        const bool need_mask = kv0 + 31 > qmin || kv0 + 32 > len;
        bfloat P0[8], P1[8];
        float corr[2];
        #pragma clang loop unroll(full)
        for (short hh = 0; hh < 2; hh++) {
            float tmax = -INFINITY;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const uint i = hh * 4 + c;
                float a = S0[i] * scale, b = S1[i] * scale;
                if (need_mask) {
                    const uint ka = kv0 + uint(sc.x) + c, kb2 = ka + 16;
                    if (ka > qpos[hh] || ka >= len) a = -INFINITY;
                    if (kb2 > qpos[hh] || kb2 >= len) b = -INFINITY;
                }
                S0[i] = a; S1[i] = b;
                tmax = max(tmax, max(a, b));
            }
            tmax = max(tmax, simd_shuffle_xor(tmax, 1));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8));
            const float mn = max(m[hh], tmax);
            corr[hh] = (mn == -INFINITY) ? 1.0f : fast::exp2(m[hh] - mn);
            float ls = 0.0f;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const uint i = hh * 4 + c;
                const bfloat pa = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S0[i] - mn));
                const bfloat pb = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S1[i] - mn));
                P0[i] = pa; P1[i] = pb;
                ls += float(pa) + float(pb);
            }
            ls += simd_shuffle_xor(ls, 1);
            ls += simd_shuffle_xor(ls, 8);
            l[hh] = l[hh] * corr[hh] + ls;
            m[hh] = mn;
        }
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 16; nf++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) O[nf][i] *= corr[i / 4];
        #pragma clang loop unroll(full)
        for (short ks = 0; ks < 2; ks++) {
            device const bfloat* v0p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y), CAP - 1) * HD;
            device const bfloat* v1p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y) + 8, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 8; np++) {
                bfloat B0[8], B1[8];
                fa_ld8(B0, v0p + 32 * np, v1p + 32 * np);
                fa_ld8(B1, v0p + 32 * np + 16, v1p + 32 * np + 16);
                if (ks == 0) fa_mma<false>(O[2 * np], O[2 * np + 1], P0, B0, B1);
                else         fa_mma<false>(O[2 * np], O[2 * np + 1], P1, B0, B1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short hh = 0; hh < 2; hh++) {
        const uint row = r0 + 8 * hh;
        if (row >= T) continue;
        device bfloat* op = out + (ulong)row * (NQ * HD) + h * HD + sc.x;
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 16; nf++)
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) op[16 * nf + c] = bfloat(O[nf][hh * 4 + c] / l[hh]);
    }
}

// attn_fa4: like attn_fa but 8 simdgroups = 2 x 32 query rows x 4 head-dim quarters (64 dims): every K / V fragment
// feeds two row fragments (attn_fa's 16-row simdgroups use each loaded fragment once and were MMA-issue bound).
// Same register budget (Q 32x64, O 32x64 fp32); the 4 partial scores are summed in the fixed order q0+q1+q2+q3 by
// every quarter (own value from registers, the rest from TG memory), so all four hold the identical S.
kernel void attn_fa4(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                     device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                     constant uint& pos0 [[buffer(6)]], constant float& scale [[buffer(7)]],
                     uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint q0 = tgid.x * 64, h = tgid.y, kvh = h / NGT;
    const uint wm = sg >> 2, wn = sg & 3, d0 = wn * 64;
    const short2 sc = fa_coord(lane);
    threadgroup float xs[16 * 256];
    const uint rb = q0 + 32 * wm + uint(sc.y);   // row of (rf, hh) = rb + 16 rf + 8 hh
#ifndef FA4_QDEV
    bfloat qa[2][4][8];
#endif
    device const bfloat* qb = q + (ulong)h * T * HD + d0 + sc.x;
#ifndef FA4_QDEV
    {
        #pragma clang loop unroll(full)
        for (short rf = 0; rf < 2; rf++) {
            device const bfloat* qp0 = qb + (ulong)min(rb + 16 * rf, T - 1) * HD;
            device const bfloat* qp1 = qb + (ulong)min(rb + 16 * rf + 8, T - 1) * HD;
            #pragma clang loop unroll(full)
            for (short kf = 0; kf < 4; kf++) fa_ld8(qa[rf][kf], qp0 + 16 * kf, qp1 + 16 * kf);
        }
    }
#endif
    float O[2][4][8];
    #pragma clang loop unroll(full)
    for (short rf = 0; rf < 2; rf++)
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 4; nf++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) O[rf][nf][i] = 0.0f;
    float m[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}}, l[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    const uint len = pos0 + T;
    const uint qmin = pos0 + q0 + 32 * wm;
    const uint kv_hi = min(pos0 + q0 + 64, len);
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + d0 + sc.x;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + d0 + sc.x;
    const uint self_i = sg * 32 + lane, grp = (sg & ~3u) * 32 + lane;

    for (uint kv0 = 0; kv0 < kv_hi; kv0 += 32) {
        float S[2][2][8];
        #pragma clang loop unroll(full)
        for (short rf = 0; rf < 2; rf++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) { S[rf][0][i] = 0.0f; S[rf][1][i] = 0.0f; }
        {
            device const bfloat* k0p = kb + (ulong)min(kv0 + uint(sc.y), CAP - 1) * HD;
            device const bfloat* k1p = kb + (ulong)min(kv0 + uint(sc.y) + 8, CAP - 1) * HD;
            device const bfloat* k2p = kb + (ulong)min(kv0 + uint(sc.y) + 16, CAP - 1) * HD;
            device const bfloat* k3p = kb + (ulong)min(kv0 + uint(sc.y) + 24, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short kf = 0; kf < 4; kf++) {
                bfloat B0[8], B1[8];
                fa_ld8(B0, k0p + 16 * kf, k1p + 16 * kf);
                fa_ld8(B1, k2p + 16 * kf, k3p + 16 * kf);
                #pragma clang loop unroll(full)
                for (short rf = 0; rf < 2; rf++) {
#ifdef FA4_QDEV
                    bfloat qf[8];
                    fa_ld8(qf, qb + (ulong)min(rb + 16 * rf, T - 1) * HD + 16 * kf, qb + (ulong)min(rb + 16 * rf + 8, T - 1) * HD + 16 * kf);
                    fa_mma<true>(S[rf][0], S[rf][1], qf, B0, B1);
#else
                    fa_mma<true>(S[rf][0], S[rf][1], qa[rf][kf], B0, B1);
#endif
                }
            }
        }
        // 4-way partial-score sum, one row fragment at a time (16 KB of TG memory)
        #pragma clang loop unroll(full)
        for (short rf = 0; rf < 2; rf++) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) { xs[i * 256 + self_i] = S[rf][0][i]; xs[(8 + i) * 256 + self_i] = S[rf][1][i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                float a = 0.0f, b = 0.0f;
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 4; w++) {
                    a += (w == wn) ? S[rf][0][i] : xs[i * 256 + grp + w * 32];
                    b += (w == wn) ? S[rf][1][i] : xs[(8 + i) * 256 + grp + w * 32];
                }
                S[rf][0][i] = a; S[rf][1][i] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const bool need_mask = kv0 + 31 > qmin || kv0 + 32 > len;
        bfloat P[2][2][8];
        float corr[2][2];
        #pragma clang loop unroll(full)
        for (short rf = 0; rf < 2; rf++)
            #pragma clang loop unroll(full)
            for (short hh = 0; hh < 2; hh++) {
                const uint qpos = pos0 + rb + 16 * rf + 8 * hh;
                float tmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) {
                    const uint i = hh * 4 + c;
                    float a = S[rf][0][i] * scale, b = S[rf][1][i] * scale;
                    if (need_mask) {
                        const uint ka = kv0 + uint(sc.x) + c, kb2 = ka + 16;
                        if (ka > qpos || ka >= len) a = -INFINITY;
                        if (kb2 > qpos || kb2 >= len) b = -INFINITY;
                    }
                    S[rf][0][i] = a; S[rf][1][i] = b;
                    tmax = max(tmax, max(a, b));
                }
                tmax = max(tmax, simd_shuffle_xor(tmax, 1));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8));
                const float mn = max(m[rf][hh], tmax);
                corr[rf][hh] = (mn == -INFINITY) ? 1.0f : fast::exp2(m[rf][hh] - mn);
                float ls = 0.0f;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) {
                    const uint i = hh * 4 + c;
                    const bfloat pa = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S[rf][0][i] - mn));
                    const bfloat pb = bfloat((mn == -INFINITY) ? 0.0f : fast::exp2(S[rf][1][i] - mn));
                    P[rf][0][i] = pa; P[rf][1][i] = pb;
                    ls += float(pa) + float(pb);
                }
                ls += simd_shuffle_xor(ls, 1);
                ls += simd_shuffle_xor(ls, 8);
                l[rf][hh] = l[rf][hh] * corr[rf][hh] + ls;
                m[rf][hh] = mn;
            }
        #pragma clang loop unroll(full)
        for (short rf = 0; rf < 2; rf++)
            #pragma clang loop unroll(full)
            for (short nf = 0; nf < 4; nf++)
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++) O[rf][nf][i] *= corr[rf][i / 4];
        #pragma clang loop unroll(full)
        for (short ks = 0; ks < 2; ks++) {
            device const bfloat* v0p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y), CAP - 1) * HD;
            device const bfloat* v1p = vb + (ulong)min(kv0 + 16 * ks + uint(sc.y) + 8, CAP - 1) * HD;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 2; np++) {
                bfloat B0[8], B1[8];
                fa_ld8(B0, v0p + 32 * np, v1p + 32 * np);
                fa_ld8(B1, v0p + 32 * np + 16, v1p + 32 * np + 16);
                #pragma clang loop unroll(full)
                for (short rf = 0; rf < 2; rf++) fa_mma<false>(O[rf][2 * np], O[rf][2 * np + 1], P[rf][ks], B0, B1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short rf = 0; rf < 2; rf++)
        #pragma clang loop unroll(full)
        for (short hh = 0; hh < 2; hh++) {
            const uint row = rb + 16 * rf + 8 * hh;
            if (row >= T) continue;
            device bfloat* op = out + (ulong)row * (NQ * HD) + h * HD + d0 + sc.x;
            #pragma clang loop unroll(full)
            for (short nf = 0; nf < 4; nf++)
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) op[16 * nf + c] = bfloat(O[rf][nf][hh * 4 + c] / l[rf][hh]);
        }
}

// ---------------- GQA split-K decode / verify attention on the tensor units ----------------
// One threadgroup per (key chunk of CHK keys, kv head). The query tile is the NGT q heads x R rows that share kv head
// `kvh`, ordered i = g*R + r: with q head-major [NQ][R][HD] that is ONE contiguous [NGT*R][HD] block, so every K/V
// block is read once for all heads and rows (the SIMT kernels paid one simd_sum per key per head and ran at
// ~315 GB/s; the old multi-row kernel scaled linearly with R). Row i = (g, r) attends keys 0 .. POS0 + r.
//   S = Q K^T (64 x 64 x 256), mask + online softmax (log2 space, bf16 P), O += P V (64 x 256 x 64)
// Partial layout = attn_rows_combine's: part[(((kvh*nchunks + chunk)*R + r)*NGT + g) * (HD+2)] = {acc[HD], m, l}.
#ifndef QM
#define QM 64
#endif
kernel void attn_gqa_partial(device bfloat* q [[buffer(0)]], device bfloat* kc [[buffer(1)]], device bfloat* vc [[buffer(2)]],
                             device float* part [[buffer(3)]], constant uint& CAP [[buffer(4)]], constant uint& POS0 [[buffer(5)]],
                             constant uint& R [[buffer(6)]], constant uint& nchunks [[buffer(7)]], constant uint& CHK [[buffer(8)]],
                             constant float& scale [[buffer(9)]],
                             uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint chunk = tgid.x, kvh = tgid.y;
    const uint NR = NGT * R;                       // valid query rows of the 64-row tile
    const uint len = POS0 + R;                     // keys present (the last row sees all of them)
    threadgroup float sS[QM * BKV];
    threadgroup bfloat sP[QM * BKV];
    threadgroup bfloat sPl[QM * BKV];   // P = hi + lo (two bf16 pieces): fp32-accurate P like MLX's decode sdpa_vector
    threadgroup float st_m[QM], st_l[QM], st_c[QM];

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q + (ulong)kvh * NR * HD, dextents<int32_t, 2>(HD, NR));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(kc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(vc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(BKV, QM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tPl(sPl, dextents<int32_t, 2>(BKV, QM));

    constexpr auto descS = matmul2d_descriptor(QM, BKV, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descO = matmul2d_descriptor(QM, HD, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;

    auto mQ = tQ.slice<HD, QM>(0, 0);
    auto mV0 = tV.slice<HD, BKV>(0, 0);
    auto mP0 = tP.slice<BKV, QM>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP0), decltype(mV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    for (uint i = tid; i < QM; i += SG * 32) { st_m[i] = -INFINITY; st_l[i] = 0.0f; st_c[i] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_lo = chunk * CHK, k_hi = min(k_lo + CHK, len);
    for (uint kv0 = k_lo; kv0 < k_hi; kv0 += BKV) {
        auto mK = tK.slice<HD, BKV>(0, kv0);
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opS.run(mQ, mK, cS);
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);        // (key col, query row)
            const uint col = idx[0], row = idx[1];
            const uint key = kv0 + col;
            const bool ok = row < NR && key < k_hi && key <= POS0 + row % R;
            sS[row * BKV + col] = ok ? cS[i] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // online softmax, TPR adjacent threads per row (shuffle-reduced max / sum)
            constexpr uint TPR = (SG * 32) / QM, CPT = BKV / TPR;
            const uint r = tid / TPR, c0 = (tid % TPR) * CPT;
            const float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = c0; c < c0 + CPT; c++) tmax = max(tmax, sS[r * BKV + c]);
            for (uint o = 1; o < TPR; o <<= 1) tmax = max(tmax, simd_shuffle_xor(tmax, o));
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : fast::exp2(mx - mn);
            float ls = 0;
            for (uint c = c0; c < c0 + CPT; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : fast::exp2(sS[r * BKV + c] - mn);
                const bfloat hi = bfloat(p);
                sP[r * BKV + c] = hi;
                sPl[r * BKV + c] = bfloat(p - float(hi));   // residual: hi + lo carries ~16 mantissa bits of P
                ls += p;
            }
            for (uint o = 1; o < TPR; o <<= 1) ls += simd_shuffle_xor(ls, o);
            simdgroup_barrier(mem_flags::mem_none);
            if (tid % TPR == 0) { st_m[r] = mn; st_l[r] = st_l[r] * corr + ls; st_c[r] = corr; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto idx = cO.get_multidimensional_index(i);
            cO[i] *= st_c[idx[1]];
        }
        auto mV = tV.slice<HD, BKV>(0, kv0);
        opO.run(mP0, mV, cO);
#ifndef GQA_P_BF16
        auto mPl = tPl.slice<BKV, QM>(0, 0);
        opO.run(mPl, mV, cO);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);           // (dim col, query row)
        const uint row = idx[1];
        if (row >= NR) continue;
        const uint g = row / R, r = row % R;
        part[((((ulong)kvh * nchunks + chunk) * R + r) * NGT + g) * (HD + 2) + idx[0]] = cO[i];
    }
    if (tid < NR) {
        const uint g = tid / R, r = tid % R;
        device float* o = part + ((((ulong)kvh * nchunks + chunk) * R + r) * NGT + g) * (HD + 2);
        o[HD] = st_m[tid]; o[HD + 1] = st_l[tid];
    }
}
