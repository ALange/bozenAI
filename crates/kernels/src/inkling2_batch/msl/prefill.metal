// Inkling 2 prefill GEMMs on the M5 tensor units (Inkling-owned; structure after qwen35's `qgemm`).
//   ink_qgemm:     C[M,N] = A[M,K] * dequant8(W[N,K])^T   8-bit affine g64 trunk weights, 16-byte aligned rows.
//   ink_moe_gemm:  per expert e, C[rows of e] = A[rows of e] * dequant(W_e)^T for routed (row, slot) pairs sorted by
//                  expert (moe_plan: cnt / off), nvfp4 (MODE 0: e2m1 codes, e4m3 scale per 16, global scale) or mxfp8
//                  (MODE 1: e4m3 codes, e8m0 scale per 32). The dequantized tile is exact in bf16 (code x block scale);
//                  the nvfp4 global scale multiplies the fp32 accumulator.
// Per K step the weight tile [BN x BK] is decoded into threadgroup memory, then matmul2d runs with the activation tile
// read straight from device memory. BM, BN, BK, SG (and MODE) are injected via #define.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define NT (SG * 32)
inline uint pk2(float a, float b) { return uint(as_type<ushort>(bfloat(a))) | (uint(as_type<ushort>(bfloat(b))) << 16); }
inline float bfr(float x) { return float(bfloat(x)); }

#ifdef QGEMM
kernel void ink_qgemm(device bfloat* A [[buffer(0)]], device const uint4* W [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                      device const bfloat* biases [[buffer(3)]], device bfloat* C [[buffer(4)]],
                      constant uint& M [[buffer(5)]], constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]],
                      uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat sB[BN * BK];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto mA0 = tA.slice<BK, BM>(0, m0);
    auto mB0 = tB.slice<BK, BN>(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
    const uint wpr = K / 16, gpr = K / 64;        // uint4 per row, groups per row
    constexpr uint PIECES = BK / 32, JOBS = BN * PIECES;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / PIECES, piece = j % PIECES, kk = k0 + piece * 32;
            const ulong row = n0 + r;
            threadgroup uint* dst = (threadgroup uint*)(sB + r * BK + piece * 32);
            if (row >= N) { for (uint w = 0; w < 16; w++) dst[w] = 0; continue; }
            const float sc = float(scales[row * gpr + kk / 64]), bi = float(biases[row * gpr + kk / 64]);
            const uint4 a = W[row * wpr + kk / 16], b = W[row * wpr + kk / 16 + 1];
            const uint vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            for (uint w = 0; w < 8; w++) {
                const uint v = vv[w];
                dst[w * 2]     = pk2(sc * float(v & 0xFF) + bi, sc * float((v >> 8) & 0xFF) + bi);
                dst[w * 2 + 1] = pk2(sc * float((v >> 16) & 0xFF) + bi, sc * float(v >> 24) + bi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice<BK, BM>(k0, m0);
        auto mB = tB.slice<BK, BN>(0, 0);
        op.run(mA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);   // (col, row) within the tile
        const uint r = m0 + idx[1], c = n0 + idx[0];
        if (r < M && c < N) C[(ulong)r * N + c] = bfloat(cT[i]);
    }
}
#endif

#ifdef MOEGEMM
inline float e4m3f(uint b) {
    const uint e = (b >> 3) & 0xfu, m = b & 7u;
    const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (b & 0x80u) ? -v : v;
}
inline float e8m0f(uint b) { return as_type<float>(b << 23); }
// e2m1 nibble value (exact): {0, .5, 1, 1.5, 2, 3, 4, 6} with sign
inline float e2m1f(uint n) {
    const uint e = (n >> 1) & 3u, m = n & 1u;
    const uint bits = e ? (((e + 126u) << 23) | (m << 22)) : (m ? (126u << 23) : 0u);
    return as_type<float>(bits | ((n & 8u) << 28));
}
// EPI 0: C[o + r][c] = acc; EPI 1 (gate/up): act[o + r][c / 2] = softcapped SwiGLU of the interleaved column pair
// (tile staged in threadgroup memory); EPI 2 (down): C[list[o + r]][c] (scatter back to (row, slot) order).
kernel void ink_moe_gemm(device bfloat* A [[buffer(0)]], device const uint4* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                         device const float* gscale [[buffer(3)]], device const uint* cnt [[buffer(4)]], device const uint* off [[buffer(5)]],
                         device bfloat* C [[buffer(6)]], constant uint& N [[buffer(7)]], constant uint& K [[buffer(8)]],
                         device const uint* list [[buffer(9)]], constant float& gcap [[buffer(10)]], constant float& ucap [[buffer(11)]],
                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint e = tgid.z, rows = cnt[e], m0 = tgid.y * BM;
    if (m0 >= rows) return;
    const uint o = off[e];
    threadgroup bfloat sB[BN * BK];
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A + (ulong)o * K, dextents<int32_t, 2>(K, rows));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const uint n0 = tgid.x * BN;
    auto mA0 = tA.slice<BK, BM>(0, m0);
    auto mB0 = tB.slice<BK, BN>(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
#if MODE == 0
    const uint wpr = K / 32, gpr = K / 16;        // uint4 (32 codes) per row, e4m3 scales per row
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const uint wpr = K / 16, gpr = K / 32;        // uint4 (16 codes) per row, e8m0 scales per row
    const float post = 1.0f;
#endif
    constexpr uint PIECES = BK / 32, JOBS = BN * PIECES;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        for (uint j = tid; j < JOBS; j += NT) {
            const uint r = j / PIECES, piece = j % PIECES, kk = k0 + piece * 32;
            const ulong rg = (ulong)e * N + n0 + r;
            threadgroup uint* dst = (threadgroup uint*)(sB + r * BK + piece * 32);
#if MODE == 0
            const uint4 q = W[rg * wpr + kk / 32];
            const float s0 = e4m3f(uint(scales[rg * gpr + kk / 16])), s1 = e4m3f(uint(scales[rg * gpr + kk / 16 + 1]));
            const uint vv[4] = {q.x, q.y, q.z, q.w};
            for (uint w = 0; w < 4; w++) {
                const uint v = vv[w];
                const float s = w < 2 ? s0 : s1;
                for (uint t = 0; t < 8; t += 2) dst[w * 4 + t / 2] = pk2(e2m1f((v >> (4 * t)) & 15u) * s, e2m1f((v >> (4 * t + 4)) & 15u) * s);
            }
#else
            const uint4 a = W[rg * wpr + kk / 16], b = W[rg * wpr + kk / 16 + 1];
            const float s = e8m0f(uint(scales[rg * gpr + kk / 32]));
            const uint vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            for (uint w = 0; w < 8; w++) {
                const uint v = vv[w];
                dst[w * 2]     = pk2(e4m3f(v & 0xFF) * s, e4m3f((v >> 8) & 0xFF) * s);
                dst[w * 2 + 1] = pk2(e4m3f((v >> 16) & 0xFF) * s, e4m3f(v >> 24) * s);
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice<BK, BM>(k0, m0);
        auto mB = tB.slice<BK, BN>(0, 0);
        op.run(mA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if EPI == 1
    static_assert(BM * BN * 4 <= BN * BK * 2, "the staged tile must fit the weight buffer");
    // stage the tile (bf16-rounded, as the matmul output) in the weight buffer, then pairwise activation
    threadgroup float* sC = (threadgroup float*)sB;   // BM x BN floats <= BN x BK bf16
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        sC[idx[1] * BN + idx[0]] = bfr(cT[i] * post);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e2 = tid; e2 < BM * BN / 2; e2 += NT) {
        const uint r = e2 / (BN / 2), j = e2 % (BN / 2);
        if (m0 + r >= rows) continue;
        const float g = sC[r * BN + 2 * j], u = sC[r * BN + 2 * j + 1];
        C[((ulong)o + m0 + r) * (N / 2) + n0 / 2 + j] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
    }
#else
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const uint r = m0 + idx[1], c = n0 + idx[0];
#if EPI == 2
        if (r < rows) C[(ulong)list[o + r] * N + c] = bfloat(cT[i] * post);
#else
        if (r < rows) C[((ulong)o + r) * N + c] = bfloat(cT[i] * post);
#endif
    }
#endif
}
#endif

#ifdef MOEAUX
// Routing plan for P pairs over E <= 512 experts in one threadgroup (1024 threads): histogram (threadgroup atomics),
// exclusive scan, placement through per-expert cursors. Pairs of one expert land in arbitrary order (every GEMM row
// depends only on its own input row; the results go back by pair index).
kernel void ink_moe_plan(device const int* inds [[buffer(0)]], device uint* cnt [[buffer(1)]], device uint* off [[buffer(2)]],
                         device uint* list [[buffer(3)]], constant uint& P [[buffer(4)]], constant uint& E [[buffer(5)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hc[512];
    threadgroup uint ho[512];
    for (uint e = tid; e < E; e += 1024) atomic_store_explicit(&hc[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P; p += 1024) atomic_fetch_add_explicit(&hc[uint(inds[p])], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint o = 0;
        for (uint e = 0; e < E; e++) { const uint c = atomic_load_explicit(&hc[e], memory_order_relaxed); ho[e] = o; cnt[e] = c; off[e] = o; o += c; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < E; e += 1024) atomic_store_explicit(&hc[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P; p += 1024) {
        const uint e = uint(inds[p]);
        list[ho[e] + atomic_fetch_add_explicit(&hc[e], 1u, memory_order_relaxed)] = p;
    }
}
// Xg[i] = X[list[i] / TOPK] (routed pairs in expert order), 4 values per thread
kernel void ink_moe_gather(device const bfloat* X [[buffer(0)]], device const uint* list [[buffer(1)]], device bfloat* Xg [[buffer(2)]],
                           constant uint& P [[buffer(3)]], constant uint& H [[buffer(4)]], constant uint& TOPK [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint i = gid / (H / 8), c = (gid % (H / 8)) * 8;
    if (i >= P) return;
    *(device uint4*)(Xg + (ulong)i * H + c) = *(device const uint4*)(X + (ulong)(list[i] / TOPK) * H + c);
}
// act[i][n] = softcapped SwiGLU of the interleaved gate / up GEMM output G[i][2n], G[i][2n + 1] (moe_act's math)
kernel void ink_moe_act(device const bfloat* G [[buffer(0)]], device bfloat* act [[buffer(1)]], constant uint& P [[buffer(2)]],
                        constant uint& N [[buffer(3)]], constant float& gcap [[buffer(4)]], constant float& ucap [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint i = gid / N, n = gid % N;
    if (i >= P) return;
    const float g = float(G[(ulong)i * 2 * N + 2 * n]), u = float(G[(ulong)i * 2 * N + 2 * n + 1]);
    act[(ulong)i * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
}
// route[list[i]] = D[i] (back to (row, slot) order for the combine)
kernel void ink_moe_scatter(device const bfloat* D [[buffer(0)]], device const uint* list [[buffer(1)]], device bfloat* route [[buffer(2)]],
                            constant uint& P [[buffer(3)]], constant uint& H [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint i = gid / (H / 4), c = (gid % (H / 4)) * 4;
    if (i >= P) return;
    *(device vec<bfloat, 4>*)(route + (ulong)list[i] * H + c) = *(device const vec<bfloat, 4>*)(D + (ulong)i * H + c);
}
#endif

#ifdef FLASH
// ---------------- prefill flash attention (tensor units), Inkling scoring ----------------
// One threadgroup = (BQ query rows of the chunk, 1 query head); q [T][24][128], K/V cache [pos][8][128] (strided tensors).
// score(r, j) = tau(r) * (q.k_j * scale + band[h][r][qpos - j] (distance < EXT)), keys j <= qpos (and within the last
// `sliding` keys on sliding layers); tau = 1 + alpha * ln(max((qpos + 1) / floor, 1)) (alpha = 0 on sliding layers).
// P enters P.V as bf16 (as mlx's prefill attention); the per-head sink logit (zero value) and the output gate
// (bf16(bf16(o) * sigmoid(gate))) are applied when the rows are written.
#define HD 128
kernel void ink_attn_flash(device bfloat* q [[buffer(0)]], device bfloat* kc [[buffer(1)]], device bfloat* vc [[buffer(2)]],
                           device const float* band [[buffer(3)]], device const bfloat* sink [[buffer(4)]], device const bfloat* gate [[buffer(5)]],
                           device bfloat* out [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& pos0 [[buffer(8)]],
                           constant uint& sliding [[buffer(9)]], constant float& alpha [[buffer(10)]], constant float& floor_n [[buffer(11)]],
                           constant float& scale [[buffer(12)]], constant uint& EXT [[buffer(13)]],
                           uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q0 = tgid.x * BQ, h = tgid.y, kvh = h / 3;
    constexpr uint SSTR = BKV + 1;
    threadgroup float sS[BQ * SSTR];
    threadgroup bfloat sP[BQ * BKV];
    threadgroup float st_m[BQ], st_l[BQ], st_c[BQ];
    threadgroup uint any_corr;
    const uint len = pos0 + T;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q + h * HD, dextents<int32_t, 2>(HD, T), array<int32_t, 2>{1, 24 * HD});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(kc + kvh * HD, dextents<int32_t, 2>(HD, len), array<int32_t, 2>{1, 8 * HD});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(vc + kvh * HD, dextents<int32_t, 2>(HD, len), array<int32_t, 2>{1, 8 * HD});
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(BKV, BQ));
    constexpr auto descS = matmul2d_descriptor(BQ, BKV, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descO = matmul2d_descriptor(BQ, HD, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;
    auto mQ = tQ.slice<HD, BQ>(0, q0);
    auto mK0 = tK.slice<HD, BKV>(0, 0);
    auto mV0 = tV.slice<HD, BKV>(0, 0);
    auto mP0 = tP.slice<BKV, BQ>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP0), decltype(mV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    for (uint i = tid; i < BQ; i += SG * 32) { st_m[i] = -INFINITY; st_l[i] = 0.0f; st_c[i] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_hi = min(pos0 + q0 + BQ, len);
    const uint first_lo = (sliding > 0 && pos0 + q0 + 1 > sliding) ? pos0 + q0 + 1 - sliding : 0;   // row 0's lowest key
    for (uint kv0 = (first_lo / BKV) * BKV; kv0 < kv_hi; kv0 += BKV) {
        auto mK = tK.slice<HD, BKV>(0, kv0);
        if (tid == 0) any_corr = 0;
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opS.run(mQ, mK, cS);
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);        // (key col, query row)
            const uint col = idx[0], row = idx[1];
            const uint key = kv0 + col, qpos = pos0 + q0 + row;
            const uint lo = (sliding > 0 && qpos + 1 > sliding) ? qpos + 1 - sliding : 0;
            float s = -INFINITY;
            if (q0 + row < T && key <= qpos && key >= lo) {
                s = cS[i] * scale;
                const uint dist = qpos - key;
                if (dist < EXT) s += band[((ulong)h * T + q0 + row) * EXT + dist];
                s *= 1.0f + alpha * log(fmax(float(qpos + 1) / floor_n, 1.0f));
            }
            sS[row * SSTR + col] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            constexpr uint TPR = (SG * 32) / BQ, CPT = BKV / TPR;
            const uint r = tid / TPR, c0 = (tid % TPR) * CPT;
            const float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = c0; c < c0 + CPT; c++) tmax = max(tmax, sS[r * SSTR + c]);
            for (uint o = 1; o < TPR; o <<= 1) tmax = max(tmax, simd_shuffle_xor(tmax, o));
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : exp(mx - mn);
            float ls = 0;
            for (uint c = c0; c < c0 + CPT; c++) {
                const float pv = (mn == -INFINITY) ? 0.0f : exp(sS[r * SSTR + c] - mn);
                const bfloat pb = bfloat(pv);
                sP[r * BKV + c] = pb;
                ls += float(pb);
            }
            for (uint o = 1; o < TPR; o <<= 1) ls += simd_shuffle_xor(ls, o);
            simdgroup_barrier(mem_flags::mem_none);
            if (tid % TPR == 0) { st_m[r] = mn; st_l[r] = st_l[r] * corr + ls; st_c[r] = corr; if (corr != 1.0f) any_corr = 1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_corr) {
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (!cO.is_valid_element(i)) continue;
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= st_c[idx[1]];
            }
        }
        auto mV = tV.slice<HD, BKV>(0, kv0);
        auto mP = tP.slice<BKV, BQ>(0, 0);
        opO.run(mP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);           // (dim col, query row)
        const uint row = idx[1], r = q0 + row;
        if (r >= T) continue;
        const float m = st_m[row], sk = float(sink[r * 24 + h]);
        const float M = max(m, sk), a = exp(m - M);
        const float o = float(bfloat(cO[i] * a / (st_l[row] * a + exp(sk - M))));
        const ulong oi = (ulong)r * 24 * HD + h * HD + idx[0];
        out[oi] = bfloat(o * (1.0f / (1.0f + exp(-float(gate[oi])))));
    }
}
#endif

#ifdef MOETGP
#ifndef GATHER_A
#define GATHER_A 0
#endif
// ---------------- grouped routed experts, register-fragment tiles (after qwen35's qmm_tgp / MLX qmm_t_nax_tgp) ----------------
// Threadgroup = (64-col tile, BM-row tile, expert) of QT_WM x QT_WN simdgroups, each owning (BM/WM) x (BN/WN) outputs
// as 16x16 fp32 fragments; per K step the weight tile is decoded once into a small threadgroup buffer (several
// threadgroups per core hide each other's decode / barriers), activations load straight into fragments.
// EPI 1: SwiGLU of the interleaved gate / up column pairs (each lane owns 4 consecutive columns) -> act [.][N/2];
// EPI 2: rows scattered back to (row, slot) order through `list`.
inline float e4m3t(uint b) {
    const uint e = (b >> 3) & 0xfu, m = b & 7u;
    const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (b & 0x80u) ? -v : v;
}
inline float e2m1t(uint n) {
    const uint e = (n >> 1) & 3u, m = n & 1u;
    const uint bits = e ? (((e + 126u) << 23) | (m << 22)) : (m ? (126u << 23) : 0u);
    return as_type<float>(bits | ((n & 8u) << 28));
}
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
#define QT_BKP (QT_BK + 8)
static_assert((QT_BN * QT_BK / 32) % (QT_SG * 32) == 0, "whole 32-value decode jobs per thread");
kernel void ink_moe_tgp(device const bfloat* A [[buffer(0)]], device const uint4* W [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                        device const float* gscale [[buffer(3)]], device const uint* cnt [[buffer(4)]], device const uint* off [[buffer(5)]],
                        device bfloat* C [[buffer(6)]], constant uint& N [[buffer(7)]], constant uint& K [[buffer(8)]],
                        device const uint* list [[buffer(9)]], constant float& gcap [[buffer(10)]], constant float& ucap [[buffer(11)]],
                        device const bfloat* biases [[buffer(12)]], constant uint& MROWS [[buffer(13)]],
                        uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // MODE 2: one dense 8-bit affine g64 matrix (trunk), MROWS rows, scales / biases bf16 (`scales` reinterpreted)
#if MODE == 2
    const uint e = 0, rows = MROWS, y_row = tgid.y * QT_BM;
    const uint o = 0, y_col = tgid.x * QT_BN;
#else
    const uint e = tgid.z, rows = cnt[e], y_row = tgid.y * QT_BM;
    const uint o = off[e], y_col = tgid.x * QT_BN;
#endif
    if (y_row >= rows) return;
    threadgroup bfloat Ws[QT_BN * QT_BKP];
    const uint tid = sg * 32 + lane;
    const uint tm = QT_SM * (sg / QT_WN), tn = QT_SN * (sg % QT_WN);
    const short2 sc = qt_coord(lane);
#if MODE == 0
    const uint wpr = K / 32, gpr = K / 16;
    const float post = gscale[e] / (448.0f * 6.0f);
#elif MODE == 2
    const uint wpr = K / 16, gpr = K / 64;
    const float post = 1.0f;
    device const bfloat* sc16 = (device const bfloat*)scales;
#else
    const uint wpr = K / 16, gpr = K / 32;
    const float post = 1.0f;
#endif
    device const bfloat* ap[QT_TM][2];
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++)
        {
            const uint rr = o + min(y_row + tm + 16 * mi + uint(sc.y) + 8 * h, rows - 1);
#if GATHER_A
            ap[mi][h] = A + (ulong)(list[rr] / GATHER_A) * K + sc.x;   // routed row straight from the token rows (A = X)
#else
            ap[mi][h] = A + (ulong)rr * K + sc.x;
#endif
        }
    float D[QT_TM][QT_TN][8];
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short ni = 0; ni < QT_TN; ni++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) D[mi][ni][i] = 0.0f;
    constexpr uint PIECES = QT_BK / 32, JOBS = QT_BN * PIECES;
#ifndef TG_NOPF
    // software pipeline (one 32-value job per thread): the next K step's codes + block scales are fetched into
    // registers before this step's MMAs, decoded into the tile after the barrier
    static_assert(JOBS == QT_SG * 32, "TG pipeline: one job per thread");
    const uint pr = tid / PIECES, ppc = tid % PIECES;
    const ulong prg = (ulong)e * N + y_col + pr;
    threadgroup uint* pdst = (threadgroup uint*)(Ws + pr * QT_BKP + ppc * 32);
#if MODE == 0
    uint4 nq = W[prg * wpr + ppc];
    uint ns0 = scales[prg * gpr + ppc * 2], ns1 = scales[prg * gpr + ppc * 2 + 1];
#elif MODE == 2
    const bool pok = prg < N;
    uint4 nqa = pok ? W[prg * wpr + ppc * 2] : uint4(0), nqb = pok ? W[prg * wpr + ppc * 2 + 1] : uint4(0);
    float nsc = pok ? float(sc16[prg * gpr + ppc / 2]) : 0.0f, nbi = pok ? float(biases[prg * gpr + ppc / 2]) : 0.0f;
#else
    uint4 nqa = W[prg * wpr + ppc * 2], nqb = W[prg * wpr + ppc * 2 + 1];
    uint ns = scales[prg * gpr + ppc];
#endif
#endif
    for (uint k0 = 0; k0 < K; k0 += QT_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef TG_NOPF
        {
#if MODE == 0
            // e2m1 pairs through half bit patterns: nibble n -> half bits (n & 7) << 9 | (n & 8) << 12 = value * 2^-14;
            // times the e4m3 block scale (x 2^14) in fp32: exact
            const float f0 = e4m3t(ns0) * 16384.0f, f1 = e4m3t(ns1) * 16384.0f;
            const uint vv[4] = {nq.x, nq.y, nq.z, nq.w};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; w++) {
                const float hs = w < 2 ? f0 : f1;
                const uint v = vv[w];
                // nibbles (0,1), (2,3), (4,5), (6,7) of the word -> 4 output pairs in order
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; t++) {
                    const uint q = (v >> (8 * t)) & 0xFFu;
                    const uint hb = ((q & 7u) << 9) | ((q & 8u) << 12) | (((q >> 4) & 7u) << 25) | (((q >> 4) & 8u) << 28);
                    const float2 f = float2(as_type<half2>(hb)) * hs;
                    pdst[w * 4 + t] = pk2(f.x, f.y);
                }
            }
#elif MODE == 2
            const uint vv[8] = {nqa.x, nqa.y, nqa.z, nqa.w, nqb.x, nqb.y, nqb.z, nqb.w};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; w++) {
                pdst[w * 2]     = pk2(nsc * float(vv[w] & 0xFF) + nbi, nsc * float((vv[w] >> 8) & 0xFF) + nbi);
                pdst[w * 2 + 1] = pk2(nsc * float((vv[w] >> 16) & 0xFF) + nbi, nsc * float(vv[w] >> 24) + nbi);
            }
#else
            const float s = as_type<float>(ns << 23);
            const uint vv[8] = {nqa.x, nqa.y, nqa.z, nqa.w, nqb.x, nqb.y, nqb.z, nqb.w};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; w++) {
                pdst[w * 2]     = pk2(e4m3t(vv[w] & 0xFF) * s, e4m3t((vv[w] >> 8) & 0xFF) * s);
                pdst[w * 2 + 1] = pk2(e4m3t((vv[w] >> 16) & 0xFF) * s, e4m3t(vv[w] >> 24) * s);
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + QT_BK < K) {
            const uint kn = (k0 + QT_BK) / 32 + ppc;   // 32-value block index of the next step
#if MODE == 0
            nq = W[prg * wpr + kn]; ns0 = scales[prg * gpr + kn * 2]; ns1 = scales[prg * gpr + kn * 2 + 1];
#elif MODE == 2
            if (pok) { nqa = W[prg * wpr + kn * 2]; nqb = W[prg * wpr + kn * 2 + 1]; nsc = float(sc16[prg * gpr + kn / 2]); nbi = float(biases[prg * gpr + kn / 2]); }
#else
            nqa = W[prg * wpr + kn * 2]; nqb = W[prg * wpr + kn * 2 + 1]; ns = scales[prg * gpr + kn];
#endif
        }
#else
#ifdef TG_NODEQ
        if (k0 == 0)
#endif
        #pragma clang loop unroll(full)
        for (uint j = tid; j < JOBS; j += QT_SG * 32) {
            const uint r = j / PIECES, piece = j % PIECES, kk = k0 + piece * 32;
            const ulong rg = (ulong)e * N + y_col + r;
            threadgroup uint* dst = (threadgroup uint*)(Ws + r * QT_BKP + piece * 32);
#if MODE == 0
            const uint4 q = W[rg * wpr + kk / 32];
            const float s0 = e4m3t(uint(scales[rg * gpr + kk / 16])), s1 = e4m3t(uint(scales[rg * gpr + kk / 16 + 1]));
            const uint vv[4] = {q.x, q.y, q.z, q.w};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; w++) {
                const float s = w < 2 ? s0 : s1;
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 8; t += 2) dst[w * 4 + t / 2] = pk2(e2m1t((vv[w] >> (4 * t)) & 15u) * s, e2m1t((vv[w] >> (4 * t + 4)) & 15u) * s);
            }
#else
            const uint4 a4 = W[rg * wpr + kk / 16], b4 = W[rg * wpr + kk / 16 + 1];
            const float s = as_type<float>(uint(scales[rg * gpr + kk / 32]) << 23);
            const uint vv[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 8; w++) {
                dst[w * 2]     = pk2(e4m3t(vv[w] & 0xFF) * s, e4m3t((vv[w] >> 8) & 0xFF) * s);
                dst[w * 2 + 1] = pk2(e4m3t((vv[w] >> 16) & 0xFF) * s, e4m3t(vv[w] >> 24) * s);
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#ifndef TG_NOMMA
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
#endif
    }
    #pragma clang loop unroll(full)
    for (short mi = 0; mi < QT_TM; mi++)
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            const uint r = y_row + tm + 16 * mi + uint(sc.y) + 8 * h;
            if (r >= rows) continue;
            #pragma clang loop unroll(full)
            for (short ni = 0; ni < QT_TN; ni++) {
                const uint c0 = y_col + tn + 16 * ni + sc.x;
#if EPI == 1
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c += 2) {
                    const float g = bfr(D[mi][ni][h * 4 + c] * post), u = bfr(D[mi][ni][h * 4 + c + 1] * post);
                    C[((ulong)o + r) * (N / 2) + (c0 + c) / 2] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
                }
#elif EPI == 2
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) C[(ulong)list[o + r] * N + c0 + c] = bfloat(D[mi][ni][h * 4 + c] * post);
#else
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++) if (MODE != 2 || c0 + c < N) C[((ulong)o + r) * N + c0 + c] = bfloat(D[mi][ni][h * 4 + c] * post);
#endif
            }
        }
}
#endif

#ifdef FA2
// ---------------- register-resident prefill flash attention (after qwen35's attn_fa), Inkling scoring ----------------
// Threadgroup = 64 query rows of one head, 4 simdgroups x 16 rows x all 128 dims: Q (16 x 128) and O (16 x 128 fp32) in
// registers, S per 32-key block from 16x32x16 tensor ops, the online softmax on the fragments, P straight into P.V.
// Layout (qverify-probe): lane coordinate (x, y); element h*4+c = (row y + 8h, col x + c); S0 = keys +0..15, S1 = +16..31.
#define HD 128
inline short2 fa_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4), short((qid & 4) | ((lane >> 1) & 3)));
}
template <bool TR>
inline void fa_mma(thread float (&C0)[8], thread float (&C1)[8], thread const bfloat (&A)[8], thread const bfloat (&B0)[8], thread const bfloat (&B1)[8]) {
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
#ifndef FA_GQA
#define FA_GQA 1
#endif
[[max_total_threads_per_threadgroup(128 * FA_GQA)]]
kernel void ink_fa(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                   device const float* band [[buffer(3)]], device const bfloat* sink [[buffer(4)]], device const bfloat* gate [[buffer(5)]],
                   device bfloat* out [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& pos0 [[buffer(8)]],
                   constant uint& sliding [[buffer(9)]], constant float& alpha [[buffer(10)]], constant float& floor_n [[buffer(11)]],
                   constant float& scale [[buffer(12)]], constant uint& EXT [[buffer(13)]], constant uint& KM [[buffer(14)]],
                   uint2 tgid [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // grid (heads, row tiles): the threadgroups in flight together are the heads of one row tile, so the 3 query heads
    // of a kv head (and the kv heads of one key range) read the same keys at the same time (cache reuse)
#if FA_GQA == 3
    // threadgroup = the 3 query heads of kv head tgid.x x 64 rows (12 simdgroups): shared key / value loads in L1
    const uint q0 = tgid.y * 64, h = tgid.x * 3 + sgi / 4, kvh = tgid.x;
    const uint sg = sgi % 4;
#else
    const uint q0 = tgid.y * 64, h = tgid.x, kvh = h / 3;
    const uint sg = sgi;
#endif
    const short2 sc = fa_coord(lane);
    const uint r0 = q0 + 16 * sg + uint(sc.y);       // this lane's rows r0, r0 + 8 (chunk rows)
    if (q0 + 16 * sg >= T) return;
    bfloat qa[8][8];
    {
        device const bfloat* qb = q + h * HD + sc.x;
        device const bfloat* qp0 = qb + (ulong)min(r0, T - 1) * 24 * HD;
        device const bfloat* qp1 = qb + (ulong)min(r0 + 8, T - 1) * 24 * HD;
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
    // log2 domain: score2 = (S * scale + band) * tau * log2(e)
    float qs[2], bt[2]; uint lo[2];
    for (short hh = 0; hh < 2; hh++) {
        const float tau = 1.0f + alpha * log(fmax(float(qpos[hh] + 1) / floor_n, 1.0f));
        bt[hh] = tau * M_LOG2E_F; qs[hh] = scale * bt[hh];
        lo[hh] = (sliding > 0 && qpos[hh] + 1 > sliding) ? qpos[hh] + 1 - sliding : 0;
    }
    const uint qmin = pos0 + q0 + 16 * sg, qmax = min(qmin + 15, len - 1);
    const uint kv_hi = qmax + 1;
    const uint kv_lo = (sliding > 0 && qmin + 1 > sliding) ? ((qmin + 1 - sliding) / 32) * 32 : 0;
    device const bfloat* kb = kc + kvh * HD + sc.x;
    device const bfloat* vb = vc + kvh * HD + sc.x;
    device const float* bandr[2] = {band + ((ulong)h * T + min(r0, T - 1)) * EXT, band + ((ulong)h * T + min(r0 + 8, T - 1)) * EXT};
    for (uint kv0 = kv_lo; kv0 < kv_hi; kv0 += 32) {
        float S0[8], S1[8];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) { S0[i] = 0.0f; S1[i] = 0.0f; }
        {
            device const bfloat* k0p = kb + (ulong)(min(kv0 + uint(sc.y), len - 1) & KM) * 1024;
            device const bfloat* k1p = kb + (ulong)(min(kv0 + uint(sc.y) + 8, len - 1) & KM) * 1024;
            device const bfloat* k2p = kb + (ulong)(min(kv0 + uint(sc.y) + 16, len - 1) & KM) * 1024;
            device const bfloat* k3p = kb + (ulong)(min(kv0 + uint(sc.y) + 24, len - 1) & KM) * 1024;
            #pragma clang loop unroll(full)
            for (short kf = 0; kf < 8; kf++) {
                bfloat B0[8], B1[8];
                fa_ld8(B0, k0p + 16 * kf, k1p + 16 * kf);
                fa_ld8(B1, k2p + 16 * kf, k3p + 16 * kf);
                fa_mma<true>(S0, S1, qa[kf], B0, B1);
            }
        }
#ifndef FA_NOVPF
        // V fragments of the first 16 keys issued before the softmax (their latency hides behind it)
        bfloat VB[4][2][8];
        {
            device const bfloat* v0p = vb + (ulong)(min(kv0 + uint(sc.y), len - 1) & KM) * 1024;
            device const bfloat* v1p = vb + (ulong)(min(kv0 + uint(sc.y) + 8, len - 1) & KM) * 1024;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; np++) { fa_ld8(VB[np][0], v0p + 32 * np, v1p + 32 * np); fa_ld8(VB[np][1], v0p + 32 * np + 16, v1p + 32 * np + 16); }
        }
#endif
        const bool edge = kv0 + 31 > qmin || (sliding > 0 && kv0 < lo[1] + 8) ;   // causal / window edge somewhere in the block
        const bool near = kv0 + 31 + EXT > qmin;                                    // some distance < EXT: band
        bfloat P0[8], P1[8];
        float corr[2];
        #pragma clang loop unroll(full)
        for (short hh = 0; hh < 2; hh++) {
            float tmax = -INFINITY;
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const uint i = hh * 4 + c;
                const uint ka = kv0 + uint(sc.x) + c, kb2 = ka + 16;
                float a = S0[i] * qs[hh], b = S1[i] * qs[hh];
                if (near) {
                    const uint da = qpos[hh] - ka, db = qpos[hh] - kb2;
                    if (ka <= qpos[hh] && da < EXT) a += bandr[hh][da] * bt[hh];
                    if (kb2 <= qpos[hh] && db < EXT) b += bandr[hh][db] * bt[hh];
                }
                if (edge) {
                    if (ka > qpos[hh] || ka < lo[hh]) a = -INFINITY;
                    if (kb2 > qpos[hh] || kb2 < lo[hh]) b = -INFINITY;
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
        if (!simd_all(corr[0] == 1.0f && corr[1] == 1.0f))   // exact: no row's max moved -> every factor is 1
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 8; nf++)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) O[nf][i] *= corr[i / 4];
        #pragma clang loop unroll(full)
        for (short ks = 0; ks < 2; ks++) {
            device const bfloat* v0p = vb + (ulong)(min(kv0 + 16 * ks + uint(sc.y), len - 1) & KM) * 1024;
            device const bfloat* v1p = vb + (ulong)(min(kv0 + 16 * ks + uint(sc.y) + 8, len - 1) & KM) * 1024;
            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; np++) {
                bfloat B0[8], B1[8];
#ifndef FA_NOVPF
                if (ks == 0) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 8; c++) { B0[c] = VB[np][0][c]; B1[c] = VB[np][1][c]; }
                } else
#endif
                { fa_ld8(B0, v0p + 32 * np, v1p + 32 * np);
                  fa_ld8(B1, v0p + 32 * np + 16, v1p + 32 * np + 16); }
                if (ks == 0) fa_mma<false>(O[2 * np], O[2 * np + 1], P0, B0, B1);
                else         fa_mma<false>(O[2 * np], O[2 * np + 1], P1, B0, B1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short hh = 0; hh < 2; hh++) {
        const uint row = r0 + 8 * hh;
        if (row >= T) continue;
        const float sk = float(sink[row * 24 + h]) * M_LOG2E_F;
        const float M = max(m[hh], sk), a = exp2(m[hh] - M), den = l[hh] * a + exp2(sk - M);
        #pragma clang loop unroll(full)
        for (short nf = 0; nf < 8; nf++)
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) {
                const ulong oi = (ulong)row * 24 * HD + h * HD + 16 * nf + sc.x + c;
                const float o = float(bfloat(O[nf][hh * 4 + c] * a / den));
                out[oi] = bfloat(o * (1.0f / (1.0f + exp(-float(gate[oi])))));
            }
    }
}
#endif
