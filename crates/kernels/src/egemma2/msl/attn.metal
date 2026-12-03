// Bidirectional (optionally sliding-window) flash attention for prefill on the tensor units. GQA, head_dim HD (256 / 512), scale 1.
// q: head-major [NH][CAP][HD]; k, v: [NKV][CAP][HD] (rows >= T finite, never NaN); out: token-major [T, NH*HD].
// One threadgroup = (BQ query rows, 1 q head):
//   S = Q K^T (matmul2d BQ x BKV x HD) -> masked fp32 tile in threadgroup memory
//   online softmax per row in log2 space, P as bf16 (as mlx's steel attention does), O = O*corr + P V (fp32 cooperative-tensor accumulator).
// Keys per query tile: all of [0, T) (full attention) or [q0 - WIN, q0 + BQ + WIN) (sliding window |i - j| <= WIN).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define NGT (NH / NKV)

kernel void attn_flash_bidir(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                             device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                             constant uint& win [[buffer(6)]], constant float& scale [[buffer(7)]], device const uint2* seg [[buffer(8)]],
                             uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q0 = tgid.x * BQ, h = tgid.y, kvh = h / NGT;
    constexpr uint SSTR = BKV + 1;
    threadgroup float sS[BQ * SSTR];
    threadgroup bfloat sP[BQ * BKV];
    threadgroup float st_m[BQ], st_l[BQ], st_c[BQ];
    threadgroup uint any_corr;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(const_cast<device bfloat*>(q) + (ulong)h * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(const_cast<device bfloat*>(kc) + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(const_cast<device bfloat*>(vc) + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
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

    // keys of this query tile: the segments its rows belong to (rows [q0, q0+BQ) are contiguous), narrowed by the window
    const uint qlast = min(q0 + BQ, T) - 1;
    uint kv_lo = seg[q0].x, kv_hi = seg[qlast].y;
    if (win > 0) { kv_lo = max(kv_lo, q0 > win ? q0 - win : 0u); kv_hi = min(kv_hi, q0 + BQ + win); }
    kv_lo = kv_lo / BKV * BKV;
    for (uint kv0 = kv_lo; kv0 < kv_hi; kv0 += BKV) {
        auto mK = tK.slice<HD, BKV>(0, kv0);
        if (tid == 0) any_corr = 0;
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opS.run(mQ, mK, cS);
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);        // (key col, query row)
            const uint col = idx[0], row = idx[1];
            const uint key = kv0 + col, qpos = q0 + row;
            bool ok = qpos < T;
            if (ok) { const uint2 sg2 = seg[qpos]; ok = key >= sg2.x && key < sg2.y; }
            if (win > 0) ok = ok && (key + win >= qpos) && (key <= qpos + win);
            sS[row * SSTR + col] = ok ? cS[i] * scale : -INFINITY;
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
            const float corr = (mn == -INFINITY) ? 1.0f : fast::exp2(mx - mn);
            float ls = 0;
            for (uint c = c0; c < c0 + CPT; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : fast::exp2(sS[r * SSTR + c] - mn);
                const bfloat pb = bfloat(p);        // the P.V matmul takes bf16 P; the sum stays fp32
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
        const uint row = idx[1];
        if (q0 + row >= T) continue;
        out[(ulong)(q0 + row) * (NH * HD) + h * HD + idx[0]] = bfloat(cO[i] / st_l[row]);
    }
}
