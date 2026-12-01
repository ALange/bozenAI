// Causal flash attention for prefill on the tensor units (GQA 24:2, head_dim 256).
// q: head-major [NQ][T][HD]; K/V cache [NKV][CAP][HD]; out [T, NQ*HD]. One threadgroup = (64 query tokens, 1 q head).
//   S = Q K^T  (matmul2d, 64x64x256)  -> scaled+masked fp32 tile in threadgroup memory
//   online softmax per row (stats in threadgroup memory), P written as bf16
//   O  = O*corr + P V  (matmul2d, 64x256x64, fp32 accumulator kept in a cooperative tensor)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define HD 256
#define NQ 24
#define NKV 2
#define BQ 64
#define BKV 64

kernel void attn_flash(device bfloat* q [[buffer(0)]], device bfloat* kc [[buffer(1)]], device bfloat* vc [[buffer(2)]],
                       device bfloat* out [[buffer(3)]], constant uint& T [[buffer(4)]], constant uint& CAP [[buffer(5)]],
                       constant uint& pos0 [[buffer(6)]], constant float& scale [[buffer(7)]],
                       uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q0 = tgid.x * BQ, h = tgid.y, kvh = h / (NQ / NKV);
    threadgroup float sS[BQ * BKV];
    threadgroup bfloat sP[BQ * BKV];
    threadgroup float st_m[BQ], st_l[BQ], st_c[BQ];

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(q + (ulong)h * T * HD, dextents<int32_t, 2>(HD, T));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(kc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(vc + (ulong)kvh * CAP * HD, dextents<int32_t, 2>(HD, CAP));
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

    const uint len = pos0 + T;
    const uint kv_hi = min(pos0 + q0 + BQ, len);               // keys needed by the last query of this tile (exclusive)
    for (uint kv0 = 0; kv0 < kv_hi; kv0 += BKV) {
        auto mK = tK.slice<HD, BKV>(0, kv0);
        auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opS.run(mQ, mK, cS);
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto idx = cS.get_multidimensional_index(i);        // (key col, query row)
            const uint col = idx[0], row = idx[1];
            const uint key = kv0 + col, qpos = pos0 + q0 + row;
            sS[row * BKV + col] = (key <= qpos && key < len && q0 + row < T) ? cS[i] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BQ) {
            const uint r = tid;
            float mx = st_m[r];
            float tmax = -INFINITY;
            for (uint c = 0; c < BKV; c++) tmax = max(tmax, sS[r * BKV + c]);
            const float mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : exp(mx - mn);
            float l = st_l[r] * corr;
            for (uint c = 0; c < BKV; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : exp(sS[r * BKV + c] - mn);
                const bfloat pb = bfloat(p);
                sP[r * BKV + c] = pb;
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
        out[(ulong)(q0 + row) * (NQ * HD) + h * HD + idx[0]] = bfloat(cO[i] / st_l[row]);
    }
}
