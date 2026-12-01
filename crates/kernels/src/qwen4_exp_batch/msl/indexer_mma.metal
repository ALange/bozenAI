// Tensor-op indexer scores for prefill: scores[row][b] = sum_h relu(q[row,h] . pooled[b]) / sqrt(128), b < (pos0+row+1)/4.
// One simdgroup per 32 query rows x 64 key blocks; four K=128 ops (one per indexer head) feed a relu-sum in registers.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define IHD 128
#define IQH 4
#define BLK 4
#define TM 32
#define TN 64

kernel void idx_scores_pf_mma(device bfloat* q [[buffer(0)]], device bfloat* pooled [[buffer(1)]], device float* scores [[buffer(2)]],
                              constant uint& pos0 [[buffer(3)]], constant uint& SS [[buffer(4)]], constant uint& T [[buffer(5)]], constant uint& nbmax [[buffer(6)]],
                              uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r0 = tg.y * TM, b0 = tg.x * TN;
    const uint rlast = min(T, r0 + TM) - 1;
    if (b0 >= (pos0 + rlast + 1) / BLK) return;                       // tile entirely beyond every row's visible blocks
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(q, dextents<int32_t, 2>(IQH * IHD, T));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(pooled, dextents<int32_t, 2>(IHD, nbmax));
    constexpr auto desc = matmul2d_descriptor(TM, TN, IHD, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mK = tk.slice<IHD, TN>(0, b0);
    auto mQ0 = tq.slice<IHD, TM>(0, r0);
    auto cH = op.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK), float>();
    auto cS = op.get_destination_cooperative_tensor<decltype(mQ0), decltype(mK), float>();
    constexpr uint CAP = TM * TN / 32;
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; i++) cS[i] = 0.0f;
#pragma clang loop unroll(full)
    for (uint h = 0; h < IQH; h++) {
        auto mQ = tq.slice<IHD, TM>(h * IHD, r0);
        op.run(mQ, mK, cH);
#pragma clang loop unroll(full)
        for (uint i = 0; i < CAP; i++) cS[i] += max(cH[i], 0.0f);
    }
    const float sc = 1.0f / sqrt(float(IHD));
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; i++) {
        if (!cS.is_valid_element(i)) continue;
        auto idx = cS.get_multidimensional_index(i);
        const uint b = b0 + idx[0], row = r0 + idx[1];
        if (row < T && b < (pos0 + row + 1) / BLK) scores[(ulong)row * SS + b] = cS[i] * sc;
    }
}
