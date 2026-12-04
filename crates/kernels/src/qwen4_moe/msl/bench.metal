#include <metal_stdlib>
using namespace metal;
#ifndef CH
#define CH 8
#endif
#ifndef ROWW
#define ROWW 1024
#endif
#ifndef UNROLL
#define UNROLL 8
#endif
// UNROLL x 16B loads per thread, strided by the grid so a simdgroup reads contiguous 512B per load.
kernel void bench_read(device const uint4* buf [[buffer(0)]], device uint* out [[buffer(1)]],
                       constant uint& n16 [[buffer(2)]], uint i [[thread_position_in_grid]], uint ng [[threads_per_grid]]) {
    uint4 acc = 0;
    #pragma unroll
    for (uint j = 0; j < UNROLL; j++) acc ^= buf[i + j * ng];
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
}

#ifdef GEMM_MPP
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// C[M,N] = A[M,K] * B[N,K]^T, bf16 in, fp32 accumulate, bf16 out. One threadgroup (SG simdgroups) per BMxBN tile.
kernel void gemm_mpp(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]],
                     constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                     uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, tgid.y * BM);
    auto mB = tB.slice(0, tgid.x * BN);
    auto mC = tC.slice(tgid.x * BN, tgid.y * BM);
    op.run(mA, mB, mC);
}
#endif

// Pattern B: each thread streams a private contiguous chunk of CH uint4 (like a matvec row), simdgroup lanes on adjacent rows.
kernel void bench_read_rows(device const uint4* buf [[buffer(0)]], device uint* out [[buffer(1)]],
                            constant uint& n16 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const uint4* p = buf + (ulong)i * CH;
    for (uint j = 0; j < CH; j += 4) { a0 ^= p[j]; a1 ^= p[j + 1]; a2 ^= p[j + 2]; a3 ^= p[j + 3]; }
    uint4 acc = a0 ^ a1 ^ a2 ^ a3;
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
}

// Pattern C: one simdgroup per row segment: 32 lanes read consecutive 4-byte words, UNROLL words per lane per step.
kernel void bench_read_u32(device const uint* buf [[buffer(0)]], device uint* out [[buffer(1)]],
                           constant uint& n16 [[buffer(2)]], uint sgid [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) {
    // each simdgroup streams ROWW words
    ulong base = ((ulong)tg * 8 + sgid) * ROWW;
    uint acc = 0;
    for (uint j = lane; j < ROWW; j += 32 * 4) {
        acc ^= buf[base + j]; acc ^= buf[base + j + 32]; acc ^= buf[base + j + 64]; acc ^= buf[base + j + 96];
    }
    acc = simd_sum(acc);
    if (acc == 0x12345678u) out[0] = 1;
}

kernel void bench_noop(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0xFFFFFFFFu) out[0] = 1; }
// dependent chain: each dispatch reads what the previous one wrote
kernel void bench_chain(device uint* buf [[buffer(0)]], uint i [[thread_position_in_grid]]) { buf[i] = buf[i] + 1; }

#ifdef GEMM_I8
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// C[M,N] (int32) = A[M,K] (int8) * B[N,K]^T (int8), one threadgroup per BMxBN tile, full K in one run.
kernel void gemm_i8(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device int32_t* C [[buffer(2)]],
                    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]],
                    uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, tgid.y * BM);
    auto mB = tB.slice(0, tgid.x * BN);
    auto mC = tC.slice(tgid.x * BN, tgid.y * BM);
    op.run(mA, mB, mC);
}
#endif

#ifdef COOP_LAYOUT
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
kernel void coop_layout(device ushort* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t sA[BM * 64]; threadgroup int8_t sB[BN * 64];
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(64, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(64, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice<64, BM>(0, 0); auto mB = tB.slice<64, BN>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    out[tid * 130] = c.get_capacity();
    for (uint i = 0; i < c.get_capacity(); i++) {
        if (c.is_valid_element(i)) { auto ix = c.get_multidimensional_index(i); out[tid * 130 + 1 + i * 2] = ix[0]; out[tid * 130 + 2 + i * 2] = ix[1]; }
        else { out[tid * 130 + 1 + i * 2] = 0xFFFF; out[tid * 130 + 2 + i * 2] = 0xFFFF; }
    }
}
#endif

#ifdef COOP_IN_LAYOUT
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// Layout of the LEFT ([K x M]) and RIGHT ([K x N], transposed-B style) input cooperative tensors of a bf16 MxNxK matmul2d with 1 simdgroup.
kernel void coop_in_layout(device ushort* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat sA[MM * KK]; threadgroup bfloat sB[NN * KK];
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(KK, MM));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(KK, NN));
    constexpr auto desc = matmul2d_descriptor(MM, NN, KK, false, BT, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto mA = tA.slice<KK, MM>(0, 0); auto mB = tB.slice<KK, NN>(0, 0);
    auto cl = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cr = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cd = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    device ushort* o = out + tid * 400;
    o[0] = cl.get_capacity(); o[1] = cr.get_capacity(); o[2] = cd.get_capacity();
    for (uint i = 0; i < cl.get_capacity() && i < 64; i++) { auto ix = cl.get_multidimensional_index((uint16_t)i); o[4 + i * 2] = ix[0]; o[5 + i * 2] = ix[1]; }
    for (uint i = 0; i < cr.get_capacity() && i < 64; i++) { auto ix = cr.get_multidimensional_index((uint16_t)i); o[140 + i * 2] = ix[0]; o[141 + i * 2] = ix[1]; }
    for (uint i = 0; i < cd.get_capacity() && i < 64; i++) { auto ix = cd.get_multidimensional_index((uint16_t)i); o[280 + i * 2] = ix[0]; o[281 + i * 2] = ix[1]; }
}
#endif

#ifdef COOP_I8_LAYOUT
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// int8 x int8 -> int32: element layouts of the left ([K x M]) / right ([K x N], transposed-B) input and destination cooperative tensors.
kernel void coop_i8_layout(device ushort* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t sA[MM * KK]; threadgroup int8_t sB[NN * KK];
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sA, dextents<int32_t, 2>(KK, MM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(KK, NN));
    constexpr auto desc = matmul2d_descriptor(MM, NN, KK, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto cl = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto cr = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using lt = metal::remove_addrspace_t<decltype(cl)>; using rt = metal::remove_addrspace_t<decltype(cr)>;
    auto cd = op.get_destination_cooperative_tensor<lt, rt, int32_t>();
    device ushort* o = out + tid * 400;
    o[0] = cl.get_capacity(); o[1] = cr.get_capacity(); o[2] = cd.get_capacity();
    for (uint i = 0; i < cl.get_capacity() && i < 64; i++) { auto ix = cl.get_multidimensional_index((uint16_t)i); o[4 + i * 2] = ix[0]; o[5 + i * 2] = ix[1]; }
    for (uint i = 0; i < cr.get_capacity() && i < 64; i++) { auto ix = cr.get_multidimensional_index((uint16_t)i); o[140 + i * 2] = ix[0]; o[141 + i * 2] = ix[1]; }
    for (uint i = 0; i < cd.get_capacity() && i < 64; i++) { auto ix = cd.get_multidimensional_index((uint16_t)i); o[280 + i * 2] = ix[0]; o[281 + i * 2] = ix[1]; }
}
#endif
