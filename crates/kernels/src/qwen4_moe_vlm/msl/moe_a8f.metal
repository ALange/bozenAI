// A8 routed-expert GEMM with operands built directly in registers (no threadgroup memory, no barriers).
// One simdgroup computes a 32-row x 16-column output tile (both gate and up in MODE 0) with 32x16x64 int8 tensor ops, one K group (64) per op:
//   left operand  (activation int8 rows, gathered through the sorted tile list) loaded straight from device,
//   right operand (6-bit weight codes of 16 columns) decoded from the packed words into int8 cooperative-tensor elements,
//   correction acc_f += Sa * (Sw * acc_i + Bw * Ra) in fp32 registers (Sa/Ra: per-row-group activation scale / code sum).
// Operand element layout (probed with bench-layout-i8, lane = thread_index_in_simdgroup):
//   k0 = 4*(lane&1) + 8*((lane>>3)&1),  r0 = ((lane>>1)&1) + 2*((lane>>2)&1) + 4*((lane>>4)&1)
//   (one K=32 op per half-group; cooperative-tensor operands require K = 16 or 32)
//   left [K=32 x M=32]  : element 16q + 8c + 4h + j  =  (k = k0 + 16c + j, m = r0 + 16q + 8h)
//   right[K=32 x N=16]  : element 8c + 4h + j        =  (k = k0 + 16c + j, n = r0 + 8h)
//   dest [N=16 x M=32]  : element 4s + j             =  (n = k0 + j,       m = r0 + 8s)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define UNROLL _Pragma("clang loop unroll(full)")
#ifndef WB
#define WB 6   // weight code width: 6 or 4 bits (4-bit experts keep the same per-group scale/bias layout)
#endif

inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }
// three consecutive (funnel-shifted when the tensor is not 4-byte aligned) words with at most four loads
inline uint3 ld3(device const uint* p, uint sh) {
    if (sh == 0) return uint3(p[0], p[1], p[2]);
    const uint a = p[0], b = p[1], c = p[2], d = p[3], r = 32 - sh;
    return uint3((a >> sh) | (b << r), (b >> sh) | (c << r), (c >> sh) | (d << r));
}

// 4 six-bit codes (24 bits) -> 4 int8 packed in a uint
inline uint pack4(uint v) { return (v & 63u) | (((v >> 6) & 63u) << 8) | (((v >> 12) & 63u) << 16) | (((v >> 18) & 63u) << 24); }
// the four 24-bit chunks of a 96-bit (16-code) segment held in three words
inline uint chunk24(uint x, uint y, uint z, uint ch) {
    return ch == 0 ? (x & 0xFFFFFFu) : ch == 1 ? (((x >> 24) | (y << 8)) & 0xFFFFFFu) : ch == 2 ? (((y >> 16) | (z << 16)) & 0xFFFFFFu) : ((z >> 8) & 0xFFFFFFu);
}

inline uint3 ld2(device const uint* p, uint sh) {
    if (sh == 0) return uint3(p[0], p[1], 0u);
    const uint a = p[0], b = p[1], c = p[2], r = 32 - sh;
    return uint3((a >> sh) | (b << r), (b >> sh) | (c << r), 0u);
}
// 4 consecutive codes of this lane's 16-code segment -> 4 int8 packed in a uint
inline uint wchunk(uint3 v, uint ch) {
#if WB == 6
    return pack4(chunk24(v.x, v.y, v.z, ch));
#else
    const uint h = ((ch < 2 ? v.x : v.y) >> (16 * (ch & 1))) & 0xFFFFu;
    return (h & 15u) | (((h >> 4) & 15u) << 8) | (((h >> 8) & 15u) << 16) | (((h >> 12) & 15u) << 24);
#endif
}

kernel void moe_gemm_a8f(device const int8_t* Qa [[buffer(0)]], device const float2* SR [[buffer(1)]], device const float* Ra_unused [[buffer(2)]],
                         device const uint* W [[buffer(3)]], device const bfloat* TM [[buffer(4)]], device const bfloat* Bi_unused [[buffer(5)]],
                         device const uint* W2 [[buffer(6)]], device const bfloat* TM2 [[buffer(7)]], device const bfloat* Bi2_unused [[buffer(8)]],
                         device bfloat* OUT [[buffer(9)]],
                         device const uint* sorted_pair [[buffer(10)]], device const uint4* tiles [[buffer(11)]], device const uint* ntiles [[buffer(12)]],
                         constant uint& N [[buffer(13)]], constant uint& K [[buffer(14)]], constant uint& wsh [[buffer(15)]], constant uint& wsh2 [[buffer(16)]],
                         uint2 tgid [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint tile = tgid.y;
    if (tile >= ntiles[0]) return;
    const uint4 ti = tiles[tile];
    const uint e = ti.x, start = ti.y, nr = ti.z;
    const uint nb = tgid.x * 64 + sgi * 16;                    // first output column of this simdgroup
    constexpr uint NM = MODE == 0 ? 2 : 1;

    const uint kl = (lane & 1) + 2 * ((lane >> 3) & 1);          // which 16-code segment of the group this lane holds (K permuted identically for both operands)
    const uint k0 = 4 * kl;                                        // dest column offset (layout)
    const uint r0 = ((lane >> 1) & 1) + 2 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);

    constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto qa_ct = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto kb_ct = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto cGi = op.get_destination_cooperative_tensor<qa_t, kb_t, int32_t>();
#if MODE == 0
    auto cUi = op.get_destination_cooperative_tensor<qa_t, kb_t, int32_t>();
#endif

    const uint g_total = K / 64;
    const ulong wpr = (ulong)K * WB / 32, gpr = g_total;
    // this lane's 4 activation rows (tile rows m = r0 + 8s) and the pointers into the quantized activations
    device const int8_t* arow[RB][4]; device const float2* srow[RB][4];
    UNROLL for (uint rb = 0; rb < RB; rb++) {
    UNROLL for (uint s = 0; s < 4; s++) {
        const uint m = min(32 * rb + r0 + 8 * s, nr - 1);       // rows past the tile are computed on a valid row and not stored
#if MODE == 0
        const ulong row = sorted_pair[start + m] / TOPK;
#else
        const ulong row = start + m;
#endif
        arow[rb][s] = Qa + row * K + 16 * kl; srow[rb][s] = SR + row * g_total;
    }
    }
    // weight row pointers: right-operand columns n = nb + r0 + 8h (h = 0,1); scale columns for the correction: nb + k0 + j
    device const uint* wr[NM][2];
    UNROLL for (uint h = 0; h < 2; h++) {
        wr[0][h] = W + (ulong)e * N * wpr + (ulong)(nb + r0 + 8 * h) * wpr;
#if MODE == 0
        wr[1][h] = W2 + (ulong)e * N * wpr + (ulong)(nb + r0 + 8 * h) * wpr;
#endif
    }
    // transposed per-group (scale, bias) pairs [E][G][N][2]: this lane's 4 columns of one group are one 16-byte load
    device const bfloat* tm0 = TM + (((ulong)e * g_total * N) + nb + k0) * 2;
#if MODE == 0
    device const bfloat* tm1 = TM2 + (((ulong)e * g_total * N) + nb + k0) * 2;
#endif
    float accG[RB][16], accU[RB][16];
    UNROLL for (uint rb = 0; rb < RB; rb++) { UNROLL for (uint i = 0; i < 16; i++) { accG[rb][i] = 0.0f; accU[rb][i] = 0.0f; } }

#ifdef ABL_QACONST
    UNROLL for (uint i = 0; i < 32; i++) qa_ct[i] = int8_t(lane + i);
#endif
    for (uint g = 0; g < g_total; g++) {
        // this lane's 16 contiguous weight codes of the group per column (shared by all row blocks)
        uint3 wg[NM][2];
        UNROLL for (uint h = 0; h < 2; h++) {
#if WB == 6
            device const uint* pw = wr[0][h] + 12 * g + 3 * kl;
            wg[0][h] = ld3(pw, wsh);
#else
            device const uint* pw = wr[0][h] + 8 * g + 2 * kl;
            wg[0][h] = ld2(pw, wsh);
#endif
#if MODE == 0
#if WB == 6
            device const uint* pw2 = wr[1][h] + 12 * g + 3 * kl;
            wg[1][h] = ld3(pw2, wsh2);
#else
            device const uint* pw2 = wr[1][h] + 8 * g + 2 * kl;
            wg[1][h] = ld2(pw2, wsh2);
#endif
#endif
        }
        // per-group (scale, bias) of this lane's 4 destination columns
        float swg[4], bwg[4];
        { const uint4 m4 = *(device const uint4*)(tm0 + (ulong)g * N * 2);
          swg[0] = as_type<float>(m4.x << 16); bwg[0] = as_type<float>(m4.x & 0xFFFF0000u); swg[1] = as_type<float>(m4.y << 16); bwg[1] = as_type<float>(m4.y & 0xFFFF0000u);
          swg[2] = as_type<float>(m4.z << 16); bwg[2] = as_type<float>(m4.z & 0xFFFF0000u); swg[3] = as_type<float>(m4.w << 16); bwg[3] = as_type<float>(m4.w & 0xFFFF0000u); }
#if MODE == 0
        float swu[4], bwu[4];
        { const uint4 m4 = *(device const uint4*)(tm1 + (ulong)g * N * 2);
          swu[0] = as_type<float>(m4.x << 16); bwu[0] = as_type<float>(m4.x & 0xFFFF0000u); swu[1] = as_type<float>(m4.y << 16); bwu[1] = as_type<float>(m4.y & 0xFFFF0000u);
          swu[2] = as_type<float>(m4.z << 16); bwu[2] = as_type<float>(m4.z & 0xFFFF0000u); swu[3] = as_type<float>(m4.w << 16); bwu[3] = as_type<float>(m4.w & 0xFFFF0000u); }
#endif
        UNROLL for (uint rb = 0; rb < RB; rb++) {
            UNROLL for (uint i = 0; i < 16; i++) { cGi[i] = 0;
#if MODE == 0
                cUi[i] = 0;
#endif
            }
            uint4 xa[4];
#ifndef ABL_QACONST
            UNROLL for (uint s = 0; s < 4; s++) xa[s] = *(device const uint4*)(arow[rb][s] + g * 64);
#endif
            UNROLL for (uint u = 0; u < 2; u++) {           // two K=32 halves of the group (chunks 2u, 2u+1 of this lane's segment)
#ifndef ABL_QACONST
                UNROLL for (uint s = 0; s < 4; s++) {
                    UNROLL for (uint c = 0; c < 2; c++) {
                        const uint x = u == 0 ? (c == 0 ? xa[s].x : xa[s].y) : (c == 0 ? xa[s].z : xa[s].w);
                        const uint base = 16 * (s >> 1) + 8 * c + 4 * (s & 1);
                        UNROLL for (uint j = 0; j < 4; j++) qa_ct[base + j] = int8_t((x >> (8 * j)) & 255u);
                    }
                }
#endif
                UNROLL for (uint h = 0; h < 2; h++) {
                    UNROLL for (uint c = 0; c < 2; c++) {
#ifdef ABL_NODEC
                        const uint x = wg[0][h].x + (2 * u + c);
#else
                        const uint x = wchunk(wg[0][h], 2 * u + c);
#endif
                        UNROLL for (uint j = 0; j < 4; j++) kb_ct[8 * c + 4 * h + j] = int8_t((x >> (8 * j)) & 255u);
                    }
                }
#ifndef ABL_NOMMA
                op.run(qa_ct, kb_ct, cGi);
#endif
#if MODE == 0
                UNROLL for (uint h = 0; h < 2; h++) {
                    UNROLL for (uint c = 0; c < 2; c++) {
#ifdef ABL_NODEC
                        const uint x = wg[1][h].x + (2 * u + c);
#else
                        const uint x = wchunk(wg[1][h], 2 * u + c);
#endif
                        UNROLL for (uint j = 0; j < 4; j++) kb_ct[8 * c + 4 * h + j] = int8_t((x >> (8 * j)) & 255u);
                    }
                }
#ifndef ABL_NOMMA
                op.run(qa_ct, kb_ct, cUi);
#endif
#endif
            }
            // correction: element 4s + j = (column k0 + j, row r0 + 8s)
            UNROLL for (uint s = 0; s < 4; s++) {
                const float2 sr = srow[rb][s][g];
                const float sq = sr.x, ra = sr.y;
                UNROLL for (uint j = 0; j < 4; j++) {
#ifdef ABL_NOCORR
                    accG[rb][4 * s + j] += float(cGi[4 * s + j]);
#else
                    accG[rb][4 * s + j] += sq * (swg[j] * float(cGi[4 * s + j]) + bwg[j] * ra);
#endif
#if MODE == 0
#ifdef ABL_NOCORR
                    accU[rb][4 * s + j] += float(cUi[4 * s + j]);
#else
                    accU[rb][4 * s + j] += sq * (swu[j] * float(cUi[4 * s + j]) + bwu[j] * ra);
#endif
#endif
                }
            }
        }
    }
    // ---- epilogue: 4 consecutive columns per (row) -> one 8-byte store
    UNROLL for (uint rb = 0; rb < RB; rb++) {
    UNROLL for (uint s = 0; s < 4; s++) {
        const uint m = 32 * rb + r0 + 8 * s;
        if (m >= nr) continue;
        float o[4];
        UNROLL for (uint j = 0; j < 4; j++) {
#if MODE == 0
            const float gg = bfr(accG[rb][4 * s + j]), uu = bfr(accU[rb][4 * s + j]);
            o[j] = bfr(gg * bfr(sigm(gg))) * uu;
#else
            o[j] = accG[rb][4 * s + j];
#endif
        }
        const uint n = nb + k0;
        uint2 pk;
        pk.x = uint(as_type<ushort>(bfloat(o[0]))) | (uint(as_type<ushort>(bfloat(o[1]))) << 16);
        pk.y = uint(as_type<ushort>(bfloat(o[2]))) | (uint(as_type<ushort>(bfloat(o[3]))) << 16);
#if MODE == 0
        *(device uint2*)(OUT + (ulong)(start + m) * N + n) = pk;
#else
        *(device uint2*)(OUT + (ulong)sorted_pair[start + m] * N + n) = pk;
#endif
    }
    }
}

// one-time: expert-stacked per-group (scale, bias) [E][N][G] x2 -> interleaved, transposed [E][G][N][2] (bf16)
kernel void a8_meta_t(device const bfloat* Sc [[buffer(0)]], device const bfloat* Bi [[buffer(1)]], device bfloat* T [[buffer(2)]],
                      constant uint& N [[buffer(3)]], constant uint& G [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint n = i % N, g = (i / N) % G; const ulong e = i / (N * G);
    const ulong src = (e * N + n) * G + g;
    T[2 * (ulong)i] = Sc[src]; T[2 * (ulong)i + 1] = Bi[src];
}
