// (qwen35-owned copy of qwen4_exp's dense_a8f) Dense quantized-linear prefill GEMM with int8 activations, operands built directly in registers (no threadgroup memory, no barriers).
// Y[M,N] (bf16) = X[M,K] (int8 + per-(row, 64-group) scale / code sum) * dequant(W[N,K])^T.  BITS in {6, 8}, GS in {64, 128}.
// One simdgroup computes RB x 32 rows by 16 columns with 32x16x32 int8 tensor ops (two per 64-wide K group). See moe_a8f.metal for the layout
// derivation: lane = thread_index_in_simdgroup, kl = (lane&1) + 2*((lane>>3)&1) selects this lane's 16 contiguous codes of the group (the K index is
// permuted identically for both operands), r0 = ((lane>>1)&1) + 2*((lane>>2)&1) + 4*((lane>>4)&1).
//   left  element 16q + 8c + 4h + j = (code 4(2u+c)+j of this lane's segment, row r0 + 16q + 8h)      [per K=32 half u]
//   right element 8c + 4h + j       = (same code index,                        column r0 + 8h)
//   dest  element 4s + j            = (column 4*kl + j, row r0 + 8s)
// 8-bit weights are made signed with ^0x80 (code - 128); the +128 offset is applied exactly in fp32 in the correction: Sw*(acc + 128*Ra) + Bw*Ra.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define UNROLL _Pragma("clang loop unroll(full)")

inline uint pack4(uint v) { return (v & 63u) | (((v >> 6) & 63u) << 8) | (((v >> 12) & 63u) << 16) | (((v >> 18) & 63u) << 24); }
inline uint chunk24(uint x, uint y, uint z, uint ch) {
    return ch == 0 ? (x & 0xFFFFFFu) : ch == 1 ? (((x >> 24) | (y << 8)) & 0xFFFFFFu) : ch == 2 ? (((y >> 16) | (z << 16)) & 0xFFFFFFu) : ((z >> 8) & 0xFFFFFFu);
}
inline uint3 ld3(device const uint* p, uint sh) {
    if (sh == 0) return uint3(p[0], p[1], p[2]);
    const uint a = p[0], b = p[1], c = p[2], d = p[3], r = 32 - sh;
    return uint3((a >> sh) | (b << r), (b >> sh) | (c << r), (c >> sh) | (d << r));
}
inline uint4 ld4(device const uint* p, uint sh) {
    if (sh == 0) return uint4(p[0], p[1], p[2], p[3]);
    const uint a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], r = 32 - sh;
    return uint4((a >> sh) | (b << r), (b >> sh) | (c << r), (c >> sh) | (d << r), (d >> sh) | (e << r));
}

kernel void dense_a8f(device const int8_t* Qa [[buffer(0)]], device const float2* SR [[buffer(1)]],
                      device const uint* W [[buffer(2)]], device const bfloat* TM [[buffer(3)]], device bfloat* Y [[buffer(4)]],
                      constant uint& M [[buffer(5)]], constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& wsh [[buffer(8)]],
                      uint2 tgid [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint nb = tgid.x * 64 + sgi * 16;                    // first output column of this simdgroup
    const uint mb = tgid.y * (32 * RB);                        // first row of this threadgroup tile
    if (mb >= M) return;
    const uint kl = (lane & 1) + 2 * ((lane >> 3) & 1);
    const uint r0 = ((lane >> 1) & 1) + 2 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);

    constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto qa_ct = op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto kb_ct = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto cD = op.get_destination_cooperative_tensor<qa_t, kb_t, int32_t>();

    const uint g_total = K / 64;
    constexpr uint WPG = BITS * 2;                              // 32-bit words per 64-code group of a row (12 for 6-bit, 16 for 8-bit)
    const ulong wpr = (ulong)g_total * WPG;
    device const int8_t* arow[RB][4]; device const float2* srow[RB][4];
    UNROLL for (uint rb = 0; rb < RB; rb++) {
        UNROLL for (uint s = 0; s < 4; s++) {
            const uint row = min(mb + 32 * rb + r0 + 8 * s, M - 1);
            arow[rb][s] = Qa + (ulong)row * K + 16 * kl; srow[rb][s] = SR + (ulong)row * g_total;
        }
    }
    device const uint* wr[2];
    UNROLL for (uint h = 0; h < 2; h++) wr[h] = W + (ulong)(nb + r0 + 8 * h) * wpr;
    device const bfloat* tm = TM + (ulong)(nb + 4 * kl) * 2;
    float acc[RB][16];
    UNROLL for (uint rb = 0; rb < RB; rb++) { UNROLL for (uint i = 0; i < 16; i++) acc[rb][i] = 0.0f; }

    for (uint g = 0; g < g_total; g++) {
        // weights: this lane's 16 codes of columns r0 and r0 + 8, as four 4-code int8 words per column (chunk index 2u + c)
        uint wq[2][4];
        UNROLL for (uint h = 0; h < 2; h++) {
#if BITS == 6
            const uint3 v = ld3(wr[h] + 12 * g + 3 * kl, wsh);
            UNROLL for (uint ch = 0; ch < 4; ch++) wq[h][ch] = pack4(chunk24(v.x, v.y, v.z, ch));
#elif BITS == 4
            device const uint* pw = wr[h] + 8 * g + 2 * kl;
            const uint a0 = wsh == 0 ? pw[0] : ((pw[0] >> wsh) | (pw[1] << (32 - wsh))), a1 = wsh == 0 ? pw[1] : ((pw[1] >> wsh) | (pw[2] << (32 - wsh)));
            UNROLL for (uint ch = 0; ch < 4; ch++) { const uint hh = ((ch < 2 ? a0 : a1) >> (16 * (ch & 1))) & 0xFFFFu;
                wq[h][ch] = (hh & 15u) | (((hh >> 4) & 15u) << 8) | (((hh >> 8) & 15u) << 16) | (((hh >> 12) & 15u) << 24); }
#else
            const uint4 v = ld4(wr[h] + 16 * g + 4 * kl, wsh);
            wq[h][0] = v.x ^ 0x80808080u; wq[h][1] = v.y ^ 0x80808080u; wq[h][2] = v.z ^ 0x80808080u; wq[h][3] = v.w ^ 0x80808080u;
#endif
        }
        // per-group (scale, bias) of this lane's 4 destination columns
        const uint gw = (g * 64) / GS;
        float sw[4], bw[4];
        { const uint4 m4 = *(device const uint4*)(tm + (ulong)gw * N * 2);
          sw[0] = as_type<float>(m4.x << 16); bw[0] = as_type<float>(m4.x & 0xFFFF0000u); sw[1] = as_type<float>(m4.y << 16); bw[1] = as_type<float>(m4.y & 0xFFFF0000u);
          sw[2] = as_type<float>(m4.z << 16); bw[2] = as_type<float>(m4.z & 0xFFFF0000u); sw[3] = as_type<float>(m4.w << 16); bw[3] = as_type<float>(m4.w & 0xFFFF0000u); }
        UNROLL for (uint rb = 0; rb < RB; rb++) {
            UNROLL for (uint i = 0; i < 16; i++) cD[i] = 0;
            uint4 xa[4];
            UNROLL for (uint s = 0; s < 4; s++) xa[s] = *(device const uint4*)(arow[rb][s] + g * 64);
            UNROLL for (uint u = 0; u < 2; u++) {
                UNROLL for (uint s = 0; s < 4; s++) {
                    UNROLL for (uint c = 0; c < 2; c++) {
                        const uint x = u == 0 ? (c == 0 ? xa[s].x : xa[s].y) : (c == 0 ? xa[s].z : xa[s].w);
                        const uint base = 16 * (s >> 1) + 8 * c + 4 * (s & 1);
                        UNROLL for (uint j = 0; j < 4; j++) qa_ct[base + j] = int8_t((x >> (8 * j)) & 255u);
                    }
                }
                UNROLL for (uint h = 0; h < 2; h++) {
                    UNROLL for (uint c = 0; c < 2; c++) {
                        const uint x = wq[h][2 * u + c];
                        UNROLL for (uint j = 0; j < 4; j++) kb_ct[8 * c + 4 * h + j] = int8_t((x >> (8 * j)) & 255u);
                    }
                }
                op.run(qa_ct, kb_ct, cD);
            }
            UNROLL for (uint s = 0; s < 4; s++) {
                const float2 sr = srow[rb][s][g];
#if BITS == 8
                const float off = 128.0f * sr.y;
#else
                const float off = 0.0f;
#endif
                UNROLL for (uint j = 0; j < 4; j++) acc[rb][4 * s + j] += sr.x * (sw[j] * (float(cD[4 * s + j]) + off) + bw[j] * sr.y);
            }
        }
    }
    UNROLL for (uint rb = 0; rb < RB; rb++) {
        UNROLL for (uint s = 0; s < 4; s++) {
            const uint row = mb + 32 * rb + r0 + 8 * s;
            if (row >= M) continue;
            uint2 pk;
            pk.x = uint(as_type<ushort>(bfloat(acc[rb][4 * s + 0]))) | (uint(as_type<ushort>(bfloat(acc[rb][4 * s + 1]))) << 16);
            pk.y = uint(as_type<ushort>(bfloat(acc[rb][4 * s + 2]))) | (uint(as_type<ushort>(bfloat(acc[rb][4 * s + 3]))) << 16);
            *(device uint2*)(Y + (ulong)row * N + nb + 4 * kl) = pk;
        }
    }
}

// one-time: per-group (scale, bias) [N][G] x2 -> interleaved transposed [G][N][2] bf16
kernel void dense_meta_t(device const bfloat* Sc [[buffer(0)]], device const bfloat* Bi [[buffer(1)]], device bfloat* T [[buffer(2)]],
                         constant uint& N [[buffer(3)]], constant uint& G [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint n = i % N, g = i / N;
    const ulong src = (ulong)n * G + g;
    T[2 * (ulong)i] = Sc[src]; T[2 * (ulong)i + 1] = Bi[src];
}

// ---- activation quantization (copied from qwen4_exp moe_a8.metal) ----
// x[M,K] bf16 -> int8 codes with one scale per (row, 64-group) = amax/127, plus the group's code sum, as float2 (scale, sum).
// One threadgroup per row, K/8 threads: 8 lanes per 64-group (8 elements per lane). Scale per (row, group).
kernel void act_quant(device const bfloat* X [[buffer(0)]], device int8_t* Q [[buffer(1)]], device float* Sa [[buffer(2)]], device float* Ra [[buffer(3)]],
                      constant uint& K [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    // qwen35: K may exceed 8192 (MLP down: 17408), so the threadgroup loops over the row in 8*nt element steps
    // (nt % 8 == 0: every 8 consecutive lanes still cover one whole 64-group)
    for (uint base = tid * 8; base < K; base += nt * 8) {
        float v[8];
        float amax = 0.0f;
        uint4 raw = *(device const uint4*)(X + (ulong)row * K + base);
        thread const bfloat* b = (thread const bfloat*)&raw;
        for (uint i = 0; i < 8; i++) { v[i] = float(b[i]); amax = max(amax, fabs(v[i])); }
        amax = max(amax, simd_shuffle_xor(amax, 1)); amax = max(amax, simd_shuffle_xor(amax, 2)); amax = max(amax, simd_shuffle_xor(amax, 4));
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / scale;
        int s = 0;
        uint2 packed;
        thread char* o = (thread char*)&packed;
        for (uint i = 0; i < 8; i++) { int q = int(clamp(rint(v[i] * inv), -127.0f, 127.0f)); o[i] = (char)q; s += q; }
        *(device uint2*)(Q + (ulong)row * K + base) = packed;
        s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
        if ((tid & 7) == 0) { device float2* sr = (device float2*)Sa; sr[(ulong)row * (K / 64) + base / 64] = float2(scale, float(s)); }
    }
}
