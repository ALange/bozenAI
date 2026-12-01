// Quantized matrix-vector(s): y[m,n] = sum_k x[m,k] * dequant(W[n,k]),  MLX affine layout.
// W: packed little-endian bitstream per row (BITS in {6,8}) at ANY byte alignment (wsh = residual shift in bits);
// scales/biases bf16 [N, K/GS].
// A threadgroup of NSG simdgroups handles RT output rows; K is split across the NSG simdgroups (split-K) and reduced
// through threadgroup memory. Each lane handles 16 consecutive k per step. BITS, GS, RT, NSG injected via #define.
#include <metal_stdlib>
using namespace metal;

#define LANE_K 16
#ifndef MT
#define MT 1
#endif
#ifndef BITS2
#define BITS2 BITS
#define GS2 GS
#endif
#ifndef GATHER
#define GATHER 0
#endif
#ifndef WSTRIDE
#define WSTRIDE 0
#endif
#ifndef MSG
#define MSG 1
#endif
// ALIGN16: 8-bit codes 16-byte aligned (weights copied to aligned buffers at load): one uint4 per 16 codes, vector x loads
#ifndef ALIGN16
#define ALIGN16 0
#endif
inline void ldx16(device const bfloat* p, thread float* xv) {
#if ALIGN16
    for (uint i = 0; i < 16; i += 4) { const float4 a = float4(*(device const bfloat4*)(p + i)); xv[i] = a.x; xv[i + 1] = a.y; xv[i + 2] = a.z; xv[i + 3] = a.w; }
#else
    for (uint i = 0; i < 16; i++) xv[i] = float(p[i]);
#endif
}

// Load logical 32-bit word j of a byte stream that starts `sh` bits (0/8/16/24) into the aligned word array `p`.
inline uint ldw(device const uint* p, uint j, uint sh) {
    return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh)));
}

inline void qmv_body(device const bfloat* xm, device const uint* w, device const bfloat* scales,
                     device const bfloat* biases, device bfloat* yrow, uint N, uint K, uint row0,
                     uint sgid, uint lane, uint wsh, threadgroup float* red)
{
    const uint wpr = K * BITS / 32;   // uint32 words per row
    const uint gpr = K / GS;          // groups per row
    float acc[RT];
    for (uint r = 0; r < RT; r++) acc[r] = 0;
#if BITS == 4 && WSTRIDE
    // 4-bit, word-strided: every lane takes one 8-value word per step (better lane occupancy for short rows, e.g. K = 640)
    for (uint wi = sgid * 32 + lane; wi < wpr; wi += NSG * 32) {
        const uint k0 = wi * 8;
        float xv[8]; float xsum = 0;
        { const float4 a = float4(*(device const bfloat4*)(xm + k0)), b = float4(*(device const bfloat4*)(xm + k0 + 4));
          xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w; }
        for (uint i = 0; i < 8; i++) xsum += xv[i];
        const uint g = k0 / GS;
        for (uint r = 0; r < RT; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            const uint v = ldw(w + (ulong)row * wpr + wi, 0, wsh);
            float dot = 0;
            for (uint i = 0; i < 8; i++) dot += xv[i] * float((v >> (4 * i)) & 15u);
            acc[r] += float(scales[(ulong)row * gpr + g]) * dot + float(biases[(ulong)row * gpr + g]) * xsum;
        }
    }
#else
    for (uint k0 = (sgid * 32 + lane) * LANE_K; k0 < K; k0 += NSG * 32 * LANE_K) {
        float xv[LANE_K];
        ldx16(xm + k0, xv);
        const uint wofs = k0 * BITS / 32;   // exact: 16 values -> BITS/2 words
        const uint g = k0 / GS;             // 16 values never cross a group when GS % 16 == 0
        for (uint r = 0; r < RT; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            device const uint* wr = w + (ulong)row * wpr + wofs;
            // MLX dequantizes to the activation dtype (bf16) and then accumulates the products in fp32.
            const float sc = float(scales[(ulong)row * gpr + g]), bi = float(biases[(ulong)row * gpr + g]);
            float dot = 0;
            if (BITS == 8) {
#if ALIGN16
                const uint4 v4 = *(device const uint4*)wr;
                const uint vv[4] = {v4.x, v4.y, v4.z, v4.w};
#endif
                for (uint j = 0; j < 4; j++) {
#if ALIGN16
                    const uint v = vv[j];
#else
                    uint v = ldw(wr, j, wsh);
#endif
                    for (uint b = 0; b < 4; b++) dot += xv[j * 4 + b] * float(bfloat(sc * float((v >> (8 * b)) & 0xFF) + bi));
                }
            } else { // BITS == 6 (16 values in 3 words) or 4 (2 words)
                uint ww[3] = {ldw(wr, 0, wsh), ldw(wr, 1, wsh), BITS == 6 ? ldw(wr, 2, wsh) : 0u};
                for (uint i = 0; i < LANE_K; i++) {
                    uint bit = i * BITS, wi = bit >> 5, sh = bit & 31;
                    uint v = ww[wi] >> sh;
                    if (sh > 32 - BITS) v |= ww[wi + 1] << (32 - sh);
                    dot += xv[i] * float(bfloat(sc * float(v & ((1u << BITS) - 1u)) + bi));
                }
            }
            acc[r] += dot;
        }
    }
#endif
    for (uint r = 0; r < RT; r++) acc[r] = simd_sum(acc[r]);
    if (NSG == 1) {
        if (lane == 0) for (uint r = 0; r < RT; r++) if (row0 + r < N) yrow[row0 + r] = bfloat(acc[r]);
    } else {
        if (lane == 0) for (uint r = 0; r < RT; r++) red[sgid * RT + r] = acc[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0 && lane < RT && row0 + lane < N) {
            float s = 0;
            for (uint g2 = 0; g2 < NSG; g2++) s += red[g2 * RT + lane];
            yrow[row0 + lane] = bfloat(s);
        }
    }
}

kernel void qmv(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    constant uint& wsh          [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[NSG * RT];
    qmv_body(x + (ulong)tg.y * K, w, scales, biases, y + (ulong)tg.y * N, N, K, tg.x * RT, sg, lane, wsh, red);
}

// Two matrices that share a shape and the same input row (GDN in_proj_b/in_proj_a, attention k_proj/v_proj): one dispatch.
kernel void qmv2(
    device const bfloat* x       [[buffer(0)]],
    device const uint*   w1      [[buffer(1)]], device const bfloat* scales1 [[buffer(2)]], device const bfloat* biases1 [[buffer(3)]],
    device const uint*   w2      [[buffer(4)]], device const bfloat* scales2 [[buffer(5)]], device const bfloat* biases2 [[buffer(6)]],
    device bfloat*       y1      [[buffer(7)]], device bfloat*       y2      [[buffer(8)]],
    constant uint& N             [[buffer(9)]],
    constant uint& K             [[buffer(10)]],
    constant uint& wsh1          [[buffer(11)]],
    constant uint& wsh2          [[buffer(12)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[NSG * RT];
    qmv_body(x + (ulong)tg.y * K, w1, scales1, biases1, y1 + (ulong)tg.y * N, N, K, tg.x * RT, sg, lane, wsh1, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qmv_body(x + (ulong)tg.y * K, w2, scales2, biases2, y2 + (ulong)tg.y * N, N, K, tg.x * RT, sg, lane, wsh2, red);
}

// Expert-gathered variant. W/scales/biases hold E stacked [N,K] matrices.
// Output row r (= tg.y) uses expert inds[r] and input row r / XDIV.
kernel void qmv_gather(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    device const int*    inds   [[buffer(7)]],
    constant uint& xdiv         [[buffer(8)]],
    constant uint& wsh          [[buffer(9)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[NSG * RT];
    const ulong e = (ulong)inds[tg.y];
    const ulong wpr = K * BITS / 32, gpr = K / GS;
#if MSG > 1
    // MSG independent simdgroups per threadgroup, each with its own RT output rows (NSG must be 1)
    qmv_body(x + (ulong)(tg.y / xdiv) * K, w + e * N * wpr, scales + e * N * gpr, biases + e * N * gpr,
             y + (ulong)tg.y * N, N, K, (tg.x * MSG + sg) * RT, 0, lane, wsh, red);
#else
    qmv_body(x + (ulong)(tg.y / xdiv) * K, w + e * N * wpr, scales + e * N * gpr, biases + e * N * gpr,
             y + (ulong)tg.y * N, N, K, tg.x * RT, sg, lane, wsh, red);
#endif
}

// ---- fused gate+up+SwiGLU matvec (decode / small t) ----
// y[row, n] = swiglu( x . dequant(Wg[n]) , x . dequant(Wu[n]) ).  One output column per threadgroup, K split over NSG simdgroups.
// GATHER: Wg/Wu are expert-stacked and row r uses expert inds[r], input row r / xdiv (else plain, input row = r).
// Defines: BITS/GS (gate), BITS2/GS2 (up), NSG, GATHER.
inline float bfr_(float x) { return float(bfloat(x)); }
// MLX's bf16 sigmoid: a fused unary kernel, whole expression in bf16 with a sign branch.
inline float sigm_(float x) {
    const float y = float(bfloat(1.0f / float(bfloat(1.0f + float(bfloat(precise::exp(fabs(x))))))));
    return x < 0.0f ? y : float(bfloat(1.0f - y));
}
// dot of 16 activation values with the dequantized (bf16) weights of one row
template <int B>
inline float dotq16(device const uint* wr, uint wsh, thread const float* xv, float sc, float bi) {
    float dot = 0;
    if (B == 8) {
        for (uint j = 0; j < 4; j++) { uint v = ldw(wr, j, wsh); for (uint b = 0; b < 4; b++) dot += xv[j * 4 + b] * float(bfloat(sc * float((v >> (8 * b)) & 0xFF) + bi)); }
    } else {
        uint ww[3] = {ldw(wr, 0, wsh), ldw(wr, 1, wsh), B == 6 ? ldw(wr, 2, wsh) : 0u};
        for (uint i = 0; i < 16; i++) { uint bit = i * B, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - B) v |= ww[wi + 1] << (32 - sh);
            dot += xv[i] * float(bfloat(sc * float(v & ((1u << B) - 1u)) + bi)); }
    }
    return dot;
}

#ifndef GRT
#define GRT 1
#endif
kernel void qmv_gate_up(device const bfloat* x [[buffer(0)]],
                        device const uint* wg [[buffer(1)]], device const bfloat* sg_ [[buffer(2)]], device const bfloat* bg [[buffer(3)]],
                        device const uint* wu [[buffer(4)]], device const bfloat* su [[buffer(5)]], device const bfloat* bu [[buffer(6)]],
                        device bfloat* y [[buffer(7)]], constant uint& N [[buffer(8)]], constant uint& K [[buffer(9)]],
                        device const int* inds [[buffer(10)]], constant uint& xdiv [[buffer(11)]],
                        constant uint& wshg [[buffer(12)]], constant uint& wshu [[buffer(13)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg.x * GRT, r = tg.y;
    const ulong wprg = (ulong)K * BITS / 32, gprg = K / GS, wpru = (ulong)K * BITS2 / 32, gpru = K / GS2;
    ulong ebg_w = 0, ebg_s = 0, ebu_w = 0, ebu_s = 0, xrow = r;
#if GATHER
    const ulong e = (ulong)inds[r];
    ebg_w = e * N * wprg; ebg_s = e * N * gprg; ebu_w = e * N * wpru; ebu_s = e * N * gpru; xrow = r / xdiv;
#endif
    device const bfloat* xm = x + xrow * K;
    float ag[GRT], au[GRT];
    for (uint c = 0; c < GRT; c++) { ag[c] = 0; au[c] = 0; }
#if WSTRIDE && BITS == 4 && BITS2 == 4 && GRT == 1
    for (uint wi = sg * 32 + lane; wi < wprg; wi += NSG * 32) {   // 4-bit, word-strided: one 8-value word per lane and step
        const uint k0 = wi * 8;
        float xv[8]; float xsum = 0;
        { const float4 a = float4(*(device const bfloat4*)(xm + k0)), b = float4(*(device const bfloat4*)(xm + k0 + 4));
          xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w; }
        for (uint i = 0; i < 8; i++) xsum += xv[i];
        const uint n = n0;
        const uint vg = ldw(wg + ebg_w + (ulong)n * wprg + wi, 0, wshg), vu = ldw(wu + ebu_w + (ulong)n * wpru + wi, 0, wshu);
        float dg = 0, du = 0;
        for (uint i = 0; i < 8; i++) { dg += xv[i] * float((vg >> (4 * i)) & 15u); du += xv[i] * float((vu >> (4 * i)) & 15u); }
        ag[0] += float(sg_[ebg_s + (ulong)n * gprg + k0 / GS]) * dg + float(bg[ebg_s + (ulong)n * gprg + k0 / GS]) * xsum;
        au[0] += float(su[ebu_s + (ulong)n * gpru + k0 / GS2]) * du + float(bu[ebu_s + (ulong)n * gpru + k0 / GS2]) * xsum;
    }
#else
    for (uint k0 = (sg * 32 + lane) * 16; k0 < K; k0 += NSG * 32 * 16) {
        float xv[16];
        for (uint i = 0; i < 16; i++) xv[i] = float(xm[k0 + i]);
#pragma clang loop unroll(full)
        for (uint c = 0; c < GRT; c++) {
            const uint n = n0 + c;
            if (n < N) {
                ag[c] += dotq16<BITS>(wg + ebg_w + (ulong)n * wprg + (k0 * BITS / 32), wshg, xv,
                                      float(sg_[ebg_s + (ulong)n * gprg + k0 / GS]), float(bg[ebg_s + (ulong)n * gprg + k0 / GS]));
                au[c] += dotq16<BITS2>(wu + ebu_w + (ulong)n * wpru + (k0 * BITS2 / 32), wshu, xv,
                                       float(su[ebu_s + (ulong)n * gpru + k0 / GS2]), float(bu[ebu_s + (ulong)n * gpru + k0 / GS2]));
            }
        }
    }
#endif
    threadgroup float part[2 * NSG * GRT];
#pragma clang loop unroll(full)
    for (uint c = 0; c < GRT; c++) {
        const float a = simd_sum(ag[c]), b = simd_sum(au[c]);
        if (lane == 0) { part[(sg * GRT + c) * 2] = a; part[(sg * GRT + c) * 2 + 1] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < GRT && n0 + lane < N) {
        float g = 0, u = 0;
        for (uint k = 0; k < NSG; k++) { g += part[(k * GRT + lane) * 2]; u += part[(k * GRT + lane) * 2 + 1]; }
        g = bfr_(g); u = bfr_(u);
        const float sil = bfr_(g * sigm_(g));       // nn.silu(gate) with MLX's bf16 sigmoid
        y[r * N + n0 + lane] = bfloat(sil * u);
    }
}

// ---- multi-token matvec: y[m, n] for m in [0, MT): weights dequantized once per lane-chunk, applied to all MT input rows ----
// Grid (ceil(N/RT), 1); NSG simdgroups split K. Used for speculative verification batches (2..8 rows).
kernel void qmv_mt(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    constant uint& wsh          [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tg.x * RT;
    const uint wpr = K * BITS / 32, gpr = K / GS;
    float acc[RT][MT];
#pragma clang loop unroll(full)
    for (uint r = 0; r < RT; r++) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MT; m++) acc[r][m] = 0;
    }
    for (uint k0 = (sg * 32 + lane) * LANE_K; k0 < K; k0 += NSG * 32 * LANE_K) {
        float xv[MT][LANE_K]; float xsum[MT];
#pragma clang loop unroll(full)
        for (uint m = 0; m < MT; m++) {
            xsum[m] = 0;
            ldx16(x + (ulong)m * K + k0, xv[m]);
#pragma clang loop unroll(full)
            for (uint i = 0; i < LANE_K; i++) xsum[m] += xv[m][i];
        }
        const uint wofs = k0 * BITS / 32;
        const uint g = k0 / GS;
#pragma clang loop unroll(full)
        for (uint r = 0; r < RT; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            device const uint* wr = w + (ulong)row * wpr + wofs;
            float q[LANE_K];
            if (BITS == 8) {
#if ALIGN16
                const uint4 v4 = *(device const uint4*)wr;
                const uint vv[4] = {v4.x, v4.y, v4.z, v4.w};
#endif
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
#if ALIGN16
                    const uint v = vv[j];
#else
                    uint v = ldw(wr, j, wsh);
#endif
#pragma clang loop unroll(full)
                    for (uint b = 0; b < 4; b++) q[j * 4 + b] = float((v >> (8 * b)) & 0xFF); }
            } else {
                uint ww[3] = {ldw(wr, 0, wsh), ldw(wr, 1, wsh), BITS == 6 ? ldw(wr, 2, wsh) : 0u};
#pragma clang loop unroll(full)
                for (uint i = 0; i < LANE_K; i++) { uint bit = i * BITS, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - BITS) v |= ww[wi + 1] << (32 - sh); q[i] = float(v & ((1u << BITS) - 1u)); }
            }
            const float sc = float(scales[(ulong)row * gpr + g]), bi = float(biases[(ulong)row * gpr + g]);
#pragma clang loop unroll(full)
            for (uint m = 0; m < MT; m++) {
                float dot = 0;
#pragma clang loop unroll(full)
                for (uint i = 0; i < LANE_K; i++) dot += xv[m][i] * q[i];
                acc[r][m] += sc * dot + bi * xsum[m];
            }
        }
    }
    threadgroup float red[NSG * RT * MT];
    for (uint r = 0; r < RT; r++) for (uint m = 0; m < MT; m++) {
        float s = simd_sum(acc[r][m]);
        if (lane == 0) red[(sg * RT + r) * MT + m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < RT * MT) {
        const uint r = lane / MT, m = lane % MT;
        if (row0 + r < N) {
            float s = 0;
            for (uint g2 = 0; g2 < NSG; g2++) s += red[(g2 * RT + r) * MT + m];
            y[(ulong)m * N + row0 + r] = bfloat(s);
        }
    }
}

// ---- multi-token fused gate+up+SwiGLU: y[m, n] = swiglu(x[m] . Wg[n], x[m] . Wu[n]) for m in [0, MT) ----
// qmv_mt for the two MLP input projections at once: each activation chunk is loaded ONCE for both matrices and RT output
// columns, the SwiGLU epilogue replaces the separate kernel. Rounding matches gate/up -> bf16, then swiglu:
// g = bf16(sum_g), u = bf16(sum_u), out = bf16(bf16(g * sigmoid_bf16(g)) * u). Same BITS/GS for both matrices.
kernel void qmv_gate_up_mt(
    device const bfloat* x  [[buffer(0)]],
    device const uint* wg [[buffer(1)]], device const bfloat* sg_ [[buffer(2)]], device const bfloat* bg [[buffer(3)]],
    device const uint* wu [[buffer(4)]], device const bfloat* su [[buffer(5)]], device const bfloat* bu [[buffer(6)]],
    device bfloat* y [[buffer(7)]], constant uint& N [[buffer(8)]], constant uint& K [[buffer(9)]],
    constant uint& wshg [[buffer(10)]], constant uint& wshu [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tg.x * RT;
    const uint wpr = K * BITS / 32, gpr = K / GS;
    float ag[RT][MT], au[RT][MT];
#pragma clang loop unroll(full)
    for (uint r = 0; r < RT; r++) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MT; m++) { ag[r][m] = 0; au[r][m] = 0; }
    }
    for (uint k0 = (sg * 32 + lane) * LANE_K; k0 < K; k0 += NSG * 32 * LANE_K) {
        float xv[MT][LANE_K]; float xsum[MT];
#pragma clang loop unroll(full)
        for (uint m = 0; m < MT; m++) {
            xsum[m] = 0;
#pragma clang loop unroll(full)
            for (uint i = 0; i < LANE_K; i++) { xv[m][i] = float(x[(ulong)m * K + k0 + i]); xsum[m] += xv[m][i]; }
        }
        const uint wofs = k0 * BITS / 32, g = k0 / GS;
#pragma clang loop unroll(full)
        for (uint r = 0; r < RT; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
#pragma clang loop unroll(full)
            for (uint mat = 0; mat < 2; mat++) {
                device const uint* wr = (mat == 0 ? wg : wu) + (ulong)row * wpr + wofs;
                const uint wsh = mat == 0 ? wshg : wshu;
                float q[LANE_K];
                uint ww[3] = {ldw(wr, 0, wsh), ldw(wr, 1, wsh), BITS == 6 ? ldw(wr, 2, wsh) : 0u};
#pragma clang loop unroll(full)
                for (uint i = 0; i < LANE_K; i++) { uint bit = i * BITS, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - BITS) v |= ww[wi + 1] << (32 - sh); q[i] = float(v & ((1u << BITS) - 1u)); }
                const float sc = float((mat == 0 ? sg_ : su)[(ulong)row * gpr + g]), bi = float((mat == 0 ? bg : bu)[(ulong)row * gpr + g]);
#pragma clang loop unroll(full)
                for (uint m = 0; m < MT; m++) {
                    float dot = 0;
#pragma clang loop unroll(full)
                    for (uint i = 0; i < LANE_K; i++) dot += xv[m][i] * q[i];
                    if (mat == 0) ag[r][m] += sc * dot + bi * xsum[m]; else au[r][m] += sc * dot + bi * xsum[m];
                }
            }
        }
    }
    threadgroup float red[NSG * RT * MT * 2];
    for (uint r = 0; r < RT; r++) for (uint m = 0; m < MT; m++) {
        const float a = simd_sum(ag[r][m]), b = simd_sum(au[r][m]);
        if (lane == 0) { red[((sg * RT + r) * MT + m) * 2] = a; red[((sg * RT + r) * MT + m) * 2 + 1] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < RT * MT) {
        const uint r = lane / MT, m = lane % MT;
        if (row0 + r < N) {
            float gs = 0, us = 0;
            for (uint g2 = 0; g2 < NSG; g2++) { gs += red[((g2 * RT + r) * MT + m) * 2]; us += red[((g2 * RT + r) * MT + m) * 2 + 1]; }
            const float gg = bfr_(gs), uu = bfr_(us);
            y[(ulong)m * N + row0 + r] = bfloat(bfr_(gg * sigm_(gg)) * uu);
        }
    }
}

// Expert-gathered 4-bit matvec for short rows (K = 640: 80 words): half a simdgroup per output row, 5 contiguous words per lane
// (all 32 lanes busy, 320 contiguous bytes per half), RT rows per simdgroup (RT even), x slice kept in registers across rows.
kernel void qmv_gather_k640(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    device const int*    inds   [[buffer(7)]],
    constant uint& xdiv         [[buffer(8)]],
    constant uint& wsh          [[buffer(9)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint KK = 640, WPR = KK / 8, GPR = KK / GS;
    const ulong e = (ulong)inds[tg.y];
    device const bfloat* xm = x + (ulong)(tg.y / xdiv) * KK;
    device const uint* we = w + e * N * WPR;
    device const bfloat* se = scales + e * N * GPR;
    device const bfloat* be = biases + e * N * GPR;
    const uint half_ = lane >> 4, hl = lane & 15, w0 = hl * 5;
    float xv[40]; float xs[5];
    for (uint q = 0; q < 5; q++) {
        float sum = 0;
        for (uint i = 0; i < 8; i++) { const float v = float(xm[(w0 + q) * 8 + i]); xv[q * 8 + i] = v; sum += v; }
        xs[q] = sum;
    }
    const uint rowbase = (tg.x * MSG + sg) * RT;
    for (uint rr = 0; rr < RT; rr += 2) {
        const uint row = rowbase + rr + half_;
        float acc = 0;
        if (row < N) {
            device const uint* wr = we + (ulong)row * WPR + w0;
            for (uint q = 0; q < 5; q++) {
                const uint v = ldw(wr, q, wsh);
                float dot = 0;
                for (uint i = 0; i < 8; i++) dot += xv[q * 8 + i] * float((v >> (4 * i)) & 15u);
                const uint g = ((w0 + q) * 8) / GS;
                acc += float(se[(ulong)row * GPR + g]) * dot + float(be[(ulong)row * GPR + g]) * xs[q];
            }
        }
        acc += simd_shuffle_xor(acc, 8); acc += simd_shuffle_xor(acc, 4); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 1);
        if (hl == 0 && row < N) y[(ulong)tg.y * N + row] = bfloat(acc);
    }
}
