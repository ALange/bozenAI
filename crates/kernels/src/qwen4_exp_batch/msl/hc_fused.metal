// Fused hyper-connection block for small token counts (decode / speculative verify).
//   (the RMSNorm runs as its own kernel and materializes the normalized vector)
//   K1 (hc_norm_matvec): matvec rows over the normalized vector -> epilogue
//        EPI 0: act = silu(bf(d)/4)        (down projection, N=320)
//        EPI 1: injw = 2*sigmoid(bf(raw)/4) (injection head, N=4)
//   K2 (hc_up_mix): up projection (N=10240, K=320) with the 4-stream mix as its epilogue -> mixed [t, 2560]
// BITS, GS (weight), EPI injected via #define.
#include <metal_stdlib>
using namespace metal;

#define HH 2560
#define HCN 4
#define KD (HH * HCN)   // 10240

inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }

// sum_i xv[i] * q[i] for 16 consecutive quantized values starting at word pointer wr (already offset to the 16-value chunk)
inline float dot16(device const uint* wr, uint wsh, thread const float* xv) {
    float dot = 0;
    if (BITS == 8) {
        for (uint j = 0; j < 4; j++) { uint v = ldw(wr, j, wsh); for (uint b = 0; b < 4; b++) dot += xv[j * 4 + b] * float((v >> (8 * b)) & 0xFF); }
    } else {
        uint ww[3] = {ldw(wr, 0, wsh), ldw(wr, 1, wsh), BITS == 6 ? ldw(wr, 2, wsh) : 0u};
        for (uint i = 0; i < 16; i++) { uint bit = i * BITS, wi = bit >> 5, sh = bit & 31; uint v = ww[wi] >> sh; if (sh > 32 - BITS) v |= ww[wi + 1] << (32 - sh); dot += xv[i] * float(v & ((1u << BITS) - 1u)); }
    }
    return dot;
}

// Matvec over the already-normalized vector (device) with the HC epilogue fused. One row per threadgroup, K split over NSG simdgroups.
kernel void hc_norm_matvec(device const bfloat* xnorm [[buffer(0)]], device const bfloat* nw_unused [[buffer(1)]],
                           device const uint* w [[buffer(2)]], device const bfloat* scales [[buffer(3)]], device const bfloat* biases [[buffer(4)]],
                           device bfloat* out [[buffer(5)]], device float* rms_unused [[buffer(6)]],
                           constant uint& N [[buffer(7)]], constant uint& wsh [[buffer(8)]], constant float& eps_unused [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x, t = tg.y;
    device const bfloat* xr = xnorm + (ulong)t * KD;
    const ulong wpr = (ulong)KD * BITS / 32, gpr = KD / GS;
    float acc = 0;
#if BITS == 4
    for (uint wi = sg * 32 + lane; wi < wpr; wi += NSG * 32) {   // word-strided: 10240 / 8 = 1280 words = 5 full steps of 256 lanes
        const uint k0 = wi * 8;
        const float4 a = float4(*(device const bfloat4*)(xr + k0)), b = float4(*(device const bfloat4*)(xr + k0 + 4));
        const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float xsum = 0, dot = 0;
        const uint v = ldw(w + (ulong)row * wpr + wi, 0, wsh);
        for (uint i = 0; i < 8; i++) { xsum += xv[i]; dot += xv[i] * float((v >> (4 * i)) & 15u); }
        acc += float(scales[(ulong)row * gpr + k0 / GS]) * dot + float(biases[(ulong)row * gpr + k0 / GS]) * xsum;
    }
#else
    for (uint k0 = (sg * 32 + lane) * 16; k0 < KD; k0 += NSG * 32 * 16) {
        float xv[16]; float xsum = 0;
        for (uint i = 0; i < 16; i++) { xv[i] = float(xr[k0 + i]); xsum += xv[i]; }
        device const uint* wr = w + (ulong)row * wpr + (k0 * BITS / 32);
        acc += float(scales[(ulong)row * gpr + k0 / GS]) * dot16(wr, wsh, xv) + float(biases[(ulong)row * gpr + k0 / GS]) * xsum;
    }
#endif
    acc = simd_sum(acc);
    threadgroup float part[NSG];
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0; for (uint k = 0; k < NSG; k++) s += part[k];
        const float d = bfr(s);
        const float tq = bfr(d * 0.25f);
        if (EPI == 0) out[(ulong)t * N + row] = bfloat(tq * bfr(sigm(tq)));
        else          out[(ulong)t * N + row] = bfloat(2.0f * bfr(sigm(tq)));
    }
}

// grid: (2560/4 threadgroups of 4 simdgroups, tokens). Simdgroup handles output column j: up rows j + s*2560, s = 0..3.
kernel void hc_up_mix(device const bfloat* act [[buffer(0)]], device const bfloat* xnorm [[buffer(1)]], device const bfloat* nw_unused [[buffer(2)]],
                      device const float* rms_unused [[buffer(3)]],
                      device const uint* w [[buffer(4)]], device const bfloat* scales [[buffer(5)]], device const bfloat* biases [[buffer(6)]],
                      device bfloat* mixed [[buffer(7)]], constant uint& wsh [[buffer(8)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y, j = tg.x * 4 + sg;
    const uint K = 320;
    const ulong wpr = (ulong)K * BITS / 32, gpr = K / GS;
    float acc[HCN] = {0, 0, 0, 0};
#if BITS == 4
    // 4 rows x 40 words = 160 (row, word) items over 32 lanes: 5 full steps (the 16-value path leaves 12 of 32 lanes idle)
    for (uint m = 0; m < 5; m++) {
        const uint item = lane + 32 * m, s = item / 40, wi = item % 40, k0 = wi * 8;
        const ulong row = (ulong)s * HH + j;
        const float4 a = float4(*(device const bfloat4*)(act + (ulong)t * K + k0)), b = float4(*(device const bfloat4*)(act + (ulong)t * K + k0 + 4));
        const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const uint v = ldw(w + row * wpr + wi, 0, wsh);
        float xsum = 0, dot = 0;
        for (uint i = 0; i < 8; i++) { xsum += xv[i]; dot += xv[i] * float((v >> (4 * i)) & 15u); }
        const float c = float(scales[row * gpr + k0 / GS]) * dot + float(biases[row * gpr + k0 / GS]) * xsum;
        for (uint q = 0; q < HCN; q++) acc[q] += q == s ? c : 0.0f;
    }
    const uint k0 = 0;
    if (false) {
#else
    const uint k0 = lane * 16;
    if (k0 < K) {
#endif
        float xv[16]; float xsum = 0;
        for (uint i = 0; i < 16; i++) { xv[i] = float(act[(ulong)t * K + k0 + i]); xsum += xv[i]; }
        for (uint s = 0; s < HCN; s++) {
            const ulong row = (ulong)s * HH + j;
            device const uint* wr = w + row * wpr + (k0 * BITS / 32);
            acc[s] = float(scales[row * gpr + k0 / GS]) * dot16(wr, wsh, xv) + float(biases[row * gpr + k0 / GS]) * xsum;
        }
    }
    float sum = 0;
    for (uint s = 0; s < HCN; s++) {
        const float u = bfr(simd_sum(acc[s]));
        if (lane == 0) {
            const float normed = float(xnorm[(ulong)t * KD + s * HH + j]);
            sum += bfr(bfr(sigm(u)) * normed);
        }
    }
    if (lane == 0) mixed[(ulong)t * HH + j] = bfloat(sum / float(HCN));
}
