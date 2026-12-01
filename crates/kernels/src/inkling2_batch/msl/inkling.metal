// Inkling 2 Mini (`inkling2_loop`) kernels that have no counterpart in the other architectures:
// short convolutions (static and dynamic), the L2-clip / RMS head preparation, the relative band mask,
// the attention-residual mixer, the sigmoid router, the routed experts (native nvfp4 / mxfp8), the loop
// message bank and controllers, and the final logit soft cap.
//
// Every formula follows the reference forward in docs/inkling2.md; deviations are called out at the site.
#include <metal_stdlib>
using namespace metal;

// The expert kernels are templated by the launcher; these defaults keep the rest of the file compilable on its own.
#ifndef MODE
#define MODE 0
#define BITS 4
#define GS 16
#endif

// ---------------- float tables (OCP / NVFP4) ----------------
// E2M1 (bias 1) computed, not table-looked-up: 16 divergent constant-memory loads per lane serialized the expert
// matvec, which is 45% of the decode step.
inline float e2m1_(uint b) {
    const uint e = (b >> 1) & 3u;
    const float m = 1.0f + float(b & 1u) * 0.5f;
    const float v = e == 0u ? float(b & 1u) * 0.5f : m * exp2(float(e) - 1.0f);
    return (b & 8u) ? -v : v;
}

// E4M3 (bias 7, no infinity; E=15,M=7 is NaN)
inline float e4m3_(uint b) {
    const uint s = (b >> 7) & 1u, e = (b >> 3) & 0xfu, m = b & 7u;
    float v;
    if (e == 0u) v = (float(m) / 8.0f) * 0.015625f;
    else if (e == 15u && m == 7u) v = NAN;
    else v = (1.0f + float(m) / 8.0f) * exp2(float(e) - 7.0f);
    return s ? -v : v;
}
// E8M0: the byte is the exponent of an exact power of two
inline float e8m0_(uint b) { return b == 255u ? NAN : exp2(float(b) - 127.0f); }

inline float bfr_(float x) { return float(bfloat(x)); }
/// MLX's bf16 sigmoid (fused unary kernel: whole expression in bf16, sign branch)
inline float sigm_(float x) {
    const float y = float(bfloat(1.0f / float(bfloat(1.0f + float(bfloat(precise::exp(fabs(x))))))));
    return x < 0.0f ? y : float(bfloat(1.0f - y));
}

// ---------------- threadgroup reduction over 32 simdgroups ----------------
inline float tg_sum(threadgroup float* part, float v, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0;
    for (uint i = 0; i < 32; i++) t += part[i];
    return t;
}

// ---------------- attention head preparation ----------------
// y = bf16(l2_clip(x * scale, thr)); HAS_SCALE=0 for k (no per-head scale), 1 for q and r.
kernel void l2_clip(device const bfloat* x [[buffer(0)]],
                    device const bfloat* scale [[buffer(1)]],
                    device bfloat* y [[buffer(2)]],
                    constant uint& D [[buffer(3)]],
                    constant float& thr [[buffer(4)]],
                    constant uint& SH [[buffer(5)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const ulong base = (ulong)tg * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) {
        float v = float(x[base + i]);
#if HAS_SCALE
        v *= float(scale[(tg % SH) * D + i]);   // per-head scale [SH][D]
#endif
        ss += v * v;
    }
    const float n = sqrt(tg_sum(part, ss, sg, lane));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 1024) {
        float v = float(x[base + i]);
#if HAS_SCALE
        v *= float(scale[(tg % SH) * D + i]);   // per-head scale [SH][D]
#endif
        y[base + i] = bfloat(v * fmin(thr / (n + 1e-6f), 1.0f));
    }
}

// y = bf16(x * rsqrt(mean(x^2) + eps))  (value norm, no gamma)
kernel void rms_ng(device const bfloat* x [[buffer(0)]],
                   device bfloat* y [[buffer(1)]],
                   constant uint& D [[buffer(2)]],
                   constant float& eps [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const ulong base = (ulong)tg * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) { float v = float(x[base + i]); ss += v * v; }
    const float r = rsqrt(tg_sum(part, ss, sg, lane) / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 1024) y[base + i] = bfloat(float(x[base + i]) * r);
}

// ---------------- short convolutions ----------------
// Static (depthwise) conv: y[t,c] = (sum_lag w[c,lag] * ctx[t+lag] + x[t,c]) / sqrt(K+1) (+ residual).
// ctx = [K-1 fp32 state rows, x]; kernel 0 pairs with the oldest time. One thread per (c,t): the state is an
// input, so all outputs are independent. Threads with t == 0 also write the next state.
#ifndef COMB
#define COMB 0
#endif
#if COMB
#define XV(tt, cc) comb_x(x, cwts, ctopk, C, tt, cc)
inline float comb_x(device const bfloat* route, device const float* wts, uint topk, uint C, uint t, uint c) {
    float s = 0;
    for (uint r = 0; r < topk; r++) s += wts[t * topk + r] * float(route[((ulong)t * topk + r) * C + c]);
    return float(bfloat(s));
}
#else
#define XV(tt, cc) float(x[(ulong)(tt) * C + (cc)])
#endif
kernel void sconv(device const bfloat* x [[buffer(0)]],
                  device const float* state [[buffer(1)]],
                  device const bfloat* w [[buffer(2)]],
                  device const bfloat* res [[buffer(3)]],
                  device bfloat* y [[buffer(4)]],
                  device float* nstate [[buffer(5)]],
                  constant uint& C [[buffer(6)]],
                  constant uint& L [[buffer(7)]],
                  constant uint& K [[buffer(8)]],
                  constant float& div [[buffer(9)]],
                  constant uint& SS [[buffer(10)]],
                  device const float* cwts [[buffer(11)]], constant uint& ctopk [[buffer(12)]],
                  uint gid [[thread_position_in_grid]]) {
    const uint c = gid % C, t = gid / C;
    if (t >= L) return;
    float acc = 0;
    for (uint lag = 0; lag < K; lag++) {
        const int idx = int(t + lag) - int(K - 1);
        const float v = idx < 0 ? state[uint(idx + int(K - 1)) * C + c] : XV(idx, c);
        acc += float(w[c * K + lag]) * v;
    }
    // the reference rounds the depthwise conv to the weight dtype before the skip and the scale
    float o = (bfr_(acc) + XV(t, c)) / div;
#if HAS_RES
    o += float(res[(ulong)t * C + c]);
#endif
    y[(ulong)t * C + c] = bfloat(o);
    if (t == 0) {
        // SS == 0: the state after the last row; else the state after every row r at nstate + r * SS (rollback snapshots)
        for (uint r = SS == 0 ? L - 1 : 0; r < L; r++) {
            device float* ns = nstate + (SS == 0 ? 0 : (ulong)r * SS);
            for (uint s = 0; s + 1 < K; s++) {
                const int idx = int(r + 1 + s) - int(K - 1);
                ns[s * C + c] = idx < 0 ? state[uint(idx + int(K - 1)) * C + c] : XV(idx, c);
            }
        }
    }
}

// Dynamic (input-dependent) conv of the global layers' K/V: weights = static[lag,c] + dyn[t, h, lag], and lag 0
// pairs with the current time (the reference indexes ctx[t + K-1-lag]).
kernel void sconv_dyn(device const bfloat* x [[buffer(0)]],
                      device const float* state [[buffer(1)]],
                      device const bfloat* stat [[buffer(2)]],
                      device const bfloat* dyn [[buffer(3)]],
                      device bfloat* y [[buffer(4)]],
                      device float* nstate [[buffer(5)]],
                      constant uint& C [[buffer(6)]],
                      constant uint& L [[buffer(7)]],
                      constant uint& K [[buffer(8)]],
                      constant uint& HEADS [[buffer(9)]],
                      constant float& div [[buffer(10)]],
                      constant uint& SS [[buffer(11)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint c = gid % C, t = gid / C;
    if (t >= L) return;
    const uint per = C / HEADS, h = c / per;
    float acc = 0;
    for (uint lag = 0; lag < K; lag++) {
        const int tm = int(t) - int(lag);   // time index of this tap (lag 0 = the current row)
        const float v = tm < 0 ? state[uint(tm + int(K - 1)) * C + c] : float(x[(ulong)tm * C + c]);
        acc += (float(stat[lag * C + c]) + float(dyn[(ulong)t * HEADS * K + h * K + lag])) * v;
    }
    y[(ulong)t * C + c] = bfloat((acc + float(x[(ulong)t * C + c])) / div);
    if (t == 0) {
        // SS == 0: the state after the last row; else the state after every row r at nstate + r * SS (rollback snapshots)
        for (uint r = SS == 0 ? L - 1 : 0; r < L; r++) {
            device float* ns = nstate + (SS == 0 ? 0 : (ulong)r * SS);
            for (uint s = 0; s + 1 < K; s++) {
                const int idx = int(r + 1 + s) - int(K - 1);
                ns[s * C + c] = idx < 0 ? state[uint(idx + int(K - 1)) * C + c] : float(x[(ulong)idx * C + c]);
            }
        }
    }
}

// ---------------- relative band ----------------
// band[h,i,d] = sum_j bf16(r[i,h,j]) * bf16(proj[j,d])   (proj is used in the activation dtype by the reference)
kernel void band_proj(device const bfloat* r [[buffer(0)]],
                      device const bfloat* proj [[buffer(1)]],   // the checkpoint stores rel_proj in bf16
                      device float* band [[buffer(2)]],
                      constant uint& H [[buffer(3)]],
                      constant uint& L [[buffer(4)]],
                      constant uint& DREL [[buffer(5)]],
                      constant uint& EXT [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint d = gid % EXT, t = gid / EXT;
    if (t >= H * L) return;
    const uint h = t % H, i = t / H;
    float acc = 0;
    for (uint j = 0; j < DREL; j++)
        acc += float(r[((ulong)i * H + h) * DREL + j]) * float(proj[j * EXT + d]);
    band[((ulong)h * L + i) * EXT + d] = acc;
}

// mask[h,i,j] f32, stride S+1. Band for backward distance < EXT, -1e30 for the future / outside the sliding window,
// 0 inside the context but outside the band; column S is the per-head sink logit.
// TAU=1 (global layers): value and band are multiplied by 1 + alpha*ln(max(pos/floor, 1)), pos = 1-based absolute.
kernel void band_mask(device const float* band [[buffer(0)]],
                      device const bfloat* sink [[buffer(1)]],
                      device float* mask [[buffer(2)]],
                      constant uint& H [[buffer(3)]],
                      constant uint& L [[buffer(4)]],
                      constant uint& S [[buffer(5)]],
                      constant uint& EXT [[buffer(6)]],
                      constant int& qoff [[buffer(7)]],
                      constant uint& sliding [[buffer(8)]],
                      constant float& alpha [[buffer(9)]],
                      constant float& floor_n [[buffer(10)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint wide = S + 1;
    const uint j = gid % wide, t = gid / wide;
    if (t >= H * L) return;
    const uint h = t % H, i = t / H;
    if (j == S) { mask[((ulong)h * L + i) * wide + j] = float(sink[i * H + h]); return; }
    const int qpos = int(i) + qoff;
    const int dist = qpos - int(j);
    float v;
    if (dist < 0 || (sliding > 0 && dist >= int(sliding))) v = -1e30f;
    else if (dist < int(EXT)) v = band[((ulong)h * L + i) * EXT + uint(dist)];
    else v = 0.0f;
#if TAU
    const float tau = 1.0f + alpha * log(fmax(float(qpos + 1) / floor_n, 1.0f));
    if (v > -1e29f) v *= tau;
#endif
    mask[((ulong)h * L + i) * wide + j] = v;
}

// ---------------- attention ----------------
// One simdgroup (32 lanes) per (head, query row); each lane owns HD/32 = 4 head dims, so the score reduction is a
// simd_sum and no threadgroup barrier appears in the key loop. Online softmax over S keys + the sink column.
kernel void attn(device const bfloat* q [[buffer(0)]],
                 device const bfloat* kc [[buffer(1)]],
                 device const bfloat* vc [[buffer(2)]],
                 device const float* mask [[buffer(3)]],
                 device bfloat* out [[buffer(4)]],
                 constant uint& H [[buffer(5)]],
                 constant uint& NKV [[buffer(6)]],
                 constant uint& HD [[buffer(7)]],
                 constant uint& L [[buffer(8)]],
                 constant uint& S [[buffer(9)]],
                 constant float& scale [[buffer(10)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, i = tg.y;
    const uint kvh = h / (H / NKV);
    const uint per = HD / 32, d0 = lane * per;
    float qv[8];
    for (uint d = 0; d < per; d++) qv[d] = float(q[((ulong)i * H + h) * HD + d0 + d]);
    float acc[8];
    for (uint d = 0; d < per; d++) acc[d] = 0;
    float mx = -INFINITY, sum = 0;
    for (uint j = 0; j <= S; j++) {
        float s;
        if (j < S) {
            float dot = 0;
            for (uint d = 0; d < per; d++) dot += qv[d] * float(kc[((ulong)j * NKV + kvh) * HD + d0 + d]);
            s = simd_sum(dot) * scale + mask[((ulong)h * L + i) * (S + 1) + j];
        } else {
            s = mask[((ulong)h * L + i) * (S + 1) + j];
        }
        const float m = fmax(mx, s);   // every lane holds the same score, so the running max is scalar
        const float e = exp(s - m), corr = exp(mx - m);
        sum = sum * corr + e;
        if (j < S) for (uint d = 0; d < per; d++) acc[d] = acc[d] * corr + e * float(vc[((ulong)j * NKV + kvh) * HD + d0 + d]);
        else for (uint d = 0; d < per; d++) acc[d] = acc[d] * corr;
        mx = m;
    }
    for (uint d = 0; d < per; d++) out[((ulong)i * H + h) * HD + d0 + d] = bfloat(acc[d] / sum);
}

// ---------------- attention residual ----------------
// states: up to four completed blocks (s0..s3) plus the partial sum, N total. keys = rms_norm(states) (no gamma),
// out[q] = sum_n softmax_n(keys[n].query[q] * H^-0.5) * keys[n].
inline device const bfloat* st_ptr(device const bfloat* s0, device const bfloat* s1, device const bfloat* s2,
                                   device const bfloat* s3, device const bfloat* partial, uint i, uint n) {
    if (i + 1 == n) return partial;
    return i == 0 ? s0 : (i == 1 ? s1 : (i == 2 ? s2 : s3));
}
kernel void attn_res(device const bfloat* s0 [[buffer(0)]],
                     device const bfloat* s1 [[buffer(1)]],
                     device const bfloat* s2 [[buffer(2)]],
                     device const bfloat* s3 [[buffer(3)]],
                     device const bfloat* partial [[buffer(4)]],
                     device const float* query [[buffer(5)]],
                     device float* out [[buffer(6)]],
                     constant uint& N [[buffer(7)]],
                     constant uint& H [[buffer(8)]],
                     constant uint& Q [[buffer(9)]],
                     constant float& eps [[buffer(10)]],
                     uint qq [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32], rmsv[8], sc[4 * 8], wgt[4 * 8];
    for (uint s = 0; s < N; s++) {
        device const bfloat* v = st_ptr(s0, s1, s2, s3, partial, s, N);
        float ss = 0;
        for (uint i = tid; i < H; i += 1024) { float f = float(v[i]); ss += f * f; }
        const float t = tg_sum(part, ss, sg, lane);
        if (tid == 0) rmsv[s] = rsqrt(t / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint s = 0; s < N; s++) {
        device const bfloat* v = st_ptr(s0, s1, s2, s3, partial, s, N);
        float dot = 0;
        for (uint i = tid; i < H; i += 1024) dot += float(v[i]) * rmsv[s] * query[qq * H + i];
        const float t = tg_sum(part, dot, sg, lane);
        if (tid == 0) sc[qq * 8 + s] = t * rsqrt(float(H));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -INFINITY, sum = 0;
        for (uint s = 0; s < N; s++) mx = fmax(mx, sc[qq * 8 + s]);
        for (uint s = 0; s < N; s++) { wgt[qq * 8 + s] = exp(sc[qq * 8 + s] - mx); sum += wgt[qq * 8 + s]; }
        for (uint s = 0; s < N; s++) wgt[qq * 8 + s] /= sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H; i += 1024) {
        float o = 0;
        for (uint s = 0; s < N; s++) o += wgt[qq * 8 + s] * float(st_ptr(s0, s1, s2, s3, partial, s, N)[i]) * rmsv[s];
        out[qq * H + i] = o;
    }
}

// ---------------- router ----------------
// scores = sigmoid(x @ W^T); top-k by scores + bias; weights = scores / sum * route_scale.
// 32 warps, 4 experts each, lanes covering `i` -> the router's reads coalesce (one thread per expert with a 9 KB
// stride between lanes cost ~0.9 ms per layer, i.e. the whole MoE budget).
kernel void router(device const bfloat* x [[buffer(0)]],
                   device const float* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]],
                   device int* inds [[buffer(3)]],
                   device float* wts [[buffer(4)]],
                   constant uint& H [[buffer(5)]],
                   constant uint& E [[buffer(6)]],
                   constant uint& TOPK [[buffer(7)]],
                   constant float& rs [[buffer(8)]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sc[512];
    const uint warp = tid / 32, per = (E + 31) / 32;
    for (uint e = 0; e < per; e++) {
        const uint j = warp * per + e;
        if (j >= E) break;
        float acc = 0;
        for (uint i = lane; i < H; i += 32) acc += float(x[i]) * w[(ulong)j * H + i];
        const float t = simd_sum(acc);
        if (lane == 0) sc[j] = 1.0f / (1.0f + exp(-t));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // top-k in one simdgroup: each lane holds up to 16 candidates; per pick, simd_max finds the value and simd_min the
    // lowest expert index holding it (the serial loop's tie rule: first maximum wins)
    if (warp == 0) {
        float v[16];
        for (uint i = 0; i < 16; i++) { const uint e = lane * per + i; v[i] = (i < per && e < E) ? sc[e] + bias[e] : -INFINITY; }
        float sum = 0;
        for (uint k = 0; k < TOPK; k++) {
            float lb = -INFINITY; uint li = 0;
            for (uint i = 0; i < per; i++) if (v[i] > lb) { lb = v[i]; li = i; }
            const float gb = simd_max(lb);
            const uint best = simd_min(lb == gb ? lane * per + li : 0xffffffffu);
            if (lane == best / per) { for (uint i = 0; i < per; i++) if (i == best % per) v[i] = -INFINITY; }
            if (lane == 0) { inds[k] = int(best); wts[k] = sc[best]; sum += sc[best]; }
        }
        if (lane == 0) for (uint k = 0; k < TOPK; k++) wts[k] = wts[k] / sum * rs;
    }
}

// ---------------- routed experts (native nvfp4 / mxfp8) ----------------
// MODE 0 = nvfp4 (E2M1 codes, E4M3 scale per 16, per-expert f32 global scale folded into the group scale),
// MODE 1 = mxfp8 (E4M3 codes, E8M0 scale per 32). BITS/GS come from the mode; NSG simdgroups split K.
#define NSG 4
#ifndef RT
#define RT 4
#endif
// dot of 16 activations with 16 dequantized weights of one row. Weights are addressed as bytes: the packed
// tensors sit at arbitrary byte offsets in the mapped shards (`qmv` gets the same shift as a bit offset).
inline float dot16(device const uchar* wr, device const uchar* sc, float post, thread const float* xv, uint k0) {
    float dot = 0;
#if MODE == 0
    const float s = e4m3_(uint(sc[k0 / 16])) * post;
    device const uchar* p = wr + k0 / 2;   // 16 nibbles = 8 bytes
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) dot += xv[i] * e2m1_((p[i / 2] >> (4 * (i % 2))) & 15u) * s;
#else
    device const uchar* p = wr + k0;
    const float s = e8m0_(uint(sc[k0 / 32]));
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) dot += xv[i] * e4m3_(uint(p[i])) * s;
#endif
    return dot;
}

// act[pair,i] = bf16(softcapped_swiglu(bf16(dot(gate row 2i)), bf16(dot(up row 2i+1))))
// w13 keeps the checkpoint's interleaved [gate0, up0, gate1, up1, ...] rows. RT row-pairs per threadgroup: one row per
// threadgroup leaves each thread ~36 MACs and is latency-bound, which is most of the decode step.
kernel void moe_act(device const bfloat* x [[buffer(0)]],
                    device const uchar* w [[buffer(1)]],
                    device const uchar* scales [[buffer(2)]],
                    device const float* gscale [[buffer(3)]],
                    device const int* inds [[buffer(4)]],
                    device bfloat* act [[buffer(5)]],
                    constant uint& N [[buffer(6)]],
                    constant uint& K [[buffer(7)]],
                    constant uint& TOPK [[buffer(8)]],
                    constant float& gcap [[buffer(9)]],
                    constant float& ucap [[buffer(10)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg.x * RT, pair = tg.y;
    const uint e = uint(inds[pair]);
    const uint rows = 2 * N, wpr = K * BITS / 8, gpr = K / GS;   // wpr = bytes per row
    const ulong wbase = (ulong)e * rows, sbase = (ulong)e * rows;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = x + (ulong)(pair / TOPK) * K;
    float ag[RT], au[RT];
    for (uint c = 0; c < RT; c++) { ag[c] = 0; au[c] = 0; }
    for (uint k0 = (sg * 32 + lane) * 16; k0 < K; k0 += NSG * 32 * 16) {
        float xv[16];
        for (uint i = 0; i < 16; i++) xv[i] = float(xm[k0 + i]);
        for (uint c = 0; c < RT; c++) {
            const uint n = n0 + c;
            if (n < N) {
                ag[c] += dot16(w + (wbase + 2 * n) * wpr, scales + (sbase + 2 * n) * gpr, post, xv, k0);
                au[c] += dot16(w + (wbase + 2 * n + 1) * wpr, scales + (sbase + 2 * n + 1) * gpr, post, xv, k0);
            }
        }
    }
    threadgroup float part[2 * NSG * RT];
    for (uint c = 0; c < RT; c++) {
        const float a = simd_sum(ag[c]), b = simd_sum(au[c]);
        if (lane == 0) { part[(sg * RT + c) * 2] = a; part[(sg * RT + c) * 2 + 1] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < RT) {
        const uint n = n0 + lane;
        if (n >= N) return;
        float g = 0, u = 0;
        for (uint k = 0; k < NSG; k++) { g += part[(k * RT + lane) * 2]; u += part[(k * RT + lane) * 2 + 1]; }
        g = bfr_(g); u = bfr_(u);   // the projections round to bf16 before the activation (reference: linear output dtype)
        act[(ulong)pair * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
    }
}

// y[pair,n] = bf16(sum_k act[pair,k] * dequant(w2[expert][n,k]))
kernel void moe_down(device const bfloat* act [[buffer(0)]],
                     device const uchar* w [[buffer(1)]],
                     device const uchar* scales [[buffer(2)]],
                     device const float* gscale [[buffer(3)]],
                     device const int* inds [[buffer(4)]],
                     device bfloat* y [[buffer(5)]],
                     constant uint& N [[buffer(6)]],
                     constant uint& K [[buffer(7)]],
                     constant uint& TOPK [[buffer(8)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg.x * RT, pair = tg.y;
    const uint e = uint(inds[pair]);
    const uint wpr = K * BITS / 8, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = act + (ulong)pair * K;
    float acc[RT];
    for (uint c = 0; c < RT; c++) acc[c] = 0;
    for (uint k0 = (sg * 32 + lane) * 16; k0 < K; k0 += NSG * 32 * 16) {
        float xv[16];
        for (uint i = 0; i < 16; i++) xv[i] = float(xm[k0 + i]);
        for (uint c = 0; c < RT; c++) {
            const uint n = n0 + c;
            if (n < N) acc[c] += dot16(w + ((ulong)e * N + n) * wpr, scales + ((ulong)e * N + n) * gpr, post, xv, k0);
        }
    }
    threadgroup float part[NSG * RT];
    for (uint c = 0; c < RT; c++) {
        const float a = simd_sum(acc[c]);
        if (lane == 0) part[sg * RT + c] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < RT) {
        const uint n = n0 + lane;
        if (n >= N) return;
        float t = 0;
        for (uint k = 0; k < NSG; k++) t += part[k * RT + lane];
        y[(ulong)pair * N + n] = bfloat(t);
    }
}

// out[tok,i] = bf16(sum_r wts[tok,r] * y[tok*TOPK+r, i])   (fp32 accumulation)
kernel void moe_combine(device const bfloat* y [[buffer(0)]],
                        device const float* wts [[buffer(1)]],
                        device bfloat* out [[buffer(2)]],
                        constant uint& TOPK [[buffer(3)]],
                        constant uint& H [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint tok = gid / H, i = gid % H;
    if (i >= H) return;
    float s = 0;
    for (uint r = 0; r < TOPK; r++) s += wts[tok * TOPK + r] * float(y[((ulong)tok * TOPK + r) * H + i]);
    out[(ulong)tok * H + i] = bfloat(s);
}

// ---------------- loop message bank / controllers ----------------
// bank = rms_norm(states) (no gamma); msgs[q] = softmax_n(query[q].bank[n] * H^-0.5) @ bank[n]
kernel void msg_bank(device const bfloat* s0 [[buffer(0)]],
                     device const bfloat* s1 [[buffer(1)]],
                     device const bfloat* s2 [[buffer(2)]],
                     device const bfloat* s3 [[buffer(3)]],
                     device const bfloat* partial [[buffer(4)]],
                     device const float* query [[buffer(5)]],
                     device float* msgs [[buffer(6)]],
                     constant uint& N [[buffer(7)]],
                     constant uint& H [[buffer(8)]],
                     constant uint& Q [[buffer(9)]],
                     constant float& eps [[buffer(10)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32], rmsv[8], sc[4 * 8], wgt[4 * 8];
    for (uint s = 0; s < N; s++) {
        device const bfloat* v = st_ptr(s0, s1, s2, s3, partial, s, N);
        float ss = 0;
        for (uint i = tid; i < H; i += 1024) { float f = float(v[i]); ss += f * f; }
        const float t = tg_sum(part, ss, sg, lane);
        if (tid == 0) rmsv[s] = rsqrt(t / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint q = 0; q < Q; q++) for (uint s = 0; s < N; s++) {
        device const bfloat* v = st_ptr(s0, s1, s2, s3, partial, s, N);
        float dot = 0;
        for (uint i = tid; i < H; i += 1024) dot += float(v[i]) * rmsv[s] * query[q * H + i];
        const float t = tg_sum(part, dot, sg, lane);
        if (tid == 0) sc[q * 8 + s] = t * rsqrt(float(H));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        for (uint q = 0; q < Q; q++) {
            float mx = -INFINITY, sum = 0;
            for (uint s = 0; s < N; s++) mx = fmax(mx, sc[q * 8 + s]);
            for (uint s = 0; s < N; s++) { wgt[q * 8 + s] = exp(sc[q * 8 + s] - mx); sum += wgt[q * 8 + s]; }
            for (uint s = 0; s < N; s++) wgt[q * 8 + s] /= sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < Q; q++)
        for (uint i = tid; i < H; i += 1024) {
            float o = 0;
            for (uint s = 0; s < N; s++) o += wgt[q * 8 + s] * float(st_ptr(s0, s1, s2, s3, partial, s, N)[i]) * rmsv[s];
            msgs[q * H + i] = o;
        }
}

// out = (1 - tanh(hidden.forget)) * x + tanh(hidden.gain) * msg
// hidden[r] = sum_{s,i} rms([x,.msg][s])[i] * down[s][i][r]; gain/forget come from the two halves of gf's columns.
kernel void loop_ctl(device const float* x [[buffer(0)]],
                     device const float* msg [[buffer(1)]],
                     device const float* down [[buffer(2)]],
                     device const float* gf [[buffer(3)]],
                     device float* out [[buffer(4)]],
                     constant uint& H [[buffer(5)]],
                     constant uint& R [[buffer(6)]],
                     constant float& eps [[buffer(7)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32], rmsv[2];
    for (uint s = 0; s < 2; s++) {
        device const float* v = s == 0 ? x : msg;
        float ss = 0;
        for (uint i = tid; i < H; i += 1024) ss += v[i] * v[i];
        const float t = tg_sum(part, ss, sg, lane);
        if (tid == 0) rmsv[s] = rsqrt(t / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // hidden[r] = sum_{s,i} z[s,i] * down[s,i,r]. A warp covers 32 consecutive `r` for one `i`, so the reads are
    // coalesced; the 1024/R groups of `i` are summed through threadgroup memory. (One thread per r with
    // 256-byte-strided loads cost 8 ms per layer.)
    threadgroup float hid[128];
    threadgroup float part_r[1024];
    const uint ch = 1024 / R;
    const uint rr = tid % R, cc = tid / R;
    {
        float acc = 0;
        for (uint idx = cc; idx < 2 * H; idx += ch) {
            const uint s = idx >= H ? 1u : 0u, i = idx - s * H;
            device const float* v = s == 0 ? x : msg;
            acc += v[i] * rmsv[s] * down[(ulong)idx * R + rr];
        }
        part_r[cc * R + rr] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        float acc = 0;
        for (uint c = 0; c < ch; c++) acc += part_r[c * R + tid];
        hid[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H; i += 1024) {
        float gain = 0, forget = 0;
        for (uint r = 0; r < R; r++) {
            gain += hid[r] * gf[r * 2 * H + i];
            forget += hid[r] * gf[r * 2 * H + H + i];
        }
        out[i] = (1.0f - precise::tanh(forget)) * x[i] + precise::tanh(gain) * msg[i];
    }
}


// byte copy (KV append, prelude restore)
kernel void copy8(device const uchar* src [[buffer(0)]],
                  device uchar* dst [[buffer(1)]],
                  constant uint& N [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid < N) dst[gid] = src[gid];
}

// ---------------- embedding / norms / attention gate ----------------
// y[i,:] = bf16(scale * code + bias) of the embedding row ids[i] (8-bit affine g64, same layout as qmv)
kernel void embed8(device const uchar* w [[buffer(0)]],
                   device const bfloat* scales [[buffer(1)]],
                   device const bfloat* biases [[buffer(2)]],
                   device const uint* ids [[buffer(3)]],
                   device bfloat* y [[buffer(4)]],
                   constant uint& K [[buffer(5)]],
                   constant uint& GRP [[buffer(6)]],   // not `GS`: that is a template macro
                   uint gid [[thread_position_in_grid]]) {
    const uint k = gid % K, row = gid / K;
    const uint id = ids[row];
    const uint gpr = K / GRP, g = k / GRP;
    const uint byte = uint(w[(ulong)id * K + k]);
    y[(ulong)row * K + k] = bfloat(float(scales[(ulong)id * gpr + g]) * float(byte) + float(biases[(ulong)id * gpr + g]));
}

// y = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w)   (the same two roundings as MLX's rms_norm)
kernel void rmsnorm(device const bfloat* x [[buffer(0)]],
                    device const bfloat* w [[buffer(1)]],
                    device bfloat* y [[buffer(2)]],
                    constant uint& D [[buffer(3)]],
                    constant float& eps [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const ulong base = (ulong)tg * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) { float v = float(x[base + i]); ss += v * v; }
    const float r = rsqrt(tg_sum(part, ss, sg, lane) / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 1024) y[base + i] = bfloat(bfr_(float(x[base + i]) * r) * float(w[i]));
}

// y = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w) for an fp32 input row (the attention-residual outputs)
kernel void rmsnorm_f32(device const float* x [[buffer(0)]],
                        device const bfloat* w [[buffer(1)]],
                        device bfloat* y [[buffer(2)]],
                        constant uint& D [[buffer(3)]],
                        constant float& eps [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    const ulong base = (ulong)tg * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) { float v = x[base + i]; ss += v * v; }
    const float r = rsqrt(tg_sum(part, ss, sg, lane) / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += 1024) y[base + i] = bfloat(bfr_(x[base + i] * r) * float(w[i]));
}

// out = bf16(x * sigmoid(gate))  (the attention output gate, fp32 product then rounded)
kernel void gate_mul(device const bfloat* x [[buffer(0)]],
                     device const bfloat* gate [[buffer(1)]],
                     device bfloat* out [[buffer(2)]],
                     constant uint& N [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < N) out[gid] = bfloat(float(x[gid]) * (1.0f / (1.0f + exp(-float(gate[gid])))));
}

// f32 -> bf16 elementwise (the final residual is fp32, the norm kernel reads bf16)
kernel void cvt_bf16(device const float* x [[buffer(0)]],
                     device bfloat* y [[buffer(1)]],
                     constant uint& N [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < N) y[gid] = bfloat(x[gid]);
}

// x *= s over a row (the full layers' log-tau scaling of q)
kernel void mul_scalar(device bfloat* x [[buffer(0)]],
                       constant float& s [[buffer(1)]],
                       constant uint& N [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < N) x[gid] = bfloat(float(x[gid]) * s);
}

// ---------------- head ----------------
// logits = tanh(x / cap) * cap, truncated to the unpadded vocabulary by the caller
kernel void softcap_slice(device const bfloat* x [[buffer(0)]],
                          device bfloat* y [[buffer(1)]],
                          constant uint& N [[buffer(2)]],
                          constant float& cap [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < N) y[gid] = bfloat(tanh(float(x[gid]) / cap) * cap);
}


// ---------------- routed experts, v2: one simdgroup per output row (pair), full-K loop, 8-byte code loads ----------------
// The checkpoint's packed tensors sit at an offset = 2 (mod 4): codes are read as 2-byte-aligned ushorts (4 per 16 nvfp4
// values, 8 per 16 mxfp8 values). E2M1 / E4M3 / E8M0 are decoded by building the float bits (no exp2, no tables).
#ifndef SGR
#define SGR 2
#endif
inline float e2m1b(uint b) {
    const uint e = (b >> 1) & 3u, m = b & 1u;
    const uint bits = e ? (((e + 126u) << 23) | (m << 22)) : (m ? (126u << 23) : 0u);
    return as_type<float>(bits | ((b & 8u) << 28));
}
inline float e4m3b(uint b) {
    const uint e = (b >> 3) & 0xfu, m = b & 7u;
    const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;   // 2^-9
    return (b & 0x80u) ? -v : v;
}
inline float e8m0b(uint b) { return as_type<float>(b << 23); }

// 4 code bytes starting at p + 4 j as one word, from aligned word loads (expert tensors may start at any byte offset)
inline uint ldb4(device const uchar* p, uint j) {
    const ulong ad = (ulong)(p + 4 * j);
    device const uint* w = (device const uint*)(ad & ~3ul);
    const uint sh = uint(ad & 3ul) * 8u;
    return sh == 0u ? w[0] : ((w[0] >> sh) | (w[1] << (32u - sh)));
}
inline float dot16v(device const uchar* row, device const uchar* sc, float post, thread const float* xv, uint c) {
    float dot = 0;
#if MODE == 0
    const float s = e4m3b(uint(sc[c])) * post;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 2; j++) {
        const uint v = ldb4(row + c * 8, j);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 8; t++) dot += xv[j * 8 + t] * e2m1b((v >> (4 * t)) & 15u);
    }
    return dot * s;
#else
    const float s = e8m0b(uint(sc[c / 2]));
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++) {
        const uint v = ldb4(row + c * 16, j);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; t++) dot += xv[j * 4 + t] * e4m3b((v >> (8 * t)) & 0xffu);
    }
    return dot * s;
#endif
}

inline void load16(device const bfloat* x, thread float* xv) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i += 4) { const vec<bfloat, 4> t = *(device const vec<bfloat, 4>*)(x + i); xv[i] = t.x; xv[i + 1] = t.y; xv[i + 2] = t.z; xv[i + 3] = t.w; }
}

kernel void moe_act2(device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device const float* gscale [[buffer(3)]], device const int* inds [[buffer(4)]], device bfloat* act [[buffer(5)]],
                     constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]],
                     constant float& gcap [[buffer(9)]], constant float& ucap [[buffer(10)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    if (n0 >= N) return;
    const uint e = uint(inds[pair]);
    const uint rows = 2 * N, wpr = K * BITS / 8, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = x + (ulong)(pair / TOPK) * K;
    float ag[SGR], au[SGR];
    for (uint r = 0; r < SGR; r++) { ag[r] = 0; au[r] = 0; }
    for (uint c = lane; c < K / 16; c += 32) {
        float xv[16];
        load16(xm + c * 16, xv);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < SGR; r++) {
            const uint n = n0 + r;
            if (n < N) {
                const ulong rg = (ulong)e * rows + 2 * n;
                ag[r] += dot16v(w + rg * wpr, scales + rg * gpr, post, xv, c);
                au[r] += dot16v(w + (rg + 1) * wpr, scales + (rg + 1) * gpr, post, xv, c);
            }
        }
    }
    for (uint r = 0; r < SGR; r++) {
        const float g0 = simd_sum(ag[r]), u0 = simd_sum(au[r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) {
            const float g = bfr_(g0), u = bfr_(u0);
            act[(ulong)pair * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
        }
    }
}

kernel void moe_down2(device const bfloat* act [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                      device const float* gscale [[buffer(3)]], device const int* inds [[buffer(4)]], device bfloat* y [[buffer(5)]],
                      constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    if (n0 >= N) return;
    const uint e = uint(inds[pair]);
    const uint wpr = K * BITS / 8, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = act + (ulong)pair * K;
    float acc[SGR];
    for (uint r = 0; r < SGR; r++) acc[r] = 0;
    for (uint c = lane; c < K / 16; c += 32) {
        float xv[16];
        load16(xm + c * 16, xv);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < SGR; r++) {
            const uint n = n0 + r;
            if (n < N) { const ulong rg = (ulong)e * N + n; acc[r] += dot16v(w + rg * wpr, scales + rg * gpr, post, xv, c); }
        }
    }
    for (uint r = 0; r < SGR; r++) {
        const float a = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) y[(ulong)pair * N + n] = bfloat(a);
    }
}


// ---------------- routed experts, v3: one 32-bit code word per lane, half-precision bit decode ----------------
// The expert tensor is bound at its offset rounded down to 4 bytes; SH = 8 * (offset & 3) re-aligns every word with a
// funnel shift (all rows share the misalignment: row strides are multiples of 4). Codes decode two at a time into half2:
//   e2m1 nibble -> half bits ((n & 7) << 9 | (n & 8) << 12) = value * 2^-14
//   e4m3 byte   -> half bits ((b & 0x7f) << 7 | (b & 0x80) << 8) = value * 2^-8      (exact, subnormals included)
// The rows of a simdgroup (NR) are flattened into one word index space so every lane has work in every iteration.
inline uint ldw(device const uint* w, ulong i, uint sh) { return sh == 0u ? w[i] : ((w[i] >> sh) | (w[i + 1] << (32u - sh))); }
inline float2 h2f(uint b) { return float2(as_type<half2>(b)); }
#if MODE == 0
#define VPW 8u
inline float dotw(uint v, device const bfloat* x) {
    const vec<bfloat, 4> xa = *(device const vec<bfloat, 4>*)x, xb = *(device const vec<bfloat, 4>*)(x + 4);
    const uint a = v & 0x0F0F0F0Fu, b = (v >> 4) & 0x0F0F0F0Fu;
    #define NIB(q) ((((q) & 0x00070007u) << 9) | (((q) & 0x00080008u) << 12))
    const float2 f04 = h2f(NIB(a)), f26 = h2f(NIB(a >> 8)), f15 = h2f(NIB(b)), f37 = h2f(NIB(b >> 8));
    #undef NIB
    return float(xa.x) * f04.x + float(xb.x) * f04.y + float(xa.z) * f26.x + float(xb.z) * f26.y
         + float(xa.y) * f15.x + float(xb.y) * f15.y + float(xa.w) * f37.x + float(xb.w) * f37.y;
}
#else
#define VPW 4u
inline float dotw(uint v, device const bfloat* x) {
    const vec<bfloat, 4> xa = *(device const vec<bfloat, 4>*)x;
    #define E43(q) ((((q) & 0x007F007Fu) << 7) | (((q) & 0x00800080u) << 8))
    const float2 f02 = h2f(E43(v & 0x00FF00FFu)), f13 = h2f(E43((v >> 8) & 0x00FF00FFu));
    #undef E43
    return float(xa.x) * f02.x + float(xa.z) * f02.y + float(xa.y) * f13.x + float(xa.w) * f13.y;
}
#endif
// scale of word c of row rg (the decode's power-of-two factor folded in)
inline float wscale(device const uchar* scales, ulong rg, uint gpr, uint c, float post) {
#if MODE == 0
    return e4m3b(uint(scales[rg * gpr + c / 2])) * post * 16384.0f;
#else
    return e8m0b(uint(scales[rg * gpr + c / 8])) * 256.0f;
#endif
}
kernel void moe_act3(device const bfloat* x [[buffer(0)]], device const uint* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device const float* gscale [[buffer(3)]], device const int* inds [[buffer(4)]], device bfloat* act [[buffer(5)]],
                     constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]],
                     constant float& gcap [[buffer(9)]], constant float& ucap [[buffer(10)]], constant uint& SH [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    if (n0 >= N) return;
    const uint e = uint(inds[pair]);
    const uint wpr = K / VPW, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = x + (ulong)(pair / TOPK) * K;
    const ulong rbase = (ulong)e * 2 * N + 2 * n0;          // rows: gate(n0), up(n0), gate(n0+1), up(n0+1), ...
    float acc[2 * SGR];
    for (uint r = 0; r < 2 * SGR; r++) acc[r] = 0;
    for (uint j = lane; j < 2 * SGR * wpr; j += 32) {
        const uint r = j / wpr, c = j - r * wpr;
        const ulong rg = rbase + r;
        const float d = dotw(ldw(w, rg * wpr + c, SH), xm + c * VPW) * wscale(scales, rg, gpr, c, post);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 2 * SGR; q++) acc[q] += q == r ? d : 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < SGR; r++) {
        const float g0 = simd_sum(acc[2 * r]), u0 = simd_sum(acc[2 * r + 1]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) {
            const float g = bfr_(g0), u = bfr_(u0);
            act[(ulong)pair * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
        }
    }
}
kernel void moe_down3(device const bfloat* act [[buffer(0)]], device const uint* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                      device const float* gscale [[buffer(3)]], device const int* inds [[buffer(4)]], device bfloat* y [[buffer(5)]],
                      constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]], constant uint& SH [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    if (n0 >= N) return;
    const uint e = uint(inds[pair]);
    const uint wpr = K / VPW, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = act + (ulong)pair * K;
    const ulong rbase = (ulong)e * N + n0;
    float acc[SGR];
    for (uint r = 0; r < SGR; r++) acc[r] = 0;
    for (uint j = lane; j < SGR * wpr; j += 32) {
        const uint r = j / wpr, c = j - r * wpr;
        const ulong rg = rbase + r;
        const float d = dotw(ldw(w, rg * wpr + c, SH), xm + c * VPW) * wscale(scales, rg, gpr, c, post);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < SGR; q++) acc[q] += q == r ? d : 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < SGR; r++) {
        const float a = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) y[(ulong)pair * N + n] = bfloat(a);
    }
}

// ---------------- routed experts, v4: 16-byte aligned code loads (experts copied to aligned buffers at load) ----------------
// Same decode as v3; each lane takes one uint4 (32 nvfp4 / 16 mxfp8 codes) of the flattened rows of its simdgroup.
// Rows per simdgroup (SGR) are picked by the launcher so that the flattened count is a multiple of 32.
inline float dotq(uint4 q, device const bfloat* x, device const uchar* srow, uint c4, float post) {
#if MODE == 0
    const float s0 = e4m3b(uint(srow[c4 * 2])) * post * 16384.0f, s1 = e4m3b(uint(srow[c4 * 2 + 1])) * post * 16384.0f;
    return (dotw(q.x, x) + dotw(q.y, x + 8)) * s0 + (dotw(q.z, x + 16) + dotw(q.w, x + 24)) * s1;
#else
    const float s = e8m0b(uint(srow[c4 / 2])) * 256.0f;
    return (dotw(q.x, x) + dotw(q.y, x + 4) + dotw(q.z, x + 8) + dotw(q.w, x + 12)) * s;
#endif
}
// router top-k (router_topk2's selection: score + bias, lowest index on ties; weights = raw scores / their sum * rs) of
// row `row`, computed by one simdgroup; returns the expert of `slot` and optionally publishes inds / wts of the row.
inline uint route_topk(device const float* sc, device const float* bias, uint E, uint TOPK, float rsc, uint row, uint slot, uint lane,
                       bool publish, device int* inds, device float* wts) {
    sc += row * E;
    const uint per = (E + 31) / 32;
    float v[8];
    for (uint i = 0; i < 8; i++) { const uint e = lane * per + i; v[i] = (i < per && e < E) ? sc[e] + bias[e] : -INFINITY; }
    float sum = 0; uint mine = 0; float wk[16]; uint ik[16];
    for (uint k = 0; k < TOPK; k++) {
        float lb = -INFINITY; uint li = 0;
        for (uint i = 0; i < per; i++) if (v[i] > lb) { lb = v[i]; li = i; }
        const float gb = simd_max(lb);
        const uint best = simd_min(lb == gb ? lane * per + li : 0xffffffffu);
        if (lane == best / per) { for (uint i = 0; i < per; i++) if (i == best % per) v[i] = -INFINITY; }
        const float raw = sc[best];
        sum += raw; wk[k] = raw; ik[k] = best;
        if (k == slot) mine = best;
    }
    if (publish && lane == 0) for (uint k = 0; k < TOPK; k++) { inds[row * TOPK + k] = int(ik[k]); wts[row * TOPK + k] = wk[k] / sum * rsc; }
    return mine;
}
kernel void moe_act4(device const bfloat* x [[buffer(0)]], device const uint4* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                     device const float* gscale [[buffer(3)]], device int* inds [[buffer(4)]], device bfloat* act [[buffer(5)]],
                     constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]],
                     constant float& gcap [[buffer(9)]], constant float& ucap [[buffer(10)]],
                     device const float* rsco [[buffer(11)]], device const float* rbias [[buffer(12)]], device float* rwts [[buffer(13)]],
                     constant uint& FUSE [[buffer(14)]], constant uint& E [[buffer(15)]], constant float& rsc [[buffer(16)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    // FUSE: the router's top-k runs here (every simdgroup for its own pair; threadgroup (0, row's first pair) publishes)
    const uint e = FUSE ? route_topk(rsco, rbias, E, TOPK, rsc, pair / TOPK, pair % TOPK, lane, tg.x == 0 && sg == 0 && pair % TOPK == 0, inds, rwts)
                        : uint(inds[pair]);
    if (n0 >= N) return;
    const uint wpr = K / (VPW * 4), gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = x + (ulong)(pair / TOPK) * K;
    const ulong rbase = (ulong)e * 2 * N + 2 * n0;
    float acc[2 * SGR];
    for (uint r = 0; r < 2 * SGR; r++) acc[r] = 0;
    #pragma clang loop unroll(full)
    for (uint j0 = 0; j0 < 2 * SGR * wpr; j0 += 32) {
        const uint j = j0 + lane;
        if (j < 2 * SGR * wpr) {
            const uint r = j / wpr, c = j - r * wpr;
            const ulong rg = rbase + r;
            const float d = dotq(w[rg * wpr + c], xm + c * VPW * 4, scales + rg * gpr, c, post);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 2 * SGR; q++) acc[q] += q == r ? d : 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < SGR; r++) {
        const float g0 = simd_sum(acc[2 * r]), u0 = simd_sum(acc[2 * r + 1]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) {
            const float g = bfr_(g0), u = bfr_(u0);
            act[(ulong)pair * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
        }
    }
}
kernel void moe_down4(device const bfloat* act [[buffer(0)]], device const uint4* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                      device const float* gscale [[buffer(3)]], device const int* inds [[buffer(4)]], device bfloat* y [[buffer(5)]],
                      constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]], constant uint& TOPK [[buffer(8)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tg.y, n0 = (tg.x * NSG + sg) * SGR;
    if (n0 >= N) return;
    const uint e = uint(inds[pair]);
    const uint wpr = K / (VPW * 4), gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    device const bfloat* xm = act + (ulong)pair * K;
    const ulong rbase = (ulong)e * N + n0;
    float acc[SGR];
    for (uint r = 0; r < SGR; r++) acc[r] = 0;
    #pragma clang loop unroll(full)
    for (uint j0 = 0; j0 < SGR * wpr; j0 += 32) {
        const uint j = j0 + lane;
        if (j < SGR * wpr) {
            const uint r = j / wpr, c = j - r * wpr;
            const ulong rg = rbase + r;
            const float d = dotq(w[rg * wpr + c], xm + c * VPW * 4, scales + rg * gpr, c, post);
            #pragma clang loop unroll(full)
            for (uint q = 0; q < SGR; q++) acc[q] += q == r ? d : 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < SGR; r++) {
        const float a = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) y[(ulong)pair * N + n] = bfloat(a);
    }
}

// ---------------- attention-residual mixer, v2: one pass, one reduction ----------------
// keys = rms_norm(states), scores = keys . query * H^-0.5, out = softmax(scores) . keys. 256 threads accumulate every
// state's sum of squares and raw query dot at once (rms factors out of the dot), one threadgroup reduction for all 2N.
kernel void attn_res2(device const bfloat* s0 [[buffer(0)]], device const bfloat* s1 [[buffer(1)]], device const bfloat* s2 [[buffer(2)]],
                      device const bfloat* s3 [[buffer(3)]], device const bfloat* partial [[buffer(4)]], device const float* query [[buffer(5)]],
                      device float* out [[buffer(6)]], constant uint& N [[buffer(7)]], constant uint& H [[buffer(8)]], constant uint& Q [[buffer(9)]],
                      constant float& eps [[buffer(10)]], constant uint& T [[buffer(11)]], uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // rows: states are [T][H] (row t at + t*H), out is [Q][T][H]
    const uint qq = tg2.x, row = tg2.y;
    s0 += row * H; s1 += row * H; s2 += row * H; s3 += row * H; partial += row * H;
    out += (ulong)(qq * T + row) * H - (ulong)qq * H;
    threadgroup float red[8][10];
    threadgroup float wr[5];
    float ss[5] = {0, 0, 0, 0, 0}, dt[5] = {0, 0, 0, 0, 0};
    device const float* qv = query + qq * H;
    for (uint i = tid; i < H; i += 256) {
        const float q = qv[i];
        for (uint s = 0; s < 5; s++) { if (s >= N) break; const float f = float(st_ptr(s0, s1, s2, s3, partial, s, N)[i]); ss[s] += f * f; dt[s] += f * q; }
    }
    for (uint s = 0; s < 5; s++) { const float a = simd_sum(ss[s]), b = simd_sum(dt[s]); if (lane == 0) { red[sg][s] = a; red[sg][5 + s] = b; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rms[5], sc[5], mx = -INFINITY, sum = 0;
        for (uint s = 0; s < N; s++) {
            float a = 0, b = 0; for (uint g = 0; g < 8; g++) { a += red[g][s]; b += red[g][5 + s]; }
            rms[s] = rsqrt(a / float(H) + eps); sc[s] = b * rms[s] * rsqrt(float(H)); mx = fmax(mx, sc[s]);
        }
        for (uint s = 0; s < N; s++) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
        for (uint s = 0; s < N; s++) wr[s] = sc[s] / sum * rms[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H; i += 256) {
        float o = 0;
        for (uint s = 0; s < 5; s++) { if (s >= N) break; o += wr[s] * float(st_ptr(s0, s1, s2, s3, partial, s, N)[i]); }
        out[qq * H + i] = o;
    }
}


// attention-residual mixer v3 (H = 2304): 576 threads, each holds one 4-wide slice of every state in registers (one
// round of loads), one reduction for all 2N sums, the output from the same registers.
kernel void attn_res3(device const bfloat* s0 [[buffer(0)]], device const bfloat* s1 [[buffer(1)]], device const bfloat* s2 [[buffer(2)]],
                      device const bfloat* s3 [[buffer(3)]], device const bfloat* partial [[buffer(4)]], device const float* query [[buffer(5)]],
                      device float* out [[buffer(6)]], constant uint& N [[buffer(7)]], constant uint& H [[buffer(8)]], constant uint& Q [[buffer(9)]],
                      constant float& eps [[buffer(10)]], constant uint& T [[buffer(11)]], uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint qq = tg2.x, row = tg2.y;
    threadgroup float red[18][10];
    threadgroup float wr[5];
    const uint i4 = tid * 4;
    const float4 q = *(device const float4*)(query + qq * H + i4);
    float4 f[5];
    float ss[5], dt[5];
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 5; s++) {
        device const bfloat* sp = st_ptr(s0, s1, s2, s3, partial, s, N) + (ulong)row * H + i4;
        f[s] = s < N ? float4(*(device const vec<bfloat, 4>*)sp) : float4(0);
    }
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 5; s++) { ss[s] = dot(f[s], f[s]); dt[s] = dot(f[s], q); }
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 5; s++) { const float a = simd_sum(ss[s]), b = simd_sum(dt[s]); if (lane == 0) { red[sg][s] = a; red[sg][5 + s] = b; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rms[5], sc[5], mx = -INFINITY, sum = 0;
        for (uint s = 0; s < N; s++) {
            float a = 0, b = 0; for (uint g = 0; g < 18; g++) { a += red[g][s]; b += red[g][5 + s]; }
            rms[s] = rsqrt(a / float(H) + eps); sc[s] = b * rms[s] * rsqrt(float(H)); mx = fmax(mx, sc[s]);
        }
        for (uint s = 0; s < N; s++) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
        for (uint s = 0; s < N; s++) wr[s] = sc[s] / sum * rms[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 o = 0;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 5; s++) if (s < N) o += wr[s] * f[s];
    *(device float4*)(out + ((ulong)qq * T + row) * H + i4) = o;
}

// ---------------- decode attention, v2 (one query row, fused band / window / tau / sink) ----------------
// grid (24 heads, NSPLIT key splits), 8 simdgroups per threadgroup, each an online softmax over a strided subset of the
// split's keys; the simdgroups merge in threadgroup memory and write one (max, sum, acc[128]) partial per split.
// score(j) = q.k_j * scale + tau * band[h][qpos - j] (distance < EXT, else 0); sliding layers see the last `sliding` keys.
#define AD_HD 128
#define AD_GQA 3
kernel void attn_dec2(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                      device const float* band [[buffer(3)]], device float* part [[buffer(4)]],
                      constant uint& S0 [[buffer(5)]], constant uint& EXT [[buffer(6)]], constant uint& sliding [[buffer(7)]],
                      constant float& alpha [[buffer(8)]], constant float& scale [[buffer(9)]], constant uint& NSPLIT [[buffer(10)]],
                      constant uint& T [[buffer(11)]], constant float& floor_n [[buffer(12)]], constant uint& KM [[buffer(13)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // row r of a T-row block sits at position S0 - 1 + r (S0 = keys visible to row 0) and sees the keys up to itself
    threadgroup float tm[8], tl[8], tacc[8][AD_HD];
    const uint h = tg.x, split = tg.y, row = tg.z, kvh = h / AD_GQA;
    const uint S = S0 + row;
    const int qpos = int(S) - 1;
    // global layers: q and the band scale by log-tau of the 1-based position (alpha = 0 on sliding layers)
    const float tau = 1.0f + alpha * log(fmax(float(S) / floor_n, 1.0f));
    q += row * 24 * AD_HD; band += row * EXT; part += (ulong)row * 24 * NSPLIT * (AD_HD + 2);
    const uint lo = sliding > 0 && S > sliding ? S - sliding : 0;
    const uint n = S - lo, per = (n + NSPLIT - 1) / NSPLIT;
    const uint j0 = lo + split * per, j1 = min(S, j0 + per);
    float qv[4];
    for (uint d = 0; d < 4; d++) qv[d] = float(q[h * AD_HD + lane * 4 + d]);
    float m = -INFINITY, l = 0, acc[4] = {0, 0, 0, 0};
    for (uint j = j0 + sg; j < j1; j += 8) {
        device const bfloat* kr = kc + ((ulong)(j & KM) * 8 + kvh) * AD_HD + lane * 4;
        float dot = 0;
        for (uint d = 0; d < 4; d++) dot += qv[d] * float(kr[d]);
        float sc = simd_sum(dot) * scale;
        const uint dist = uint(qpos - int(j));
        if (dist < EXT) sc += band[h * T * EXT + dist];
        sc *= tau;
        const float mn = fmax(m, sc), corr = exp(m - mn), e = exp(sc - mn);
        l = l * corr + e;
        device const bfloat* vr = vc + ((ulong)(j & KM) * 8 + kvh) * AD_HD + lane * 4;
        for (uint d = 0; d < 4; d++) acc[d] = acc[d] * corr + e * float(vr[d]);
        m = mn;
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (uint d = 0; d < 4; d++) tacc[sg][lane * 4 + d] = acc[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (uint g = 0; g < 8; g++) M = fmax(M, tm[g]);
        float L = 0, o[4] = {0, 0, 0, 0};
        for (uint g = 0; g < 8; g++) {
            const float w = tm[g] == -INFINITY ? 0.0f : exp(tm[g] - M);
            L += tl[g] * w;
            for (uint d = 0; d < 4; d++) o[d] += tacc[g][lane * 4 + d] * w;
        }
        device float* pp = part + ((ulong)h * NSPLIT + split) * (AD_HD + 2);
        if (lane == 0) { pp[0] = M; pp[1] = L; }
        for (uint d = 0; d < 4; d++) pp[2 + lane * 4 + d] = o[d];
    }
}

// decode attention v3: threadgroup = (kv head, key split), simdgroup = block row; each simdgroup serves the 3 query
// heads of the kv head (GQA) for its row, so a key / value is read from memory once per threadgroup instead of once
// per (query head, row). Same scoring as attn_dec2 (band, log-tau, causal limit per row, sliding window); one online
// softmax per (row, head), partials in attn_dec2's layout (combined by attn_dec2_combine).
kernel void attn_dec3(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                      device const float* band [[buffer(3)]], device float* part [[buffer(4)]],
                      constant uint& S0 [[buffer(5)]], constant uint& EXT [[buffer(6)]], constant uint& sliding [[buffer(7)]],
                      constant float& alpha [[buffer(8)]], constant float& scale [[buffer(9)]], constant uint& NSPLIT [[buffer(10)]],
                      constant uint& T [[buffer(11)]], constant float& floor_n [[buffer(12)]], constant uint& KM [[buffer(13)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.x, split = tg.y, row = sg;
    if (row >= T) return;
    // split ranges over the keys visible to the LAST row (all rows share the partition, as the combine expects)
    const uint Smax = S0 + T - 1;
    const uint lo_all = sliding > 0 && S0 > sliding ? S0 - sliding : 0;
    const uint n_all = Smax - lo_all, per = (n_all + NSPLIT - 1) / NSPLIT;
    const uint j0 = lo_all + split * per, j1 = min(Smax, j0 + per);
    const uint S = S0 + row;
    const int qpos = int(S) - 1;
    const uint lo = sliding > 0 && S > sliding ? S - sliding : 0;
    const float tau = 1.0f + alpha * log(fmax(float(S) / floor_n, 1.0f));
    float4 qv[3], acc[3];
    float m[3], l[3];
    for (uint j = 0; j < 3; j++) {
        device const bfloat* qp = q + ((ulong)row * 24 + kvh * 3 + j) * AD_HD + lane * 4;
        qv[j] = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        acc[j] = 0; m[j] = -INFINITY; l[j] = 0;
    }
    const uint jb = max(j0, lo), je = min(j1, S);
    // 4 keys per step: their K / V loads are issued together (one memory latency per 4 keys)
    for (uint key0 = jb; key0 < je; key0 += 4) {
        float4 kk[4], vv[4];
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4; u++) {
            const uint key = min(key0 + u, je - 1);
            kk[u] = float4(*(device const vec<bfloat, 4>*)(kc + ((ulong)(key & KM) * 8 + kvh) * AD_HD + lane * 4));
            vv[u] = float4(*(device const vec<bfloat, 4>*)(vc + ((ulong)(key & KM) * 8 + kvh) * AD_HD + lane * 4));
        }
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4; u++) {
            const uint key = key0 + u;
            if (key >= je) break;
            const uint dist = uint(qpos - int(key));
            for (uint j = 0; j < 3; j++) {
                float sc = simd_sum(dot(qv[j], kk[u])) * scale;
                if (dist < EXT) sc += band[((ulong)(kvh * 3 + j) * T + row) * EXT + dist];
                sc *= tau;
                const float mn = fmax(m[j], sc), corr = exp(m[j] - mn), e = exp(sc - mn);
                l[j] = l[j] * corr + e; acc[j] = acc[j] * corr + e * vv[u]; m[j] = mn;
            }
        }
    }
    for (uint j = 0; j < 3; j++) {
        device float* pp = part + (((ulong)row * 24 + kvh * 3 + j) * NSPLIT + split) * (AD_HD + 2);
        if (lane == 0) { pp[0] = m[j]; pp[1] = l[j]; }
        pp[2 + lane * 4] = acc[j].x; pp[3 + lane * 4] = acc[j].y; pp[4 + lane * 4] = acc[j].z; pp[5 + lane * 4] = acc[j].w;
    }
}

// decode attention v4 (long contexts): attn_dec3's threadgroup / partial layout, but one LANE per key: 32 keys per step,
// each lane dots its key with the 3 query heads (queries in threadgroup memory, no per-key reduction), one softmax
// update per 32-key block, then O += P V with the probabilities broadcast and each lane owning 4 dims.
kernel void attn_dec4(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                      device const float* band [[buffer(3)]], device float* part [[buffer(4)]],
                      constant uint& S0 [[buffer(5)]], constant uint& EXT [[buffer(6)]], constant uint& sliding [[buffer(7)]],
                      constant float& alpha [[buffer(8)]], constant float& scale [[buffer(9)]], constant uint& NSPLIT [[buffer(10)]],
                      constant uint& T [[buffer(11)]], constant float& floor_n [[buffer(12)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.x, split = tg.y, row = sg;
    threadgroup float qs[16][3][AD_HD];
    if (row >= T) return;
    const uint Smax = S0 + T - 1;
    const uint lo_all = sliding > 0 && S0 > sliding ? S0 - sliding : 0;
    const uint n_all = Smax - lo_all, per = (n_all + NSPLIT - 1) / NSPLIT;
    const uint j0 = lo_all + split * per, j1 = min(Smax, j0 + per);
    const uint S = S0 + row;
    const int qpos = int(S) - 1;
    const uint lo = sliding > 0 && S > sliding ? S - sliding : 0;
    const float tau = 1.0f + alpha * log(fmax(float(S) / floor_n, 1.0f));
    for (uint j = 0; j < 3; j++)
        for (uint d = lane; d < AD_HD; d += 32) qs[row][j][d] = float(q[((ulong)row * 24 + kvh * 3 + j) * AD_HD + d]) * scale;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc[3] = {0, 0, 0};
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    const uint jb = max(j0, lo), je = min(j1, S);
    for (uint key0 = jb; key0 < je; key0 += 32) {
        const uint key = key0 + lane;
        const bool ok = key < je;
        float s3[3] = {0, 0, 0};
        if (ok) {
            device const vec<bfloat, 4>* kr = (device const vec<bfloat, 4>*)(kc + ((ulong)key * 8 + kvh) * AD_HD);
            for (uint d4 = 0; d4 < AD_HD / 4; d4++) {
                const float4 kk = float4(kr[d4]);
                for (uint j = 0; j < 3; j++) s3[j] += dot(kk, *(threadgroup const float4*)&qs[row][j][d4 * 4]);
            }
        }
        const uint dist = uint(qpos - int(key));
        float p3[3];
        for (uint j = 0; j < 3; j++) {
            float sc = s3[j];
            if (ok && dist < EXT) sc += band[((ulong)(kvh * 3 + j) * T + row) * EXT + dist];
            sc = ok ? sc * tau : -INFINITY;
            const float bm = simd_max(sc), mn = fmax(m[j], bm);
            const float corr = mn == -INFINITY ? 1.0f : exp(m[j] - mn);
            p3[j] = ok ? exp(sc - mn) : 0.0f;
            l[j] = l[j] * corr + simd_sum(p3[j]); acc[j] *= corr; m[j] = mn;
        }
        const uint nk = min(32u, je - key0);
        for (uint u = 0; u < nk; u++) {
            const float4 vv = float4(*(device const vec<bfloat, 4>*)(vc + ((ulong)(key0 + u) * 8 + kvh) * AD_HD + lane * 4));
            for (uint j = 0; j < 3; j++) acc[j] += simd_shuffle(p3[j], u) * vv;
        }
    }
    for (uint j = 0; j < 3; j++) {
        device float* pp = part + (((ulong)row * 24 + kvh * 3 + j) * NSPLIT + split) * (AD_HD + 2);
        if (lane == 0) { pp[0] = m[j]; pp[1] = l[j]; }
        pp[2 + lane * 4] = acc[j].x; pp[3 + lane * 4] = acc[j].y; pp[4 + lane * 4] = acc[j].z; pp[5 + lane * 4] = acc[j].w;
    }
}

// merge the splits of every head plus the sink logit (an extra key with zero value) -> out [24 * 128] bf16
kernel void attn_dec2_combine(device const float* part [[buffer(0)]], device const bfloat* sink [[buffer(1)]], device bfloat* out [[buffer(2)]],
                              constant uint& NSPLIT [[buffer(3)]], device const bfloat* gate [[buffer(4)]], constant uint& HAS_GATE [[buffer(5)]],
                              uint2 hr [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = hr.x, row = hr.y;
    part += (ulong)row * 24 * NSPLIT * (AD_HD + 2); sink += row * 24; out += row * 24 * AD_HD;
    float M = float(sink[h]);
    for (uint s = 0; s < NSPLIT; s++) M = fmax(M, part[((ulong)h * NSPLIT + s) * (AD_HD + 2)]);
    float L = exp(float(sink[h]) - M), o[4] = {0, 0, 0, 0};
    for (uint s = 0; s < NSPLIT; s++) {
        device const float* pp = part + ((ulong)h * NSPLIT + s) * (AD_HD + 2);
        const float w = pp[0] == -INFINITY ? 0.0f : exp(pp[0] - M);
        L += pp[1] * w;
        for (uint d = 0; d < 4; d++) o[d] += pp[2 + lane * 4 + d] * w;
    }
    // with HAS_GATE: the output gate (gate_mul's math, both roundings) is applied here
    for (uint d = 0; d < 4; d++) {
        const uint i = h * AD_HD + lane * 4 + d;
        const float a = float(bfloat(o[d] / L));
        out[i] = HAS_GATE ? bfloat(a * (1.0f / (1.0f + exp(-float(gate[row * 24 * AD_HD + i]))))) : bfloat(a);
    }
}


// ---------------- loop controller, v2: two parallel phases ----------------
// phase 1 (LC_G threadgroups): each recomputes the two RMS factors, then reduces its slice of the 2H rows of `down` for
// all R rank outputs -> part[g][R]. phase 2: hidden = sum of the partials; out = (1 - tanh(h.forget)) x + tanh(h.gain) msg.
#define LC_G 36
kernel void loop_hid(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* down [[buffer(2)]],
                     device float* part [[buffer(3)]], constant uint& H [[buffer(4)]], constant uint& R [[buffer(5)]], constant float& eps [[buffer(6)]],
                     uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, row = gg.y;
    x += row * H; msg += row * H; part += row * LC_G * R;
    threadgroup float red[2][8], rmsv[2], acc_t[256];
    float a = 0, b = 0;
    for (uint i = tid; i < H; i += 256) { a += x[i] * x[i]; b += msg[i] * msg[i]; }
    a = simd_sum(a); b = simd_sum(b);
    if (lane == 0) { red[0][sg] = a; red[1][sg] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2) { float t = 0; for (uint k = 0; k < 8; k++) t += red[tid][k]; rmsv[tid] = rsqrt(t / float(H) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (2 * H + LC_G - 1) / LC_G, lo = g * per, hi = min(2 * H, lo + per);
    const uint cpr = 256 / R, rr = tid % R, cc = tid / R;
    float acc = 0;
    for (uint idx = lo + cc; idx < hi; idx += cpr) {
        const uint s = idx >= H ? 1u : 0u, i = idx - s * H;
        acc += (s == 0 ? x[i] : msg[i]) * rmsv[s] * down[(ulong)idx * R + rr];
    }
    acc_t[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) { float t = 0; for (uint c = 0; c < cpr; c++) t += acc_t[c * R + tid]; part[g * R + tid] = t; }
}
kernel void loop_out(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* gf [[buffer(2)]],
                     device const float* part [[buffer(3)]], device float* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& R [[buffer(6)]],
                     uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint g = gg.x, row = gg.y;
    x += row * H; msg += row * H; part += row * LC_G * R; out += row * H;
    threadgroup float hid[128];
    if (tid < R) { float t = 0; for (uint k = 0; k < LC_G; k++) t += part[k * R + tid]; hid[tid] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = g * 256 + tid;
    if (i >= H) return;
    float gain = 0, forget = 0;
    for (uint r = 0; r < R; r++) { gain += hid[r] * gf[r * 2 * H + i]; forget += hid[r] * gf[r * 2 * H + H + i]; }
    out[i] = (1.0f - precise::tanh(forget)) * x[i] + precise::tanh(gain) * msg[i];
}


// ---------------- loop controller, v3 (R = 64): 48 dot groups + 72 output groups ----------------
// loop_hid3: group g (< 24: rows of x, else rows of msg) reduces its 96 rows of `down` for all 64 rank outputs and the
// sum of squares of its 96 input values -> part[g][65] (raw dots; the RMS factors are applied in loop_out3).
// loop_out3: hid = rms_x * sum_{g<24} dot + rms_m * sum_{g>=24} dot; 32 outputs per threadgroup, the rank split over
// the 8 simdgroups. out = (1 - tanh(h.forget)) x + tanh(h.gain) msg.
#define LC3_G 48
kernel void loop_hid3(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* down [[buffer(2)]],
                      device float* part [[buffer(3)]], constant uint& H [[buffer(4)]],
                      uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, row = gg.y;
    const uint per = 2 * H / LC3_G, lo = g * per, s = lo >= H ? 1u : 0u;
    device const float* src = (s == 0 ? x : msg) + row * H + (lo - s * H);
    part += (row * LC3_G + g) * 65;
    threadgroup float acc_t[256], red[8];
    const uint rr = tid & 63, cc = tid >> 6;
    // per = 96 rows: 24 per thread, all loads issued before the FMAs (latency-bound otherwise)
    float dv[24], sv[24];
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 24; q++) { const uint j = cc + 4 * q; dv[q] = j < per ? down[(ulong)(lo + j) * 64 + rr] : 0.0f; sv[q] = j < per ? src[j] : 0.0f; }
    float acc = 0;
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 24; q++) acc += sv[q] * dv[q];
    acc_t[tid] = acc;
    float q = 0;
    for (uint j = tid; j < per; j += 256) q += src[j] * src[j];
    q = simd_sum(q);
    if (lane == 0) red[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) part[tid] = acc_t[tid] + acc_t[64 + tid] + acc_t[128 + tid] + acc_t[192 + tid];
    if (tid == 64) { float t = 0; for (uint k = 0; k < 8; k++) t += red[k]; part[64] = t; }
}
kernel void loop_out3(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* gf [[buffer(2)]],
                      device const float* part [[buffer(3)]], device float* out [[buffer(4)]], constant uint& H [[buffer(5)]],
                      constant float& eps [[buffer(6)]],
                      uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, row = gg.y;
    x += row * H; msg += row * H; part += row * LC3_G * 65; out += row * H;
    threadgroup float dsum[4][2][64], ssq[2], hid[64], red[2][8][32];
    {   // partial reduce: thread (q = tid / 64, r = tid % 64) sums 12 groups of one half
        const uint r = tid & 63, q = tid >> 6;
        float a = 0, b = 0;
        for (uint k = q * 6; k < q * 6 + 6; k++) { a += part[k * 65 + r]; b += part[(24 + k) * 65 + r]; }
        dsum[q][0][r] = a; dsum[q][1][r] = b;
        if (tid < 2) { float t = 0; for (uint k = 0; k < 24; k++) t += part[(tid * 24 + k) * 65 + 64]; ssq[tid] = rsqrt(t / float(H) + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        const float a = dsum[0][0][tid] + dsum[1][0][tid] + dsum[2][0][tid] + dsum[3][0][tid];
        const float b = dsum[0][1][tid] + dsum[1][1][tid] + dsum[2][1][tid] + dsum[3][1][tid];
        hid[tid] = a * ssq[0] + b * ssq[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = g * 32 + lane;
    float gain = 0, forget = 0;
    if (i < H) {
        float gv[8], fv[8];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; q++) { const uint r = sg * 8 + q; gv[q] = gf[r * 2 * H + i]; fv[q] = gf[r * 2 * H + H + i]; }
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; q++) { gain += hid[sg * 8 + q] * gv[q]; forget += hid[sg * 8 + q] * fv[q]; }
    }
    red[0][sg][lane] = gain; red[1][sg][lane] = forget;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && i < H) {
        float ga = 0, fo = 0;
        for (uint k = 0; k < 8; k++) { ga += red[0][k][lane]; fo += red[1][k][lane]; }
        out[i] = (1.0f - precise::tanh(fo)) * x[i] + precise::tanh(ga) * msg[i];
    }
}

// ---------------- router, v2: parallel logits, then one simdgroup top-k ----------------
kernel void router_logits(device const bfloat* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* sc [[buffer(2)]],
                          constant uint& H [[buffer(3)]], constant uint& E [[buffer(4)]],
                          uint2 gg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, row = gg.y;
    x += row * H; sc += row * E;
    const uint j = g * 4 + sg;
    if (j >= E) return;
    float acc = 0;
    for (uint i = lane; i < H; i += 32) acc += float(x[i]) * w[(ulong)j * H + i];
    const float t = simd_sum(acc);
    if (lane == 0) sc[j] = 1.0f / (1.0f + exp(-t));
}
// router v3: one threadgroup (256 threads) per expert; the expert's weight row (H f32) is loaded once, all loads in flight
// together (H / 1024 float4 per thread), reused for every row; one reduction per row. sc[row][e] = sigmoid(w_e . x_row).
kernel void router_logits3(device const bfloat* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* sc [[buffer(2)]],
                           constant uint& H [[buffer(3)]], constant uint& E [[buffer(4)]], constant uint& T [[buffer(5)]],
                           uint e [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[16][8];
    const uint n4 = H / 4;   // float4 per row (576)
    float4 wv[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; k++) { const uint i = tid + k * 256; wv[k] = i < n4 ? w[(ulong)e * n4 + i] : float4(0); }
    for (uint r = 0; r < T; r++) {
        device const bfloat* xr = x + (ulong)r * H;
        float acc = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; k++) {
            const uint i = tid + k * 256;
            if (i < n4) { const vec<bfloat, 4> xv = *(device const vec<bfloat, 4>*)(xr + i * 4); acc += dot(wv[k], float4(xv)); }
        }
        acc = simd_sum(acc);
        if (lane == 0) red[r][sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float t = 0;
        for (uint k = 0; k < 8; k++) t += red[tid][k];
        sc[tid * E + e] = 1.0f / (1.0f + exp(-t));
    }
}
// router v3 with the MLP RMSNorm fused: each expert's threadgroup normalizes the f32 rows itself (rmsnorm_f32's math:
// bf16(bf16(h * rinv) * w)); threadgroup 0 also writes the normalized rows (the experts' input).
kernel void router_norm3(device const float* h [[buffer(0)]], device const float4* w [[buffer(1)]], device float* sc [[buffer(2)]],
                         constant uint& H [[buffer(3)]], constant uint& E [[buffer(4)]], constant uint& T [[buffer(5)]],
                         device const bfloat* nw [[buffer(6)]], device bfloat* xn [[buffer(7)]], constant float& eps [[buffer(8)]],
                         uint e [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[64][8], rs[8];   // batch set: up to 64 verify rows
    const uint n4 = H / 4;
    float4 wv[3], gw[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; k++) {
        const uint i = tid + k * 256;
        wv[k] = i < n4 ? w[(ulong)e * n4 + i] : float4(0);
        gw[k] = i < n4 ? float4(*(device const vec<bfloat, 4>*)(nw + i * 4)) : float4(0);
    }
    for (uint r = 0; r < T; r++) {
        device const float4* hr = (device const float4*)(h + (ulong)r * H);
        float4 hv[3];
        float ss = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; k++) { const uint i = tid + k * 256; hv[k] = i < n4 ? hr[i] : float4(0); ss += dot(hv[k], hv[k]); }
        ss = simd_sum(ss);
        if (lane == 0) rs[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rinv = rsqrt((rs[0] + rs[1] + rs[2] + rs[3] + rs[4] + rs[5] + rs[6] + rs[7]) / float(H) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; k++) {
            const uint i = tid + k * 256;
            if (i < n4) {
                const float4 x = float4(vec<bfloat, 4>(float4(vec<bfloat, 4>(hv[k] * rinv)) * gw[k]));
                if (e == 0) *(device vec<bfloat, 4>*)(xn + (ulong)r * H + i * 4) = vec<bfloat, 4>(x);
                acc += dot(wv[k], x);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) red[r][sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float t = 0;
        for (uint k = 0; k < 8; k++) t += red[tid][k];
        sc[tid * E + e] = 1.0f / (1.0f + exp(-t));
    }
}
kernel void router_topk2(device const float* sc [[buffer(0)]], device const float* bias [[buffer(1)]], device int* inds [[buffer(2)]],
                         device float* wts [[buffer(3)]], constant uint& E [[buffer(4)]], constant uint& TOPK [[buffer(5)]], constant float& rs [[buffer(6)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    sc += row * E; inds += row * TOPK; wts += row * TOPK;
    const uint per = (E + 31) / 32;
    float v[16];
    for (uint i = 0; i < 16; i++) { const uint e = lane * per + i; v[i] = (i < per && e < E) ? sc[e] + bias[e] : -INFINITY; }
    float sum = 0;
    for (uint k = 0; k < TOPK; k++) {
        float lb = -INFINITY; uint li = 0;
        for (uint i = 0; i < per; i++) if (v[i] > lb) { lb = v[i]; li = i; }
        const float gb = simd_max(lb);
        const uint best = simd_min(lb == gb ? lane * per + li : 0xffffffffu);
        if (lane == best / per) { for (uint i = 0; i < per; i++) if (i == best % per) v[i] = -INFINITY; }
        if (lane == 0) { inds[k] = int(best); wts[k] = sc[best]; sum += sc[best]; }
    }
    if (lane == 0) for (uint k = 0; k < TOPK; k++) wts[k] = wts[k] / sum * rs;
}


// ---------------- routed experts, expert-ordered (multi-row: verify blocks and prefill chunks) ----------------
// plan: per expert the number of (row, slot) pairs routed to it, its offset, and the pair indices in pair order.
kernel void moe_plan(device const int* inds [[buffer(0)]], device uint* cnt [[buffer(1)]], device uint* off [[buffer(2)]],
                     device uint* list [[buffer(3)]], constant uint& P [[buffer(4)]], constant uint& E [[buffer(5)]],
                     uint e [[thread_index_in_threadgroup]]) {
    threadgroup uint c[512];
    uint n = 0;
    if (e < E) for (uint p = 0; p < P; p++) n += uint(inds[p]) == e;
    if (e < E) c[e] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e >= E) return;
    uint o = 0;
    for (uint j = 0; j < e; j++) o += c[j];
    cnt[e] = n; off[e] = o;
    uint w = o;
    for (uint p = 0; p < P; p++) if (uint(inds[p]) == e) list[w++] = p;
}

#ifndef MAXP
#define MAXP 16
#endif
// gate + up + softcapped SwiGLU for every pair of expert tg.y; SGR output rows per simdgroup, weights decoded once per chunk
kernel void moe_act_e(device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                      device const float* gscale [[buffer(3)]], device const uint* cnt [[buffer(4)]], device const uint* off [[buffer(5)]],
                      device const uint* list [[buffer(6)]], device bfloat* act [[buffer(7)]],
                      constant uint& N [[buffer(8)]], constant uint& K [[buffer(9)]], constant uint& TOPK [[buffer(10)]],
                      constant float& gcap [[buffer(11)]], constant float& ucap [[buffer(12)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.y, np = min(cnt[e], (uint)MAXP);
    const uint n0 = (tg.x * NSG + sg) * SGR;
    if (np == 0 || n0 >= N) return;
    device const uint* lp = list + off[e];
    const uint rows = 2 * N, wpr = K * BITS / 8, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    float ag[MAXP][SGR], au[MAXP][SGR];
    for (uint j = 0; j < MAXP; j++) for (uint r = 0; r < SGR; r++) { ag[j][r] = 0; au[j][r] = 0; }
    for (uint c = lane; c < K / 16; c += 32) {
        float wg[SGR][16], wu[SGR][16];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < SGR; r++) {
            const uint n = min(n0 + r, N - 1);
            const ulong rg = (ulong)e * rows + 2 * n;
            #if MODE == 0
            {
                const float sg_ = e4m3b(uint((scales + rg * gpr)[c])) * post, su_ = e4m3b(uint((scales + (rg + 1) * gpr)[c])) * post;
                for (uint j = 0; j < 2; j++) {
                    const uint vg = ldb4(w + rg * wpr + c * 8, j), vu = ldb4(w + (rg + 1) * wpr + c * 8, j);
                    for (uint t = 0; t < 8; t++) { wg[r][j * 8 + t] = e2m1b((vg >> (4 * t)) & 15u) * sg_; wu[r][j * 8 + t] = e2m1b((vu >> (4 * t)) & 15u) * su_; }
                }
            }
            #else
            {
                const float sg_ = e8m0b(uint((scales + rg * gpr)[c / 2])), su_ = e8m0b(uint((scales + (rg + 1) * gpr)[c / 2]));
                for (uint j = 0; j < 4; j++) {
                    const uint vg = ldb4(w + rg * wpr + c * 16, j), vu = ldb4(w + (rg + 1) * wpr + c * 16, j);
                    for (uint t = 0; t < 4; t++) { wg[r][j * 4 + t] = e4m3b((vg >> (8 * t)) & 0xffu) * sg_; wu[r][j * 4 + t] = e4m3b((vu >> (8 * t)) & 0xffu) * su_; }
                }
            }
            #endif
        }
        for (uint j = 0; j < np; j++) {
            float xv[16];
            load16(x + (ulong)(lp[j] / TOPK) * K + c * 16, xv);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < SGR; r++) {
                float dg = 0, du = 0;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 16; i++) { dg += xv[i] * wg[r][i]; du += xv[i] * wu[r][i]; }
                ag[j][r] += dg; au[j][r] += du;
            }
        }
    }
    for (uint j = 0; j < np; j++) for (uint r = 0; r < SGR; r++) {
        const float g0 = simd_sum(ag[j][r]), u0 = simd_sum(au[j][r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) {
            const float g = bfr_(g0), u = bfr_(u0);
            act[(ulong)lp[j] * N + n] = bfloat(precise::tanh(g / gcap) * gcap * (1.0f / (1.0f + exp(-g))) * (precise::tanh(u / ucap) * ucap));
        }
    }
}

kernel void moe_down_e(device const bfloat* act [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                       device const float* gscale [[buffer(3)]], device const uint* cnt [[buffer(4)]], device const uint* off [[buffer(5)]],
                       device const uint* list [[buffer(6)]], device bfloat* y [[buffer(7)]],
                       constant uint& N [[buffer(8)]], constant uint& K [[buffer(9)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.y, np = min(cnt[e], (uint)MAXP);
    const uint n0 = (tg.x * NSG + sg) * SGR;
    if (np == 0 || n0 >= N) return;
    device const uint* lp = list + off[e];
    const uint wpr = K * BITS / 8, gpr = K / GS;
#if MODE == 0
    const float post = gscale[e] / (448.0f * 6.0f);
#else
    const float post = 1.0f;
#endif
    float acc[MAXP][SGR];
    for (uint j = 0; j < MAXP; j++) for (uint r = 0; r < SGR; r++) acc[j][r] = 0;
    for (uint c = lane; c < K / 16; c += 32) {
        float wv[SGR][16];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < SGR; r++) {
            const ulong rg = (ulong)e * N + min(n0 + r, N - 1);
            #if MODE == 0
            const float s_ = e4m3b(uint((scales + rg * gpr)[c])) * post;
            for (uint j = 0; j < 2; j++) { const uint vv = ldb4(w + rg * wpr + c * 8, j); for (uint t = 0; t < 8; t++) wv[r][j * 8 + t] = e2m1b((vv >> (4 * t)) & 15u) * s_; }
            #else
            const float s_ = e8m0b(uint((scales + rg * gpr)[c / 2]));
            for (uint j = 0; j < 4; j++) { const uint vv = ldb4(w + rg * wpr + c * 16, j); for (uint t = 0; t < 4; t++) wv[r][j * 4 + t] = e4m3b((vv >> (8 * t)) & 0xffu) * s_; }
            #endif
        }
        for (uint j = 0; j < np; j++) {
            float xv[16];
            load16(act + (ulong)lp[j] * K + c * 16, xv);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < SGR; r++) { float d = 0; for (uint i = 0; i < 16; i++) d += xv[i] * wv[r][i]; acc[j][r] += d; }
        }
    }
    for (uint j = 0; j < np; j++) for (uint r = 0; r < SGR; r++) {
        const float a = simd_sum(acc[j][r]);
        const uint n = n0 + r;
        if (lane == 0 && n < N) y[(ulong)lp[j] * N + n] = bfloat(a);
    }
}

// ======================= DSpark block drafter (mtp.safetensors) =======================
// Context rows are the target's taps: the partial entering visits 5 / 23 / 41 ([3][R][H] at `taps`) and the final-norm
// output ([R][H] at `fin`). Mix set s (0..2 = draft layers, 3 = Markov head):
//   out[s][r] = bf16(rms_norm_f32(sum_i alpha[s][i] * tap_i[r]) * w[s])        (MLX mix_rmsnorm)
kernel void ds_mix(device const bfloat* taps [[buffer(0)]], device const bfloat* fin [[buffer(1)]], device const float* alpha [[buffer(2)]],
                   device const bfloat* w [[buffer(3)]], device bfloat* out [[buffer(4)]], constant uint& H [[buffer(5)]],
                   constant uint& RS [[buffer(6)]], constant uint& row0 [[buffer(7)]], constant uint& NR [[buffer(8)]], constant float& eps [[buffer(9)]],
                   uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint r = row0 + g.x, s = g.y;
    threadgroup float m[2304], red[8], rinv;
    const float a0 = alpha[s * 4], a1 = alpha[s * 4 + 1], a2 = alpha[s * 4 + 2], a3 = alpha[s * 4 + 3];
    float ss = 0;
    for (uint i = tid; i < H; i += 256) {
        const float v = float(taps[(ulong)r * H + i]) * a0 + float(taps[((ulong)RS + r) * H + i]) * a1
                      + float(taps[((ulong)2 * RS + r) * H + i]) * a2 + float(fin[(ulong)r * H + i]) * a3;
        m[i] = v; ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0; for (uint k = 0; k < 8; k++) t += red[k]; rinv = rsqrt(t / float(H) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H; i += 256) out[((ulong)s * NR + g.x) * H + i] = bfloat(m[i] * rinv * float(w[s * H + i]));
}

// Per-head prep of `rows` x `heads` x 128: optional RMSNorm (MLX two roundings) and RoPE (non-traditional halves,
// theta^(-i/64), position pos0 + row), written to dst[slot][head][128]; slot = (pos0 + row) % RING with RING > 0, else row.
kernel void ds_prep(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* dst [[buffer(2)]],
                    constant uint& heads [[buffer(3)]], constant uint& pos0 [[buffer(4)]], constant uint& flags [[buffer(5)]],
                    constant uint& RING [[buffer(6)]], constant float& eps [[buffer(7)]], constant float& ltheta [[buffer(8)]],
                    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = g.x, row = g.y, pos = pos0 + row;
    device const bfloat* src = x + ((ulong)row * heads + h) * 128;
    float a = float(src[tid]), b = float(src[tid + 64]);
    threadgroup float red[2];
    if (flags & 1u) {
        float ss = simd_sum(a * a + b * b);
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rinv = rsqrt((red[0] + red[1]) / 128.0f + eps);
        a = float(bfloat(float(bfloat(a * rinv)) * float(w[tid])));
        b = float(bfloat(float(bfloat(b * rinv)) * float(w[tid + 64])));
    }
    if (flags & 2u) {
        const float th = float(pos) * exp(-float(tid) / 64.0f * ltheta);
        const float c = cos(th), s = sin(th);
        const float a2 = a * c - b * s, b2 = b * c + a * s;
        a = a2; b = b2;
    }
    const uint slot = RING > 0 ? pos % RING : row;
    device bfloat* d = dst + ((ulong)slot * heads + h) * 128;
    d[tid] = bfloat(a); d[tid + 64] = bfloat(b);
}

// Block attention: 8 rows x 24 heads attend NRING ring keys (positions start .. start+NRING-1, slot = pos % RING) and
// the 8 block keys, no mask. Threadgroup = (kv head, key split); simdgroup = block row, 3 query heads per simdgroup.
// part[((row * 24 + h) * NS + split)] = {max, sum, o[128]}.
kernel void ds_attn(device const bfloat* q [[buffer(0)]], device const bfloat* rk [[buffer(1)]], device const bfloat* rv [[buffer(2)]],
                    device const bfloat* bk [[buffer(3)]], device const bfloat* bv [[buffer(4)]], device float* part [[buffer(5)]],
                    constant uint& NRING [[buffer(6)]], constant uint& start [[buffer(7)]], constant uint& RING [[buffer(8)]],
                    constant uint& NS [[buffer(9)]], constant float& scale [[buffer(10)]],
                    uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = g.x, split = g.y, row = sg;
    const uint total = NRING + 8, per = (total + NS - 1) / NS, j0 = split * per, j1 = min(total, j0 + per);
    float4 qv[3], o[3];
    float mx[3], l[3];
    for (uint j = 0; j < 3; j++) {
        const uint h = kvh * 3 + j;
        device const bfloat* qp = q + ((ulong)row * 24 + h) * 128 + lane * 4;
        qv[j] = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3])) * scale;
        o[j] = 0; mx[j] = -INFINITY; l[j] = 0;
    }
    for (uint jj = j0; jj < j1; jj++) {
        device const bfloat* kp; device const bfloat* vp;
        if (jj < NRING) { const uint slot = (start + jj) % RING; kp = rk + ((ulong)slot * 8 + kvh) * 128; vp = rv + ((ulong)slot * 8 + kvh) * 128; }
        else { const uint b = jj - NRING; kp = bk + ((ulong)b * 8 + kvh) * 128; vp = bv + ((ulong)b * 8 + kvh) * 128; }
        const float4 kk = float4(float(kp[lane * 4]), float(kp[lane * 4 + 1]), float(kp[lane * 4 + 2]), float(kp[lane * 4 + 3]));
        const float4 vv = float4(float(vp[lane * 4]), float(vp[lane * 4 + 1]), float(vp[lane * 4 + 2]), float(vp[lane * 4 + 3]));
        for (uint j = 0; j < 3; j++) {
            const float s = simd_sum(dot(qv[j], kk));
            const float nm = fmax(mx[j], s), c = exp(mx[j] - nm), e = exp(s - nm);
            l[j] = l[j] * c + e; o[j] = o[j] * c + vv * e; mx[j] = nm;
        }
    }
    for (uint j = 0; j < 3; j++) {
        const uint h = kvh * 3 + j;
        device float* pp = part + (((ulong)row * 24 + h) * NS + split) * 130;
        if (lane == 0) { pp[0] = mx[j]; pp[1] = l[j]; }
        pp[2 + lane * 4] = o[j].x; pp[3 + lane * 4] = o[j].y; pp[4 + lane * 4] = o[j].z; pp[5 + lane * 4] = o[j].w;
    }
}
kernel void ds_attn_combine(device const float* part [[buffer(0)]], device bfloat* out [[buffer(1)]], constant uint& NS [[buffer(2)]],
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = g.x, row = g.y;
    device const float* pp = part + ((ulong)row * 24 + h) * NS * 130;
    float M = -INFINITY;
    for (uint s = 0; s < NS; s++) M = fmax(M, pp[s * 130]);
    float L = 0, o[4] = {0, 0, 0, 0};
    for (uint s = 0; s < NS; s++) {
        const float m = pp[s * 130];
        const float w = m == -INFINITY ? 0.0f : exp(m - M);
        L += pp[s * 130 + 1] * w;
        for (uint d = 0; d < 4; d++) o[d] += pp[s * 130 + 2 + lane * 4 + d] * w;
    }
    for (uint d = 0; d < 4; d++) out[((ulong)row * 24 + h) * 128 + lane * 4 + d] = bfloat(o[d] / L);
}

kernel void ds_add(device const bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]], device bfloat* y [[buffer(2)]],
                   constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = bfloat(float(a[i]) + float(b[i]));
}
// MLX: silu(g) = g * sigmoid(g) (each bf16), then * up (bf16)
kernel void ds_silu_mul(device const bfloat* g [[buffer(0)]], device const bfloat* u [[buffer(1)]], device bfloat* y [[buffer(2)]],
                        constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float x = float(g[i]);
    const float sg = float(bfloat(1.0f / (1.0f + exp(-x))));
    y[i] = bfloat(float(bfloat(x * sg)) * float(u[i]));
}

// ---- Markov head (rank 256), one draft step = mk_proj + mk_logits; greedy picks reduce on the GPU ----
// partials: [NP] x {float best, uint idx} of the previous step; prev = their argmax (lowest index on ties), or the anchor.
inline uint mk_prev(device const float2* parts, uint NP, uint anchor, uint step, uint tid, uint sg, uint lane, threadgroup float* bv, threadgroup uint* bi) {
    if (step == 0) return anchor;
    float best = -INFINITY; uint idx = 0xffffffffu;
    for (uint i = tid; i < NP; i += 256) {
        const float v = parts[i].x; const uint k = as_type<uint>(parts[i].y);
        if (v > best || (v == best && k < idx)) { best = v; idx = k; }
    }
    for (uint off = 16; off > 0; off /= 2) {
        const float ov = simd_shuffle_down(best, off); const uint oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = bv[0]; uint k = bi[0];
    for (uint s = 1; s < 8; s++) if (bv[s] > b || (bv[s] == b && bi[s] < k)) { b = bv[s]; k = bi[s]; }
    return k;
}
// proj[o] = bf16(rnn_w[o] . [state | w1[prev] | hid[step] | rowsf] + b[o]); one simdgroup per output, 8 per threadgroup
kernel void mk_proj(device const bfloat* state [[buffer(0)]], device const bfloat* w1 [[buffer(1)]], device const bfloat* hid [[buffer(2)]],
                    device const bfloat* rowsf [[buffer(3)]], device const bfloat* rw [[buffer(4)]], device const bfloat* rb [[buffer(5)]],
                    device const float2* parts [[buffer(6)]], device uint* tokens [[buffer(7)]], device bfloat* proj [[buffer(8)]],
                    constant uint& NP [[buffer(9)]], constant uint& anchor [[buffer(10)]], constant uint& step [[buffer(11)]], constant uint& H [[buffer(12)]],
                    constant uint& SAMPLED [[buffer(13)]],
                    uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8]; threadgroup uint bi[8];
    // sampled drafts: the previous step's pick is already in tokens[]; greedy: reduce its argmax partials here
    const uint prev = SAMPLED ? (step == 0 ? anchor : tokens[step - 1]) : mk_prev(parts, NP, anchor, step, tid, sg, lane, bv, bi);
    if (!SAMPLED && g == 0 && tid == 0 && step > 0) tokens[step - 1] = prev;
    const uint o = g * 8 + sg, K = 512 + 2 * H;
    device const bfloat* wr = rw + (ulong)o * K;
    float acc = 0;
    for (uint e = lane; e < K; e += 32) {
        float x;
        if (e < 256) x = float(state[e]);
        else if (e < 512) x = float(w1[(ulong)prev * 256 + e - 256]);
        else if (e < 512 + H) x = float(hid[(ulong)step * H + e - 512]);
        else x = float(rowsf[e - 512 - H]);
        acc += x * float(wr[e]);
    }
    acc = simd_sum(acc);
    if (lane == 0) proj[o] = bfloat(acc + float(rb[o]));
}
// bias[v] = bf16(bf16(latent . fold[:, v]) + fold_bias[v]); logit = softcap(base[v] + bias[v]) (padded vocab -inf);
// per-threadgroup argmax over 1024 entries -> parts[g]. Threadgroup 0 also advances the RNN state.
kernel void mk_logits(device const bfloat* proj [[buffer(0)]], device bfloat* state [[buffer(1)]], device const bfloat* fold [[buffer(2)]],
                      device const bfloat* base [[buffer(3)]], device float2* parts [[buffer(4)]], device float* qlog [[buffer(5)]],
                      constant uint& V [[buffer(6)]], constant uint& UNP [[buffer(7)]], constant float& cap [[buffer(8)]], constant uint& WQ [[buffer(9)]],
                      constant uint& CK [[buffer(10)]], device uint* cid [[buffer(11)]],
                      device const uint* vmap [[buffer(12)]], constant uint& USE_MAP [[buffer(13)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    // CK > 0 (sampled drafts): instead of the argmax partial, this threadgroup's top-CK (value, id) go to
    // qlog[g * CK + k] / cid[g * CK + k] (the global top-CK is inside the union of the per-threadgroup ones)
    threadgroup float lat[256], bv[8]; threadgroup uint bi[8];
    threadgroup float cv_s[8 * 32]; threadgroup uint ci_s[8 * 32];
    float lv[4]; uint li[4];
    {
        const float p2 = float(proj[512 + tid]);
        lat[tid] = float(bfloat(precise::tanh(p2)));
        if (g == 0) {
            const float gate = float(bfloat(1.0f / (1.0f + exp(-float(proj[tid])))));
            const float kept = float(bfloat(gate * float(state[tid])));
            const float blend = float(bfloat(float(bfloat(1.0f - gate)) * float(bfloat(precise::tanh(float(proj[256 + tid]))))));
            state[tid] = bfloat(kept + blend);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = -INFINITY; uint idx = 0xffffffffu;
    for (uint q = 0; q < 4; q++) {
        const uint v = g * 1024 + q * 256 + tid;
        lv[q] = -INFINITY; li[q] = 0xffffffffu;
        if (v >= V) continue;
        float acc = 0;
        for (uint r = 0; r < 256; r++) acc += lat[r] * float(fold[(ulong)r * V + v]);
        const float bias = float(bfloat(float(bfloat(acc)) + float(fold[(ulong)256 * V + v])));
        float l = float(base[v]) + bias;
        l = precise::tanh(l / cap) * cap;
        if (v >= UNP) l = -INFINITY;
        if (WQ && CK == 0) qlog[v] = l;
        const uint tokid = USE_MAP ? vmap[v] : v;   // reduced draft vocabulary: row -> token id
        lv[q] = l; li[q] = tokid;
        if (l > best || (l == best && tokid < idx)) { best = l; idx = tokid; }
    }
    if (CK > 0) {
        // per simdgroup: top-CK of its 128 values by repeated extraction, then simdgroup 0 merges the 8 lists
        for (uint k = 0; k < CK; k++) {
            float m = lv[0]; uint mi = 0;
            for (uint q = 1; q < 4; q++) if (lv[q] > m || (lv[q] == m && li[q] < li[mi])) { m = lv[q]; mi = q; }
            const float gm = simd_max(m);
            const uint gid = simd_min(m == gm ? li[mi] : 0xffffffffu);
            if (m == gm && li[mi] == gid) lv[mi] = -INFINITY;
            if (lane == 0) { cv_s[sg * 32 + k] = gm; ci_s[sg * 32 + k] = gid; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float mv[8]; uint mid[8];
            for (uint q = 0; q < 8; q++) { const uint j = q * 32 + lane; const bool ok = (j % 32) < CK && lane < CK; mv[q] = ok ? cv_s[q * 32 + lane] : -INFINITY; mid[q] = ok ? ci_s[q * 32 + lane] : 0xffffffffu; }
            for (uint k = 0; k < CK; k++) {
                float m = mv[0]; uint mi = 0;
                for (uint q = 1; q < 8; q++) if (mv[q] > m || (mv[q] == m && mid[q] < mid[mi])) { m = mv[q]; mi = q; }
                const float gm = simd_max(m);
                const uint gid = simd_min(m == gm ? mid[mi] : 0xffffffffu);
                if (m == gm && mid[mi] == gid) mv[mi] = -INFINITY;
                if (lane == 0) { qlog[g * CK + k] = gm; cid[g * CK + k] = gid; }
            }
        }
        return;
    }
    for (uint off = 16; off > 0; off /= 2) {
        const float ov = simd_shuffle_down(best, off); const uint oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = bv[0]; uint k = bi[0];
        for (uint s = 1; s < 8; s++) if (bv[s] > b || (bv[s] == b && bi[s] < k)) { b = bv[s]; k = bi[s]; }
        parts[g] = float2(b, as_type<float>(k));
    }
}
kernel void mk_final(device const float2* parts [[buffer(0)]], device uint* tokens [[buffer(1)]], constant uint& NP [[buffer(2)]],
                     constant uint& step [[buffer(3)]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8]; threadgroup uint bi[8];
    const uint k = mk_prev(parts, NP, 0, 1, tid, sg, lane, bv, bi);
    if (tid == 0) tokens[step] = k;
}
// greedy pick of `rows` logit rows [rows][n] bf16 -> out[row] (lowest index on ties); one threadgroup per row
kernel void argmax_rows(device const bfloat* x [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32]; threadgroup uint bi[32];
    device const bfloat* r = x + (ulong)g * n;
    float best = -INFINITY; uint idx = 0xffffffffu;
    for (uint i = tid; i < n; i += 1024) { const float v = float(r[i]); if (v > best) { best = v; idx = i; } }
    for (uint off = 16; off > 0; off /= 2) {
        const float ov = simd_shuffle_down(best, off); const uint oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = bv[0]; uint k = bi[0];
        for (uint s = 1; s < 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < k)) { b = bv[s]; k = bi[s]; }
        out[g] = k;
    }
}
// rows of a conv-state snapshot area back into the live state (rollback after a partial accept)

// ---------------- speculative sampling (Inkling-owned copies of the radix top-k + draft pick) ----------------
// Top-K (K <= 64) of each row (radix select on order-preserving keys, 3 passes of 11/11/10 bits), sorted descending,
// ties lower index first. Grid (R) threadgroups of 1024 threads. cidx [R][64] ids, cval [R][64] values.
inline uint ink_okey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
template <typename T>
inline void ink_topk_impl(device const T* xr, device uint* cidx, device float* cval, uint n, uint K, uint row, uint tid, uint sg, uint lane,
                          threadgroup atomic_uint* hist, threadgroup uint* sgt, threadgroup uint* st, threadgroup uint* selk, threadgroup uint* seli) {
    if (tid == 0) { st[0] = 0; st[1] = K; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 3; pass++) {
        const uint nbits = pass == 2 ? 10u : 11u, shift = pass == 0 ? 21u : (pass == 1 ? 10u : 0u), mask = (1u << nbits) - 1u;
        for (uint i = tid; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = st[0];
        for (uint i = tid; i < n; i += 1024) {
            const uint key = ink_okey(float(xr[i]));
            if (pass == 0 || (key >> (shift + nbits)) == pre) atomic_fetch_add_explicit(&hist[(key >> shift) & mask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rem = st[1];
        const uint d0 = mask - 2 * tid, d1 = d0 - 1;
        const uint h0 = 2 * tid <= mask ? atomic_load_explicit(&hist[d0], memory_order_relaxed) : 0u;
        const uint h1 = 2 * tid + 1 <= mask ? atomic_load_explicit(&hist[d1], memory_order_relaxed) : 0u;
        const uint loc = h0 + h1, ex = simd_prefix_exclusive_sum(loc), tot = simd_sum(loc);
        if (lane == 0) sgt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cum = ex;
        for (uint k = 0; k < sg; k++) cum += sgt[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cum < rem && cum + loc >= rem) {
            const bool first = cum + h0 >= rem;
            st[0] = (pass == 0 ? 0u : (pre << nbits)) | (first ? d0 : d1);
            st[1] = rem - cum - (first ? 0u : h0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = st[0], take_eq = st[1];
    const uint B = (n + 1023) / 1024, lo = min(tid * B, n), hi = min(lo + B, n);
    uint ce = 0, cg = 0;
    for (uint i = lo; i < hi; i++) { const uint key = ink_okey(float(xr[i])); ce += key == thr; cg += key > thr; }
    const uint ex_e = simd_prefix_exclusive_sum(ce), tot_e = simd_sum(ce), ex_g = simd_prefix_exclusive_sum(cg), tot_g = simd_sum(cg);
    if (lane == 0) { sgt[sg] = tot_e; sgt[32 + sg] = tot_g; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = ex_e, gb = ex_g;
    for (uint k = 0; k < sg; k++) { rank += sgt[k]; gb += sgt[32 + k]; }
    for (uint i = lo; i < hi; i++) {
        const uint key = ink_okey(float(xr[i]));
        if (key > thr) { const uint sl = gb + min(rank, take_eq); if (sl < 64) { selk[sl] = key; seli[sl] = i; } gb++; }
        else if (key == thr) { if (rank < take_eq) { const uint sl = gb + rank; if (sl < 64) { selk[sl] = key; seli[sl] = i; } } rank++; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint a = 1; a < K; a++) { const uint k = selk[a], v = seli[a]; int b = int(a) - 1;
            while (b >= 0 && selk[b] < k) { selk[b + 1] = selk[b]; seli[b + 1] = seli[b]; b--; }
            selk[b + 1] = k; seli[b + 1] = v; }
        for (uint a = 0; a < K; a++) { cidx[row * 64 + a] = seli[a]; cval[row * 64 + a] = float(xr[seli[a]]); }
    }
}
kernel void ink_topk_bf(device const bfloat* x [[buffer(0)]], device uint* cidx [[buffer(1)]], device float* cval [[buffer(2)]],
                        constant uint& n [[buffer(3)]], constant uint& K [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[2048]; threadgroup uint sgt[64]; threadgroup uint st[2]; threadgroup uint selk[64]; threadgroup uint seli[64];
    ink_topk_impl(x + (ulong)row * n, cidx, cval, n, K, row, tid, sg, lane, hist, sgt, st, selk, seli);
}
kernel void ink_topk_f(device const float* x [[buffer(0)]], device uint* cidx [[buffer(1)]], device float* cval [[buffer(2)]],
                       constant uint& n [[buffer(3)]], constant uint& K [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[2048]; threadgroup uint sgt[64]; threadgroup uint st[2]; threadgroup uint selk[64]; threadgroup uint seli[64];
    ink_topk_impl(x + (ulong)row * n, cidx, cval, n, K, row, tid, sg, lane, hist, sgt, st, selk, seli);
}
inline float ink_urand(uint seed, uint ctr, uint i, uint purpose) {
    uint h = seed ^ (ctr * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu) ^ (purpose * 0xC2B2AE35u);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float ink_cw(device const float* cv, uint j, float temp) { return exp((cv[j] - cv[0]) / temp); }
// Sample a draft from the filtered (top-K, temperature, top-p) distribution of candidates (row 0 of ci/cv) and record it
// exactly: qid/qp [64] (unused: id 0xFFFFFFFF, p 0). tokens[step] = the draft.
kernel void ink_draft_pick(device const uint* ci [[buffer(0)]], device const float* cv [[buffer(1)]], device uint* tokens [[buffer(2)]],
                           device uint* qid [[buffer(3)]], device float* qp [[buffer(4)]], constant uint& K [[buffer(5)]],
                           constant float& temp [[buffer(6)]], constant float& top_p [[buffer(7)]], constant uint& seed [[buffer(8)]],
                           constant uint& step [[buffer(9)]], device const uint* map [[buffer(10)]], constant uint& use_map [[buffer(11)]],
                           uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    float z = 0; for (uint j = 0; j < K; j++) z += ink_cw(cv, j, temp);
    float acc = 0; uint keep = K; bool done = false;
    for (uint j = 0; j < K; j++) { if (!done) { acc += ink_cw(cv, j, temp) / z; if (acc >= top_p) { keep = j + 1; done = true; } } }
    float z2 = 0; for (uint j = 0; j < keep; j++) z2 += ink_cw(cv, j, temp);
    float r = ink_urand(seed, step, 0, 7) * z2; uint pick = 0; done = false;
    for (uint j = 0; j < keep; j++) { if (done) continue; pick = j; r -= ink_cw(cv, j, temp); if (r <= 0) done = true; }
    for (uint j = 0; j < 64; j++) { qid[step * 64 + j] = j < keep ? (use_map ? map[ci[j]] : ci[j]) : 0xFFFFFFFFu; qp[step * 64 + j] = j < keep ? ink_cw(cv, j, temp) / z2 : 0.0f; }
    tokens[step] = use_map ? map[ci[pick]] : ci[pick];
}

// ---------------- fused attention-head preparation (one level instead of conv -> clip/norm -> append/band) ----------------
// kv_prep: threadgroup g < 8 = K head g, else V head g - 8; thread = channel of the head; all `T` rows in order.
// Short conv (static: bf16-rounded tap sum + skip, / div; dynamic (global layers): (static + per-row dyn) taps, lag 0 =
// current row, + skip, / div), then K: l2 clip (thr) / V: RMS norm without gamma, written straight to the KV cache rows
// pos0 + r. The conv state is updated in place; with SS > 0 the state after every row also goes to snap + r * SS.
inline float tg_sum128(threadgroup float* red, float v, uint sg, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[0] + red[1] + red[2] + red[3];
}
kernel void kv_prep(device const bfloat* xk [[buffer(0)]], device const bfloat* xv [[buffer(1)]],
                    device float* stk [[buffer(2)]], device float* stv [[buffer(3)]],
                    device const bfloat* wk [[buffer(4)]], device const bfloat* wv [[buffer(5)]],
                    device const bfloat* dk [[buffer(6)]], device const bfloat* dv [[buffer(7)]],
                    device bfloat* kc [[buffer(8)]], device bfloat* vc [[buffer(9)]],
                    device float* snk [[buffer(10)]], device float* snv [[buffer(11)]],
                    constant uint& T [[buffer(12)]], constant uint& pos0 [[buffer(13)]], constant uint& DYN [[buffer(14)]],
                    constant uint& SS [[buffer(15)]], constant float& thr [[buffer(16)]], constant float& eps [[buffer(17)]], constant uint& KM [[buffer(18)]],
                    uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint C = 1024, isv = g >= 8 ? 1u : 0u, h = g - 8 * isv, c = h * 128 + tid;
    device const bfloat* x = isv ? xv : xk;
    device float* st = isv ? stv : stk;
    device const bfloat* w = isv ? wv : wk;
    device const bfloat* dy = isv ? dv : dk;
    device bfloat* cache = isv ? vc : kc;
    device float* sn = isv ? snv : snk;
    threadgroup float red[4];
    float win[3] = {st[c], st[C + c], st[2 * C + c]};   // oldest first
    float wt[4];
    for (uint l = 0; l < 4; l++) wt[l] = DYN ? float(w[l * C + c]) : float(w[c * 4 + l]);
    for (uint r = 0; r < T; r++) {
        const float xr = float(x[(ulong)r * C + c]);
        float o;
        if (DYN) {
            // lag 0 = current row, lag l = l rows back
            const float tap[4] = {xr, win[2], win[1], win[0]};
            float acc = 0;
            for (uint l = 0; l < 4; l++) acc += (wt[l] + float(dy[(ulong)r * 32 + h * 4 + l])) * tap[l];
            o = float(bfloat((acc + xr) / 3.0f));
        } else {
            // kernel tap 0 pairs with the oldest row
            const float acc = wt[0] * win[0] + wt[1] * win[1] + wt[2] * win[2] + wt[3] * xr;
            o = float(bfloat((bfr_(acc) + xr) / 2.2360679775f));
        }
        win[0] = win[1]; win[1] = win[2]; win[2] = xr;
        if (SS > 0) { sn[(ulong)r * SS + c] = win[0]; sn[(ulong)r * SS + C + c] = win[1]; sn[(ulong)r * SS + 2 * C + c] = win[2]; }
        const float ss = tg_sum128(red, o * o, sg, lane);
        const float y = isv ? o * rsqrt(ss / 128.0f + eps) : o * fmin(thr / (sqrt(ss) + 1e-6f), 1.0f);
        cache[(ulong)((pos0 + r) & KM) * C + c] = bfloat(y);
    }
    st[c] = win[0]; st[C + c] = win[1]; st[2 * C + c] = win[2];
}
// qr_prep: threadgroup (g, row): g < 24 = query head g: l2 clip of q * q_scale[g] (thr) -> q2; else relative head
// h = g - 24: l2 clip of r * r_scale[h] (rthr, 16 values) and its band row band[h][row][0..EXT) = r2 . rel_proj.
kernel void qr_prep(device const bfloat* pq [[buffer(0)]], device const bfloat* qs [[buffer(1)]], device bfloat* q2 [[buffer(2)]],
                    device const bfloat* pr [[buffer(3)]], device const bfloat* rs [[buffer(4)]], device const bfloat* proj [[buffer(5)]],
                    device float* band [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& EXT [[buffer(8)]],
                    constant float& thr [[buffer(9)]], constant float& rthr [[buffer(10)]],
                    uint2 gr [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gr.x, row = gr.y;
    threadgroup float red[4], rr[16];
    if (g < 24) {
        const ulong i = (ulong)row * 3072 + g * 128 + tid;
        const float v = float(pq[i]) * float(qs[g * 128 + tid]);
        const float ss = tg_sum128(red, v * v, sg, lane);
        q2[i] = bfloat(v * fmin(thr / (sqrt(ss) + 1e-6f), 1.0f));
        return;
    }
    const uint h = g - 24;
    const float v = tid < 16 ? float(pr[(ulong)row * 384 + h * 16 + tid]) * float(rs[h * 16 + tid]) : 0.0f;
    const float ss = tg_sum128(red, v * v, sg, lane);
    if (tid < 16) rr[tid] = float(bfloat(v * fmin(rthr / (sqrt(ss) + 1e-6f), 1.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < EXT; d += 128) {
        float acc = 0;
        for (uint j = 0; j < 16; j++) acc += rr[j] * float(proj[j * EXT + d]);
        band[((ulong)h * T + row) * EXT + d] = acc;
    }
}

// kv_post (prefill chunks): threadgroup (g, row), g < 8 = K head g (l2 clip, thr), else V head g - 8 (RMS norm without
// gamma); conv outputs ck / cv [T][1024] -> the KV cache rows pos0 + row (kv_prep's math without the conv).
kernel void kv_post(device const bfloat* ck [[buffer(0)]], device const bfloat* cv [[buffer(1)]], device bfloat* kc [[buffer(2)]],
                    device bfloat* vc [[buffer(3)]], constant uint& pos0 [[buffer(4)]], constant float& thr [[buffer(5)]], constant float& eps [[buffer(6)]], constant uint& KM [[buffer(7)]],
                    uint2 gr [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gr.x, row = gr.y, isv = g >= 8 ? 1u : 0u, c = (g - 8 * isv) * 128 + tid;
    threadgroup float red[4];
    const float o = float((isv ? cv : ck)[(ulong)row * 1024 + c]);
    const float ss = tg_sum128(red, o * o, sg, lane);
    const float y = isv ? o * rsqrt(ss / 128.0f + eps) : o * fmin(thr / (sqrt(ss) + 1e-6f), 1.0f);
    (isv ? vc : kc)[(ulong)((pos0 + row) & KM) * 1024 + c] = bfloat(y);
}

// ---------------- loop controller for prefill chunks (R = 64): weights in registers, RB rows per threadgroup ----------------
// loop_hid4: loop_hid3's partials for rows rb0 .. rb0 + RB (the thread's 24 `down` values loaded once).
#define LC_RB 16
kernel void loop_hid4(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* down [[buffer(2)]],
                      device float* part [[buffer(3)]], constant uint& H [[buffer(4)]], constant uint& T [[buffer(5)]],
                      uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, rb0 = gg.y * LC_RB;
    const uint per = 2 * H / LC3_G, lo = g * per, s = lo >= H ? 1u : 0u;
    threadgroup float acc_t[256], red[8];
    const uint rr = tid & 63, cc = tid >> 6;
    float dv[24];
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 24; q++) { const uint j = cc + 4 * q; dv[q] = j < per ? down[(ulong)(lo + j) * 64 + rr] : 0.0f; }
    for (uint r = rb0; r < min(rb0 + LC_RB, T); r++) {
        device const float* src = (s == 0 ? x : msg) + (ulong)r * H + (lo - s * H);
        float acc = 0;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 24; q++) { const uint j = cc + 4 * q; acc += (j < per ? src[j] : 0.0f) * dv[q]; }
        acc_t[tid] = acc;
        float qq = 0;
        for (uint j = tid; j < per; j += 256) qq += src[j] * src[j];
        qq = simd_sum(qq);
        if (lane == 0) red[sg] = qq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* pr = part + ((ulong)r * LC3_G + g) * 65;
        if (tid < 64) pr[tid] = acc_t[tid] + acc_t[64 + tid] + acc_t[128 + tid] + acc_t[192 + tid];
        if (tid == 64) { float t = 0; for (uint k = 0; k < 8; k++) t += red[k]; pr[64] = t; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// loop_red: hid[r][k] = rms_x * sum_{g<24} dot + rms_m * sum_{g>=24} dot (loop_out3's reduction, once per row)
kernel void loop_red(device const float* part [[buffer(0)]], device float* hid [[buffer(1)]], constant uint& H [[buffer(2)]],
                     constant float& eps [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float* pr = part + (ulong)r * LC3_G * 65;
    threadgroup float ssq[2];
    if (tid < 2) { float t = 0; for (uint k = 0; k < 24; k++) t += pr[(tid * 24 + k) * 65 + 64]; ssq[tid] = rsqrt(t / float(H) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = 0, b = 0;
    for (uint k = 0; k < 24; k++) { a += pr[k * 65 + tid]; b += pr[(24 + k) * 65 + tid]; }
    hid[r * 64 + tid] = a * ssq[0] + b * ssq[1];
}
// loop_out4: out = (1 - tanh(h.forget)) x + tanh(h.gain) msg for RB rows (the thread's 8 + 8 gain / forget weights once)
kernel void loop_out4(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* gf [[buffer(2)]],
                      device const float* hid [[buffer(3)]], device float* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& T [[buffer(6)]],
                      uint2 gg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint g = gg.x, rb0 = gg.y * LC_RB, i = g * 32 + lane;
    threadgroup float red[2][8][32];
    float gv[8], fv[8];
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 8; q++) { const uint k = sg * 8 + q; gv[q] = i < H ? gf[k * 2 * H + i] : 0.0f; fv[q] = i < H ? gf[k * 2 * H + H + i] : 0.0f; }
    for (uint r = rb0; r < min(rb0 + LC_RB, T); r++) {
        device const float* hr = hid + r * 64 + sg * 8;
        float gain = 0, forget = 0;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 8; q++) { gain += hr[q] * gv[q]; forget += hr[q] * fv[q]; }
        red[0][sg][lane] = gain; red[1][sg][lane] = forget;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && i < H) {
            float ga = 0, fo = 0;
            for (uint k = 0; k < 8; k++) { ga += red[0][k][lane]; fo += red[1][k][lane]; }
            const ulong o = (ulong)r * H + i;
            out[o] = (1.0f - precise::tanh(fo)) * x[o] + precise::tanh(ga) * msg[o];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------- loop controller on f32 simdgroup matrices (prefill chunks, R = 64) ----------------
// loop_mma_hid: threadgroup = 32 rows (4 simdgroups x 8 rows); hid[r] = rms_x[r] * (x[r] . down_x) + rms_m[r] * (msg[r] . down_m)
// with down [2H][64] f32. loop_mma_out: threadgroup = 32 rows x 32 outputs; gain / forget = hid . gf, then the gated mix.
kernel void loop_mma_hid(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* down [[buffer(2)]],
                         device float* hid [[buffer(3)]], constant uint& H [[buffer(4)]], constant uint& T [[buffer(5)]], constant float& eps [[buffer(6)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg * 32 + sg * 8;
    if (r0 >= T) return;
    threadgroup float st[4][2][8 * 64];
    threadgroup float rs[4][2][8];
    simdgroup_float8x8 ax[8], am[8];
    for (uint n = 0; n < 8; n++) { ax[n] = simdgroup_float8x8(0); am[n] = simdgroup_float8x8(0); }
    device const float* xr = x + (ulong)r0 * H;
    device const float* mr = msg + (ulong)r0 * H;
    for (uint k = 0; k < H; k += 8) {
        simdgroup_float8x8 a, b, c;
        simdgroup_load(a, xr + k, H);
        simdgroup_load(c, mr + k, H);
        for (uint n = 0; n < 8; n++) {
            simdgroup_load(b, down + (ulong)k * 64 + n * 8, 64);
            simdgroup_multiply_accumulate(ax[n], a, b, ax[n]);
            simdgroup_load(b, down + ((ulong)H + k) * 64 + n * 8, 64);
            simdgroup_multiply_accumulate(am[n], c, b, am[n]);
        }
    }
    // RMS factors of the 8 rows (4 lanes per row)
    {
        const uint rr = lane / 4, q = lane % 4;
        float sx = 0, sm = 0;
        for (uint i = q; i < H; i += 4) { const float a = xr[(ulong)rr * H + i], b = mr[(ulong)rr * H + i]; sx += a * a; sm += b * b; }
        sx += simd_shuffle_xor(sx, 1); sx += simd_shuffle_xor(sx, 2);
        sm += simd_shuffle_xor(sm, 1); sm += simd_shuffle_xor(sm, 2);
        if (q == 0) { rs[sg][0][rr] = rsqrt(sx / float(H) + eps); rs[sg][1][rr] = rsqrt(sm / float(H) + eps); }
    }
    for (uint n = 0; n < 8; n++) { simdgroup_store(ax[n], &st[sg][0][n * 8], 64); simdgroup_store(am[n], &st[sg][1][n * 8], 64); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 8 * 64; e += 32) {
        const uint rr = e / 64, n = e % 64;
        if (r0 + rr < T) hid[(ulong)(r0 + rr) * 64 + n] = st[sg][0][e] * rs[sg][0][rr] + st[sg][1][e] * rs[sg][1][rr];
    }
}
kernel void loop_mma_out(device const float* x [[buffer(0)]], device const float* msg [[buffer(1)]], device const float* gf [[buffer(2)]],
                         device const float* hid [[buffer(3)]], device float* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& T [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint i0 = tg.x * 32, r0 = tg.y * 32 + sg * 8;
    if (r0 >= T) return;
    threadgroup float st[4][2][8 * 32];
    simdgroup_float8x8 ag[4], af[4];
    for (uint n = 0; n < 4; n++) { ag[n] = simdgroup_float8x8(0); af[n] = simdgroup_float8x8(0); }
    for (uint k = 0; k < 64; k += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, hid + (ulong)r0 * 64 + k, 64);
        for (uint n = 0; n < 4; n++) {
            simdgroup_load(b, gf + (ulong)k * 2 * H + i0 + n * 8, 2 * H);
            simdgroup_multiply_accumulate(ag[n], a, b, ag[n]);
            simdgroup_load(b, gf + (ulong)k * 2 * H + H + i0 + n * 8, 2 * H);
            simdgroup_multiply_accumulate(af[n], a, b, af[n]);
        }
    }
    for (uint n = 0; n < 4; n++) { simdgroup_store(ag[n], &st[sg][0][n * 8], 32); simdgroup_store(af[n], &st[sg][1][n * 8], 32); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 8 * 32; e += 32) {
        const uint rr = e / 32, i = i0 + e % 32;
        if (r0 + rr >= T || i >= H) continue;
        const ulong o = (ulong)(r0 + rr) * H + i;
        out[o] = (1.0f - precise::tanh(st[sg][1][e])) * x[o] + precise::tanh(st[sg][0][e]) * msg[o];
    }
}

// bf16 -> f32 (exact widening)
kernel void widen_f32(device const bfloat* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i * 4 < n) { const float4 v = float4(*(device const vec<bfloat, 4>*)(x + i * 4)); *(device float4*)(y + i * 4) = v; }
}
// router logits of a prefill chunk on f32 simdgroup matrices: threadgroup = 32 rows (4 simdgroups x 8), all E = 128
// experts; sc[r][e] = sigmoid(x[r] . w[e]) with x the (bf16-exact) normalized rows widened to f32.
kernel void router_mma(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* sc [[buffer(2)]],
                       constant uint& H [[buffer(3)]], constant uint& T [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // threadgroup = (32 rows, 32 experts): simdgroup = 8 rows x 32 experts (4 accumulators)
    const uint r0 = tg.x * 32 + sg * 8, e0 = tg.y * 32;
    if (r0 >= T) return;
    threadgroup float st[4][8 * 32];
    simdgroup_float8x8 acc[4];
    for (uint n = 0; n < 4; n++) acc[n] = simdgroup_float8x8(0);
    device const float* xr = x + (ulong)r0 * H;
    for (uint k = 0; k < H; k += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, xr + k, H);
        for (uint n = 0; n < 4; n++) {
            simdgroup_load(b, w + (ulong)(e0 + n * 8) * H + k, H, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[n], a, b, acc[n]);
        }
    }
    for (uint n = 0; n < 4; n++) simdgroup_store(acc[n], &st[sg][n * 8], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 8 * 32; e += 32) {
        const uint rr = e / 32;
        if (r0 + rr < T) sc[(ulong)(r0 + rr) * 128 + e0 + e % 32] = 1.0f / (1.0f + exp(-st[sg][e]));
    }
}

// x[rows[i]] = feat[fidx[i]] (image features into a chunk's embedded rows; H = 2304)
kernel void scatter_rows(device const bfloat* feat [[buffer(0)]], device const uint* fidx [[buffer(1)]], device const uint* rows [[buffer(2)]],
                         device bfloat* x [[buffer(3)]], constant uint& H [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, i = gid.y;
    if (d < H) x[(ulong)rows[i] * H + d] = feat[(ulong)fidx[i] * H + d];
}
