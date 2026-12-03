// Gated delta net (linear attention) kernels. Rounding points mirror the MLX reference (bf16 between ops).
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// g = exp(-exp(A_log) * softplus(a + dt_bias)),  beta = sigmoid(b)     [T, Hv]
kernel void gdn_gates(device const bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]],
                      device const bfloat* A_log [[buffer(2)]], device const bfloat* dt_bias [[buffer(3)]],
                      device float* g [[buffer(4)]], device float* beta [[buffer(5)]],
                      constant uint& n [[buffer(6)]], constant uint& Hv [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint h = i % Hv;
    float s = bfr(float(a[i]) + float(dt_bias[h]));
    float sp = bfr(max(s, 0.0f) + log(1.0f + exp(-fabs(s))));
    g[i] = exp(-exp(float(A_log[h])) * sp);
    beta[i] = bfr(sigm(float(b[i])));
}

// Depthwise causal conv1d (kernel 4) + SiLU with 3-row state. x,out: [T,C]; state: [3,C]; w: [C,4].
// Grid: (C, ceil(T/TC)). The chunk containing the last row writes state_out.
kernel void gdn_conv(device const bfloat* x [[buffer(0)]], device const bfloat* state_in [[buffer(1)]],
                     device const bfloat* w [[buffer(2)]], device bfloat* out [[buffer(3)]],
                     device bfloat* state_out [[buffer(4)]], constant uint& T [[buffer(5)]],
                     constant uint& C [[buffer(6)]], constant uint& TC [[buffer(7)]],
                     device bfloat* state_mid [[buffer(8)]], constant uint& want_mid [[buffer(9)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, chunk = gid.y;
    if (c >= C) return;
    const uint t0 = chunk * TC, t1 = min(T, t0 + TC);
    const float w0 = float(w[c * 4]), w1 = float(w[c * 4 + 1]), w2 = float(w[c * 4 + 2]), w3 = float(w[c * 4 + 3]);
    float p[3];
    for (int j = 0; j < 3; j++) {
        int idx = int(t0) - 3 + j;
        p[j] = idx >= 0 ? float(x[(ulong)idx * C + c]) : float(state_in[(ulong)(idx + 3) * C + c]);
    }
    for (uint t = t0; t < t1; t++) {
        float cur = float(x[(ulong)t * C + c]);
        float acc = w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * cur;
        float c1 = bfr(acc);
        out[(ulong)t * C + c] = bfloat(c1 * bfr(sigm(c1)));
        p[0] = p[1]; p[1] = p[2]; p[2] = cur;
        if (t < want_mid) for (int j = 0; j < 3; j++) state_mid[((ulong)t * 3 + j) * C + c] = bfloat(p[j]);   // window after row t (snapshots 0..want_mid-1)
    }
    if (t1 == T) for (int j = 0; j < 3; j++) state_out[(ulong)j * C + c] = bfloat(p[j]);
}

// Decode / verification batches: depthwise conv + SiLU fused with the q/k L2 norm. One threadgroup of 128 threads per 128-channel
// head of the conv input (q heads, k heads, then v heads); every thread owns one channel for all T (<= 8) rows.
kernel void gdn_conv_norm(device const bfloat* x [[buffer(0)]], device const bfloat* state_in [[buffer(1)]],
                          device const bfloat* w [[buffer(2)]], device bfloat* out [[buffer(3)]],
                          device bfloat* state_out [[buffer(4)]], constant uint& T [[buffer(5)]], constant uint& C [[buffer(6)]],
                          device bfloat* state_mid [[buffer(7)]], constant uint& want_mid [[buffer(8)]],
                          device bfloat* qkn [[buffer(9)]], constant uint& Hk [[buffer(10)]], constant float& qscale [[buffer(11)]],
                          uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c = head * 128 + tid;
    const float w0 = float(w[c * 4]), w1 = float(w[c * 4 + 1]), w2 = float(w[c * 4 + 2]), w3 = float(w[c * 4 + 3]);
    float p[3];
    for (int j = 0; j < 3; j++) p[j] = float(state_in[(ulong)j * C + c]);
    const bool qk = head < 2 * Hk;
    threadgroup float part[4];
    for (uint t = 0; t < T; t++) {
        const float cur = float(x[(ulong)t * C + c]);
        const float c1 = bfr(w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * cur);
        const float o = float(bfloat(c1 * bfr(sigm(c1))));
        out[(ulong)t * C + c] = bfloat(o);
        p[0] = p[1]; p[1] = p[2]; p[2] = cur;
        if (t < want_mid) for (int j = 0; j < 3; j++) state_mid[((ulong)t * 3 + j) * C + c] = bfloat(p[j]);
        if (qk) {   // uniform per threadgroup
            float ss = simd_sum(bfr(o * o));
            if (lane == 0) part[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = bfr(part[0] + part[1] + part[2] + part[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float r = bfr(rsqrt(bfr(ss + 1e-6f)));
            const float n = bfr(o * r);
            qkn[(ulong)t * (2 * Hk * 128) + c] = bfloat(head < Hk ? n * qscale : n);
        }
    }
    for (int j = 0; j < 3; j++) state_out[(ulong)j * C + c] = bfloat(p[j]);
}

// L2-normalize q and k heads (eps added to the sum of squares); q additionally scaled by qscale.
// conv: [T, Cin] (q at h*128, k at KEYDIM + h*128); out: [T, 2*KEYDIM] same offsets. One simdgroup per (head, t).
kernel void gdn_qk_norm(device const bfloat* conv [[buffer(0)]], device bfloat* out [[buffer(1)]],
                        constant uint& Cin [[buffer(2)]], constant uint& Hk [[buffer(3)]], constant float& qscale [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y;                 // h in [0, 2*Hk)
    const uint off = h * 128;                      // q heads then k heads, contiguous
    device const bfloat* src = conv + (ulong)t * Cin + off + lane * 4;
    device bfloat* dst = out + (ulong)t * (2 * Hk * 128) + off + lane * 4;
    float v[4]; float ss = 0;
    for (int i = 0; i < 4; i++) { v[i] = float(src[i]); ss += bfr(v[i] * v[i]); }
    ss = bfr(simd_sum(ss));
    float r = bfr(rsqrt(bfr(ss + 1e-6f)));
    for (int i = 0; i < 4; i++) {
        float n = bfr(v[i] * r);
        dst[i] = bfloat(h < Hk ? n * qscale : n);
    }
}

// Delta-rule recurrence. state [Hv, Dv=128, Dk=128] fp32 (updated in place); q/k from qkn [T, 2*Hk*128]; v from conv [T, Cin].
// One simdgroup owns DVR consecutive state rows of one head (independent dependency chains interleave, hiding shuffle latency);
// lanes split Dk 4-way each. 4 simdgroups per threadgroup. The next step's inputs are prefetched while the current one computes.
#ifndef DVR
#define DVR 1
#endif
// Deferred speculative commit:
//   GVERIFY: outputs for the T verification rows from the committed state, state NOT written; the rows' k / v / g / beta are copied to
//            the stash (same layout as qkn / conv / g / beta) so that
//   GCOMMIT: (after the accept decision) re-applies rows 0..ctrl[1] from the stash to the committed state, writing no outputs.
//   Both run exactly the per-step arithmetic of the plain path, so the committed state is bit-identical to sequential decoding.
#ifndef GVERIFY
#define GVERIFY 0
#endif
// one scalar decay per (token, value head)
#define GLOAD(tt) float4(g[(tt) * Hv + hv])
#ifndef GCOMMIT
#define GCOMMIT 0
#endif
kernel void gdn_recurrent(device const bfloat* qkn [[buffer(0)]], device const bfloat* conv [[buffer(1)]],
                          device const float* g [[buffer(2)]], device const float* beta [[buffer(3)]],
                          device float* state [[buffer(4)]], device bfloat* y [[buffer(5)]],
                          constant uint& T_in [[buffer(6)]], constant uint& Cin [[buffer(7)]],
                          constant uint& Hk [[buffer(8)]], constant uint& Hv [[buffer(9)]],
                          device float* state_mid [[buffer(10)]], constant uint& want_mid [[buffer(11)]],
                          device bfloat* st_qkn [[buffer(12)]], device bfloat* st_conv [[buffer(13)]], device float* st_g [[buffer(14)]], device float* st_beta [[buffer(15)]],
                          device const uint* ctrl [[buffer(16)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
#if GCOMMIT
    const uint T = ctrl[1] + 1;
#else
    const uint T = T_in;
#endif
    const uint dv0 = (tg.x * 4 + sg) * DVR, hv = tg.y, hk = hv / (Hv / Hk);
    const uint keydim = Hk * 128;
    float st[DVR][4];
    for (uint r = 0; r < DVR; r++) {
        device float* srow = state + ((ulong)hv * 128 + dv0 + r) * 128 + lane * 4;
        for (int i = 0; i < 4; i++) st[r][i] = srow[i];
    }
    device const bfloat* qbase = qkn + hk * 128 + lane * 4;
    device const bfloat* vbase = conv + 2 * keydim + hv * 128 + dv0;
    // prefetch step 0
    float qf[4], kf[4], vv[DVR], bt; float4 gt;
    for (int i = 0; i < 4; i++) { qf[i] = float(qbase[i]); kf[i] = float(qbase[keydim + i]); }
    for (uint r = 0; r < DVR; r++) vv[r] = float(vbase[r]);
    gt = GLOAD(0); bt = beta[hv];
#if GVERIFY
    {   // stash this head's inputs of every row: k (one writer per key head), v rows of this simdgroup, gates (one writer per value head)
        const uint keydim2 = Hk * 128;
        for (uint t = 0; t < T; t++) {
            if (tg.x == 0 && sg == 0 && hv % (Hv / Hk) == 0) for (int i = 0; i < 4; i++) st_qkn[(ulong)t * 2 * keydim2 + keydim2 + hk * 128 + lane * 4 + i] = qbase[(ulong)t * 2 * keydim2 + keydim2 + i];
            if (lane < DVR) st_conv[(ulong)t * Cin + 2 * keydim2 + hv * 128 + dv0 + lane] = vbase[(ulong)t * Cin + lane];
            if (tg.x == 0 && sg == 0 && lane == 0) { st_g[t * Hv + hv] = g[t * Hv + hv]; st_beta[t * Hv + hv] = beta[t * Hv + hv]; }
        }
    }
#endif
    for (uint t = 0; t < T; t++) {
        // issue loads for t+1 (independent of the state chain)
        float qn[4], kn[4], vn[DVR], bn = 0; float4 gn = float4(0);
        if (t + 1 < T) {
            device const bfloat* qp = qbase + (ulong)(t + 1) * (2 * keydim);
            for (int i = 0; i < 4; i++) { qn[i] = float(qp[i]); kn[i] = float(qp[keydim + i]); }
            for (uint r = 0; r < DVR; r++) vn[r] = float(vbase[(ulong)(t + 1) * Cin + r]);
            gn = GLOAD(t + 1); bn = beta[(t + 1) * Hv + hv];
        } else {
            for (int i = 0; i < 4; i++) { qn[i] = 0; kn[i] = 0; }
            for (uint r = 0; r < DVR; r++) vn[r] = 0;
        }
        float kv[DVR];
        for (uint r = 0; r < DVR; r++) {
            float a = 0;
            for (int i = 0; i < 4; i++) { st[r][i] *= gt[i]; a += st[r][i] * kf[i]; }
            kv[r] = a;
        }
        for (uint r = 0; r < DVR; r++) kv[r] = simd_sum(kv[r]);
        float o[DVR];
        for (uint r = 0; r < DVR; r++) {
            const float delta = (vv[r] - kv[r]) * bt;
            float a = 0;
            for (int i = 0; i < 4; i++) { st[r][i] += kf[i] * delta; a += st[r][i] * qf[i]; }
            o[r] = a;
        }
        for (uint r = 0; r < DVR; r++) o[r] = simd_sum(o[r]);
#if !GCOMMIT
        if (lane == 0) for (uint r = 0; r < DVR; r++) y[((ulong)t * Hv + hv) * 128 + dv0 + r] = bfloat(o[r]);
#endif
        if (t < want_mid) for (uint r = 0; r < DVR; r++) { device float* mrow = state_mid + (ulong)t * Hv * 128 * 128 + ((ulong)hv * 128 + dv0 + r) * 128 + lane * 4; for (int i = 0; i < 4; i++) mrow[i] = st[r][i]; }
        for (int i = 0; i < 4; i++) { qf[i] = qn[i]; kf[i] = kn[i]; }
        for (uint r = 0; r < DVR; r++) vv[r] = vn[r];
        gt = gn; bt = bn;
    }
#if !GVERIFY
    for (uint r = 0; r < DVR; r++) {
        device float* srow = state + ((ulong)hv * 128 + dv0 + r) * 128 + lane * 4;
        for (int i = 0; i < 4; i++) srow[i] = st[r][i];
    }
#endif
}

// out = rms_norm(y, w, eps) * act(z)   per (t, hv) row of 128 (act = sigmoid, or silu with GATE_SILU). y: [T,Hv,128]; z,out: [T,Hv*128]
#ifndef GATE_SILU
#define GATE_SILU 0
#endif
kernel void gdn_norm_gate(device const bfloat* y [[buffer(0)]], device const bfloat* z [[buffer(1)]],
                          device const bfloat* w [[buffer(2)]], device bfloat* out [[buffer(3)]],
                          constant uint& Hv [[buffer(4)]], constant float& eps [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = ((ulong)tg.y * Hv + tg.x) * 128 + lane * 4;
    float v[4]; float ss = 0;
    for (int i = 0; i < 4; i++) { v[i] = float(y[base + i]); ss += v[i] * v[i]; }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / 128.0f + eps);
    for (int i = 0; i < 4; i++) {
        float n = bfr(v[i] * r * float(w[lane * 4 + i]));
        const float zz = float(z[base + i]);
        out[base + i] = bfloat(n * (GATE_SILU ? zz * sigm(zz) : sigm(zz)));
    }
}
