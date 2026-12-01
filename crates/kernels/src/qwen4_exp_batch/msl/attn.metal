// Full attention (GQA, head_dim 256, partial rotary 64 half-split, qk RMS norm (1+w), output gate).
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

#define HD 256
#ifndef SEL
#define SEL 0
#endif
#ifndef CTRL
#define CTRL 0
#endif
#define NQ 24
#define NKV 2
#define ROT 64

// ---- M-RoPE (vision requests): (t, h, w) position of cache slot `s` for rotary frequency pair `j` (of 32).
// Interleaved sections [11, 11, 10]: j % 3 == 1 (j < 33) -> h, j % 3 == 2 (j < 30) -> w, otherwise t. Slots past the
// prompt table use slot + delta on all three axes.
inline float mrope_pos(uint s, uint j, device const int* tab, device const int* meta) {
    const int tlen = meta[0], delta = meta[1];
    if (int(s) >= tlen) return float(int(s) + delta);
    const uint axis = (j % 3 == 1 && j < 33) ? 1u : ((j % 3 == 2 && j < 30) ? 2u : 0u);
    return float(tab[s * 3 + axis]);
}

// q/k: RMSNorm (1+w) per head + RoPE on the first 64 dims; v: copy. K/V go straight into the cache [NKV][CAP][HD].
// Grid: (NQ + 2*NKV simdgroup slots, T); one simdgroup (32 lanes x 8 dims) per slot.
kernel void attn_prep(device const bfloat* qproj [[buffer(0)]], device const bfloat* kproj [[buffer(1)]],
                      device const bfloat* vproj [[buffer(2)]], device const bfloat* qw [[buffer(3)]],
                      device const bfloat* kw [[buffer(4)]], device bfloat* qout [[buffer(5)]],
                      device bfloat* kcache [[buffer(6)]], device bfloat* vcache [[buffer(7)]],
                      constant uint& CAP [[buffer(8)]], constant uint& pos0_c [[buffer(9)]],
                      constant float& log_theta [[buffer(10)]], constant float& eps [[buffer(11)]], constant uint& T [[buffer(12)]],
                      device const uint* ctrl [[buffer(13)]],
                      device const int* rtab [[buffer(20)]], device const int* rmeta [[buffer(21)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x, t = tg.y;
    const uint pos0 = CTRL ? ctrl[0] : pos0_c;
    device const bfloat* src; device const bfloat* w = nullptr; device bfloat* dst; bool norm = true;
    if (slot < NQ)            { src = qproj + (ulong)t * (NQ * 2 * HD) + slot * 2 * HD; w = qw; dst = qout + ((ulong)slot * T + t) * HD; }
    else if (slot < NQ + NKV) { uint h = slot - NQ; src = kproj + (ulong)t * (NKV * HD) + h * HD; w = kw; dst = kcache + ((ulong)h * CAP + pos0 + t) * HD; }
    else                      { uint h = slot - NQ - NKV; src = vproj + (ulong)t * (NKV * HD) + h * HD; dst = vcache + ((ulong)h * CAP + pos0 + t) * HD; norm = false; }
    float x[8];
    for (int i = 0; i < 8; i++) x[i] = float(src[lane * 8 + i]);
    if (!norm) { for (int i = 0; i < 8; i++) dst[lane * 8 + i] = bfloat(x[i]); return; }
    float ss = 0;
    for (int i = 0; i < 8; i++) ss += x[i] * x[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(HD) + eps);
    float y[8];
    for (int i = 0; i < 8; i++) y[i] = bfr(x[i] * r * (1.0f + float(w[lane * 8 + i])));
    // RoPE: dims j and j+32 (j < 32) rotate together; lanes 0..3 hold the first halves, lanes 4..7 the second halves.
    float p[8];
    for (int i = 0; i < 8; i++) p[i] = simd_shuffle_xor(y[i], 4);
    if (lane < 8) {
        for (int i = 0; i < 8; i++) {
            const uint j = (lane & 3) * 8 + i;
            const float ang = mrope_pos(pos0 + t, j, rtab, rmeta) * precise::exp(-(float(j) / 32.0f) * log_theta);
            const float c = precise::cos(ang), s = precise::sin(ang);
            y[i] = lane < 4 ? (y[i] * c - p[i] * s) : (y[i] * c + p[i] * s);
        }
    }
    for (int i = 0; i < 8; i++) dst[lane * 8 + i] = bfloat(y[i]);
}

// Reference-correct causal attention: one simdgroup per (q head, token), online softmax over cached keys.
// q: [T, NQ, HD]; cache [NKV][CAP][HD]; out: [T, NQ*HD]. Token t attends to positions 0 .. pos0+t.
kernel void attn_simple(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                        device const bfloat* vc [[buffer(2)]], device bfloat* out [[buffer(3)]],
                        constant uint& CAP [[buffer(4)]], constant uint& pos0 [[buffer(5)]], constant float& scale [[buffer(6)]], constant uint& T [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = tg.y, kvh = h / (NQ / NKV);
    const uint L = pos0 + t + 1;
    float qf[8], acc[8];
    for (int i = 0; i < 8; i++) { qf[i] = float(q[((ulong)h * T + t) * HD + lane * 8 + i]); acc[i] = 0; }
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + lane * 8;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + lane * 8;
    float m = -INFINITY, l = 0;
    for (uint j = 0; j < L; j++) {
        float d = 0;
        for (int i = 0; i < 8; i++) d += qf[i] * float(kb[(ulong)j * HD + i]);
        const float s = simd_sum(d) * scale;
        const float mn = max(m, s);
        const float corr = exp(m - mn), pj = exp(s - mn);
        l = l * corr + pj;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * corr + pj * float(vb[(ulong)j * HD + i]);
        m = mn;
    }
    for (int i = 0; i < 8; i++) out[((ulong)t * NQ + h) * HD + lane * 8 + i] = bfloat(acc[i] / l);
}

// out[t, h*256+i] = attn * sigmoid(gate), gate from q_proj output (second half of each head's 512)
kernel void attn_gate(device const bfloat* attn [[buffer(0)]], device const bfloat* qproj [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;               // i in [0, NQ*HD)
    const uint h = i / HD, d = i % HD;
    const float g = bfr(sigm(float(qproj[(ulong)t * (NQ * 2 * HD) + h * 2 * HD + HD + d])));
    out[(ulong)t * (NQ * HD) + i] = bfloat(float(attn[(ulong)t * (NQ * HD) + i]) * g);
}

// ---------------- flash-decoding (single query token) ----------------
// Pass A: grid (chunks, NKV). Each threadgroup (128 threads) handles CH=128 keys of one KV head for all GQA q heads of it.
//   thread i owns key j = chunk*128 + i for the q.k scores; then lanes split the 256 value dims for P.V.
// Partial results per (kvh, chunk, g): m, l, acc[256] in `part` (fp32), laid out [NKV][chunks][G][HD + 2].
#define G (NQ / NKV)      // 12 q heads per kv head
#ifndef CH
#define CH 128
#endif
#define NSG (CH / 32)
#define VD (HD / CH)       // value dims owned per thread
kernel void attn_decode_partial(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                                device const bfloat* vc [[buffer(2)]], device float* part [[buffer(3)]],
                                constant uint& CAP [[buffer(4)]], constant uint& Lc [[buffer(5)]],
                                constant float& scale [[buffer(6)]], constant uint& nchunks [[buffer(7)]],
                                device const int* toks [[buffer(8)]], device const uint* ntoks [[buffer(9)]], constant uint& QS [[buffer(10)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint chunk = tg.x, kvh = tg.y;
#if SEL
    const uint L = ntoks[0];
    threadgroup uint tk[CH];
#else
    const uint L = Lc;
#endif
    if (chunk * CH >= L) {                               // empty chunk: neutral partial (m = -inf, l = 0, acc = 0)
        device float* out = part + (((ulong)kvh * nchunks + chunk) * G) * (HD + 2);
        for (uint g = 0; g < G; g++) {
            device float* o = out + g * (HD + 2);
            for (uint d = tid; d < HD; d += CH) o[d] = 0.0f;
            if (tid == 0) { o[HD] = -INFINITY; o[HD + 1] = 0.0f; }
        }
        return;
    }
    threadgroup float qs[G * HD];        // 12 KB
    threadgroup float ps[G * CH];
    threadgroup float red[G * NSG * 2];
    for (uint i = tid; i < G * HD; i += CH) qs[i] = float(q[(ulong)(kvh * G + i / HD) * QS + (i % HD)]) * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = chunk * CH + tid;
    const bool valid = j < L;
#if SEL
    const uint kpos = valid ? (uint)toks[j] : 0u;
    tk[tid] = kpos;
#else
    const uint kpos = j;
#endif
    float s[G];
    for (uint g = 0; g < G; g++) s[g] = 0;
    if (valid) {
        device const bfloat4* kr = (device const bfloat4*)(kc + ((ulong)kvh * CAP + kpos) * HD);
        for (uint d = 0; d < HD / 4; d++) {
            float4 kv = float4(kr[d]);
            for (uint g = 0; g < G; g++) {
                threadgroup const float4* qg = (threadgroup const float4*)(qs + g * HD);
                s[g] += dot(kv, qg[d]);
            }
        }
    }
    float m[G];
    for (uint g = 0; g < G; g++) {
        float v = valid ? s[g] : -INFINITY;
        v = simd_max(v);
        if (lane == 0) red[(g * NSG + sg) * 2] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < G; g++) { float x = red[(g * NSG) * 2]; for (uint k2 = 1; k2 < NSG; k2++) x = max(x, red[(g * NSG + k2) * 2]); m[g] = x; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < G; g++) {
        float p = valid ? exp(s[g] - m[g]) : 0.0f;
        ps[g * CH + tid] = p;
        float l = simd_sum(p);
        if (lane == 0) red[(g * NSG + sg) * 2 + 1] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // P.V: each thread owns VD consecutive value dims across all G heads
    float acc[G][VD];
    for (uint g = 0; g < G; g++) for (uint i = 0; i < VD; i++) acc[g][i] = 0;
    const uint nvalid = min((uint)CH, L - min(L, chunk * CH));
    for (uint jj0 = 0; jj0 < nvalid; jj0 += 8) {
        float vv[8][VD];
#pragma clang loop unroll(full)
        for (uint u = 0; u < 8; u++) {
            const uint jj = jj0 + u;
#if SEL
            const ulong vrow = jj < nvalid ? (ulong)tk[jj] : 0ul;
#else
            const ulong vrow = jj < nvalid ? (ulong)(chunk * CH + jj) : 0ul;
#endif
            device const bfloat* vp = vc + ((ulong)kvh * CAP + vrow) * HD + tid * VD;
            for (uint i = 0; i < VD; i++) vv[u][i] = float(vp[i]);
        }
#pragma clang loop unroll(full)
        for (uint u = 0; u < 8; u++) {
            const uint jj = jj0 + u;
            for (uint g = 0; g < G; g++) { const float p = jj < nvalid ? ps[g * CH + jj] : 0.0f; for (uint i = 0; i < VD; i++) acc[g][i] += p * vv[u][i]; }
        }
    }
    device float* out = part + (((ulong)kvh * nchunks + chunk) * G) * (HD + 2);
    for (uint g = 0; g < G; g++) {
        device float* o = out + g * (HD + 2);
        for (uint i = 0; i < VD; i++) o[tid * VD + i] = acc[g][i];
        if (tid == 0) {
            float l = 0; for (uint k2 = 0; k2 < NSG; k2++) l += red[(g * NSG + k2) * 2 + 1];
            o[HD] = m[g]; o[HD + 1] = l;
        }
    }
}

// Pass B: merge chunk partials. Grid (NQ); 256 threads (one per value dim).
kernel void attn_decode_combine(device const float* part [[buffer(0)]], device bfloat* out [[buffer(1)]],
                                constant uint& nchunks [[buffer(2)]], uint h [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint kvh = h / G, g = h % G;
    float M = -INFINITY;
    for (uint c = 0; c < nchunks; c++) M = max(M, part[(((ulong)kvh * nchunks + c) * G + g) * (HD + 2) + HD]);
    float num = 0, den = 0;
    for (uint c = 0; c < nchunks; c++) {
        device const float* o = part + (((ulong)kvh * nchunks + c) * G + g) * (HD + 2);
        const float w = o[HD] == -INFINITY ? 0.0f : exp(o[HD] - M);
        num += w * o[d]; den += w * o[HD + 1];
    }
    out[(ulong)h * HD + d] = bfloat(num / den);
}

// ---- flash-decoding v2: simdgroup-per-key (coalesced K/V rows), online softmax in registers ----
// Grid (chunks, NKV); 8 simdgroups; CH2 keys per threadgroup, interleaved across simdgroups. Same `part` layout as v1.
#define CH2 128
kernel void attn_decode_partial2(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                                 device const bfloat* vc [[buffer(2)]], device float* part [[buffer(3)]],
                                 constant uint& CAP [[buffer(4)]], constant uint& L [[buffer(5)]],
                                 constant float& scale [[buffer(6)]], constant uint& nchunks [[buffer(7)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint chunk = tg.x, kvh = tg.y;
    float qf[G][8];
    for (uint g = 0; g < G; g++)
        for (int i = 0; i < 8; i++) qf[g][i] = float(q[(ulong)(kvh * G + g) * HD + lane * 8 + i]) * scale;
    float m[G], l[G], acc[G][8];
    for (uint g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0; for (int i = 0; i < 8; i++) acc[g][i] = 0; }
    device const bfloat* kb = kc + (ulong)kvh * CAP * HD + lane * 8;
    device const bfloat* vb = vc + (ulong)kvh * CAP * HD + lane * 8;
    for (uint jj = 0; jj < CH2 / 8; jj++) {
        const uint j = chunk * CH2 + sg + jj * 8;
        if (j >= L) break;
        float kf[8], vf[8];
        for (int i = 0; i < 8; i++) { kf[i] = float(kb[(ulong)j * HD + i]); vf[i] = float(vb[(ulong)j * HD + i]); }
        float s[G];
        for (uint g = 0; g < G; g++) { float d = 0; for (int i = 0; i < 8; i++) d += qf[g][i] * kf[i]; s[g] = d; }
        for (uint g = 0; g < G; g++) s[g] = simd_sum(s[g]);
        for (uint g = 0; g < G; g++) {
            const float mn = max(m[g], s[g]);
            const float corr = exp(m[g] - mn), p = exp(s[g] - mn);
            l[g] = l[g] * corr + p;
            for (int i = 0; i < 8; i++) acc[g][i] = acc[g][i] * corr + p * vf[i];
            m[g] = mn;
        }
    }
    // merge the 8 simdgroups: global max, then rescaled sums
    threadgroup float tm[8 * G], tl[8 * G], tacc[G * HD];
    if (lane == 0) for (uint g = 0; g < G; g++) { tm[sg * G + g] = m[g]; tl[sg * G + g] = l[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M[G];
    for (uint g = 0; g < G; g++) { float x = -INFINITY; for (uint s2 = 0; s2 < 8; s2++) x = max(x, tm[s2 * G + g]); M[g] = x; }
    for (uint r = 0; r < 8; r++) {
        if (sg == r) {
            for (uint g = 0; g < G; g++) {
                const float w = (m[g] == -INFINITY) ? 0.0f : exp(m[g] - M[g]);
                for (int i = 0; i < 8; i++) {
                    const uint d = lane * 8 + i;
                    tacc[g * HD + d] = (r == 0 ? 0.0f : tacc[g * HD + d]) + w * acc[g][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = part + (((ulong)kvh * nchunks + chunk) * G) * (HD + 2);
    if (sg < 4) {
        // 4 simdgroups x 3 heads each write the merged accumulators
        for (uint gi = 0; gi < 3; gi++) {
            const uint g = sg * 3 + gi;
            device float* o = out + g * (HD + 2);
            for (int i = 0; i < 8; i++) o[lane * 8 + i] = tacc[g * HD + lane * 8 + i];
            if (lane == 0) {
                float ls = 0; for (uint s2 = 0; s2 < 8; s2++) ls += (tm[s2 * G + g] == -INFINITY) ? 0.0f : tl[s2 * G + g] * exp(tm[s2 * G + g] - M[g]);
                o[HD] = M[g]; o[HD + 1] = ls;
            }
        }
    }
}


// ---------------- sparse prefill attention ----------------
// One threadgroup (128 threads) per (query row, kv head): all 12 q heads of the kv head attend to the row's token list
// toks[row*TS ..], processed in chunks of 128 keys with an online softmax. q: head-major [24][T][256]; out: [T][24*256].
kernel void attn_sparse_pf(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                           device const int* toks [[buffer(3)]], device const uint* ntoks [[buffer(4)]], device bfloat* out [[buffer(5)]],
                           constant uint& CAP [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& TS [[buffer(8)]],
                           constant float& scale [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x, kvh = tg.y;
    threadgroup float qs[G * HD];
    threadgroup float ps[G * CH];
    threadgroup uint tk[CH];
    threadgroup float red[G * 4 * 2];
    for (uint i = tid; i < G * HD; i += 128) qs[i] = float(q[((ulong)(kvh * G + i / HD) * T + row) * HD + (i % HD)]) * scale;
    const uint n = ntoks[row];
    device const int* tl = toks + (ulong)row * TS;
    float m[G], l[G], acc0[G], acc1[G];
    for (uint g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0; acc0[g] = 0; acc1[g] = 0; }
    for (uint c = 0; c * CH < n; c++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint j = c * CH + tid;
        const bool valid = j < n;
        const uint kpos = valid ? (uint)tl[j] : 0u;
        tk[tid] = kpos;
        float s[G];
        for (uint g = 0; g < G; g++) s[g] = 0;
        if (valid) {
            device const bfloat4* kr = (device const bfloat4*)(kc + ((ulong)kvh * CAP + kpos) * HD);
            for (uint d = 0; d < HD / 4; d++) {
                float4 kv = float4(kr[d]);
                for (uint g = 0; g < G; g++) s[g] += dot(kv, ((threadgroup const float4*)(qs + g * HD))[d]);
            }
        }
        for (uint g = 0; g < G; g++) {
            float v = valid ? s[g] : -INFINITY;
            v = simd_max(v);
            if (lane == 0) red[(g * 4 + sg) * 2] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float corr[G];
        for (uint g = 0; g < G; g++) {
            const float cm = max(max(red[(g * 4) * 2], red[(g * 4 + 1) * 2]), max(red[(g * 4 + 2) * 2], red[(g * 4 + 3) * 2]));
            const float mn = max(m[g], cm);
            corr[g] = exp(m[g] - mn);
            m[g] = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < G; g++) {
            const float p = valid ? exp(s[g] - m[g]) : 0.0f;
            ps[g * CH + tid] = p;
            const float lsum = simd_sum(p);
            if (lane == 0) red[(g * 4 + sg) * 2 + 1] = lsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < G; g++) {
            l[g] = l[g] * corr[g] + red[(g * 4) * 2 + 1] + red[(g * 4 + 1) * 2 + 1] + red[(g * 4 + 2) * 2 + 1] + red[(g * 4 + 3) * 2 + 1];
            acc0[g] *= corr[g]; acc1[g] *= corr[g];
        }
        const uint nvalid = min((uint)CH, n - c * CH);
        for (uint jj = 0; jj < nvalid; jj++) {
            const float2 vv = float2(((device const bfloat2*)(vc + ((ulong)kvh * CAP + tk[jj]) * HD))[tid]);
            for (uint g = 0; g < G; g++) { const float p = ps[g * CH + jj]; acc0[g] += p * vv.x; acc1[g] += p * vv.y; }
        }
    }
    for (uint g = 0; g < G; g++) {
        const float inv = l[g] > 0 ? 1.0f / l[g] : 0.0f;
        device bfloat2* o = (device bfloat2*)(out + (ulong)row * (NQ * HD) + (kvh * G + g) * HD);
        o[tid] = bfloat2(bfloat(acc0[g] * inv), bfloat(acc1[g] * inv));
    }
}
