#include <metal_stdlib>
using namespace metal;
#ifndef GS
#define GS 64
#endif
#ifndef DIL
#define DIL 3
#endif
inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint ldw(device const uint* p, uint j, uint sh) { return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh))); }

// Quantized (8-bit, group GS) embedding row gather, written HC times (hidden streams are tiled): out [T, HC*H].
// grid: (H/4 words, T). W row = H*8/32 words.
kernel void embed_tile(device const uint* ids [[buffer(0)]], device const uint* w [[buffer(1)]],
                       device const bfloat* scales [[buffer(2)]], device const bfloat* biases [[buffer(3)]],
                       device bfloat* out [[buffer(4)]], constant uint& H [[buffer(5)]], constant uint& HC [[buffer(6)]],
                       constant uint& wsh [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j >= H / 4) return;
    const ulong tok = ids[t];
    const uint v = ldw(w + tok * (H / 4), j, wsh);
    const uint g = (j * 4) / GS;
    const float sc = float(scales[tok * (H / GS) + g]), bi = float(biases[tok * (H / GS) + g]);
    for (uint b = 0; b < 4; b++) {
        bfloat o = bfloat(sc * float((v >> (8 * b)) & 0xFF) + bi);
        for (uint s = 0; s < HC; s++) out[(ulong)t * HC * H + s * H + j * 4 + b] = o;
    }
}

// Greedy argmax over `n` bf16 logits (one threadgroup of 1024 threads) -> out[0]
kernel void argmax_bf16(device const bfloat* x [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY; uint bi = 0;
    for (uint i = tid; i < n; i += 1024) { float v = float(x[i]); if (v > best) { best = v; bi = i; } }
    float gb = simd_max(best);
    uint cand = (best == gb) ? bi : 0xFFFFFFFFu;
    uint gi = simd_min(cand);
    threadgroup float rb[32]; threadgroup uint ri[32];
    if (lane == 0) { rb[sg] = gb; ri[sg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = rb[0]; uint i = ri[0];
        for (uint s = 1; s < 32; s++) if (rb[s] > b || (rb[s] == b && ri[s] < i)) { b = rb[s]; i = ri[s]; }
        out[0] = i;
    }
}

// argmax over a reduced vocabulary: writes map[argmax] (the full-vocabulary id) instead of the index
kernel void argmax_map(device const bfloat* x [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]], device const uint* map [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY; uint bi = 0;
    for (uint i = tid; i < n; i += 1024) { float v = float(x[i]); if (v > best) { best = v; bi = i; } }
    float gb = simd_max(best);
    uint cand = (best == gb) ? bi : 0xFFFFFFFFu;
    uint gi = simd_min(cand);
    threadgroup float rb[32]; threadgroup uint ri[32];
    if (lane == 0) { rb[sg] = gb; ri[sg] = gi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = rb[0]; uint i = ri[0];
        for (uint s = 1; s < 32; s++) if (rb[s] > b || (rb[s] == b && ri[s] < i)) { b = rb[s]; i = ri[s]; }
        out[0] = map[i];
    }
}

// PLE gate: per (t, stream s): gate = sum_d(keys[t,s,d] * queries[t,s,d]) / sqrt(H); gate = sign*sqrt(max(|g|,1e-6));
// gated[t,s,d] = sigmoid(gate) * values[t,d].  One simdgroup per (s, t).
kernel void ple_gated(device const bfloat* keys [[buffer(0)]], device const bfloat* queries [[buffer(1)]],
                      device const bfloat* values [[buffer(2)]], device bfloat* gated [[buffer(3)]],
                      constant uint& H [[buffer(4)]], constant uint& HC [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.x, t = tg.y;
    device const bfloat* kp = keys + ((ulong)t * HC + s) * H;
    device const bfloat* qp = queries + ((ulong)t * HC + s) * H;
    float acc = 0;
    for (uint d = lane; d < H; d += 32) acc += bfr(float(kp[d]) * float(qp[d]));
    acc = simd_sum(acc);
    float g = bfr(bfr(acc) / sqrt((float)H));
    g = (g > 0 ? 1.0f : (g < 0 ? -1.0f : 0.0f)) * bfr(sqrt(max(fabs(g), 1e-6f)));
    const float sg = bfr(sigm(g));
    for (uint d = lane; d < H; d += 32) gated[((ulong)t * HC + s) * H + d] = bfloat(sg * float(values[(ulong)t * H + d]));
}

// PLE short conv: depthwise, kernel 4, dilation DIL, with (3*DIL)-row left state; + SiLU; residual add of `res`:
// out[t,c] = res[t,c] + silu(sum_j w[c][j] * in[t - (3-j)*DIL, c])    (in = concat(state, normed))
// x,out,res: [T,C]; state_in/out: [3*DIL, C] (ping-pong). Thread per channel; sequential over T (T is the prefill length).
kernel void ple_conv(device const bfloat* x [[buffer(0)]], device const bfloat* state_in [[buffer(1)]],
                     device const bfloat* w [[buffer(2)]], device const bfloat* res [[buffer(3)]],
                     device bfloat* out [[buffer(4)]], device bfloat* state_out [[buffer(5)]],
                     constant uint& T [[buffer(6)]], constant uint& C [[buffer(7)]],
                     device bfloat* state_mid [[buffer(8)]], constant uint& want_mid [[buffer(9)]], uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const int S = 3 * DIL;
    const float w0 = float(w[c * 4]), w1 = float(w[c * 4 + 1]), w2 = float(w[c * 4 + 2]), w3 = float(w[c * 4 + 3]);
    for (uint t = 0; t < T; t++) {
        // inputs at relative positions t-3*DIL .. t in concat(state, x)
        float v[4];
        for (int j = 0; j < 4; j++) {
            int idx = (int)t - (3 - j) * DIL;          // index into x timeline
            v[j] = idx >= 0 ? float(x[(ulong)idx * C + c]) : float(state_in[(ulong)(idx + S) * C + c]);
        }
        float c1 = bfr(w0 * v[0] + w1 * v[1] + w2 * v[2] + w3 * v[3]);
        float sil = bfr(c1 * bfr(sigm(c1)));
        out[(ulong)t * C + c] = bfloat(float(res[(ulong)t * C + c]) + sil);
        if (t < want_mid) {   // window after row t: last S rows of concat(state, x[0..t+1))
            for (int r = 0; r < S; r++) { int idx = (int)(t + 1) - S + r; state_mid[((ulong)t * S + r) * C + c] = bfloat(idx >= 0 ? float(x[(ulong)idx * C + c]) : float(state_in[(ulong)(idx + S) * C + c])); }
        }
    }
    // new state = last S rows of concat(state, x)
    for (int r = 0; r < S; r++) {
        int idx = (int)T - S + r;
        state_out[(ulong)r * C + c] = bfloat(idx >= 0 ? float(x[(ulong)idx * C + c]) : float(state_in[(ulong)(idx + S) * C + c]));
    }
}

kernel void add_bf16(device bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) a[i] = bfloat(float(a[i]) + float(b[i]));
}

// ---- GPU PLE gather for a single decode token ----
// tab layout (device const long*): [0..2] multipliers, [3] eos, [4..19] head sizes, [20..35] head offsets, [36..164] shard row offsets (129), [165] code bits, [166] scale groups per row
// tens: 128 x 3 x {slot, byte offset} (weight, scales, biases); the PLE shard files are bound as buffers 6..15 (slot = which one).
// ctx: 2 x long (previous 2 tokens), updated in place.
kernel void ple_decode(device const uint* tok_buf [[buffer(0)]], device const long* tab [[buffer(1)]],
                       device const long* tens [[buffer(2)]], device long* ctx [[buffer(3)]], device bfloat* emb [[buffer(4)]],
                       constant uint& tok_index [[buffer(5)]],
                       device const uchar* s0 [[buffer(6)]], device const uchar* s1 [[buffer(7)]], device const uchar* s2 [[buffer(8)]],
                       device const uchar* s3 [[buffer(9)]], device const uchar* s4 [[buffer(10)]], device const uchar* s5 [[buffer(11)]],
                       device const uchar* s6 [[buffer(12)]], device const uchar* s7 [[buffer(13)]], device const uchar* s8 [[buffer(14)]],
                       device const uchar* s9 [[buffer(15)]], device long* ctx_out [[buffer(16)]], constant uint& emb_off [[buffer(17)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup long rows[16];
    threadgroup long c0s, c1s, toks;
    if (tid == 0) { c0s = ctx[0]; c1s = ctx[1]; toks = (long)tok_buf[tok_index]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        const long eos = tab[3];
        const long c0 = c0s, c1 = c1s, tok = toks;
        const long prev_eos = (c1 == eos) ? 1 : ((c0 == eos) ? 0 : -1);
        const long pos_in_seg = 2 - (prev_eos + 1);
        const long sh1 = (pos_in_seg >= 1) ? c1 : eos;
        const long sh2 = (pos_in_seg >= 2) ? c0 : eos;
        long mixed = (tid < 8) ? (tok * tab[0]) ^ (sh1 * tab[1]) : ((tok * tab[0]) ^ (sh1 * tab[1])) ^ (sh2 * tab[2]);
        rows[tid] = (mixed % tab[4 + tid]) + tab[20 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < 2048; o += 256) {
        const uint h = o / 128, d = o % 128;
        const long row = rows[h];
        uint lo = 0, hi = 128;
        while (lo < hi) { uint mid = (lo + hi + 1) / 2; if (tab[36 + mid] <= row) lo = mid; else hi = mid - 1; }
        const ulong local = (ulong)(row - tab[36 + lo]);
        device const uchar* base[3];
        for (uint k = 0; k < 3; k++) {
            const long slot = tens[(lo * 3 + k) * 2], off = tens[(lo * 3 + k) * 2 + 1];
            device const uchar* b = s0;
            if (slot == 1) b = s1; else if (slot == 2) b = s2; else if (slot == 3) b = s3; else if (slot == 4) b = s4;
            else if (slot == 5) b = s5; else if (slot == 6) b = s6; else if (slot == 7) b = s7; else if (slot == 8) b = s8; else if (slot == 9) b = s9;
            base[k] = b + off;
        }
        const uint pb = uint(tab[165]), ng = uint(tab[166]);          // code width (4 or 6 bits), scale groups per row
        device const uchar* w = base[0] + local * (128 * pb / 8);
        device const uchar* sc = base[1] + (local * ng + d / (128 / ng)) * 2;
        device const uchar* bi = base[2] + (local * ng + d / (128 / ng)) * 2;
        const uint bit = d * pb, byte = bit / 8, sh = bit % 8;
        const uint v = ((uint(w[byte]) | (uint(w[byte + 1]) << 8)) >> sh) & ((1u << pb) - 1u);
        const float s = as_type<float>((uint(sc[0]) | (uint(sc[1]) << 8)) << 16);
        const float b = as_type<float>((uint(bi[0]) | (uint(bi[1]) << 8)) << 16);
        emb[emb_off + o] = bfloat(s * float(v) + b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { ctx_out[0] = c1s; ctx_out[1] = toks; }
}

// ---- GPU PLE gather for a prefill chunk: one threadgroup per token (ids in tok_buf, previous context in c0 / c1) ----
// tab layout (device const long*): [0..2] multipliers, [3] eos, [4..19] head sizes, [20..35] head offsets, [36..164] shard row offsets (129), [165] code bits, [166] scale groups per row
// tens: 128 x 3 x {slot, byte offset} (weight, scales, biases); the PLE shard files are bound as buffers 6..15 (slot = which one).
// ctx: 2 x long (previous 2 tokens), updated in place.
kernel void ple_prefill(device const uint* tok_buf [[buffer(0)]], device const long* tab [[buffer(1)]],
                       device const long* tens [[buffer(2)]], constant long& pc0 [[buffer(3)]], device bfloat* emb [[buffer(4)]],
                       constant long& pc1 [[buffer(5)]],
                       device const uchar* s0 [[buffer(6)]], device const uchar* s1 [[buffer(7)]], device const uchar* s2 [[buffer(8)]],
                       device const uchar* s3 [[buffer(9)]], device const uchar* s4 [[buffer(10)]], device const uchar* s5 [[buffer(11)]],
                       device const uchar* s6 [[buffer(12)]], device const uchar* s7 [[buffer(13)]], device const uchar* s8 [[buffer(14)]],
                       device const uchar* s9 [[buffer(15)]], uint tid [[thread_index_in_threadgroup]], uint ti [[threadgroup_position_in_grid]]) {
    threadgroup long rows[16];
    threadgroup long c0s, c1s, toks;
    if (tid == 0) {
        toks = (long)tok_buf[ti];
        c1s = ti >= 1 ? (long)tok_buf[ti - 1] : pc1;
        c0s = ti >= 2 ? (long)tok_buf[ti - 2] : (ti == 1 ? pc1 : pc0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        const long eos = tab[3];
        const long c0 = c0s, c1 = c1s, tok = toks;
        const long prev_eos = (c1 == eos) ? 1 : ((c0 == eos) ? 0 : -1);
        const long pos_in_seg = 2 - (prev_eos + 1);
        const long sh1 = (pos_in_seg >= 1) ? c1 : eos;
        const long sh2 = (pos_in_seg >= 2) ? c0 : eos;
        long mixed = (tid < 8) ? (tok * tab[0]) ^ (sh1 * tab[1]) : ((tok * tab[0]) ^ (sh1 * tab[1])) ^ (sh2 * tab[2]);
        rows[tid] = (mixed % tab[4 + tid]) + tab[20 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < 2048; o += 256) {
        const uint h = o / 128, d = o % 128;
        const long row = rows[h];
        uint lo = 0, hi = 128;
        while (lo < hi) { uint mid = (lo + hi + 1) / 2; if (tab[36 + mid] <= row) lo = mid; else hi = mid - 1; }
        const ulong local = (ulong)(row - tab[36 + lo]);
        device const uchar* base[3];
        for (uint k = 0; k < 3; k++) {
            const long slot = tens[(lo * 3 + k) * 2], off = tens[(lo * 3 + k) * 2 + 1];
            device const uchar* b = s0;
            if (slot == 1) b = s1; else if (slot == 2) b = s2; else if (slot == 3) b = s3; else if (slot == 4) b = s4;
            else if (slot == 5) b = s5; else if (slot == 6) b = s6; else if (slot == 7) b = s7; else if (slot == 8) b = s8; else if (slot == 9) b = s9;
            base[k] = b + off;
        }
        const uint pb = uint(tab[165]), ng = uint(tab[166]);          // code width (4 or 6 bits), scale groups per row
        device const uchar* w = base[0] + local * (128 * pb / 8);
        device const uchar* sc = base[1] + (local * ng + d / (128 / ng)) * 2;
        device const uchar* bi = base[2] + (local * ng + d / (128 / ng)) * 2;
        const uint bit = d * pb, byte = bit / 8, sh = bit % 8;
        const uint v = ((uint(w[byte]) | (uint(w[byte + 1]) << 8)) >> sh) & ((1u << pb) - 1u);
        const float s = as_type<float>((uint(sc[0]) | (uint(sc[1]) << 8)) << 16);
        const float b = as_type<float>((uint(bi[0]) | (uint(bi[1]) << 8)) << 16);
        emb[(ulong)ti * 2048 + o] = bfloat(s * float(v) + b);
    }
}

// Cache prefetch: read [n16 x 16B] and discard (pulls the lines into the GPU/system caches for a following kernel).
kernel void prefetch_read(device const uint4* buf [[buffer(0)]], device uint* sink [[buffer(1)]], constant uint& n16 [[buffer(2)]],
                          uint i [[thread_position_in_grid]], uint ng [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint j = i; j < n16; j += ng) acc ^= buf[j];
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xDEADBEEFu) sink[0] = 1;
}

// MTP input fusion: out[t, s, j] = bf16( pe[t, j] + ph[t*4 + s, j] )  (embedding projection broadcast over the 4 streams)
kernel void mtp_fuse(device const bfloat* pe [[buffer(0)]], device const bfloat* ph [[buffer(1)]], device bfloat* out [[buffer(2)]],
                     uint3 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, s = gid.y, t = gid.z;
    if (j >= 2048) return;
    out[((ulong)t * 4 + s) * 2048 + j] = bfloat(float(pe[(ulong)t * 2048 + j]) + float(ph[((ulong)t * 4 + s) * 2048 + j]));
}

kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

// conditional copy: only when the previous round REJECTED the draft (ctrl[1] == 0)
kernel void copy_u32_if_reject(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                               device const uint* ctrl [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (ctrl[1] == 0 && i < n) dst[i] = src[i];
}

// ---- GPU-resident speculative round control ----
// state: [0]=cur token, [1]=draft token, [2]=next cur.  ctrl: [0]=committed position, [1]=accept flag, [2]=round counter.
kernel void spec_prep(device const uint* state [[buffer(0)]], device uint* ids [[buffer(1)]]) { ids[0] = state[0]; ids[1] = state[1]; }

kernel void spec_decide(device const uint* tok [[buffer(0)]], device uint* state [[buffer(1)]], device uint* ctrl [[buffer(2)]],
                        device uint* ring [[buffer(3)]], device uint* mtp_ids [[buffer(4)]], constant uint& ring_size [[buffer(5)]]) {
    const uint n2 = tok[0], n3 = tok[1], draft = state[1];
    const uint accept = (n2 == draft) ? 1u : 0u;
    const uint round = ctrl[2];
    ctrl[1] = accept;
    device uint* e = ring + (round % ring_size) * 4;
    e[0] = n2; e[1] = n3; e[2] = accept; e[3] = round;
    mtp_ids[0] = n2; mtp_ids[1] = n3;
    state[2] = accept ? n3 : n2;
}

kernel void spec_finish(device const uint* mtp_tok [[buffer(0)]], device uint* state [[buffer(1)]], device uint* ctrl [[buffer(2)]]) {
    const uint accept = ctrl[1];
    state[0] = state[2];
    state[1] = accept ? mtp_tok[1] : mtp_tok[0];
    ctrl[0] += accept ? 2u : 1u;
    ctrl[2] += 1u;
}

// PLE context after the round: ctx = accept ? ctx_full : ctx_mid
kernel void ple_ctx_select(device const long* ctx_mid [[buffer(0)]], device const long* ctx_full [[buffer(1)]], device long* ctx [[buffer(2)]],
                           device const uint* ctrl [[buffer(3)]]) {
    const device long* src = ctrl[1] ? ctx_full : ctx_mid;
    ctx[0] = src[0]; ctx[1] = src[1];
}

// ---- generalized speculative round: R verify rows (R-1 drafts) ----
// state: [0]=cur, [1..3]=drafts d1..d3, [7]=next cur.  ctrl: [0]=committed position, [1]=accepted drafts a (0..R-1), [2]=round.
// ring entry (8 words): [0]=a, [1]=round, [2..2+R)=verified tokens n_0..n_{R-1}.
kernel void specn_prep(device const uint* state [[buffer(0)]], device uint* ids [[buffer(1)]], constant uint& R [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < R) ids[i] = state[i];
}

kernel void specn_decide(device const uint* tok [[buffer(0)]], device uint* state [[buffer(1)]], device uint* ctrl [[buffer(2)]],
                         device uint* ring [[buffer(3)]], device uint* mtp_ids [[buffer(4)]], constant uint& ring_size [[buffer(5)]], constant uint& R [[buffer(6)]]) {
    uint a = 0;
    while (a + 1 < R && tok[a] == state[1 + a]) a++;      // draft d_{a+1} accepted iff it equals the verified token of the previous row
    const uint round = ctrl[2];
    ctrl[1] = a;
    device uint* e = ring + (round % ring_size) * 8;
    e[0] = a; e[1] = round;
    for (uint i = 0; i < R; i++) { e[2 + i] = tok[i]; mtp_ids[i] = tok[i]; }
    state[7] = tok[a];
}

// after the MTP batch pass: next round's cur = verified token n_a, first draft = MTP guess of row a, advance the committed position
kernel void specn_finish(device const uint* mtp_tok [[buffer(0)]], device uint* state [[buffer(1)]], device uint* ctrl [[buffer(2)]]) {
    const uint a = ctrl[1];
    state[0] = state[7];
    state[1] = mtp_tok[a];
    ctrl[0] += a + 1u;
    ctrl[2] += 1u;
}

// chain hidden input: copy the pre-mixer MTP hidden of row a (8192 bf16 = 4096 words) to `dst`
kernel void specn_pick_hidden(device const uint* hid [[buffer(0)]], device uint* dst [[buffer(1)]], device const uint* ctrl [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < 4096) dst[i] = hid[ctrl[1] * 4096 + i];
}

// chain step input: token = state[j]; ctrl2 = ctrl with the committed position advanced by `off`
kernel void specn_chain_in(device const uint* state [[buffer(0)]], device uint* ids1 [[buffer(1)]], device const uint* ctrl [[buffer(2)]], device uint* ctrl2 [[buffer(3)]],
                           constant uint& j [[buffer(4)]], constant uint& off [[buffer(5)]]) {
    ids1[0] = state[j];
    ctrl2[0] = ctrl[0] + off; ctrl2[1] = ctrl[1]; ctrl2[2] = ctrl[2];
}

kernel void specn_chain_out(device const uint* tok [[buffer(0)]], device uint* state [[buffer(1)]], constant uint& j [[buffer(2)]]) { state[j] = tok[0]; }

// rollback: restore the snapshot of the accepted row when a < D (src = [D][stride words])
kernel void copy_u32_sel(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& stride [[buffer(3)]],
                         constant uint& D [[buffer(4)]], device const uint* ctrl [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    const uint a = ctrl[1];
    if (a < D && i < n) dst[i] = src[(ulong)a * stride + i];
}

// PLE token context after the round = context after consuming row a (ctxs[i] = after row i)
kernel void ple_ctx_selectn(device const long* ctxs [[buffer(0)]], device long* ctx [[buffer(1)]], device const uint* ctrl [[buffer(2)]]) {
    const uint a = ctrl[1];
    ctx[0] = ctxs[a * 2]; ctx[1] = ctxs[a * 2 + 1];
}


// ---------------- speculative sampling ----------------
// Top-K (K <= 64) logits of each row (radix select on order-preserving keys, 3 passes of 11/11/10 bits), sorted descending.
// Grid (R) threadgroups of 1024 threads. cidx [R][64] token ids, cval [R][64] logits.
inline uint okey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void logits_topk(device const bfloat* x [[buffer(0)]], device uint* cidx [[buffer(1)]], device float* cval [[buffer(2)]],
                        constant uint& n [[buffer(3)]], constant uint& K [[buffer(4)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const bfloat* xr = x + (ulong)row * n;
    threadgroup atomic_uint hist[2048]; threadgroup uint sgt[64]; threadgroup uint st[2];
    threadgroup uint selk[64]; threadgroup uint seli[64];
    if (tid == 0) { st[0] = 0; st[1] = K; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 3; pass++) {
        const uint nbits = pass == 2 ? 10u : 11u, shift = pass == 0 ? 21u : (pass == 1 ? 10u : 0u), mask = (1u << nbits) - 1u;
        for (uint i = tid; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = st[0];
        for (uint i = tid; i < n; i += 1024) {
            const uint key = okey(float(xr[i]));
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
    // gather in index order: (#greater before) + min(#equal before, take_eq)
    const uint B = (n + 1023) / 1024, lo = min(tid * B, n), hi = min(lo + B, n);
    uint ce = 0, cg = 0;
    for (uint i = lo; i < hi; i++) { const uint key = okey(float(xr[i])); ce += key == thr; cg += key > thr; }
    const uint ex_e = simd_prefix_exclusive_sum(ce), tot_e = simd_sum(ce), ex_g = simd_prefix_exclusive_sum(cg), tot_g = simd_sum(cg);
    if (lane == 0) { sgt[sg] = tot_e; sgt[32 + sg] = tot_g; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = ex_e, gb = ex_g;
    for (uint k = 0; k < sg; k++) { rank += sgt[k]; gb += sgt[32 + k]; }
    for (uint i = lo; i < hi; i++) {
        const uint key = okey(float(xr[i]));
        if (key > thr) { const uint sl = gb + min(rank, take_eq); if (sl < 64) { selk[sl] = key; seli[sl] = i; } gb++; }
        else if (key == thr) { if (rank < take_eq) { const uint sl = gb + rank; if (sl < 64) { selk[sl] = key; seli[sl] = i; } } rank++; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {   // insertion sort, descending key (stable: lower index first among equals)
        for (uint a = 1; a < K; a++) { const uint k = selk[a], v = seli[a]; int b = int(a) - 1;
            while (b >= 0 && selk[b] < k) { selk[b + 1] = selk[b]; seli[b + 1] = seli[b]; b--; }
            selk[b + 1] = k; seli[b + 1] = v; }
        for (uint a = 0; a < K; a++) { cidx[row * 64 + a] = seli[a]; cval[row * 64 + a] = float(xr[seli[a]]); }
    }
}

inline float urand(uint seed, uint round, uint i, uint purpose) {
    uint h = seed ^ (round * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu) ^ (purpose * 0xC2B2AE35u);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
// Filtered (temperature, top-k = K candidates, top-p) distribution of one candidate row, recomputed from the logits on demand
// (no private probability arrays: they miscompiled on this toolchain). prob(j) = w(j) / z2 for j < keep.
inline float cw(device const float* cv, uint j, float temp) { return exp((cv[j] - cv[0]) / temp); }
inline void cfilter(device const float* cv, uint K, float temp, float top_p, thread uint& keep, thread float& z2) {
    float z = 0; for (uint j = 0; j < K; j++) z += cw(cv, j, temp);
    float acc = 0; keep = K; bool done = false;
    for (uint j = 0; j < K; j++) { if (!done) { acc += cw(cv, j, temp) / z; if (acc >= top_p) { keep = j + 1; done = true; } } }
    z2 = 0; for (uint j = 0; j < keep; j++) z2 += cw(cv, j, temp);
}
// Speculative sampling with deterministic (greedy) drafts: draft d of row i is accepted with probability p_i(d); on rejection the
// token is drawn from p_i with d removed (renormalized); after R-1 acceptances the bonus is drawn from p_{R-1}. The output
// distribution equals sampling the target model token by token (temperature, top-k, top-p applied to every row).
kernel void specn_decide_sample(device const uint* cidx [[buffer(0)]], device const float* cval [[buffer(1)]], device uint* state [[buffer(2)]], device uint* ctrl [[buffer(3)]],
                                device uint* ring [[buffer(4)]], device uint* mtp_ids [[buffer(5)]], constant uint& ring_size [[buffer(6)]], constant uint& R [[buffer(7)]],
                                constant uint& K [[buffer(8)]], constant float& temp [[buffer(9)]], constant float& top_p [[buffer(10)]], constant uint& seed [[buffer(11)]]) {
    const uint round = ctrl[2];
    uint tok[4] = {0, 0, 0, 0}; uint a = 0;
    for (uint i = 0; i < R; i++) {
        device const float* cv = cval + i * 64; device const uint* ci = cidx + i * 64;
        uint keep; float z2; cfilter(cv, K, temp, top_p, keep, z2);
        if (i + 1 < R) {
            const uint d = state[1 + i];
            float wd = 0; uint jd = 64;
            for (uint j = 0; j < keep; j++) if (ci[j] == d) { wd = cw(cv, j, temp); jd = j; }
            if (urand(seed, round, i, 0) * z2 < wd) { tok[i] = d; a = i + 1; continue; }
            float r = urand(seed, round, i, 1) * (z2 - wd); uint pick = jd == 0 ? 1 : 0; bool done = false;
            for (uint j = 0; j < keep; j++) { if (j == jd || done) continue; pick = j; r -= cw(cv, j, temp); if (r <= 0) done = true; }
            tok[i] = ci[min(pick, keep - 1)]; a = i; break;
        } else {
            float r = urand(seed, round, i, 1) * z2; uint pick = 0; bool done = false;
            for (uint j = 0; j < keep; j++) { if (done) continue; pick = j; r -= cw(cv, j, temp); if (r <= 0) done = true; }
            tok[i] = ci[pick]; a = i;
        }
    }
    ctrl[1] = a;
    device uint* e = ring + (round % ring_size) * 8;
    e[0] = a; e[1] = round;
    for (uint i = 0; i < R; i++) { const uint t = i <= a ? tok[i] : tok[a]; e[2 + i] = t; mtp_ids[i] = t; }
    state[7] = tok[a];
}

// Sample one draft token per row from the draft head's filtered distribution q (temperature, top-p over the top-K candidates of
// logits_topk) and keep q: qid/qp [row][64]. map: candidate index -> token id (reduced-vocabulary draft head).
kernel void draft_pick(device const uint* cidx [[buffer(0)]], device const float* cval [[buffer(1)]], device const uint* map [[buffer(2)]],
                       device uint* out_tok [[buffer(3)]], device uint* qid [[buffer(4)]], device float* qp [[buffer(5)]],
                       constant uint& K [[buffer(6)]], constant float& temp [[buffer(7)]], constant float& top_p [[buffer(8)]], constant uint& seed [[buffer(9)]],
                       device const uint* ctrl [[buffer(10)]], constant uint& salt [[buffer(11)]], constant uint& rows [[buffer(12)]], uint i [[thread_position_in_grid]]) {
    if (i >= rows) return;
    device const float* cv = cval + i * 64; device const uint* ci = cidx + i * 64;
    uint keep; float z2; cfilter(cv, K, temp, top_p, keep, z2);
    float r = urand(seed, ctrl[2], i, salt) * z2; uint pick = 0; bool done = false;
    for (uint j = 0; j < keep; j++) { if (done) continue; pick = j; r -= cw(cv, j, temp); if (r <= 0) done = true; }
    for (uint j = 0; j < 64; j++) { qid[i * 64 + j] = j < keep ? map[ci[j]] : 0xFFFFFFFFu; qp[i * 64 + j] = j < keep ? cw(cv, j, temp) / z2 : 0.0f; }
    out_tok[i] = map[ci[pick]];
}
// copy one row of q (row = ctrl[1] when use_a, else `row`) into slot `slot` of the per-depth q store
kernel void q_copy(device const uint* qid [[buffer(0)]], device const float* qp [[buffer(1)]], device uint* sid [[buffer(2)]], device float* sp [[buffer(3)]],
                   device const uint* ctrl [[buffer(4)]], constant uint& use_a [[buffer(5)]], constant uint& row [[buffer(6)]], constant uint& slot [[buffer(7)]], uint j [[thread_position_in_grid]]) {
    if (j >= 64) return;
    const uint r = use_a ? ctrl[1] : row;
    sid[slot * 64 + j] = qid[r * 64 + j]; sp[slot * 64 + j] = qp[r * 64 + j];
}
inline float qof(device const uint* sid, device const float* sq, uint slot, uint id) { float q = 0; for (uint t = 0; t < 64; t++) if (sid[slot * 64 + t] == id) q = sq[slot * 64 + t]; return q; }
// Speculative sampling with sampled drafts (Leviathan/Chen): draft d ~ q is accepted with probability min(1, p(d) / q(d));
// on rejection the token is drawn from max(0, p - q) (renormalized); after R-1 acceptances the bonus is drawn from p_{R-1}.
kernel void specn_decide_sampleq(device const uint* cidx [[buffer(0)]], device const float* cval [[buffer(1)]], device uint* state [[buffer(2)]], device uint* ctrl [[buffer(3)]],
                                 device uint* ring [[buffer(4)]], device uint* mtp_ids [[buffer(5)]], constant uint& ring_size [[buffer(6)]], constant uint& R [[buffer(7)]],
                                 constant uint& K [[buffer(8)]], constant float& temp [[buffer(9)]], constant float& top_p [[buffer(10)]], constant uint& seed [[buffer(11)]],
                                 device const uint* sid [[buffer(12)]], device const float* sq [[buffer(13)]]) {
    const uint round = ctrl[2];
    uint tok[4] = {0, 0, 0, 0}; uint a = 0;
    for (uint i = 0; i < R; i++) {
        device const float* cv = cval + i * 64; device const uint* ci = cidx + i * 64;
        uint keep; float z2; cfilter(cv, K, temp, top_p, keep, z2);
        if (i + 1 < R) {
            const uint d = state[1 + i], slot = 1 + i;
            float pd = 0; for (uint j = 0; j < keep; j++) if (ci[j] == d) pd = cw(cv, j, temp) / z2;
            const float qd = qof(sid, sq, slot, d);
            if (qd > 0 && urand(seed, round, i, 0) * qd < pd) { tok[i] = d; a = i + 1; continue; }
            float zr = 0;
            for (uint j = 0; j < keep; j++) zr += max(cw(cv, j, temp) / z2 - qof(sid, sq, slot, ci[j]), 0.0f);
            const bool plain = zr <= 0;
            float r = urand(seed, round, i, 1) * (plain ? 1.0f : zr); uint pick = 0; bool done = false;
            for (uint j = 0; j < keep; j++) {
                if (done) continue;
                const float w = plain ? cw(cv, j, temp) / z2 : max(cw(cv, j, temp) / z2 - qof(sid, sq, slot, ci[j]), 0.0f);
                if (w <= 0) continue;
                pick = j; r -= w; if (r <= 0) done = true;
            }
            tok[i] = ci[pick]; a = i; break;
        } else {
            float r = urand(seed, round, i, 1) * z2; uint pick = 0; bool done = false;
            for (uint j = 0; j < keep; j++) { if (done) continue; pick = j; r -= cw(cv, j, temp); if (r <= 0) done = true; }
            tok[i] = ci[pick]; a = i;
        }
    }
    ctrl[1] = a;
    device uint* e = ring + (round % ring_size) * 8;
    e[0] = a; e[1] = round;
    for (uint i = 0; i < R; i++) { const uint t = i <= a ? tok[i] : tok[a]; e[2 + i] = t; mtp_ids[i] = t; }
    state[7] = tok[a];
}

// q of slot `slot` := one-hot at the current draft state[slot] (stale drafts after a depth change are treated as fixed guesses)
kernel void q_onehot(device const uint* state [[buffer(0)]], device uint* sid [[buffer(1)]], device float* sq [[buffer(2)]], constant uint& slot [[buffer(3)]], uint j [[thread_position_in_grid]]) {
    if (j >= 64) return;
    sid[slot * 64 + j] = j == 0 ? state[slot] : 0xFFFFFFFFu; sq[slot * 64 + j] = j == 0 ? 1.0f : 0.0f;
}


// Image features replace the embedded pad tokens: hidden[pos[i]][s][:] = feat[i][:] for each hyper-connection stream s.
kernel void vision_scatter(device const bfloat* feat [[buffer(0)]], device const uint* pos [[buffer(1)]], device bfloat* hidden [[buffer(2)]],
                           constant uint& H [[buffer(3)]], constant uint& HCS [[buffer(4)]], constant uint& base [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, i = gid.y;
    if (d >= H) return;
    const bfloat v = feat[(ulong)i * H + d];
    for (uint s = 0; s < HCS; s++) hidden[((ulong)(pos[i] - base) * HCS + s) * H + d] = v;
}
