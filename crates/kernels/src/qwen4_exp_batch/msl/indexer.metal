// Sparse indexer (Qwen Sparse Attention): block-pooled keys, block scores, top-k block selection (decode).
// Indexer head dim 128, 4 query heads + 1 key head per full-attention layer, compress ratio 4, budget 512 blocks.
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }

#ifndef CTRL
#define CTRL 0
#endif
#define IHD 128
#define IQH 4
#define BLK 4
#define TOPB 512

// ---- M-RoPE (vision requests): (t, h, w) position of cache slot `s` for rotary frequency pair `j` (of 32).
// Interleaved sections [11, 11, 10]: j % 3 == 1 (j < 33) -> h, j % 3 == 2 (j < 30) -> w, otherwise t. Slots past the
// prompt table use slot + delta on all three axes.
inline float mrope_pos(uint s, uint j, device const int* tab, device const int* meta) {
    const int tlen = meta[0], delta = meta[1];
    if (int(s) >= tlen) return float(int(s) + delta);
    const uint axis = (j % 3 == 1 && j < 33) ? 1u : ((j % 3 == 2 && j < 30) ? 2u : 0u);
    return float(tab[s * 3 + axis]);
}

// qk: [T, 640] = 4 q heads (128) + raw key (128). slot < 4: q head -> layernorm (1+w) + RoPE(first 64 dims) -> qout[(t*4+slot)*128];
// slot 4: raw key copied to raw cache position pos0+t (no norm/rope). Grid (5, T) of one simdgroup (4 dims per lane).
kernel void idx_prep(device const bfloat* qk [[buffer(0)]], device const bfloat* qw [[buffer(1)]], device bfloat* qout [[buffer(2)]],
                     device bfloat* raw [[buffer(3)]], constant uint& pos0_c [[buffer(4)]], constant float& log_theta [[buffer(5)]],
                     constant float& eps [[buffer(6)]], device const uint* ctrl [[buffer(7)]],
                     device const int* rtab [[buffer(20)]], device const int* rmeta [[buffer(21)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tg.x, t = tg.y;
    const uint pos0 = CTRL ? ctrl[0] : pos0_c;
    device const bfloat* src = qk + (ulong)t * 640 + slot * IHD;
    float x[4];
    for (int i = 0; i < 4; i++) x[i] = float(src[lane * 4 + i]);
    if (slot == IQH) { for (int i = 0; i < 4; i++) raw[(ulong)(pos0 + t) * IHD + lane * 4 + i] = bfloat(x[i]); return; }
    float ss = 0; for (int i = 0; i < 4; i++) ss += x[i] * x[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(IHD) + eps);
    float y[4]; for (int i = 0; i < 4; i++) y[i] = bfr(x[i] * r * (1.0f + float(qw[lane * 4 + i])));
    float p[4]; for (int i = 0; i < 4; i++) p[i] = simd_shuffle_xor(y[i], 8);
    if (lane < 16) {
        for (int i = 0; i < 4; i++) {
            const uint j = (lane & 7) * 4 + i;
            const float ang = mrope_pos(pos0 + t, j, rtab, rmeta) * precise::exp(-(float(j) / 32.0f) * log_theta);
            const float c = precise::cos(ang), s = precise::sin(ang);
            y[i] = lane < 8 ? (y[i] * c - p[i] * s) : (y[i] * c + p[i] * s);
        }
    }
    for (int i = 0; i < 4; i++) qout[((ulong)t * IQH + slot) * IHD + lane * 4 + i] = bfloat(y[i]);
}

// Pooled block b: mean of 4 raw keys (fp32 -> bf16) -> layernorm (1+w) -> RoPE at position 4*b -> pooled[b].
inline void pool_block(uint b, uint lane, device const bfloat* raw, device const bfloat* kw, device bfloat* pooled, float log_theta, float eps, device const int* rtab, device const int* rmeta) {
    float x[4];
    for (int i = 0; i < 4; i++) {
        float s = 0; for (uint k = 0; k < BLK; k++) s += float(raw[(ulong)(b * BLK + k) * IHD + lane * 4 + i]);
        x[i] = bfr(s / float(BLK));
    }
    float ss = 0; for (int i = 0; i < 4; i++) ss += x[i] * x[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(IHD) + eps);
    float y[4]; for (int i = 0; i < 4; i++) y[i] = bfr(x[i] * r * (1.0f + float(kw[lane * 4 + i])));
    float p[4]; for (int i = 0; i < 4; i++) p[i] = simd_shuffle_xor(y[i], 8);
    if (lane < 16) {
        for (int i = 0; i < 4; i++) {
            const uint j = (lane & 7) * 4 + i;
            // a pooled block is rotated with the position of its FIRST token (reference: full_position_ids[..., 4 b])
            const float ang = mrope_pos(b * BLK, j, rtab, rmeta) * precise::exp(-(float(j) / 32.0f) * log_theta);
            const float c = precise::cos(ang), s = precise::sin(ang);
            y[i] = lane < 8 ? (y[i] * c - p[i] * s) : (y[i] * c + p[i] * s);
        }
    }
    for (int i = 0; i < 4; i++) pooled[(ulong)b * IHD + lane * 4 + i] = bfloat(y[i]);
}

kernel void idx_pool(device const bfloat* raw [[buffer(0)]], device const bfloat* kw [[buffer(1)]], device bfloat* pooled [[buffer(2)]],
                     constant uint& b0 [[buffer(3)]], constant float& log_theta [[buffer(4)]], constant float& eps [[buffer(5)]],
                     device const int* rtab [[buffer(20)]], device const int* rmeta [[buffer(21)]],
                     uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    pool_block(b0 + tg, lane, raw, kw, pooled, log_theta, eps, rtab, rmeta);
}

// Control-driven pooling for a speculative pair: grid of `rows` threadgroups; row r just appended position ctrl[0]+r; if that
// position closes a block, pool it.
kernel void idx_pool_ctrl(device const bfloat* raw [[buffer(0)]], device const bfloat* kw [[buffer(1)]], device bfloat* pooled [[buffer(2)]],
                          device const uint* ctrl [[buffer(3)]], constant float& log_theta [[buffer(4)]], constant float& eps [[buffer(5)]],
                          device const int* rtab [[buffer(20)]], device const int* rmeta [[buffer(21)]],
                          uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pos_r = ctrl[0] + tg;
    if (((pos_r + 1) % BLK) != 0) return;
    pool_block((pos_r + 1) / BLK - 1, lane, raw, kw, pooled, log_theta, eps, rtab, rmeta);
}

// scores[b] = sum_h max(q_h . pooled_b, 0) / sqrt(128)   (fp32). Grid ceil(nb/256) x 256 threads.
kernel void idx_scores(device const bfloat* q [[buffer(0)]], device const bfloat* pooled [[buffer(1)]], device float* scores [[buffer(2)]],
                       constant uint& nb_c [[buffer(3)]], device const uint* ctrl [[buffer(4)]], constant uint& row [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint nb = CTRL ? (ctrl[0] + row + 1) / BLK : nb_c;
    threadgroup float qs[IQH * IHD];
    for (uint i = tid; i < IQH * IHD; i += 256) qs[i] = float(q[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = tg * 256 + tid;
    if (b >= nb) return;
    device const bfloat4* kr = (device const bfloat4*)(pooled + (ulong)b * IHD);
    float a[IQH] = {0, 0, 0, 0};
    for (uint d = 0; d < IHD / 4; d++) {
        const float4 kv = float4(kr[d]);
        for (uint h = 0; h < IQH; h++) a[h] += dot(kv, ((threadgroup const float4*)(qs + h * IHD))[d]);
    }
    float s = 0; for (uint h = 0; h < IQH; h++) s += max(a[h], 0.0f);
    scores[b] = s / sqrt(float(IHD));
}

// Select the TOPB highest-scoring blocks (radix select on the non-negative float bits), expand them to token indices, and append
// the incomplete-block tail (tokens nb*4 .. pos). toks[0 .. 4*TOPB) = selected tokens, then the tail; ntoks[0] = total.
// When nb <= TOPB every visible token 0..pos is listed (dense regime).
inline void topk_body(device const float* scores, device int* toks, device uint* ntoks, uint nb, uint pos, uint tid,
                      threadgroup atomic_uint* hist, threadgroup atomic_uint* cnt, threadgroup uint* st, threadgroup int* selb, threadgroup uint* sgt, uint sg, uint lane) {
    threadgroup atomic_uint& sel_n = cnt[0]; threadgroup atomic_uint& eq_n = cnt[1];
    threadgroup uint& prefix = st[0]; threadgroup uint& remaining = st[1];
    if (nb <= TOPB) {
        for (uint i = tid; i <= pos; i += 1024) toks[i] = (int)i;
        if (tid == 0) ntoks[0] = pos + 1;
        return;
    }
    if (tid == 0) { prefix = 0; remaining = TOPB; atomic_store_explicit(&sel_n, 0u, memory_order_relaxed); atomic_store_explicit(&eq_n, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3 passes over the 31 value bits (scores are >= 0): 11 + 10 + 10 bits. Wide digits spread the exponent/mantissa so the shared histogram
    // atomics do not serialize on a few bins; the digit search is a parallel suffix scan (2 bins per thread, highest digit first).
    for (uint pass = 0; pass < 3; pass++) {
        const uint nbits = pass == 0 ? 11u : 10u, shift = pass == 0 ? 20u : (pass == 1 ? 10u : 0u), mask = (1u << nbits) - 1u;
        for (uint i = tid; i < 2048; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pre = prefix;
        for (uint i = tid; i < nb; i += 1024) {
            const uint key = as_type<uint>(scores[i]);
            if (pass == 0 || (key >> (shift + nbits)) == pre) atomic_fetch_add_explicit(&hist[(key >> shift) & mask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rem = remaining;
        const uint d0 = mask - 2 * tid, d1 = d0 - 1;                       // this thread's two bins, descending
        const uint h0 = 2 * tid <= mask ? atomic_load_explicit(&hist[d0], memory_order_relaxed) : 0u;
        const uint h1 = 2 * tid + 1 <= mask ? atomic_load_explicit(&hist[d1], memory_order_relaxed) : 0u;
        const uint loc = h0 + h1, ex = simd_prefix_exclusive_sum(loc), tot = simd_sum(loc);
        if (lane == 0) sgt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cum = ex;
        for (uint k = 0; k < sg; k++) cum += sgt[k];
        if (cum < rem && cum + loc >= rem) {                                // exactly one thread owns the threshold digit
            const bool first = cum + h0 >= rem;
            prefix = (pass == 0 ? 0u : (pre << nbits)) | (first ? d0 : d1);
            remaining = rem - cum - (first ? 0u : h0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = prefix, take_eq = remaining;
    // Deterministic tie-break at the threshold: keep the LOWEST block indices among equal scores. Each thread owns a contiguous
    // index range; an exclusive prefix sum of the per-thread equal counts (in thread order) gives every equal element its rank.
    const uint B = (nb + 1023) / 1024;
    const uint lo = min(tid * B, nb), hi = min(lo + B, nb);
    uint ce = 0, cg = 0;
    for (uint i = lo; i < hi; i++) { const uint key = as_type<uint>(scores[i]); ce += key == thr ? 1u : 0u; cg += key > thr ? 1u : 0u; }
    const uint ex_e = simd_prefix_exclusive_sum(ce), tot_e = simd_sum(ce), ex_g = simd_prefix_exclusive_sum(cg), tot_g = simd_sum(cg);
    if (lane == 0) { sgt[sg] = tot_e; sgt[32 + sg] = tot_g; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = ex_e, gbefore = ex_g;
    for (uint k = 0; k < sg; k++) { rank += sgt[k]; gbefore += sgt[32 + k]; }
    // Selected elements are written in index order: slot = (#greater before) + (#selected equal before); the equal elements that are not
    // selected all follow every selected equal one, so the slot of any selected element is gbefore + min(eq_before, take_eq).
    for (uint i = lo; i < hi; i++) {
        const uint key = as_type<uint>(scores[i]);
        if (key > thr) { selb[gbefore + min(rank, take_eq)] = (int)i; gbefore++; }
        else if (key == thr) { if (rank < take_eq) selb[gbefore + rank] = (int)i; rank++; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < TOPB) { const int b = selb[tid]; for (uint j = 0; j < BLK; j++) toks[tid * BLK + j] = b * (int)BLK + (int)j; }
    if (tid == 0) {
        const uint tail_start = nb * BLK;
        const uint tail = pos + 1 - tail_start;
        for (uint k = 0; k < tail; k++) toks[TOPB * BLK + k] = (int)(tail_start + k);
        ntoks[0] = TOPB * BLK + tail;
    }
}

kernel void idx_topk(device const float* scores [[buffer(0)]], device int* toks [[buffer(1)]], device uint* ntoks [[buffer(2)]],
                     constant uint& nb_c [[buffer(3)]], constant uint& pos_c [[buffer(4)]], device const uint* ctrl [[buffer(5)]], constant uint& row [[buffer(6)]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pos = CTRL ? ctrl[0] + row : pos_c;
    const uint nb = CTRL ? (pos + 1) / BLK : nb_c;
    threadgroup atomic_uint hist[2048]; threadgroup atomic_uint cnt[2]; threadgroup uint st[2]; threadgroup int selb[TOPB]; threadgroup uint sgt[64];
    topk_body(scores, toks, ntoks, nb, pos, tid, hist, cnt, st, selb, sgt, sg, lane);
}

// ---------------- prefill (T queries per call) ----------------
// scores_pf[row][b] for b < nb_row = (pos0+row+1)/4. Grid (ceil(nb_max/256), T). q: [T][4][128] indexer queries; stride SS between rows.
kernel void idx_scores_pf(device const bfloat* q [[buffer(0)]], device const bfloat* pooled [[buffer(1)]], device float* scores [[buffer(2)]],
                          constant uint& pos0 [[buffer(3)]], constant uint& SS [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.y;
    const uint nb = (pos0 + row + 1) / BLK;
    const uint b = tg.x * 256 + tid;
    if (tg.x * 256 >= nb) return;                       // whole tile beyond this query's blocks
    threadgroup float qs[IQH * IHD];
    for (uint i = tid; i < IQH * IHD; i += 256) qs[i] = float(q[(ulong)row * IQH * IHD + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= nb) return;
    device const bfloat4* kr = (device const bfloat4*)(pooled + (ulong)b * IHD);
    float a[IQH] = {0, 0, 0, 0};
    for (uint d = 0; d < IHD / 4; d++) {
        const float4 kv = float4(kr[d]);
        for (uint h = 0; h < IQH; h++) a[h] += dot(kv, ((threadgroup const float4*)(qs + h * IHD))[d]);
    }
    float s = 0; for (uint h = 0; h < IQH; h++) s += max(a[h], 0.0f);
    scores[(ulong)row * SS + b] = s / sqrt(float(IHD));
}

// One threadgroup per query row. toks: [T][TS], ntoks: [T].
kernel void idx_topk_pf(device const float* scores [[buffer(0)]], device int* toks [[buffer(1)]], device uint* ntoks [[buffer(2)]],
                        constant uint& pos0 [[buffer(3)]], constant uint& SS [[buffer(4)]], constant uint& TS [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pos = pos0 + row;
    threadgroup atomic_uint hist[2048]; threadgroup atomic_uint cnt[2]; threadgroup uint st[2]; threadgroup int selb[TOPB]; threadgroup uint sgt[64];
    topk_body(scores + (ulong)row * SS, toks + (ulong)row * TS, ntoks + row, (pos + 1) / BLK, pos, tid, hist, cnt, st, selb, sgt, sg, lane);
}
