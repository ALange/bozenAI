// Staged NAX GEMM for SHORT row counts (the speculative verify pass, 2..31 rows):
//   y[m,n] = sum_k x[m,k] * dequant(W[n,k]),  x/y bf16, W MLX affine 4-bit g64 at any byte alignment (wsh = residual bits).
// The M5 NAX tensor units do the multiply as 16x32x16 register-fragment matmul2d ops (MLX's `qmm_t_nax_staged_impl`
// operand layout — verified against the cooperative tensors' own coordinate introspection by `qverify-probe`); the
// qgemm-style slice op is 60 % slower at these tile sizes (measured). The SIMT lanes only unpack each weight once
// (bf16(sc*q + bi), rounded exactly like MLX's staged loader) into a double-buffered threadgroup tile, one step
// ahead in registers — the prefetch that hides the DRAM latency.
// Split-K (`splits`, grid z) multiplies the threadgroup count for narrow N and caps the serial K-steps per
// threadgroup; fp32 partials are summed by `qverify_combine`. 4-bit g64 only (one scale fetch per staging chunk).
// BM rows x BN cols per threadgroup of BM/16 simdgroups; BK = 64 K-step. BM, BN, BK via #define.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline uint ldw(device const uint* p, uint j, uint sh) {
    return sh == 0 ? p[j] : ((p[j] >> sh) | (p[j + 1] << (32 - sh)));
}

#define SG ((BM / 16))
#define TGP (SG * 32)
#define BKP (BK + 8)                                   // padded K row of the staged tile (keeps TG vec loads aligned)
#define NW ((BK / 2 * BN / TGP) / 4)                    // packed words staged per thread per step
#define NVAL (NW * 8)                                   // bf16 values written per thread per step

static_assert(BK == 64, "one 64-value step per matmul2d issue");
static_assert(BM % 16 == 0 && SG >= 1, "whole simdgroups");
static_assert(BN % 32 == 0, "slice width");
static_assert(NW * 4 == BK / 2 * BN / TGP, "whole words per thread");
static_assert(NVAL <= GS && GS % BK == 0, "one quant group per staging chunk");

// Lane position within a 16x16 NAX fragment: x = column quad (0/4/8/12), y = row pair (0..7).
inline short2 nax_coord(uint lane) {
    const short qid = short(lane >> 2);
    return short2(short(((qid & 2) | (lane & 1)) * 4), short((qid & 4) | ((lane >> 1) & 3)));
}

// C[16,32] += A[16,16] * B[16,32]; A row-major frag, B stored n-major (transpose), fp32 accumulate in C.
// Register layout verified against the MPP cooperative tensors' get_multidimensional_index (see qverify-probe).
inline void mma1632(thread float (&Cn0)[8], thread float (&Cn1)[8],
                    thread const bfloat (&A)[8], thread const bfloat (&Bn0)[8], thread const bfloat (&Bn1)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>,
                                                               remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { ct_a[i] = A[i]; ct_b[i] = Bn0[i]; ct_b[8 + i] = Bn1[i]; ct_c[i] = Cn0[i]; ct_c[8 + i] = Cn1[i]; }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { Cn0[i] = ct_c[i]; Cn1[i] = ct_c[8 + i]; }
}

kernel void qverify(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& wsh          [[buffer(8)]],
#ifdef QVSPLIT
    device float*        part   [[buffer(9)]],
#endif
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ws[2][BN * BKP];
    const uint y_row = tgid.y * BM, y_col = tgid.x * BN;
#ifdef QVSPLIT
    const uint kbeg = tgid.z * (K / QVSPLIT), kend = kbeg + K / QVSPLIT;   // this split's K range
#else
    const uint kbeg = 0, kend = K;
#endif
    const uint nsteps = (kend - kbeg) / BK;
    const uint ti = sg * 32 + lane;                // staging thread index
    const short2 sc = nax_coord(lane);             // (column quad, row pair) of this lane's NAX fragments
    const uint tile_rows = min(uint(BM), M - y_row);
    const uint sm = 16 * sg;                       // this simdgroup's row strip
    const uint rows = min(uint(16), tile_rows > sm ? tile_rows - sm : 0);

    // ---- activations: this lane's rows of the 16-row strip, kept in registers across the K loop
    const device bfloat* x0 = x + (ulong)(y_row + min(sm + uint(sc.y), tile_rows - 1)) * K + sc.x + kbeg;
    const device bfloat* x1 = x + (ulong)(y_row + min(sm + uint(sc.y) + 8, tile_rows - 1)) * K + sc.x + kbeg;
    vec<bfloat, 4> a_cur[BK / 16][2], a_next[BK / 16][2];
    if (rows > 0) {
        #pragma clang loop unroll(full)
        for (short s = 0; s < BK / 16; s++) {
            a_cur[s][0] = *(const device vec<bfloat, 4>*)(x0 + s * 16);
            a_cur[s][1] = *(const device vec<bfloat, 4>*)(x1 + s * 16);
        }
    }
    float D[BN / 16][8];
    #pragma clang loop unroll(full)
    for (short j = 0; j < BN / 16; j++) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) D[j][i] = 0.0f;
    }

    // ---- weight staging: thread ti dequants NVAL values of tile row bi, byte offset bj within each BK step
    constexpr uint NREAD = NW * 4;                 // packed bytes per thread per step
    const uint bi = NREAD * ti / (BK / 2);
    const uint bj = NREAD * ti % (BK / 2);
    const uint wpr = K * BITS / 32, gpr = K / GS;
    device const uint* wrow = w + (ulong)(y_col + bi) * wpr;
    device const bfloat* srow = scales + (ulong)(y_col + bi) * gpr;
    device const bfloat* brow = biases + (ulong)(y_col + bi) * gpr;

    // staging registers, double-buffered by step parity (constant indices keep them in registers):
    // step k+BK is fetched while step k computes, so ~2 steps of packed weights are in flight per threadgroup.
    uint32_t raw0[NW], raw1[NW];
    float sc_w0 = 0, bi_w0 = 0, sc_w1 = 0, bi_w1 = 0;
    {   // step 0 -> raw0
        const uint bit = wsh + BITS * (kbeg + 2 * bj);
        device const uint* p = wrow + (bit >> 5);
        const uint sh = bit & 31;
        #pragma clang loop unroll(full)
        for (short i = 0; i < NW; i++) raw0[i] = sh == 0 ? p[i] : ldw(p, i, sh);
        sc_w0 = float(srow[(kbeg + 2 * bj) / GS]); bi_w0 = float(brow[(kbeg + 2 * bj) / GS]);
    }
    if (nsteps > 1) {   // step BK -> raw1
        const uint bit = wsh + BITS * (kbeg + BK + 2 * bj);
        device const uint* p = wrow + (bit >> 5);
        const uint sh = bit & 31;
        #pragma clang loop unroll(full)
        for (short i = 0; i < NW; i++) raw1[i] = sh == 0 ? p[i] : ldw(p, i, sh);
        sc_w1 = float(srow[(kbeg + BK + 2 * bj) / GS]); bi_w1 = float(brow[(kbeg + BK + 2 * bj) / GS]);
    }
    {   // dequant raw0 into Ws[0]: bf16(sc*q + bi) rounded once, two bf16 per word (qgemm's pack2)
        threadgroup uint* dw = (threadgroup uint*)(&Ws[0][0] + bi * BKP + 2 * bj);
        #pragma clang loop unroll(full)
        for (short i = 0; i < NW * 4; i++) {
            const uint b = raw0[i >> 2] >> (8 * (i & 3));
            dw[i] = uint(as_type<ushort>(bfloat(sc_w0 * float(b & 15) + bi_w0)))
                  | (uint(as_type<ushort>(bfloat(sc_w0 * float((b >> 4) & 15) + bi_w0))) << 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- main loop: iteration it consumes Ws[it & 1] (step kbeg + it*BK) and stages step it+1 into Ws[(it+1) & 1]
    // from the parity buffer, refilling that buffer with step it+2 (the prefetch that hides the DRAM latency).
    for (uint k = kbeg, it = 0; k < kend; k += BK, it++) {
        const uint st = it + 1;                       // the step being staged this iteration
        if (k + 2 * BK < kend) {                      // refill the parity buffer two steps ahead
            const uint bit = wsh + BITS * (k + 2 * BK + 2 * bj);
            device const uint* p = wrow + (bit >> 5);
            const uint sh = bit & 31;
            const uint g = (k + 2 * BK + 2 * bj) / GS;
            if (it & 1) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < NW; i++) raw1[i] = sh == 0 ? p[i] : ldw(p, i, sh);
                sc_w1 = float(srow[g]); bi_w1 = float(brow[g]);
            } else {
                #pragma clang loop unroll(full)
                for (short i = 0; i < NW; i++) raw0[i] = sh == 0 ? p[i] : ldw(p, i, sh);
                sc_w0 = float(srow[g]); bi_w0 = float(brow[g]);
            }
        }
        if (rows > 0) {
            if (st < nsteps) {
                #pragma clang loop unroll(full)
                for (short s2 = 0; s2 < BK / 16; s2++) {
                    a_next[s2][0] = *(const device vec<bfloat, 4>*)(x0 + st * BK + s2 * 16);
                    a_next[s2][1] = *(const device vec<bfloat, 4>*)(x1 + st * BK + s2 * 16);
                }
            }
#ifndef QV_NOMMA
            const threadgroup bfloat* ws = &Ws[it & 1][0] + sc.y * BKP + sc.x;
            #pragma clang loop unroll(full)
            for (short s2 = 0; s2 < BK / 16; s2++) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < BN / 16; j += 2) {
                    const threadgroup bfloat* p0 = ws + (j * 16) * BKP + s2 * 16;
                    const threadgroup bfloat* p1 = p0 + 16 * BKP;
                    bfloat b0[8], b1[8], a[8];
                    #pragma clang loop unroll(full)
                    for (short h = 0; h < 2; h++) {
                        const vec<bfloat, 4> u0 = *(const threadgroup vec<bfloat, 4>*)(p0 + h * 8 * BKP);
                        const vec<bfloat, 4> u1 = *(const threadgroup vec<bfloat, 4>*)(p1 + h * 8 * BKP);
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; c++) { b0[h * 4 + c] = u0[c]; b1[h * 4 + c] = u1[c]; }
                    }
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) { a[c] = a_cur[s2][0][c]; a[4 + c] = a_cur[s2][1][c]; }
                    mma1632(D[j], D[j + 1], a, b0, b1);
                }
            }
#endif
            #pragma clang loop unroll(full)
            for (short s2 = 0; s2 < BK / 16; s2++) { a_cur[s2][0] = a_next[s2][0]; a_cur[s2][1] = a_next[s2][1]; }
        }
        if (st < nsteps) {
#ifndef QV_NOSTAGE
            threadgroup uint* dw = (threadgroup uint*)(&Ws[st & 1][0] + bi * BKP + 2 * bj);
            if (it & 1) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < NW * 4; i++) {
                    const uint b = raw0[i >> 2] >> (8 * (i & 3));
                    dw[i] = uint(as_type<ushort>(bfloat(sc_w0 * float(b & 15) + bi_w0)))
                          | (uint(as_type<ushort>(bfloat(sc_w0 * float((b >> 4) & 15) + bi_w0))) << 16);
                }
            } else {
                #pragma clang loop unroll(full)
                for (short i = 0; i < NW * 4; i++) {
                    const uint b = raw1[i >> 2] >> (8 * (i & 3));
                    dw[i] = uint(as_type<ushort>(bfloat(sc_w1 * float(b & 15) + bi_w1)))
                          | (uint(as_type<ushort>(bfloat(sc_w1 * float((b >> 4) & 15) + bi_w1))) << 16);
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- epilogue: this lane's 8 destination elements per 16-column fragment
    if (rows <= 0) return;
#ifdef QVSPLIT
    device float* pb = part + ((ulong)tgid.z * M + y_row + sm) * N + y_col;   // fp32 partials, combined by qverify_combine
    #define QV_OUT(row, col, v) pb[(ulong)(row) * N + (col)] = (v)
#else
    device bfloat* yb = y + (ulong)(y_row + sm) * N + y_col;
    #define QV_OUT(row, col, v) yb[(ulong)(row) * N + (col)] = bfloat(v)
#endif
    #pragma clang loop unroll(full)
    for (short jf = 0; jf < BN / 16; jf++) {
        #pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
            if ((uint)sc.y + 8u * (uint)h < rows) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++)
                    QV_OUT(sc.y + 8 * h, 16 * jf + sc.x + c, D[jf][h * 4 + c]);
            }
        }
    }
}


#ifdef PROBE
// Ground truth for the 16x32x16 simdgroup matmul2d register layout: dumps every register's (col,row) coordinate
// for the left/right/destination cooperative tensors, then a product with A/B filled by the assumed convention.
kernel void qvprobe(device float* out [[buffer(0)]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
#ifndef QVP_TR
#define QVP_TR true
#endif
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, QVP_TR, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>,
                                                                remove_addrspace_t<decltype(ct_b)>, float>();
    const short base = short((sg * 32 + lane) * 256);
    short w = 0;
    #define DUMP(WHICH, CT) \
    for (uint16_t i = 0; i < (CT).get_capacity(); ++i) { \
        if (!(CT).is_valid_element(i)) continue; \
        auto idx = (CT).get_multidimensional_index(i); \
        out[base + w * 4] = WHICH; out[base + w * 4 + 1] = i; out[base + w * 4 + 2] = idx[0]; out[base + w * 4 + 3] = idx[1]; w++; \
    }
    DUMP(0, ct_a) DUMP(1, ct_b) DUMP(2, ct_c)
    // product test: A[r][k] = 100*r + k, B[n][k] = n (every element of logical row n) -> C[r][n] = n*(1600r+120)
    const short2 sc = nax_coord(lane);
    bfloat a[8], b0[8], b1[8];
    for (short c = 0; c < 4; c++) {
        a[c] = bfloat(100 * sc.y + (sc.x + c));
        a[4 + c] = bfloat(100 * (sc.y + 8) + (sc.x + c));
    }
    for (short h = 0; h < 2; h++) for (short c = 0; c < 4; c++) {
        b0[h * 4 + c] = bfloat(sc.y + 8 * h);
        b1[h * 4 + c] = bfloat(sc.y + 8 * h + 16);
    }
    for (short i = 0; i < 8; i++) { ct_a[i] = a[i]; ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; ct_c[i] = 0; ct_c[8 + i] = 0; }
    op.run(ct_a, ct_b, ct_c);
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        out[base + w * 4] = 3; out[base + w * 4 + 1] = i; out[base + w * 4 + 2] = idx[0]; out[base + w * 4 + 3] = ct_c[i]; w++;
    }
}
#endif


// Sum the split-K partials: y[m,n] = bf16(sum_z part[z*M + m, n]). Partials are exact fp32 sums of bf16 products,
// so the only new rounding vs the single-pass kernel is the single final bf16 round (same as the matvec's).
kernel void qverify_combine(
    device const float* part [[buffer(0)]],
    device bfloat*       y    [[buffer(1)]],
    constant uint& M          [[buffer(2)]],
    constant uint& N         [[buffer(3)]],
    constant uint& S          [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= M * N) return;
    float acc = 0;
    for (uint z = 0; z < S; z++) acc += part[(ulong)(z * M) * N + tid];
    y[tid] = bfloat(acc);
}


// ---- direct-register NAX verify GEMM (no threadgroup staging, no barriers in the K loop) ----
// Same numerics as `qverify`: every weight is dequantized ONCE to bf16(sc*q + bi) (MLX staged rounding) and the tensor
// units multiply; fp32 accumulate. The difference is the operand path: the K order inside a 256-wide window is permuted
// so each lane's right-operand fragment elements are one whole quant group of its own rows (32 contiguous bytes = 4
// lanes x 32 B = one 128 B line per weight row per window), loaded straight from device memory into registers. The
// left operand (activations, <= 16 rows) uses the same permutation, so the dot products are unchanged (fp32 sum order
// differs, like any GEMM tile change). Each simdgroup owns QD_BN output columns and a K slice (QD_NSG simdgroups per
// threadgroup split K, partials summed through threadgroup memory; QVSPLIT grid z splits further via qverify_combine).
// Requires 4-bit g64, K % 256 == 0, N % QD_BN == 0, M <= 16.
#ifdef QD_BN
#define QD_NR (QD_BN / 8)          // weight rows per lane (4 per 32-column fragment pair)
static_assert(QD_BN % 32 == 0, "whole fragment pairs");
kernel void qvdirect(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& wsh          [[buffer(8)]],
#ifdef QVSPLIT
    device float*        part   [[buffer(9)]],
#endif
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const short2 sc = nax_coord(lane);
    const uint q = uint(sc.x) >> 2;                 // which 64-wide quant group of the 256-wide window this lane holds
    const uint col0 = tgid.x * QD_BN;
    const uint wpr = K / 8, gpr = K / GS;
    const uint nwin_all = K / 256;
#ifdef QVSPLIT
    const uint zb = tgid.z * nwin_all / QVSPLIT, ze = (tgid.z + 1) * nwin_all / QVSPLIT;
#else
    const uint zb = 0, ze = nwin_all;
#endif
    const uint wb = zb + sg * (ze - zb) / QD_NSG, we = zb + (sg + 1) * (ze - zb) / QD_NSG;

    // this lane's weight rows: fragment pair p, sub-row i -> col0 + 32p + 8i + sc.y (i = 0,1: left fragment h=0,1;
    // i = 2,3: right fragment h=0,1)
    device const uint* wr[QD_NR]; device const bfloat* sr[QD_NR]; device const bfloat* br[QD_NR];
    #pragma clang loop unroll(full)
    for (short r = 0; r < QD_NR; r++) {
        const uint row = col0 + 32 * (r >> 2) + 8 * (r & 3) + uint(sc.y);
        wr[r] = w + (ulong)row * wpr; sr[r] = scales + (ulong)row * gpr; br[r] = biases + (ulong)row * gpr;
    }
    const uint m0 = uint(sc.y), m1 = uint(sc.y) + 8;
    const bool v0 = m0 < M, v1 = m1 < M;
    device const bfloat* x0 = x + (ulong)min(m0, M - 1) * K + q * 64;
    device const bfloat* x1 = x + (ulong)min(m1, M - 1) * K + q * 64;

    float D[QD_BN / 16][8];
    #pragma clang loop unroll(full)
    for (short j = 0; j < QD_BN / 16; j++) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; i++) D[j][i] = 0.0f;
    }
    uint raw[QD_NR][8];
    float s_[QD_NR], b_[QD_NR];
    auto fetch = [&](uint win) {
        const uint g = win * 4 + q;
        #pragma clang loop unroll(full)
        for (short r = 0; r < QD_NR; r++) {
            device const uint* p = wr[r] + g * 8;
            if (wsh == 0) {
                const uint4 a = *(device const uint4*)p, b = *(device const uint4*)(p + 4);
                raw[r][0] = a.x; raw[r][1] = a.y; raw[r][2] = a.z; raw[r][3] = a.w;
                raw[r][4] = b.x; raw[r][5] = b.y; raw[r][6] = b.z; raw[r][7] = b.w;
            } else {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; i++) raw[r][i] = ldw(p, i, wsh);
            }
            s_[r] = float(sr[r][g]); b_[r] = float(br[r][g]);
        }
    };
    if (wb < we) fetch(wb);
    for (uint win = wb; win < we; win++) {
        uint cur[QD_NR][8]; float cs[QD_NR], cb[QD_NR];
        #pragma clang loop unroll(full)
        for (short r = 0; r < QD_NR; r++) {
            cs[r] = s_[r]; cb[r] = b_[r];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) cur[r][i] = raw[r][i];
        }
        if (win + 1 < we) fetch(win + 1);            // next window's weights in flight while this one computes
        const uint kofs = win * 256;
        #pragma clang loop unroll(full)
        for (short s = 0; s < 16; s++) {
            bfloat a[8];
            const vec<bfloat, 4> xa = v0 ? *(const device vec<bfloat, 4>*)(x0 + kofs + s * 4) : vec<bfloat, 4>(0);
            const vec<bfloat, 4> xb = v1 ? *(const device vec<bfloat, 4>*)(x1 + kofs + s * 4) : vec<bfloat, 4>(0);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; c++) { a[c] = xa[c]; a[4 + c] = xb[c]; }
            #pragma clang loop unroll(full)
            for (short p = 0; p < QD_BN / 32; p++) {
                bfloat b0[8], b1[8];
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; h++) {
                    const uint wl = cur[4 * p + h][s >> 1] >> ((s & 1) * 16);
                    const uint wh = cur[4 * p + 2 + h][s >> 1] >> ((s & 1) * 16);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
#ifdef QD_NODQ
                        b0[h * 4 + c] = as_type<bfloat>(ushort(wl >> (4 * c))); b1[h * 4 + c] = as_type<bfloat>(ushort(wh >> (4 * c)));
#else
                        b0[h * 4 + c] = bfloat(cs[4 * p + h] * float((wl >> (4 * c)) & 15u) + cb[4 * p + h]);
                        b1[h * 4 + c] = bfloat(cs[4 * p + 2 + h] * float((wh >> (4 * c)) & 15u) + cb[4 * p + 2 + h]);
#endif
                    }
                }
#ifdef QD_NOMMA
                for (short i = 0; i < 8; i++) { D[2 * p][i] += float(b0[i]) * float(a[i]); D[2 * p + 1][i] += float(b1[i]); }
#else
                mma1632(D[2 * p], D[2 * p + 1], a, b0, b1);
#endif
            }
        }
    }

    // ---- split-K reduction over the QD_NSG simdgroups, then rows < M out
    threadgroup float red[QD_NSG > 1 ? QD_NSG : 1][16 * QD_BN];
    const uint rows = min(M, 16u);
    if (QD_NSG > 1) {
        #pragma clang loop unroll(full)
        for (short jf = 0; jf < QD_BN / 16; jf++)
            #pragma clang loop unroll(full)
            for (short h = 0; h < 2; h++)
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; c++)
                    red[sg][(sc.y + 8 * h) * QD_BN + 16 * jf + sc.x + c] = D[jf][h * 4 + c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#ifdef QVSPLIT
    device float* pb = part + ((ulong)tgid.z * M) * N + col0;
    #define QD_OUT(row, col, v) pb[(ulong)(row) * N + (col)] = (v)
#else
    device bfloat* yb = y + col0;
    #define QD_OUT(row, col, v) yb[(ulong)(row) * N + (col)] = bfloat(v)
#endif
    if (QD_NSG > 1) {
        for (uint e = sg * 32 + lane; e < rows * QD_BN; e += QD_NSG * 32) {
            float s = 0;
            #pragma clang loop unroll(full)
            for (short g2 = 0; g2 < QD_NSG; g2++) s += red[g2][e];
            QD_OUT(e / QD_BN, e % QD_BN, s);
        }
    } else {
        #pragma clang loop unroll(full)
        for (short jf = 0; jf < QD_BN / 16; jf++)
            #pragma clang loop unroll(full)
            for (short h = 0; h < 2; h++)
                if (uint(sc.y) + 8u * uint(h) < rows)
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) QD_OUT(sc.y + 8 * h, 16 * jf + sc.x + c, D[jf][h * 4 + c]);
    }
}
#endif


// ---- native-int4 NAX verify GEMM (oMLX qwen35_packed_linear "small" kernel design, on the stock MLX layout) ----
// The tensor units read the 4-bit codes straight from device memory (uint4b_format right operand: no SIMT dequant at
// all) and multiply 8 activation rows x QN_TILE columns x one 64-wide quant group per op. The affine terms are applied
// per group afterwards: y += scale * (x . q) + bias * sum_group(x) (MLX's qmv algebra). The stock layout keeps each
// column's quant group as 32 contiguous bytes (tensor column stride = K nibbles); four consecutive groups per
// iteration touch each column's whole 128 B line. One threadgroup = one QN_TILE-column tile x one K split; QN_PARTS
// partitions of QN_SG simdgroups each stream part of the split, partials meet in threadgroup memory. M <= 8.
#ifdef QN_TILE
#ifndef QN_N1
#define QN_N1 QN_N
#endif
#ifndef QN_N2
#define QN_N2 QN_N
#endif
// concatenated projections (same input): global column c -> segment output (each segment row-major [M, its N])
inline void qn_store(device bfloat* y, device bfloat* y1, device bfloat* y2, uint row, uint c, float v) {
    if (c < QN_N1) y[(ulong)row * QN_N1 + c] = bfloat(v);
    else if (c < QN_N2) y1[(ulong)row * (QN_N2 - QN_N1) + (c - QN_N1)] = bfloat(v);
    else y2[(ulong)row * (QN_N - QN_N2) + (c - QN_N2)] = bfloat(v);
}
inline float qn_bfr(float x) { return float(bfloat(x)); }
inline float qn_sigm(float x) {   // MLX's bf16 sigmoid (same as mlp.metal's `sigm`)
    const float y = float(bfloat(1.0f / float(bfloat(1.0f + float(bfloat(precise::exp(fabs(x))))))));
    return x < 0.0f ? y : float(bfloat(1.0f - y));
}
kernel void qvnax(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& M_           [[buffer(5)]],
    constant uint& wsh          [[buffer(8)]],
#ifdef QVSPLIT
    device float*        kpart  [[buffer(9)]],
#endif
    device bfloat*       y1     [[buffer(10)]],
    device bfloat*       y2     [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  simd [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int GROUPS = QN_K / 64;
#ifdef QVSPLIT
    constexpr int KS = QVSPLIT;
#else
    constexpr int KS = 1;
#endif
    constexpr int GPS = GROUPS / KS;            // quant groups per K split
    constexpr int GPP = GPS / QN_PARTS;         // quant groups per partition
    static_assert(GPP % 4 == 0 && GPS * KS == GROUPS && GPP * QN_PARTS == GPS, "whole 4-group steps");
    const int M = int(M_);
    threadgroup float sums[GPS * 8];
    threadgroup float partials[QN_PARTS * 8 * QN_TILE];
    const uint tile = tgid.x, split = tgid.y;
    const uint part = simd / QN_SG;
    const uint gs = split * GPS;
    const uint g0 = gs + part * GPP;
    const uint n0 = tile * QN_TILE;
    const uint tid = simd * 32 + lane;
    constexpr uint NT = QN_PARTS * QN_SG * 32;

    // per-row sums of x over each quant group of this split (the bias term)
    for (uint idx = simd; idx < 8u * GPS; idx += QN_PARTS * QN_SG) {
        const uint row = idx % 8, gl = idx / 8;
        float v = 0.0f;
        if (int(row) < M) {
            const device bfloat* xr = x + (ulong)row * QN_K + (gs + gl) * 64;
            v = simd_sum(float(xr[lane]) + float(xr[lane + 32]));
        }
        if (lane == 0) sums[gl * 8 + row] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef QN_PACKED
    // oMLX tile layout: codes [tile][group][col][32 B], affine [tile][group/4][col][4]
    device uchar* wtile = (device uchar*)w + (ulong)tile * GROUPS * QN_TILE * 32;
    #define QN_WSTRIDE 64
    #define QN_GOFS(g) ((ulong)(g) * QN_TILE * 32)
#else
    device uchar* wtile = (device uchar*)w + (wsh >> 3) + (ulong)n0 * (QN_K / 2);
    #define QN_WSTRIDE QN_K
    #define QN_GOFS(g) ((ulong)(g) * 32)
#endif
    auto a = tensor((device bfloat*)x, dextents<int, 2>{QN_K, M}, array<int, 2>{1, QN_K});
    constexpr auto desc = matmul2d_descriptor(8, QN_TILE, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<QN_SG>> op;
    tensor<device uint4b_format, dextents<int, 2>, tensor_inline> bfirst(wtile, dextents<int, 2>{64, QN_TILE}, array<int, 2>{1, QN_WSTRIDE});
    auto a_first = a.template slice<64, 8>(0, 0);
    auto b_first = bfirst.template slice<64, QN_TILE>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    for (ushort i = 0; i < 4; ++i) acc[i] = 0.0f;
    const auto first = acc.get_multidimensional_index(ushort(0));
    const uint my_col = first[0], my_row = first[1];
    device const bfloat* srow = scales + (ulong)(n0 + my_col) * GROUPS;
    device const bfloat* brow = biases + (ulong)(n0 + my_col) * GROUPS;

    for (uint gi = 0; gi < GPP; gi += 4) {
        const uint g = g0 + gi;
        float sv[16], bv[16];
#ifdef QN_PACKED
        {
            const ulong at = ((ulong)tile * GROUPS * QN_TILE) + ((ulong)(g / 4) * QN_TILE + my_col) * 4;
            const vec<bfloat, 16> s16 = *(const device vec<bfloat, 16>*)(scales + at);
            const vec<bfloat, 16> b16 = *(const device vec<bfloat, 16>*)(biases + at);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i++) { sv[i] = float(s16[i]); bv[i] = float(b16[i]); }
        }
#else
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) { sv[i * 4 + j] = float(srow[i * GROUPS + g + j]); bv[i * 4 + j] = float(brow[i * GROUPS + g + j]); }
#endif
        decltype(acc) p0, p1, p2, p3;
        auto run = [&](int j, thread decltype(acc)& pa) {
            auto as = a.template slice<64, 8>(int(g + j) * 64, 0);
            tensor<device uint4b_format, dextents<int, 2>, tensor_inline> bt(wtile + QN_GOFS(g + j), dextents<int, 2>{64, QN_TILE}, array<int, 2>{1, QN_WSTRIDE});
            auto bs = bt.template slice<64, QN_TILE>(0, 0);
            op.run(as, bs, pa);
        };
        run(0, p0); run(1, p1); run(2, p2); run(3, p3);
        const uint gl = g - gs;
        const float x0 = sums[(gl + 0) * 8 + my_row], x1 = sums[(gl + 1) * 8 + my_row];
        const float x2 = sums[(gl + 2) * 8 + my_row], x3 = sums[(gl + 3) * 8 + my_row];
        for (ushort i = 0; i < 4; ++i) {
            acc[i] += p0[i] * sv[i * 4 + 0] + x0 * bv[i * 4 + 0];
            acc[i] += p1[i] * sv[i * 4 + 1] + x1 * bv[i * 4 + 1];
            acc[i] += p2[i] * sv[i * 4 + 2] + x2 * bv[i * 4 + 2];
            acc[i] += p3[i] * sv[i * 4 + 3] + x3 * bv[i * 4 + 3];
        }
    }
    *(threadgroup float4*)(partials + (part * 8 + my_row) * QN_TILE + my_col) = float4(acc[0], acc[1], acc[2], acc[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < uint(M) * QN_TILE; i += NT) {
        const uint row = i / QN_TILE, col = i % QN_TILE;
        float v = 0.0f;
        for (uint p = 0; p < QN_PARTS; ++p) v += partials[(p * 8 + row) * QN_TILE + col];
#ifdef QVSPLIT
        kpart[((ulong)split * M + row) * QN_N + n0 + col] = v;
#else
        qn_store(y, y1, y2, row, n0 + col, v);
#endif
    }
}

// Split-K partial sum + output scatter (or the fused SwiGLU: out[m, c] = swiglu(gate = col c, up = col c + QN_N1),
// rounded exactly like `swiglu` after bf16 gate/up projections).
kernel void qvnax_combine(device const float* part [[buffer(0)]], device bfloat* y [[buffer(1)]],
                          device bfloat* y1 [[buffer(2)]], device bfloat* y2 [[buffer(3)]],
                          constant uint& M [[buffer(4)]], constant uint& S [[buffer(5)]], uint tid [[thread_position_in_grid]]) {
#ifdef QN_SWIGLU
    if (tid >= M * QN_N1) return;
    const uint row = tid / QN_N1, c = tid % QN_N1;
    float g = 0, u = 0;
    for (uint z = 0; z < S; z++) { const ulong b = ((ulong)z * M + row) * QN_N; g += part[b + c]; u += part[b + QN_N1 + c]; }
    const float t = float(bfloat(g));
    const float sil = qn_bfr(t * qn_bfr(qn_sigm(t)));
    y[(ulong)row * QN_N1 + c] = bfloat(sil * float(bfloat(u)));
#else
    if (tid >= M * QN_N) return;
    const uint row = tid / QN_N, c = tid % QN_N;
    float acc = 0;
    for (uint z = 0; z < S; z++) acc += part[((ulong)z * M + row) * QN_N + c];
    qn_store(y, y1, y2, row, c, acc);
#endif
}
#endif


// ---- repack a stock 4-bit g64 weight into qvnax's tile layout (GPU, at load) ----
// codes: dst word d = ((t * G + g) * 128 + c) * 8 + wi  <-  source row t*128+c, bytes g*32 + wi*4 (any byte alignment)
kernel void qvnax_pack_codes(device const uint* w [[buffer(0)]], device uint* dst [[buffer(1)]],
                             constant uint& N [[buffer(2)]], constant uint& K [[buffer(3)]], constant uint& wsh [[buffer(4)]],
                             uint d [[thread_position_in_grid]]) {
    const uint G = K / 64;
    if (d >= N * K / 8) return;
    const uint wi = d % 8, c = (d / 8) % 128, tg = d / (8 * 128);
    const uint g = tg % G, t = tg / G;
    const uint row = t * 128 + c;
    dst[d] = ldw(w + (ulong)row * (K / 8) + g * 8, wi, wsh);
}
// affine: dst e = ((t * (G/4) + g/4) * 128 + c) * 4 + g%4  <-  src[row * G + g]
kernel void qvnax_pack_affine(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                              constant uint& N [[buffer(2)]], constant uint& G [[buffer(3)]], uint e [[thread_position_in_grid]]) {
    if (e >= N * G) return;
    const uint gm = e % 4, c = (e / 4) % 128, r = e / 512;
    const uint g4 = r % (G / 4), t = r / (G / 4);
    dst[e] = src[(ulong)(t * 128 + c) * G + g4 * 4 + gm];
}


// ---- native-int4 NAX prefill GEMM on the tile-repacked weights (qvnax generalized to QG_BM-row tiles) ----
// y[M, N] = x . dequant(W)^T with the affine terms folded per 64-wide group: y += s * (x . q) + b * sum_g(x).
// The tensor units read the 4-bit codes straight from the packed copy (no SIMT dequant: the fp32 dequant was ~20 % of
// qmm_tgp's time, 107 vs 127 TFLOP/s without it). `xsum` = per-row group sums of x ([M][K/64] fp32, qnax_xsum).
#ifdef QG_BM
kernel void qnax_xsum(device const bfloat* x [[buffer(0)]], device float* xs [[buffer(1)]], constant uint& M [[buffer(2)]],
                      constant uint& K [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.y, g = tg.x * 8 + sg;          // 8 groups per threadgroup of 8 simdgroups
    if (row >= M || g >= K / 64) return;
    const device bfloat* xr = x + (ulong)row * K + g * 64;
    const float v = simd_sum(float(xr[lane]) + float(xr[lane + 32]));
    if (lane == 0) xs[(ulong)row * (K / 64) + g] = v;
}

kernel void qnax_gemm(
    device const bfloat* x      [[buffer(0)]],
    device const uint*   w      [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* biases [[buffer(3)]],
    device bfloat*       y      [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    device const float*  xsum   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  simd [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int GROUPS = QN_K / 64;
    const uint tile = tgid.x, m0 = tgid.y * QG_BM;
    const int rows = int(min(uint(QG_BM), M - m0));
    device uchar* wtile = (device uchar*)w + (ulong)tile * GROUPS * 128 * 32;
    const ulong abase = (ulong)tile * GROUPS * 128;     // packed affine base of this tile
    auto a = tensor((device bfloat*)x + (ulong)m0 * QN_K, dextents<int, 2>{QN_K, rows}, array<int, 2>{1, QN_K});
    constexpr auto desc = matmul2d_descriptor(QG_BM, 128, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<QG_SG>> op;
    tensor<device uint4b_format, dextents<int, 2>, tensor_inline> bfirst(wtile, dextents<int, 2>{64, 128}, array<int, 2>{1, 64});
    auto a_first = a.template slice<64, QG_BM>(0, 0);
    auto b_first = bfirst.template slice<64, 128>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_first), decltype(b_first), float>();
    constexpr int CAP = (QG_BM * 128) / (QG_SG * 32);   // destination elements per thread
    short2 rc[CAP];                                    // (col, row) of each destination element, fixed for the kernel
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) {
        acc[i] = 0.0f;
        if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); rc[i] = short2(idx[0], idx[1]); }
        else rc[i] = short2(0, -1);
    }
    for (int g = 0; g < GROUPS; g += 2) {
        decltype(acc) p0, p1;
        {
            auto as = a.template slice<64, QG_BM>(g * 64, 0);
            tensor<device uint4b_format, dextents<int, 2>, tensor_inline> bt(wtile + (ulong)g * 128 * 32, dextents<int, 2>{64, 128}, array<int, 2>{1, 64});
            auto bs = bt.template slice<64, 128>(0, 0);
            op.run(as, bs, p0);
        }
        {
            auto as = a.template slice<64, QG_BM>((g + 1) * 64, 0);
            tensor<device uint4b_format, dextents<int, 2>, tensor_inline> bt(wtile + (ulong)(g + 1) * 128 * 32, dextents<int, 2>{64, 128}, array<int, 2>{1, 64});
            auto bs = bt.template slice<64, 128>(0, 0);
            op.run(as, bs, p1);
        }
        const ulong ab = abase + (ulong)(g / 4) * 128 * 4 + (g % 4);   // + col * 4 (+1 for group g+1)
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; i++) {
            if (rc[i].y < 0 || rc[i].y >= rows) continue;
            const ulong o = ab + (ulong)rc[i].x * 4;
            const device float* xs = xsum + (ulong)(m0 + rc[i].y) * GROUPS + g;
            acc[i] += p0[i] * float(scales[o]) + xs[0] * float(biases[o]);
            acc[i] += p1[i] * float(scales[o + 1]) + xs[1] * float(biases[o + 1]);
        }
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) {
        if (rc[i].y < 0 || rc[i].y >= rows) continue;
        y[(ulong)(m0 + rc[i].y) * QN_N + tile * 128 + rc[i].x] = bfloat(acc[i]);
    }
}
#endif
