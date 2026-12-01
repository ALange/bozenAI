// Sparse prefill attention on the tensor units. One threadgroup per (query row, kv head): the 12 q heads of the kv head form
// a 16-row Q tile (rows 12..15 zero); the row's selected keys are gathered CHK at a time into threadgroup memory
//   S = Q K^T (matmul2d 16xCHKx256) -> scaled fp32 -> online softmax (per row) -> P bf16 -> O += P V (matmul2d 16x256xCHK)
// q: head-major [24][T][256]; K/V cache [2][CAP][256]; toks [T][TS] key positions, ntoks [T]; out [T][24*256].
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define HD 256
#define NQ 24
#define G 12
#define NT (SG * 32)

#ifndef GROUPED
kernel void attn_sparse_pf(device const bfloat* q [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                           device const int* toks [[buffer(3)]], device const uint* ntoks [[buffer(4)]], device bfloat* out [[buffer(5)]],
                           constant uint& CAP [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& TS [[buffer(8)]],
                           constant float& scale [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.x, kvh = tg.y;
    threadgroup bfloat sQ[16 * HD];
    threadgroup bfloat sK[CHK * HD];
    threadgroup float sS[16 * CHK];
    threadgroup bfloat sP[16 * CHK];
    threadgroup float st_m[16], st_l[16], st_c[16];
    threadgroup uint tk[CHK];

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(HD, 16));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(HD, CHK));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(CHK, 16));
    constexpr auto descS = matmul2d_descriptor(16, CHK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descO = matmul2d_descriptor(16, HD, CHK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;
    auto mQ = tQ.slice<HD, 16>(0, 0);
    auto mK = tK.slice<HD, CHK>(0, 0);
    auto mP = tP.slice<CHK, 16>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP), decltype(mK), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    for (uint i = tid; i < 16 * HD; i += NT) {
        const uint g = i / HD;
        sQ[i] = g < G ? q[((ulong)(kvh * G + g) * T + row) * HD + (i % HD)] : bfloat(0.0f);
    }
    if (tid < 16) { st_m[tid] = -INFINITY; st_l[tid] = 0.0f; st_c[tid] = 1.0f; }
    const uint n = ntoks[row];
    device const int* tl = toks + (ulong)row * TS;
    device const bfloat* kbase = kc + (ulong)kvh * CAP * HD;
    device const bfloat* vbase = vc + (ulong)kvh * CAP * HD;
    constexpr uint VEC = CHK * HD / 8;                 // uint4 (8 bf16) vectors per tile

    for (uint c0 = 0; c0 < n; c0 += CHK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < CHK) tk[tid] = c0 + tid < n ? (uint)tl[c0 + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = tid; v < VEC; v += NT) {
            const uint r = v / (HD / 8), c8 = v % (HD / 8);
            *(threadgroup uint4*)(sK + r * HD + c8 * 8) = *(device const uint4*)(kbase + (ulong)tk[r] * HD + c8 * 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            opS.run(mQ, mK, cS);
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (!cS.is_valid_element(i)) continue;
                auto idx = cS.get_multidimensional_index(i);        // (key col, head row)
                sS[idx[1] * CHK + idx[0]] = (c0 + idx[0] < n) ? cS[i] * scale : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < G) {
            const uint r = tid;
            float tmax = -INFINITY;
            for (uint c = 0; c < CHK; c++) tmax = max(tmax, sS[r * CHK + c]);
            const float mx = st_m[r], mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : exp(mx - mn);
            float l = st_l[r] * corr;
            for (uint c = 0; c < CHK; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : exp(sS[r * CHK + c] - mn);
                const bfloat pb = bfloat(p);
                sP[r * CHK + c] = pb;
                l += float(pb);
            }
            st_m[r] = mn; st_l[r] = l; st_c[r] = corr;
        } else if (tid >= 16 && tid < 16 + (16 - G) * CHK / 4) {   // zero the pad rows of P (rows 12..15)
            const uint i = tid - 16;
            for (uint c = 0; c < 4; c++) sP[(G + i * 4 / CHK) * CHK + (i * 4 % CHK) + c] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = tid; v < VEC; v += NT) {                      // V tile replaces K in sK
            const uint r = v / (HD / 8), c8 = v % (HD / 8);
            *(threadgroup uint4*)(sK + r * HD + c8 * 8) = *(device const uint4*)(vbase + (ulong)tk[r] * HD + c8 * 8);
        }
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto idx = cO.get_multidimensional_index(i);
            cO[i] *= st_c[idx[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV(sK, dextents<int32_t, 2>(HD, CHK));
            auto mV = tV.slice<HD, CHK>(0, 0);
            opO.run(mP, mV, cO);
        }
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);               // (dim col, head row)
        const uint g = idx[1];
        if (g >= G) continue;
        const float l = st_l[g];
        out[(ulong)row * (NQ * HD) + (kvh * G + g) * HD + idx[0]] = bfloat(l > 0 ? cO[i] / l : 0.0f);
    }
}
#endif

#ifdef GROUPED
// ================= grouped version: R neighbouring query rows share one union key list =================
// qt layout: [group][kvh][MP][HD], tile row = ri*G + g (ri < R), zero padded.
kernel void sp_qtile(device const bfloat* q [[buffer(0)]], device bfloat* qt [[buffer(1)]], constant uint& T [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint grp = tg.x, kvh = tg.y, row0 = grp * R;
    device bfloat* dst = qt + ((ulong)grp * 2 + kvh) * MP * HD;
    for (uint i = tid; i < MP * HD / 8; i += 256) {
        const uint r = i / (HD / 8), c8 = i % (HD / 8), ri = r / G, g = r % G;
        uint4 val = uint4(0);
        if (ri < R && row0 + ri < T) val = *(device const uint4*)(q + ((ulong)(kvh * G + g) * T + row0 + ri) * HD + c8 * 8);
        *(device uint4*)(dst + r * HD + c8 * 8) = val;
    }
}

// One thread per group: R-way merge of the (ascending) per-row lists into a union list with a membership bitmask.
kernel void sp_union(device const int* toks [[buffer(0)]], device const uint* ntoks [[buffer(1)]], device int* utoks [[buffer(2)]],
                     device uchar* umask [[buffer(3)]], device uint* un [[buffer(4)]],
                     constant uint& T [[buffer(5)]], constant uint& TS [[buffer(6)]], uint grp [[thread_position_in_grid]]) {
    const uint row0 = grp * R;
    if (row0 >= T) return;
    uint p[R], n[R];
    for (uint r = 0; r < R; r++) { p[r] = 0; n[r] = row0 + r < T ? ntoks[row0 + r] : 0; }
    device int* ut = utoks + (ulong)grp * R * TS;
    device uchar* um = umask + (ulong)grp * R * TS;
    uint cnt = 0;
    while (true) {
        int mn = 0x7fffffff;
        for (uint r = 0; r < R; r++) if (p[r] < n[r]) mn = min(mn, toks[(ulong)(row0 + r) * TS + p[r]]);
        if (mn == 0x7fffffff) break;
        uint m = 0;
        for (uint r = 0; r < R; r++) if (p[r] < n[r] && toks[(ulong)(row0 + r) * TS + p[r]] == mn) { m |= 1u << r; p[r]++; }
        ut[cnt] = mn; um[cnt] = (uchar)m; cnt++;
    }
    un[grp] = cnt;
}

kernel void attn_sparse_pf_u(device bfloat* qt [[buffer(0)]], device const bfloat* kc [[buffer(1)]], device const bfloat* vc [[buffer(2)]],
                             device const int* utoks [[buffer(3)]], device const uchar* umask [[buffer(4)]], device const uint* un [[buffer(5)]],
                             device bfloat* out [[buffer(6)]],
                             constant uint& CAP [[buffer(7)]], constant uint& T [[buffer(8)]], constant uint& TS [[buffer(9)]], constant float& scale [[buffer(10)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint grp = tg.x, kvh = tg.y, row0 = grp * R;
    threadgroup bfloat sK[CHK * HD];
    threadgroup float sS[MP * CHK];
    threadgroup bfloat sP[MP * CHK];
    threadgroup float st_m[MP], st_l[MP], st_c[MP];
    threadgroup uint tk[CHK];
    threadgroup uchar mk[CHK];
#ifdef QTG
    threadgroup bfloat sQ[MP * HD];
    for (uint v = tid; v < MP * HD / 8; v += NT) *(threadgroup uint4*)(sQ + v * 8) = *(device const uint4*)(qt + ((ulong)grp * 2 + kvh) * MP * HD + v * 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(HD, MP));
#else
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(qt + ((ulong)grp * 2 + kvh) * MP * HD, dextents<int32_t, 2>(HD, MP));
#endif
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(HD, CHK));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(CHK, MP));
    constexpr auto descS = matmul2d_descriptor(MP, CHK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descO = matmul2d_descriptor(MP, HD, CHK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SG>> opS;
    matmul2d<descO, execution_simdgroups<SG>> opO;
    auto mQ = tQ.slice<HD, MP>(0, 0);
    auto mK = tK.slice<HD, CHK>(0, 0);
    auto mP = tP.slice<CHK, MP>(0, 0);
    auto cO = opO.get_destination_cooperative_tensor<decltype(mP), decltype(mK), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
    if (tid < MP) { st_m[tid] = -INFINITY; st_l[tid] = 0.0f; st_c[tid] = 1.0f; }
    const uint n = un[grp];
    device const int* tl = utoks + (ulong)grp * R * TS;
    device const uchar* ml = umask + (ulong)grp * R * TS;
    device const bfloat* kbase = kc + (ulong)kvh * CAP * HD;
    device const bfloat* vbase = vc + (ulong)kvh * CAP * HD;
    constexpr uint VEC = CHK * HD / 8;

    for (uint c0 = 0; c0 < n; c0 += CHK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < CHK) { const bool ok = c0 + tid < n; tk[tid] = ok ? (uint)tl[c0 + tid] : 0u; mk[tid] = ok ? ml[c0 + tid] : (uchar)0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef NOGATHER
        for (uint v = tid; v < VEC; v += NT) {
            const uint r = v / (HD / 8), c8 = v % (HD / 8);
            *(threadgroup uint4*)(sK + r * HD + c8 * 8) = *(device const uint4*)(kbase + (ulong)tk[r] * HD + c8 * 8);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto cS = opS.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
#ifndef NOMMA
            opS.run(mQ, mK, cS);
#endif
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (!cS.is_valid_element(i)) continue;
                auto idx = cS.get_multidimensional_index(i);        // (key col, tile row)
                const uint ri = idx[1] / G;
                sS[idx[1] * CHK + idx[0]] = (ri < R && ((mk[idx[0]] >> ri) & 1)) ? cS[i] * scale : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef NOSOFT
        for (uint r = tid; r < MP; r += NT) {
            float tmax = -INFINITY;
            for (uint c = 0; c < CHK; c++) tmax = max(tmax, sS[r * CHK + c]);
            const float mx = st_m[r], mn = max(mx, tmax);
            const float corr = (mn == -INFINITY) ? 1.0f : exp(mx - mn);
            float l = st_l[r] * corr;
            for (uint c = 0; c < CHK; c++) {
                const float p = (mn == -INFINITY) ? 0.0f : exp(sS[r * CHK + c] - mn);
                const bfloat pb = bfloat(p);
                sP[r * CHK + c] = pb;
                l += float(pb);
            }
            st_m[r] = mn; st_l[r] = l; st_c[r] = corr;
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef NOGATHER
        for (uint v = tid; v < VEC; v += NT) {
            const uint r = v / (HD / 8), c8 = v % (HD / 8);
            *(threadgroup uint4*)(sK + r * HD + c8 * 8) = *(device const uint4*)(vbase + (ulong)tk[r] * HD + c8 * 8);
        }
#endif
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto idx = cO.get_multidimensional_index(i);
            cO[i] *= st_c[idx[1]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV(sK, dextents<int32_t, 2>(HD, CHK));
            auto mV = tV.slice<HD, CHK>(0, 0);
#ifndef NOMMA
            opO.run(mP, mV, cO);
#endif
        }
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto idx = cO.get_multidimensional_index(i);               // (dim col, tile row)
        const uint ri = idx[1] / G, g = idx[1] % G;
        if (ri >= R || row0 + ri >= T) continue;
        const float l = st_l[idx[1]];
        out[(ulong)(row0 + ri) * (NQ * HD) + (kvh * G + g) * HD + idx[0]] = bfloat(l > 0 ? cO[i] / l : 0.0f);
    }
}
#endif
