// Qwen4 RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1 + w), computed in fp32, output bf16.
// Normalization groups of GROUP elements within a row (GROUP == D for a plain norm).
// grid: (D/GROUP, M) threadgroups of 256 threads.
#include <metal_stdlib>
using namespace metal;

kernel void rmsnorm_q4(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant uint& D       [[buffer(3)]],
    constant uint& GROUP   [[buffer(4)]],
    constant float& eps    [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const ulong base = (ulong)tg.y * D + (ulong)tg.x * GROUP;
    const uint wbase = tg.x * GROUP;
    float ss = 0;
    for (uint i = tid; i < GROUP; i += 256) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[8];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 8; i++) tot += part[i];
    const float r = rsqrt(tot / float(GROUP) + eps);
    for (uint i = tid; i < GROUP; i += 256)
        y[base + i] = bfloat(float(x[base + i]) * r * (1.0f + float(w[wbase + i])));
}

// Residual injection fused into the HC RMSNorm:  hyper[t,s,:] += branch[t,:] * injw[t,s]  (written back in place), then
// normed = rmsnorm_q4(hyper)  per stream group. grid: (4 groups, t) threadgroups of 640 threads, 4 contiguous elements each.
kernel void rmsnorm_inject(device bfloat* hyper [[buffer(0)]], device const bfloat* branch [[buffer(1)]],
                           device const bfloat* injw [[buffer(2)]], device const bfloat* w [[buffer(3)]],
                           device bfloat* normed [[buffer(4)]], constant float& eps [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.x, t = tg.y;
    const uint H = 2560;
    const ulong base = (ulong)t * 4 * H + (ulong)s * H;
    const float iw = float(injw[(ulong)t * 4 + s]);
    const uint i = tid * 4;
    float v[4]; float ss = 0;
    device const bfloat4* hp = (device const bfloat4*)(hyper + base + i);
    device const bfloat4* bp = (device const bfloat4*)(branch + (ulong)t * H + i);
    const float4 hv = float4(*hp), bv = float4(*bp);
    bfloat4 nvv;
    for (uint r = 0; r < 4; r++) {
        const float inj = float(bfloat(bv[r] * iw));
        const bfloat nv = bfloat(hv[r] + inj);
        nvv[r] = nv; v[r] = float(nv); ss += v[r] * v[r];
    }
    *(device bfloat4*)(hyper + base + i) = nvv;
    ss = simd_sum(ss);
    threadgroup float part[20];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0; for (uint k = 0; k < 20; k++) tot += part[k];
    const float rr = rsqrt(tot / float(H) + eps);
    const float4 wv = float4(*(device const bfloat4*)(w + s * H + i));
    bfloat4 o;
    for (uint r = 0; r < 4; r++) o[r] = bfloat(v[r] * rr * (1.0f + wv[r]));
    *(device bfloat4*)(normed + base + i) = o;
}

// rmsnorm_inject where the residual branch is the MoE combine, computed on the fly:
//   branch[j] = bf( bfr( sum_s bfr(score_s * down[s,j]) ) + bfr( bfr(sigmoid(sgate)) * shared[j] ) )
kernel void rmsnorm_inject_moe(device bfloat* hyper [[buffer(0)]], device const bfloat* down [[buffer(1)]],
                               device const bfloat* scores [[buffer(2)]], device const bfloat* shared [[buffer(3)]],
                               device const bfloat* sgate [[buffer(4)]], device const bfloat* injw [[buffer(5)]],
                               device const bfloat* w [[buffer(6)]], device bfloat* normed [[buffer(7)]], constant float& eps [[buffer(8)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint s = tg.x, t = tg.y;
    const uint H = 2560;
    const ulong base = (ulong)t * 4 * H + (ulong)s * H;
    const float iw = float(injw[(ulong)t * 4 + s]);
    const uint i = tid * 4;
    float4 acc = float4(0);
    for (uint e = 0; e < 10; e++) {
        const float sc = float(scores[(ulong)t * 10 + e]);
        const float4 d = float4(*(device const bfloat4*)(down + ((ulong)t * 10 + e) * H + i));
        for (uint r = 0; r < 4; r++) acc[r] += float(bfloat(sc * d[r]));
    }
    const float sgv = float(bfloat(1.0f / (1.0f + exp(-float(sgate[t])))));
    const float4 shv = float4(*(device const bfloat4*)(shared + (ulong)t * H + i));
    const float4 hv = float4(*(device const bfloat4*)(hyper + base + i));
    float v[4]; float ss = 0; bfloat4 nvv;
    for (uint r = 0; r < 4; r++) {
        const float br = float(bfloat(float(bfloat(acc[r])) + float(bfloat(sgv * shv[r]))));
        const float inj = float(bfloat(br * iw));
        const bfloat nv = bfloat(hv[r] + inj);
        nvv[r] = nv; v[r] = float(nv); ss += v[r] * v[r];
    }
    *(device bfloat4*)(hyper + base + i) = nvv;
    ss = simd_sum(ss);
    threadgroup float part[20];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0; for (uint k = 0; k < 20; k++) tot += part[k];
    const float rr = rsqrt(tot / float(H) + eps);
    const float4 wv = float4(*(device const bfloat4*)(w + s * H + i));
    bfloat4 o;
    for (uint r = 0; r < 4; r++) o[r] = bfloat(v[r] * rr * (1.0f + wv[r]));
    *(device bfloat4*)(normed + base + i) = o;
}
