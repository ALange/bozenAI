// Qwen3.5 RMSNorm: y = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w)  — plain `w` (MLX nn.RMSNorm), no 1+w.
// Two roundings: mx.fast.rms_norm rounds its normalized output to bf16 before the weight multiply.
// grid: (1, M) threadgroups of 1024 threads (one row per threadgroup; 256 threads left 20 serial elements per thread
// and only one core busy — that alone cost 19 us per norm on the 27B).
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }

kernel void rmsnorm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant uint&  D   [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const ulong base = (ulong)tg.y * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) { float v = float(x[base + i]); ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float part[32];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 32; i++) tot += part[i];
    const float r = rsqrt(tot / float(D) + eps);
    for (uint i = tid; i < D; i += 1024) y[base + i] = bfloat(bfr(float(x[base + i]) * r) * float(w[i]));
}

// Residual + norm in one pass: a = bf16(a + add); y = bf16(bf16(a * rsqrt(mean(a^2)+eps)) * w)
kernel void rmsnorm_add(
    device bfloat*       a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat*       y [[buffer(3)]],
    constant uint&  D   [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const ulong base = (ulong)tg.y * D;
    float ss = 0;
    for (uint i = tid; i < D; i += 1024) {
        const float v = float(bfloat(float(a[base + i]) + float(b[base + i])));
        a[base + i] = bfloat(v);
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float part[32];
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < 32; i++) tot += part[i];
    const float r = rsqrt(tot / float(D) + eps);
    for (uint i = tid; i < D; i += 1024) y[base + i] = bfloat(bfr(float(a[base + i]) * r) * float(w[i]));
}

// a[0..n) = bf16(a + b)
kernel void add_bf16(device bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) a[i] = bfloat(float(a[i]) + float(b[i]));
}
