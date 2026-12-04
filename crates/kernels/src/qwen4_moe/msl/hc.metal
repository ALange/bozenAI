// Hyper-connection pointwise ops. Intermediates are rounded to bf16 at the same op boundaries
// as the MLX reference (compiled elementwise graphs keep bf16 between ops).
#include <metal_stdlib>
using namespace metal;

inline float bfr(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// out = silu(in / HC)
kernel void hc_activate(device const bfloat* in [[buffer(0)]], device bfloat* out [[buffer(1)]],
                        constant uint& n [[buffer(2)]], constant float& inv_hc [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float t = bfr(float(in[i]) * inv_hc);
    float s = bfr(sigm(t));
    out[i] = bfloat(t * s);
}

// out = silu(bf16(sum_z part[z, i]) / HC): the split-K partial sums of the down projection are reduced in a fixed order
kernel void hc_activate_sk(device const float* part [[buffer(0)]], device bfloat* out [[buffer(1)]],
                           constant uint& n [[buffer(2)]], constant float& inv_hc [[buffer(3)]], constant uint& S [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float a = 0;
    for (uint z = 0; z < S; z++) a += part[(ulong)z * n + i];
    float t = bfr(bfr(a) * inv_hc);
    float s = bfr(sigm(t));
    out[i] = bfloat(t * s);
}

// mixed[m, j] = mean_s( sigmoid(p[m, s*H + j]) * normed[m, s*H + j] )
kernel void hc_mix(device const bfloat* p [[buffer(0)]], device const bfloat* normed [[buffer(1)]],
                   device bfloat* out [[buffer(2)]], constant uint& H [[buffer(3)]], constant uint& HC [[buffer(4)]],
                   uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, m = gid.y;
    if (j >= H) return;
    float acc = 0;
    for (uint s = 0; s < HC; s++) {
        ulong o = (ulong)m * HC * H + s * H + j;
        float sg = bfr(sigm(float(p[o])));
        acc += bfr(sg * float(normed[o]));
    }
    out[(ulong)m * H + j] = bfloat(acc / float(HC));
}

// out = 2 * sigmoid(in / HC)
kernel void hc_inj_gate(device const bfloat* in [[buffer(0)]], device bfloat* out [[buffer(1)]],
                        constant uint& n [[buffer(2)]], constant float& inv_hc [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float t = bfr(float(in[i]) * inv_hc);
    out[i] = bfloat(2.0f * bfr(sigm(t)));
}

// out[m, s, j] = hyper[m, s, j] + branch[m, j] * injw[m, s]
kernel void hc_inject(device const bfloat* branch [[buffer(0)]], device const bfloat* hyper [[buffer(1)]],
                      device const bfloat* injw [[buffer(2)]], device bfloat* out [[buffer(3)]],
                      constant uint& H [[buffer(4)]], constant uint& HC [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, m = gid.y;
    if (j >= H) return;
    float b = float(branch[(ulong)m * H + j]);
    for (uint s = 0; s < HC; s++) {
        ulong o = (ulong)m * HC * H + s * H + j;
        float inj = bfr(b * float(injw[(ulong)m * HC + s]));
        out[o] = bfloat(float(hyper[o]) + inj);
    }
}
