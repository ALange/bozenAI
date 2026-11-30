// Qwen3.5 SwiGLU: out = bf16( bf16(silu(gate)) * up )   (same rounding points as the mlx reference).
#include <metal_stdlib>
using namespace metal;
inline float bfr(float x) { return float(bfloat(x)); }
// MLX's bf16 sigmoid: a fused unary kernel that runs the whole expression in bf16
// (metal::precise::exp, then bf16 add / divide / subtract) with a sign branch.
inline float sigm(float x) {
    const float y = float(bfloat(1.0f / float(bfloat(1.0f + float(bfloat(precise::exp(fabs(x))))))));
    return x < 0.0f ? y : float(bfloat(1.0f - y));
}

kernel void swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                   device bfloat* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float t = float(gate[i]);
    float sil = bfr(t * bfr(sigm(t)));
    out[i] = bfloat(sil * float(up[i]));
}
