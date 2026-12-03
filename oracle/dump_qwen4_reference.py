"""Tiny random-weight Qwen4 (dense) reference: HF transformers (PR #51678) -> MLX-style quantized checkpoint + goldens.

There is no public Qwen4 checkpoint, so correctness of the bozenai `qwen4` arch is proven on a small random model whose
dimensions respect the kernels' tiling (head_dim 256, GDN 128x128 heads, hc 4 x lowrank 320, indexer block 4).

Usage:  python oracle/dump_qwen4_reference.py <out_dir> [--bits 8] [--gs 64] [--idx-heads 4] [--idx-dim 128] [--seed 0]
Writes: <out_dir>/model.safetensors (+ config.json in HF-VLM layout), <out_dir>/golden/{prompt.json, logits.bin, hidden_L*.bin, greedy.json}
Needs torch + safetensors + transformers at/after e5f7ee3 (see the venv recipe in docs/qwen4.md).
"""
import argparse, json, os, sys
import numpy as np
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--bits", type=int, default=8)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--idx-heads", type=int, default=4)
ap.add_argument("--idx-dim", type=int, default=128)
ap.add_argument("--hidden", type=int, default=2560)
ap.add_argument("--inter", type=int, default=1024)
ap.add_argument("--heads", type=int, default=24)
ap.add_argument("--kv-heads", type=int, default=2)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--vhe", type=int, default=48, help="linear_num_value_heads")
ap.add_argument("--khe", type=int, default=16, help="linear_num_key_heads")
ap.add_argument("--vocab", type=int, default=2048)
ap.add_argument("--ntok", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gate", default="silu", choices=["silu", "sigmoid"], help="GDN output gate activation (output_gate_type)")
a = ap.parse_args()

from transformers import Qwen4ForCausalLM, Qwen4TextConfig

torch.manual_seed(a.seed)
layer_types = ["indexed_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(a.layers)]
cfg = Qwen4TextConfig(
    vocab_size=a.vocab, hidden_size=a.hidden, intermediate_size=a.inter, num_hidden_layers=a.layers,
    num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, head_dim=256, hidden_act="silu",
    max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
    rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": True},
    linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_num_key_heads=a.khe, linear_num_value_heads=a.vhe, layer_types=layer_types,
    hc_count=4, hc_lowrank=320, output_gate_type=a.gate,
    indexer_n_heads=a.idx_heads, indexer_kv_heads=1, indexer_head_dim=a.idx_dim, indexer_budget=2048, indexer_compress_ratio=4,
    eos_token_id=1, pad_token_id=0,
)
model = Qwen4ForCausalLM(cfg).eval()

# --- random init that keeps activations O(1): weights ~ N(0, 1/fan_in); norms / gates left at their init
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.ndim == 2:
            p.copy_(torch.randn_like(p) / np.sqrt(p.shape[1]))
        elif n.endswith("norm.weight") or "layernorm" in n:
            p.copy_(torch.randn_like(p) * 0.1)
        elif n.endswith("A_log"):
            p.copy_(torch.empty_like(p).uniform_(0.0, 2.0).log())
        elif n.endswith("dt_bias"):
            p.copy_(torch.randn_like(p) * 0.5)
        elif p.ndim == 3 and "conv1d" in n:
            p.copy_(torch.randn_like(p) * 0.5)

def quantize(w: torch.Tensor, bits: int, gs: int):
    """MLX affine quantization: w ~ scale * q + bias per group of `gs` along the last dim. Returns (packed u32, scales, biases, dequant)."""
    out, k = w.shape
    wf = w.float().reshape(out, k // gs, gs)
    lo, hi = wf.min(-1, keepdim=True).values, wf.max(-1, keepdim=True).values
    levels = (1 << bits) - 1
    scale = ((hi - lo) / levels).clamp_min(1e-8)
    scale = scale.to(torch.bfloat16).float()
    bias = lo.to(torch.bfloat16).float()
    q = torch.round((wf - bias) / scale).clamp(0, levels).to(torch.int64)
    deq = (q.float() * scale + bias).reshape(out, k)
    flat = q.reshape(out, k)
    per = 32 // bits
    assert (k % per) == 0 and bits in (4, 8)
    packed = torch.zeros(out, k // per, dtype=torch.int64)
    for j in range(per):
        packed |= flat[:, j::per] << (bits * j)
    packed = (packed & 0xFFFFFFFF).numpy().astype(np.uint32)
    return packed, scale.squeeze(-1).to(torch.bfloat16), bias.squeeze(-1).to(torch.bfloat16), deq.to(torch.bfloat16)

tensors = {}
quant_cfg = {"group_size": a.gs, "bits": a.bits}
sd = model.state_dict()
for name, w in list(sd.items()):
    mname = "language_model." + name
    if w.ndim == 2 and (name.endswith(".weight")) and "norm" not in name:
        gs = a.gs if w.shape[1] % a.gs == 0 else None
        if gs is None:
            tensors[mname] = w.to(torch.bfloat16).contiguous(); continue
        packed, s, b, deq = quantize(w, a.bits, gs)
        base = mname[: -len(".weight")]
        tensors[base + ".weight"] = torch.from_numpy(packed.view(np.int32)).view(torch.int32).contiguous() if False else torch.from_numpy(packed.astype(np.int64)).to(torch.int64).to(torch.int32).contiguous()
        tensors[base + ".scales"] = s.contiguous(); tensors[base + ".biases"] = b.contiguous()
        with torch.no_grad(): sd[name].copy_(deq.float())          # the reference runs on the dequantized weights
    else:
        v = w
        if name.endswith("conv1d.weight") and v.ndim == 3: v = v.transpose(1, 2)   # HF [C,1,K] -> MLX [C,K,1]
        tensors[mname] = v.to(torch.bfloat16).contiguous()
        with torch.no_grad(): sd[name].copy_(v.to(torch.bfloat16).float() if name.endswith("conv1d.weight") is False else w.to(torch.bfloat16).float())
model.load_state_dict(sd)
model = model.float().eval()

os.makedirs(a.out, exist_ok=True)
gold = os.path.join(a.out, "golden"); os.makedirs(gold, exist_ok=True)
save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata={"format": "mlx"})
text = {k: v for k, v in cfg.to_dict().items() if k not in ("transformers_version",)}
text["model_type"] = "qwen4_text"
json.dump({"model_type": "qwen4", "architectures": ["Qwen4ForConditionalGeneration"], "text_config": text,
           "quantization": quant_cfg, "vocab_size": a.vocab}, open(os.path.join(a.out, "config.json"), "w"), indent=1)

# --- goldens: prefill logits of a prompt + per-layer hidden states + greedy continuation
g = torch.Generator().manual_seed(a.seed + 1)
ids = torch.randint(2, a.vocab, (1, a.ntok), generator=g)
with torch.no_grad():
    out = model(input_ids=ids, output_hidden_states=True)
    out.logits[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(gold, "logits_last.bin"))
    out.logits[0].float().numpy().astype(np.float32).tofile(os.path.join(gold, "logits_all.bin"))
    for i, h in enumerate(out.hidden_states):
        h[0].float().numpy().astype(np.float32).tofile(os.path.join(gold, f"hidden_L{i}.bin"))
    # stage dumps of layer 0 (and the first attention layer) for kernel debugging
    store = {}; handles = []
    def hook(name):
        def f(mod, inp, out):
            outs = out if isinstance(out, tuple) else (out,)
            for i, o in enumerate(outs):
                if torch.is_tensor(o): store[f"{name}.{i}"] = o[0].float().numpy()
        return f
    for li in (0, a.layers - 1):
        L = model.model.layers[li]
        for nm in ("attn_hyper_connection", "mlp_hyper_connection", "linear_attn", "self_attn", "mlp"):
            if hasattr(L, nm) and getattr(L, nm) is not None: handles.append(getattr(L, nm).register_forward_hook(hook(f"l{li}.{nm}")))
    G = model.model.layers[0].linear_attn
    for nm in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"): handles.append(getattr(G, nm).register_forward_hook(hook(f"l0.gdn.{nm}")))
    def norm_hook(m_, i_, o_):
        store["l0.gdn.norm_in"] = i_[0].reshape(a.ntok, -1).float().numpy(); store["l0.gdn.norm_gate"] = i_[1].reshape(a.ntok, -1).float().numpy()
        store["l0.gdn.norm_out"] = o_.reshape(a.ntok, -1).float().numpy()
    handles.append(G.norm.register_forward_hook(norm_hook))
    model(input_ids=ids)
    for h_ in handles: h_.remove()
    for k_, v_ in store.items(): v_.astype(np.float32).tofile(os.path.join(gold, f"stage_{k_}.bin"))
    gen = model.generate(input_ids=ids, max_new_tokens=24, do_sample=False)
json.dump({"ids": ids[0].tolist(), "greedy": gen[0, a.ntok:].tolist(), "layers": a.layers, "hidden": a.hidden, "vocab": a.vocab}, open(os.path.join(gold, "prompt.json"), "w"))
print("wrote", a.out, "greedy", gen[0, a.ntok:].tolist())
