"""Reference activations of the EmbeddingGemma 2 audio path (mlx_vlm): mel features, tower stages, soft tokens, final vector.
Run with oMLX's bundled Python:  PYTHONPATH=<oMLX site-packages> <python> oracle/dump_egemma2_audio.py <model dir> <out dir> <wav> [<wav> ...]"""
import sys, json, wave, numpy as np
import mlx.core as mx
from pathlib import Path
from mlx_vlm.utils import load_model, load_processor
mdir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = load_model(mdir); proc = load_processor(mdir)
meta = []
for n, path in enumerate(sys.argv[3:]):
    w = wave.open(path); sr = w.getframerate(); assert sr == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
    wav = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    inputs = proc(text="<|audio|>", audio=[wav], return_tensors="mlx")
    print(path, len(wav), {k: tuple(v.shape) if hasattr(v, "shape") else type(v) for k, v in inputs.items()})
    ids = np.array(inputs["input_ids"])[0]
    feats = inputs["input_features"]; fmask = inputs["input_features_mask"]
    print("  ids", ids.tolist()[:6], "...", ids.tolist()[-3:], len(ids))
    at = model.audio_tower
    x, m = at.subsample_conv_projection(feats, ~fmask.astype(mx.bool_) if fmask.dtype != mx.bool_ else ~fmask)
    taps = {"sscp": x}
    cvm = at._build_causal_valid_mask()
    h = x
    for i, blk in enumerate(at.layers):
        h = blk(h, m, cvm)
        if i in (0, 5, 11): taps[f"l{i}"] = h
    h = at.output_proj(h); taps["proj"] = h
    soft = model.embed_audio(h); taps["soft"] = soft
    res = model(**inputs)
    vec = np.array(res.text_embeds.astype(mx.float32))[0]
    np.array(ids, dtype=np.int32).tofile(out / f"a{n}_ids.bin"); np.array(feats.astype(mx.float32)).tofile(out / f"a{n}_feats.bin")
    np.array(fmask.astype(mx.int32)).tofile(out / f"a{n}_fmask.bin"); np.array(wav).astype(np.float32).tofile(out / f"a{n}_wav.bin")
    for k, v in taps.items(): np.array(v.astype(mx.float32)).tofile(out / f"a{n}_{k}.bin")
    vec.astype(np.float32).tofile(out / f"a{n}_vec.bin")
    meta.append({"path": path, "samples": int(len(wav)), "frames": int(feats.shape[1]), "ids": int(len(ids)), "soft": int(soft.shape[1]), "sscp": list(x.shape)})
    print("  feats", feats.shape, "valid frames", int(np.array(fmask).sum()), "sscp", x.shape, "soft", soft.shape, "vec[:4]", vec[:4])
json.dump(meta, open(out / "audio_meta.json", "w"))
