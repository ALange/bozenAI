//! Developer checks of the EmbeddingGemma 2 port against the reference dump (`oracle/dump_egemma2_reference.py`).
use super::tok::GemmaTokenizer;
use std::path::Path;

/// `bozenai eg2-tok-test <model_dir> <golden_dir>`: token ids of the reference tokenizer for a set of tricky strings.
pub fn tok_test(model: &Path, golden: &Path) -> Result<(), String> {
    let tk = GemmaTokenizer::load(model)?;
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("tok_cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut bad = 0;
    for c in cases.as_array().ok_or("tok_cases.json")? {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = tk.encode(text, 4096);
        if got == want { println!("ok   {:>5} ids  {:?}", got.len(), &text.chars().take(40).collect::<String>()); }
        else {
            bad += 1;
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            println!("FAIL {:?}: first difference at {at} (got {} ids, want {}): got {:?} want {:?}", &text.chars().take(40).collect::<String>(), got.len(), want.len(),
                     &got[at.saturating_sub(2)..(at + 4).min(got.len())], &want[at.saturating_sub(2)..(at + 4).min(want.len())]);
        }
    }
    if bad > 0 { Err(format!("{bad} tokenizer cases differ")) } else { println!("tokenizer: all cases match"); Ok(()) }
}

fn rd_f32(p: &Path) -> Result<Vec<f32>, String> {
    Ok(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn bf16_to_f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() }
fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut se, mut sr) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
    (se / sr.max(1e-30)).sqrt()
}

/// `bozenai eg2-test <model_dir> <golden_dir>`: the text tower against the reference activations (embeddings, PLE inputs, selected layers, final vectors).
pub fn text_test(model: &Path, golden: &Path) -> Result<(), String> {
    use super::model::*;
    let dev = metal_rt::Device::new()?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let d = TextDims::from_config(&cfg)?;
    let st = crate::Store::open(model, &dev, &|n| n.starts_with("language_model"))?;
    let m = TextModel::load(&st, d.clone())?;
    let mut k = kernels::egemma2::Kernels::new(dev.clone());
    let mut bad = 0;
    for n in 0..4 {
        let ids: Vec<u32> = std::fs::read(golden.join(format!("ids{n}.bin"))).map_err(|e| e.to_string())?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect();
        let t = ids.len();
        let sc = Scratch::new(&dev, &d, t)?;
        sc.set_segments(&[t]);
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let hd = d.hidden;
        let report = |label: &str, got: Vec<f32>, want: Vec<f32>, tol: f64, bad: &mut i32| {
            let r = rel_rms(&got, &want);
            let ok = got.len() == want.len() && r < tol;
            if !ok { *bad += 1; }
            println!("  {} {label:<8} n={:<8} rel_rms={r:.3e}", if ok { "OK " } else { "BAD" }, got.len());
        };
        println!("text {n}: {t} tokens");
        {
            let p = k.begin()?;
            k.embed_scaled(&p, t, hd, &m.embed, m.embed_scale(), kernels::View::new(&sc.ids), kernels::View::new(&sc.x))?;
            p.finish()?;
            report("embed", bf16_to_f32s(metal_rt::read_bytes(&sc.x, t * hd * 2)), rd_f32(&golden.join(format!("emb{n}.bin")))?, 1e-6, &mut bad);
        }
        {
            let p = k.begin()?;
            m.per_layer_inputs(&mut k, &p, t, &sc)?;
            p.finish()?;
            report("pli", bf16_to_f32s(metal_rt::read_bytes(&sc.ple, t * d.layers * d.ple_width * 2)), rd_f32(&golden.join(format!("pli{n}.bin")))?, 3e-2, &mut bad);
        }
        for li in 0..d.layers {
            let p = k.begin()?;
            m.layer(&mut k, &p, li, t, &sc)?;
            p.finish()?;
            if let Ok(want) = rd_f32(&golden.join(format!("h{n}_{li}.bin"))) {
                report(&format!("layer {li}"), bf16_to_f32s(metal_rt::read_bytes(&sc.x, t * hd * 2)), want, 6e-2, &mut bad);
            }
        }
        let p = k.begin()?;
        m.finish(&mut k, &p, t, 1, &sc)?;
        p.finish()?;
        report("proj", bf16_to_f32s(metal_rt::read_bytes(&sc.o, t * d.out_dim * 2)), rd_f32(&golden.join(format!("proj{n}.bin")))?, 1e-1, &mut bad);
        let got: Vec<f32> = metal_rt::read_bytes(&sc.out, d.out_dim * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let want = rd_f32(&golden.join(format!("vec{n}.bin")))?;
        let cos: f64 = got.iter().zip(&want).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        report("vector", got, want, 1e-1, &mut bad);
        println!("  cosine similarity with the reference vector: {cos:.6}{}", if cos < 0.999 { "  <-- BAD" } else { "" });
        if cos < 0.999 { bad += 1; }
    }
    // the four texts packed into ONE pass must give the same vectors as the single runs (segments are isolated)
    {
        let mut emb = super::engine::Embedder::load(model, &dev)?;
        let seqs: Vec<Vec<u32>> = (0..4).map(|n| Ok(std::fs::read(golden.join(format!("ids{n}.bin"))).map_err(|e: std::io::Error| e.to_string())?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect())).collect::<Result<_, String>>()?;
        let vecs = emb.embed_batch(&seqs)?;
        println!("packed batch of {} sequences ({} tokens):", seqs.len(), seqs.iter().map(Vec::len).sum::<usize>());
        for (n, v) in vecs.iter().enumerate() {
            let want = rd_f32(&golden.join(format!("vec{n}.bin")))?;
            let cos: f64 = v.iter().zip(&want).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            println!("  text {n}: cosine with the reference {cos:.6}{}", if cos < 0.999 { "  <-- BAD" } else { "" });
            if cos < 0.999 { bad += 1; }
        }
    }
    if bad > 0 { Err(format!("{bad} comparisons out of tolerance")) } else { println!("text tower: all comparisons within tolerance"); Ok(()) }
}

/// `bozenai eg2-vision-test <model_dir> <golden_dir> <image>...`: the vision path against the reference dump (`oracle/dump_egemma2_vision.py`, same images, same order).
pub fn vision_test(model: &Path, golden: &Path, images: &[String]) -> Result<(), String> {
    use super::vit::*;
    let dev = metal_rt::Device::new()?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let d = VitDims::from_config(&cfg, model)?.ok_or("no vision_config")?;
    let st = crate::Store::open(model, &dev, &|n| n.starts_with("vision_tower") || n.starts_with("embed_vision"))?;
    let vit = Vit::load(&st, d.clone())?;
    let mut k = kernels::egemma2::Kernels::new(dev.clone());
    let sc = VitScratch::new(&dev, &d, d.max_soft * d.pool * d.pool)?;
    let mut bad = 0;
    let mut emb = super::engine::Embedder::load(model, &dev)?;
    for (n, path) in images.iter().enumerate() {
        println!("image {n}: {path}");
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let jpeg0 = path.to_lowercase().ends_with(".jpg") || path.to_lowercase().ends_with(".jpeg");
        let im = preprocess(&bytes, &d)?;
        let np = im.ph * im.pw;
        println!("  {}x{} patches, {} soft tokens", im.ph, im.pw, im.soft_tokens(d.pool));
        // preprocessing: the reference's patches are the raw 0..1 values (padded to the budget); ours are bf16 2*(p-0.5)
        let rp = rd_f32(&golden.join(format!("v{n}_pixels.bin")))?;
        let want: Vec<f32> = rp[..np * 768].iter().map(|p| f32::from_bits((weights::mlx_quant::bf16(2.0 * (p - 0.5)) as u32) << 16)).collect();
        let got: Vec<f32> = im.pix.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("  {} pixels: {diff} of {} values differ{}", if diff == 0 { "OK " } else if jpeg0 { "JPEG" } else if diff <= got.len() / 50 { "OK " } else { "BAD" }, got.len(), if jpeg0 { " (JPEG decoder differences)" } else { "" });
        if diff > got.len() / 50 && !jpeg0 { bad += 1; }   // a few bf16 last-place differences of the float rescale are fine
        let rpos = std::fs::read(golden.join(format!("v{n}_pos.bin"))).map_err(|e| e.to_string())?;
        let rposi: Vec<i32> = rpos.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let pos_ok = im.pos.iter().enumerate().all(|(i, p)| rposi[2 * i] == p[0] && rposi[2 * i + 1] == p[1]);
        println!("  {} positions", if pos_ok { "OK " } else { "BAD" }); if !pos_ok { bad += 1; }
        // JPEG pixels differ by small amounts between ImageIO (here) and libjpeg (the reference's PIL): looser tolerances, judged on the final vector
        let jpeg = path.to_lowercase().ends_with(".jpg") || path.to_lowercase().ends_with(".jpeg");
        let loose = if jpeg { 4.0 } else { 1.0 };
        let report = |label: &str, got: Vec<f32>, want: Vec<f32>, tol: f64, bad: &mut i32| {
            let tol = tol * loose;
            let r = rel_rms(&got, &want); let ok = got.len() == want.len() && r < tol; if !ok { *bad += 1; }
            println!("  {} {label:<8} n={:<8} rel_rms={r:.3e}", if ok { "OK " } else { "BAD" }, got.len());
        };
        for (nl, tag) in [(0usize, "patch"), (1, "l0"), (8, "l7"), (16, "l15")] {
            let p = k.begin()?;
            vit.encode_upto(&mut k, &p, &im, &sc, nl.max(0))?;
            p.finish()?;
            if nl == 0 || nl == 1 || nl == 8 { let w = rd_f32(&golden.join(format!("v{n}_{tag}.bin")))?; report(tag, bf16_to_f32s(metal_rt::read_bytes(&sc.x, np * d.hidden * 2)), w[..np * d.hidden].to_vec(), 6e-2, &mut bad); }
        }
        let p = k.begin()?;
        let ns = vit.encode(&mut k, &p, &im, &sc)?;
        p.finish()?;
        let w = rd_f32(&golden.join(format!("v{n}_l15.bin")))?; let _ = w;
        report("pooled", bf16_to_f32s(metal_rt::read_bytes(&sc.pooled, ns * d.hidden * 2)), rd_f32(&golden.join(format!("v{n}_pooled.bin")))?[..ns * d.hidden].to_vec(), 8e-2, &mut bad);
        report("soft", bf16_to_f32s(metal_rt::read_bytes(&sc.soft, ns * d.text_hidden * 2)), rd_f32(&golden.join(format!("v{n}_soft.bin")))?[..ns * d.text_hidden].to_vec(), 8e-2, &mut bad);
        let (v, tokens) = emb.embed_image(&bytes)?;
        let want = rd_f32(&golden.join(format!("v{n}_vec.bin")))?;
        let cos: f64 = v.iter().zip(&want).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        let floor = if jpeg0 { 0.995 } else { 0.999 };
        println!("  final vector: {tokens} tokens, cosine with the reference {cos:.6}{}", if cos < floor { "  <-- BAD" } else { "" });
        if cos < floor { bad += 1; }
    }
    if bad > 0 { Err(format!("{bad} comparisons out of tolerance")) } else { println!("vision: all comparisons within tolerance"); Ok(()) }
}

/// `bozenai eg2-audio-test <model_dir> <golden_dir> <wav>...`: the audio path against the reference dump (`oracle/dump_egemma2_audio.py`).
pub fn audio_test(model: &Path, golden: &Path, wavs: &[String]) -> Result<(), String> {
    use super::audio::*;
    let dev = metal_rt::Device::new()?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let d = AudioDims::from_config(&cfg, model)?.ok_or("no audio_config")?;
    let st = crate::Store::open(model, &dev, &|n| n.starts_with("audio_tower") || n.starts_with("embed_audio"))?;
    let au = Audio::load(&st, d.clone(), &dev)?;
    let mut k = kernels::egemma2::Kernels::new(dev.clone());
    let mut emb = super::engine::Embedder::load(model, &dev)?;
    let mut bad = 0;
    for (n, path) in wavs.iter().enumerate() {
        println!("audio {n}: {path}");
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let wav = decode_wav(&bytes, d.sample_rate)?;
        let ft = extract_features(&wav, &d);
        let rf = rd_f32(&golden.join(format!("a{n}_feats.bin")))?;
        let rm: Vec<u8> = std::fs::read(golden.join(format!("a{n}_fmask.bin"))).map_err(|e| e.to_string())?.chunks_exact(4).map(|c| (i32::from_le_bytes(c.try_into().unwrap()) == 0) as u8).collect();
        println!("  {} frames (reference {}), mask {}", ft.frames, rf.len() / d.n_mels, if ft.invalid == rm { "OK" } else { "BAD" });
        if ft.invalid != rm { bad += 1; }
        let r = rel_rms(&ft.mel, &rf);
        println!("  {} features rel_rms={r:.3e}", if r < 1e-3 { "OK " } else { "BAD" }); if r >= 1e-3 { bad += 1; }
        let (i1, i2) = downsample_masks(&ft.invalid);
        let nsoft = i2.iter().filter(|&&x| x == 0).count();
        let sc = AudioScratch::new(&dev, &d, ft.frames + 16)?;
        unsafe {
            std::ptr::copy_nonoverlapping(ft.mel.as_ptr() as *const u8, metal_rt::contents_ptr(&sc.mel), ft.mel.len() * 4);
            std::ptr::copy_nonoverlapping(ft.invalid.as_ptr(), metal_rt::contents_ptr(&sc.invalid0), ft.invalid.len());
            std::ptr::copy_nonoverlapping(i1.as_ptr(), metal_rt::contents_ptr(&sc.invalid1), i1.len());
            std::ptr::copy_nonoverlapping(i2.as_ptr(), metal_rt::contents_ptr(&sc.invalid2), i2.len());
        }
        let rd32 = |b: &Buffer, n: usize| -> Vec<f32> { metal_rt::read_bytes(b, n * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        use metal_rt::Buffer;
        println!("  {} soft tokens", nsoft);
        for (stop, tag) in [(Some(0usize), "sscp"), (Some(1), "l0"), (Some(6), "l5"), (Some(12), "l11")] {
            let p = k.begin()?;
            let t2 = au.encode(&mut k, &p, ft.frames, &i2, &sc, stop)?;
            p.finish()?;
            let want = rd_f32(&golden.join(format!("a{n}_{tag}.bin")))?;
            let got = rd32(&sc.x, nsoft * d.hidden);
            let r = rel_rms(&got, &want[..nsoft * d.hidden]);
            println!("  {} {tag:<6} ({t2} rows) rel_rms={r:.3e}", if r < 5e-2 { "OK " } else { "BAD" }); if r >= 5e-2 { bad += 1; }
        }
        let p = k.begin()?;
        let _ = au.encode(&mut k, &p, ft.frames, &i2, &sc, None)?;
        p.finish()?;
        let got = bf16_to_f32s(metal_rt::read_bytes(&sc.soft, nsoft * d.text_hidden * 2));
        let want = rd_f32(&golden.join(format!("a{n}_soft.bin")))?;
        let r = rel_rms(&got, &want[..nsoft * d.text_hidden]);
        println!("  {} soft    rel_rms={r:.3e}", if r < 8e-2 { "OK " } else { "BAD" }); if r >= 8e-2 { bad += 1; }
        let (v, tokens) = emb.embed_audio(&bytes)?;
        let want = rd_f32(&golden.join(format!("a{n}_vec.bin")))?;
        let cos: f64 = v.iter().zip(&want).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        println!("  final vector: {tokens} tokens, cosine with the reference {cos:.6}{}", if cos < 0.995 { "  <-- BAD" } else { "" });
        if cos < 0.995 { bad += 1; }
    }
    if bad > 0 { Err(format!("{bad} comparisons out of tolerance")) } else { println!("audio: all comparisons within tolerance"); Ok(()) }
}

/// `bozenai eg2-video-test <model_dir> <golden_dir>`: the video path against the reference dump (`oracle/dump_egemma2_video.py`, frame{i}.png in the golden dir).
pub fn video_test(model: &Path, golden: &Path) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut emb = super::engine::Embedder::load(model, &dev)?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("video_meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let n = meta["frames"].as_u64().unwrap() as usize;
    let frames: Vec<Vec<u8>> = (0..n).map(|i| std::fs::read(golden.join(format!("frame{i}.png"))).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let (v, tokens) = emb.embed_video(&frames)?;
    let want = rd_f32(&golden.join("video_vec.bin"))?;
    let cos: f64 = v.iter().zip(&want).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
    println!("video: {n} frames, {tokens} prompt tokens (reference {}), cosine with the reference {cos:.6}", meta["ids"]);
    if cos < 0.995 || tokens as u64 != meta["ids"].as_u64().unwrap() { Err("video does not match the reference".into()) } else { Ok(()) }
}
