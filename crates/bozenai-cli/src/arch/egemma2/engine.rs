//! The EmbeddingGemma 2 engine: owns the model, kernels and activation buffers; turns an input item (text, optionally with an image,
//! video frames and an audio clip) into one L2-normalised 768-dim vector.
//!
//! An item is rendered like the model's chat template does: `text` followed by one `<|image|>` / `<|video|>` / `<|audio|>`
//! placeholder per medium (unless the text carries its own placeholders), tokenized with `<bos>` / `<eos>` around it, and each
//! placeholder is expanded into `<|image> <soft tokens> <image|>` (video: one such group per frame; audio: `<|audio> .. <audio|>`).
//! The soft-token rows of the text tower's input come from the vision / audio towers. Text is truncated at `max_length`; media inputs
//! that do not fit are refused (a cut could remove placeholders).
use super::audio::{self, Audio, AudioDims, AudioScratch};
use super::model::{Scratch, TextDims, TextModel, MAX_SEGS};
use super::tok::GemmaTokenizer;
use super::vit::{preprocess_budget, Patches, Vit, VitDims, VitScratch};
use kernels::egemma2::Kernels;
use kernels::View;
use metal_rt::Device;
use std::path::Path;

/// Default per-input token limit (what oMLX and the reference server use).
pub const MAX_TOKENS: usize = 8192;
/// Largest `max_length` a request may ask for.
pub const MAX_TOKENS_LIMIT: usize = 32768;
/// Token budget of one packed pass (several short inputs share a pass; a single longer input still runs alone).
const PACK_TOKENS: usize = 8192;

/// One embedding input: any combination of text, an image, video frames (encoded images) and an audio clip (WAV).
#[derive(Default, Clone)]
pub struct Item { pub text: Option<String>, pub image: Option<Vec<u8>>, pub video: Option<Vec<Vec<u8>>>, pub audio: Option<Vec<u8>> }
impl Item {
    pub fn text(t: &str) -> Self { Self { text: Some(t.to_string()), ..Default::default() } }
    pub fn has_media(&self) -> bool { self.image.is_some() || self.video.is_some() || self.audio.is_some() }
}

/// Media of a prepared item, with the rows of the text tower's input they replace.
enum Payload { Image(Patches), Audio { ft: audio::Features, i1: Vec<u8>, i2: Vec<u8> } }
struct Scatter { rows: Vec<u32>, payload: Payload }

pub struct Embedder {
    pub model: TextModel<'static>,
    pub kernels: Kernels,
    pub dev: Device,
    pub tk: GemmaTokenizer,
    sc: Scratch,
    pub name: String,
    model_dir: std::path::PathBuf,
    /// the vision tower, loaded on the first image
    vit: Option<(Vit<'static>, VitScratch)>,
    vit_dims: Option<VitDims>,
    /// the audio tower, loaded on the first audio input
    audio: Option<(Audio<'static>, AudioScratch)>,
    audio_dims: Option<AudioDims>,
    cfg: serde_json::Value,
    /// weight stores (text tower, then the lazily loaded vision / audio towers); declared last so they drop last
    own: Vec<crate::engine::OwnedStore>,
}

impl Embedder {
    pub fn load(path: &Path, dev: &Device) -> Result<Self, String> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(path.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let dims = TextDims::from_config(&cfg)?;
        let t0 = std::time::Instant::now();
        let st = crate::Store::open(path, dev, &|n| n.starts_with("language_model"))?;
        let (store, own) = crate::engine::OwnedStore::new(st);
        if std::env::var("BOZEN_NO_RESIDENT").is_err() {
            let mut all: Vec<metal_rt::Buffer> = store.bufs.clone(); all.push(store.aux.clone());
            store.res.borrow_mut().push(dev.make_resident(&all)?);
        }
        let model = TextModel::load(store, dims.clone())?;
        eprintln!("[embedding model loaded in {:.2?}]", t0.elapsed());
        let sc = Scratch::new(dev, &dims, 512)?;
        let name = path.file_name().and_then(|x| x.to_str()).unwrap_or("embedding-gemma2").to_string();
        let vit_dims = VitDims::from_config(&cfg, path)?;
        let audio_dims = AudioDims::from_config(&cfg, path)?;
        Ok(Self { model, kernels: Kernels::new(dev.clone()), dev: dev.clone(), tk: GemmaTokenizer::load(path)?, sc, name, model_dir: path.to_path_buf(), vit: None, vit_dims, audio: None, audio_dims, cfg, own: vec![own] })
    }

    pub fn out_dim(&self) -> usize { self.model.d.out_dim }

    fn ensure(&mut self, t: usize) -> Result<(), String> {
        if t > self.sc.cap { self.sc = Scratch::new(&self.dev, &self.model.d, t.next_power_of_two().max(512))?; }
        Ok(())
    }

    fn token(&self, key: &str, default: u32) -> u32 { self.cfg.get(key).and_then(|x| x.as_u64()).map(|x| x as u32).unwrap_or(default) }

    // ------------------------------------------------------------------ text batches

    /// Encode several sequences (each already `<bos> ... <eos>`) in packed passes: attention and pooling stay inside each sequence.
    /// Returns one normalised vector per sequence.
    pub fn embed_batch(&mut self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(seqs.len());
        let mut i = 0;
        while i < seqs.len() {
            let (mut j, mut tok) = (i, 0usize);
            while j < seqs.len() && j - i < MAX_SEGS && (j == i || tok + seqs[j].len() <= PACK_TOKENS) { tok += seqs[j].len(); j += 1; }
            out.extend(self.embed_packed(&seqs[i..j])?);
            i = j;
        }
        Ok(out)
    }

    fn embed_packed(&mut self, seqs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
        if seqs.iter().any(|s| s.is_empty()) { return Err("empty input".into()); }
        let t: usize = seqs.iter().map(Vec::len).sum();
        self.ensure(t)?;
        let d = self.model.d.clone();
        let flat: Vec<u32> = seqs.iter().flatten().copied().collect();
        unsafe { std::ptr::copy_nonoverlapping(flat.as_ptr(), metal_rt::contents_ptr(&self.sc.ids) as *mut u32, t) };
        self.sc.set_segments(&seqs.iter().map(Vec::len).collect::<Vec<_>>());
        let p = self.kernels.begin()?;
        self.kernels.embed_scaled(&p, t, d.hidden, &self.model.embed, self.model.embed_scale(), View::new(&self.sc.ids), View::new(&self.sc.x))?;
        self.model.per_layer_inputs(&mut self.kernels, &p, t, &self.sc)?;
        for li in 0..d.layers { self.model.layer(&mut self.kernels, &p, li, t, &self.sc)?; }
        self.model.finish(&mut self.kernels, &p, t, seqs.len(), &self.sc)?;
        p.finish()?;
        let all: Vec<f32> = metal_rt::read_bytes(&self.sc.out, seqs.len() * d.out_dim * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(all.chunks(d.out_dim).map(<[f32]>::to_vec).collect())
    }

    /// Token ids of a plain text: `<bos> ... <eos>`, cut at `max_len` (or refused when `truncate` is false).
    pub fn text_ids(&self, text: &str, max_len: usize, truncate: bool) -> Result<Vec<u32>, String> {
        let mut body = self.tk.encode_plain(text);
        if truncate && body.len() + 2 > max_len { body.truncate(max_len.saturating_sub(2)); }
        // without truncation the whole text is encoded (as oMLX does), up to the engine's hard limit
        if body.len() + 2 > MAX_TOKENS_LIMIT { return Err(format!("input is {} tokens, which exceeds the {MAX_TOKENS_LIMIT}-token limit", body.len() + 2)); }
        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.push(self.tk.bos); ids.extend(body); ids.push(self.tk.eos);
        Ok(ids)
    }

    /// Embed several plain texts together (packed passes); returns the vectors and the total token count.
    pub fn embed_texts_with(&mut self, texts: &[&str], max_len: usize, truncate: bool) -> Result<(Vec<Vec<f32>>, usize), String> {
        let seqs: Vec<Vec<u32>> = texts.iter().map(|t| self.text_ids(t, max_len, truncate)).collect::<Result<_, _>>()?;
        let n = seqs.iter().map(Vec::len).sum();
        Ok((self.embed_batch(&seqs)?, n))
    }
    pub fn embed_texts(&mut self, texts: &[&str]) -> Result<(Vec<Vec<f32>>, usize), String> { self.embed_texts_with(texts, MAX_TOKENS, true) }
    pub fn embed_text(&mut self, text: &str) -> Result<(Vec<f32>, usize), String> { let (mut v, n) = self.embed_texts(&[text])?; Ok((v.remove(0), n)) }

    // ------------------------------------------------------------------ the towers (loaded on first use)

    fn ensure_vit(&mut self) -> Result<(), String> {
        if self.vit.is_some() { return Ok(()); }
        let d = self.vit_dims.clone().ok_or("this model has no vision tower")?;
        let t0 = std::time::Instant::now();
        let st = crate::Store::open(&self.model_dir, &self.dev, &|n| n.starts_with("vision_tower") || n.starts_with("embed_vision"))?;
        let (st, own) = crate::engine::OwnedStore::new(st);
        self.own.push(own);
        if std::env::var("BOZEN_NO_RESIDENT").is_err() { let mut all: Vec<metal_rt::Buffer> = st.bufs.clone(); all.push(st.aux.clone()); st.res.borrow_mut().push(self.dev.make_resident(&all)?); }
        let vit = Vit::load(st, d.clone())?;
        let sc = VitScratch::new(&self.dev, &d, d.max_soft.max(d.video_max_soft) * d.pool * d.pool)?;
        eprintln!("[vision tower loaded in {:.2?}]", t0.elapsed());
        self.vit = Some((vit, sc));
        Ok(())
    }

    fn ensure_audio(&mut self) -> Result<(), String> {
        if self.audio.is_some() { return Ok(()); }
        let d = self.audio_dims.clone().ok_or("this model has no audio tower")?;
        let t0 = std::time::Instant::now();
        let st = crate::Store::open(&self.model_dir, &self.dev, &|n| n.starts_with("audio_tower") || n.starts_with("embed_audio"))?;
        let (st, own) = crate::engine::OwnedStore::new(st);
        self.own.push(own);
        if std::env::var("BOZEN_NO_RESIDENT").is_err() { let mut all: Vec<metal_rt::Buffer> = st.bufs.clone(); all.push(st.aux.clone()); st.res.borrow_mut().push(self.dev.make_resident(&all)?); }
        let au = Audio::load(st, d.clone(), &self.dev)?;
        let frames_cap = (d.max_samples + d.frame / 2 + d.pad_multiple) / d.hop + 2;
        let sc = AudioScratch::new(&self.dev, &d, frames_cap)?;
        eprintln!("[audio tower loaded in {:.2?}]", t0.elapsed());
        self.audio = Some((au, sc));
        Ok(())
    }

    // ------------------------------------------------------------------ general items

    /// Embed one item. `max_len` / `truncate` apply to the token sequence (see the module docs). Returns (vector, prompt token count).
    pub fn embed_item(&mut self, item: &Item, max_len: usize, truncate: bool) -> Result<(Vec<f32>, usize), String> {
        let trace = std::env::var("BOZEN_EG2_TRACE").is_ok();
        let t_start = std::time::Instant::now();
        if !item.has_media() { return self.embed_texts_with(&[item.text.as_deref().unwrap_or("")], max_len, truncate).map(|(mut v, n)| (v.remove(0), n)); }
        let max_len = max_len.min(MAX_TOKENS_LIMIT);
        let (img_tok, vid_tok, aud_tok) = (self.token("image_token_id", 258880), self.token("video_token_id", 258884), self.token("audio_token_id", 258881));
        let (img_s, vid_s, aud_s) = ("<|image|>", "<|video|>", "<|audio|>");
        // the prompt text: the template appends one placeholder per medium unless the text places them itself
        let text = item.text.clone().unwrap_or_default();
        let have = [(img_s, item.image.is_some()), (vid_s, item.video.is_some()), (aud_s, item.audio.is_some())];
        let manual = have.iter().any(|(s, _)| text.contains(s));
        let mut prompt = text.clone();
        if manual {
            for (s, present) in have { let n = text.matches(s).count(); if n != present as usize { return Err(format!("the text has {n} `{s}` placeholder(s) but {} {} input(s) were given", present as usize, &s[2..s.len() - 2])); } }
        } else { for (s, present) in have { if present { prompt.push_str(s); } } }
        // preprocess the media (this also fixes how many soft tokens each takes)
        let vd = self.vit_dims.clone();
        let image = match &item.image { Some(b) => Some(preprocess_budget(b, vd.as_ref().ok_or("this model has no vision tower")?, vd.as_ref().unwrap().max_soft)?), None => None };
        let video: Option<Vec<Patches>> = match &item.video {
            Some(frames) => {
                let vd = vd.as_ref().ok_or("this model has no vision tower")?;
                if frames.is_empty() { return Err("video: no frames".into()); }
                let idx: Vec<usize> = if frames.len() <= vd.max_frames { (0..frames.len()).collect() }
                    else { (0..vd.max_frames).map(|i| (i as f64 * (frames.len() - 1) as f64 / (vd.max_frames - 1).max(1) as f64) as usize).collect() };
                Some(idx.iter().map(|&i| preprocess_budget(&frames[i], vd, vd.video_max_soft)).collect::<Result<_, _>>()?)
            }
            None => None,
        };
        let aud = match &item.audio {
            Some(b) => {
                let ad = self.audio_dims.clone().ok_or("this model has no audio tower")?;
                let wav = audio::decode_wav(b, ad.sample_rate)?;
                if wav.is_empty() { return Err("audio: no samples".into()); }
                let ft = audio::extract_features(&wav, &ad);
                if ft.frames < 8 { return Err("audio: clip is too short".into()); }
                let (i1, i2) = audio::downsample_masks(&ft.invalid);
                if i2.iter().all(|&x| x != 0) { return Err("audio: clip has no valid frames".into()); }
                Some((ft, i1, i2))
            }
            None => None,
        };
        let t_pre = t_start.elapsed();
        // tokens: the prompt with every placeholder expanded; soft-token rows are recorded for the scatter
        let pad = self.model.d.pad_id;
        let (boi, eoi, boa, eoa) = (self.token("boi_token_id", 255999), self.token("eoi_token_id", 258882), self.token("boa_token_id", 256000), self.token("eoa_token_index", 258883));
        let vpool = vd.as_ref().map(|v| v.pool).unwrap_or(3);
        let (mut image, mut video, mut aud) = (image, video, aud);
        let mut ids = vec![self.tk.bos];
        let mut scat: Vec<Scatter> = Vec::new();
        for id in self.tk.encode_plain(&prompt) {
            if id == img_tok { let pt = image.take().ok_or("an image placeholder without an image")?; push_group(&mut ids, &mut scat, boi, eoi, pad, pt.soft_tokens(vpool), Payload::Image(pt)); }
            else if id == vid_tok { for pt in video.take().ok_or("a video placeholder without a video")? { push_group(&mut ids, &mut scat, boi, eoi, pad, pt.soft_tokens(vpool), Payload::Image(pt)); } }
            else if id == aud_tok { let (ft, i1, i2) = aud.take().ok_or("an audio placeholder without audio")?; let n = i2.iter().filter(|&&x| x == 0).count(); push_group(&mut ids, &mut scat, boa, eoa, pad, n, Payload::Audio { ft, i1, i2 }); }
            else { ids.push(id); }
        }
        ids.push(self.tk.eos);
        let t = ids.len();
        if t > max_len { return Err(format!("input is {t} tokens, which exceeds the {max_len}-token limit for media inputs")); }
        self.ensure(t)?;
        let d = self.model.d.clone();
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), metal_rt::contents_ptr(&self.sc.ids) as *mut u32, t) };
        self.sc.set_segments(&[t]);
        if scat.iter().any(|s| matches!(s.payload, Payload::Image(_))) { self.ensure_vit()?; }
        if scat.iter().any(|s| matches!(s.payload, Payload::Audio { .. })) { self.ensure_audio()?; }
        let p = self.kernels.begin()?;
        self.kernels.embed_scaled(&p, t, d.hidden, &self.model.embed, self.model.embed_scale(), View::new(&self.sc.ids), View::new(&self.sc.x))?;
        p.finish()?;
        // one pass per medium: the towers' scratch (pixels, positions, features) is written by the CPU when a medium is encoded
        for s in &scat {
            let posb = self.dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(s.rows.as_ptr() as *const u8, s.rows.len() * 4) })?;
            let p = self.kernels.begin()?;
            match &s.payload {
                Payload::Image(pt) => {
                    let (vit, vsc) = self.vit.as_ref().unwrap();
                    let n = vit.encode(&mut self.kernels, &p, pt, vsc)?;
                    self.kernels.scatter_rows(&p, n, d.hidden, View::new(&vsc.soft), View::new(&posb), View::new(&self.sc.x))?;
                }
                Payload::Audio { ft, i1, i2 } => {
                    let (au, asc) = self.audio.as_ref().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(ft.mel.as_ptr() as *const u8, metal_rt::contents_ptr(&asc.mel), ft.mel.len() * 4);
                        std::ptr::copy_nonoverlapping(ft.invalid.as_ptr(), metal_rt::contents_ptr(&asc.invalid0), ft.invalid.len());
                        std::ptr::copy_nonoverlapping(i1.as_ptr(), metal_rt::contents_ptr(&asc.invalid1), i1.len());
                        std::ptr::copy_nonoverlapping(i2.as_ptr(), metal_rt::contents_ptr(&asc.invalid2), i2.len());
                    }
                    let n = au.encode(&mut self.kernels, &p, ft.frames, i2, asc, None)?;
                    self.kernels.scatter_rows(&p, n, d.hidden, View::new(&asc.soft), View::new(&posb), View::new(&self.sc.x))?;
                }
            }
            p.finish()?;
        }
        let t_towers = t_start.elapsed();
        let p = self.kernels.begin()?;
        self.model.per_layer_inputs(&mut self.kernels, &p, t, &self.sc)?;
        for li in 0..d.layers { self.model.layer(&mut self.kernels, &p, li, t, &self.sc)?; }
        self.model.finish(&mut self.kernels, &p, t, 1, &self.sc)?;
        p.finish()?;
        if trace { eprintln!("[eg2 trace] {t} tokens: preprocessing {:.1} ms, towers {:.1} ms, text tower {:.1} ms", t_pre.as_secs_f64() * 1e3, (t_towers - t_pre).as_secs_f64() * 1e3, (t_start.elapsed() - t_towers).as_secs_f64() * 1e3); }
        Ok((metal_rt::read_bytes(&self.sc.out, d.out_dim * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), t))
    }

    pub fn embed_image(&mut self, bytes: &[u8]) -> Result<(Vec<f32>, usize), String> { self.embed_item(&Item { image: Some(bytes.to_vec()), ..Default::default() }, MAX_TOKENS, true) }
    pub fn embed_audio(&mut self, wav: &[u8]) -> Result<(Vec<f32>, usize), String> { self.embed_item(&Item { audio: Some(wav.to_vec()), ..Default::default() }, MAX_TOKENS, true) }
    pub fn embed_video(&mut self, frames: &[Vec<u8>]) -> Result<(Vec<f32>, usize), String> { self.embed_item(&Item { video: Some(frames.to_vec()), ..Default::default() }, MAX_TOKENS, true) }
}

impl Embedder {
    /// Run every path once on synthetic inputs (a 96x96 BMP, a 1 s tone) so shaders are compiled and the towers loaded before the first request.
    pub fn warmup(&mut self) -> Result<(), String> {
        for _ in 0..6 { self.embed_text("warm-up")?; }
        for _ in 0..4 { self.embed_text(&"warm-up text of moderate length ".repeat(12))?; }   // the tensor-unit GEMM path (>= 32 rows)
        if self.vit_dims.is_some() {
            let (w, h) = (96usize, 96usize);
            let mut bmp = b"BM".to_vec();
            let row = (w * 3 + 3) & !3;
            bmp.extend(((54 + row * h) as u32).to_le_bytes()); bmp.extend([0u8; 4]); bmp.extend(54u32.to_le_bytes());
            bmp.extend(40u32.to_le_bytes()); bmp.extend((w as u32).to_le_bytes()); bmp.extend((h as u32).to_le_bytes()); bmp.extend(1u16.to_le_bytes()); bmp.extend(24u16.to_le_bytes());
            bmp.extend([0u8; 24]);
            for y in 0..h { for x in 0..row { bmp.push(if x < w * 3 { ((x * 5 + y * 3) & 255) as u8 } else { 0 }); } }
            self.embed_item(&Item { text: Some("warm-up".into()), image: Some(bmp), ..Default::default() }, MAX_TOKENS, true)?;
        }
        if let Some(ad) = &self.audio_dims {
            let n = ad.sample_rate;
            let pcm: Vec<u8> = (0..n).flat_map(|i| (((i as f32 * 0.05).sin() * 8000.0) as i16).to_le_bytes()).collect();
            let mut wav = b"RIFF".to_vec();
            wav.extend((36 + pcm.len() as u32).to_le_bytes()); wav.extend(b"WAVEfmt "); wav.extend(16u32.to_le_bytes()); wav.extend(1u16.to_le_bytes()); wav.extend(1u16.to_le_bytes());
            wav.extend((ad.sample_rate as u32).to_le_bytes()); wav.extend((ad.sample_rate as u32 * 2).to_le_bytes()); wav.extend(2u16.to_le_bytes()); wav.extend(16u16.to_le_bytes());
            wav.extend(b"data"); wav.extend((pcm.len() as u32).to_le_bytes()); wav.extend(pcm);
            self.embed_item(&Item { audio: Some(wav), ..Default::default() }, MAX_TOKENS, true)?;
        }
        Ok(())
    }
}

/// Append `open, n x pad, close` to `ids` and record that the n pad rows take the medium's soft tokens.
fn push_group(ids: &mut Vec<u32>, scat: &mut Vec<Scatter>, open: u32, close: u32, pad: u32, n: usize, payload: Payload) {
    ids.push(open);
    let first = ids.len() as u32;
    ids.extend(std::iter::repeat_n(pad, n));
    ids.push(close);
    scat.push(Scatter { rows: (first..first + n as u32).collect(), payload });
}
