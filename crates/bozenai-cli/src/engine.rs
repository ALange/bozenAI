//! Model discovery and generation for the user-facing commands.
use crate::arch::{inkling2, qwen35};
use crate::{arch, config, load_mtp, model, mtp, open_model, prefill_chunk, prefix,
            set_sampling, spec_generate, tokenizer, Sampler};
use metal_rt::Device;
use std::path::Path;

pub type Sampling = (f32, f32, u32, u32);

/// Owns a model's weight store for as long as the engine that borrows it as `&'static` lives. It must be the LAST field of the engine
/// (fields drop in declaration order): dropping it releases the residency sets, the no-copy weight buffers and the checkpoint mappings.
pub struct OwnedStore(*mut crate::Store);
impl OwnedStore {
    pub fn new(st: crate::Store) -> (&'static crate::Store, OwnedStore) {
        let p = Box::into_raw(Box::new(st));
        (unsafe { &*p }, OwnedStore(p))
    }
}
impl Drop for OwnedStore { fn drop(&mut self) { unsafe { drop(Box::from_raw(self.0)); } } }

pub struct GenReq<'a> {
    pub ids: &'a [u32],
    pub max_tokens: usize,
    pub ctx: usize,
    pub sampling: Option<Sampling>,
}

/// Prompt tokens the last `generate` call restored from the prefix cache (engines without one leave it at 0).
/// The server resets it before each request and reads it afterwards.
/// Prompt tokens served from the prefix cache by the request this thread last ran (thread-local: every loaded model has its own engine thread).
pub struct LastCached;
thread_local! { static LAST_CACHED_TL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
impl LastCached {
    pub fn store(&self, v: usize, _o: std::sync::atomic::Ordering) { LAST_CACHED_TL.with(|c| c.set(v)); }
    pub fn load(&self, _o: std::sync::atomic::Ordering) -> usize { LAST_CACHED_TL.with(|c| c.get()) }
}
pub static LAST_CACHED: LastCached = LastCached;

pub struct GenStats {
    pub n: usize,
    pub rounds: usize,
    pub prefill: f64,
    pub decode: f64,
}

impl GenStats {
    pub fn line(&self, prompt: usize) -> String {
        format!("[{prompt} prompt tokens, prefill {:.0} ms | {} tokens at {:.1} tok/s, {:.2} tok/round]",
                self.prefill * 1e3, self.n, self.n as f64 / self.decode.max(1e-9),
                self.n as f64 / self.rounds.max(1) as f64)
    }
}

/// Tokens one concurrency slot produced in a batched step; `done` = the sequence finished (EOS or max_tokens) and its slot is free.
pub struct SlotOut { pub slot: usize, pub toks: Vec<u32>, pub done: bool }

/// Progress of a chunked admission (`Engine::batch_admit_advance`): tokens other slots produced meanwhile, and the finished
/// admission once the whole prompt is prefilled: (slot, first token or None when the sequence ended at once).
pub struct AdmitProgress { pub outs: Vec<SlotOut>, pub done: Option<(usize, Option<u32>)> }

pub trait Engine {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String;
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String>;
    /// Turn the prompt-prefix cache on with a budget of `gb` GB (None: BOZEN_PREFIX_GB, else 24).
    fn enable_prefix(&self, _gb: Option<f64>) {}
    /// Switch to multi-sequence serving with `n` slots of `cap` tokens each (`serve --concurrency`), on the architecture's
    /// concurrency kernel set. Engines without one refuse.
    fn enable_concurrency(&mut self, _n: usize, _cap: usize) -> Result<(), String> { Err("--concurrency is not supported for this model architecture yet".into()) }
    /// Number of sequence slots (1 = no batching).
    fn batch_slots(&self) -> usize { 1 }
    fn batch_has_free(&self) -> bool { false }
    fn batch_active(&self) -> usize { 0 }
    /// Prefill a new sequence into a free slot; returns (slot, first token or None if it ended immediately, tokens other slots
    /// produced while the pipeline was drained).
    fn batch_admit(&mut self, _ids: &[u32], _max_tokens: usize, _sampling: Option<Sampling>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> { Err("no batching".into()) }
    /// True when `batch_admit_begin` / `batch_admit_advance` prefill a prompt in slices, so the server can decode the other
    /// sequences between slices instead of stalling them for the whole prefill.
    fn batch_chunked_admit(&self) -> bool { false }
    /// Start admitting a prompt (text, or with `images`: `ids` already holds each image's pad tokens): reserve a slot, restore
    /// the cached prefix, plan the prefill. Returns the tokens other slots produced while the pipeline drained. Only one
    /// admission at a time; `batch_has_free` is false while it runs.
    fn batch_admit_begin(&mut self, _ids: &[u32], _images: &[crate::vision::VImage], _max_tokens: usize, _sampling: Option<Sampling>)
        -> Result<Vec<SlotOut>, String> { Err("no chunked admission".into()) }
    /// Prefill up to `max_rows` more prompt rows (`usize::MAX`: everything left, one segment at a time as `batch_admit` does).
    fn batch_admit_advance(&mut self, _max_rows: usize) -> Result<AdmitProgress, String> { Err("no chunked admission".into()) }
    /// Advance all active sequences by one completed command buffer.
    fn batch_step(&mut self) -> Result<Vec<SlotOut>, String> { Err("no batching".into()) }
    /// `batch_admit` for a prompt with images (`ids` already holds each image's pad tokens, vision::expand_pads).
    fn batch_admit_vision(&mut self, _ids: &[u32], _images: &[crate::vision::VImage], _max_tokens: usize, _sampling: Option<Sampling>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> { Err("this model does not accept images with --concurrency".into()) }
    /// Image-pad token id when this model accepts images.
    fn image_token(&self) -> Option<u32> { None }
    /// Generation with images: `req.ids` already holds each image's pad tokens (vision::expand_pads), in image order.
    fn generate_vision(&mut self, _req: GenReq<'_>, _images: &[crate::vision::VImage], _emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        Err("this model does not accept images".into())
    }
    fn warmup(&mut self, tk: &tokenizer::Tokenizer, ctx: usize, thinking: bool,
              effort: tokenizer::Effort, long_prompt: bool) -> Result<(), String> {
        prefix::disable();
        let mut warm = |text: &str| -> Result<(), String> {
            let ids = tk.encode(&self.render(&[("user", text)], thinking, effort));
            let n = ids.len().min(ctx.saturating_sub(64));
            if n == 0 { return Err("context too small for warm-up".into()); }
            self.generate(GenReq { ids: &ids[..n], max_tokens: 8, ctx, sampling: None }, &mut |_| {})?;
            Ok(())
        };
        warm("hello")?;
        if long_prompt {
            let text: String = (0..900).map(|i| format!("line {i}: the quick brown fox jumps over the lazy dog. ")).collect();
            warm(&text)?;
        }
        Ok(())
    }
}

struct Qwen35 {
    model: qwen35::model::Model<'static>,
    kernels: kernels::qwen35::Kernels,
    scratch: qwen35::model::Scratch,
    /// the MTP head when the checkpoint ships one (speculative decoding); `None` = plain decode
    mtp: Option<qwen35::mtp::Mtp<'static>>,
    dev: Device,
    batch: Option<qwen35::batch::Q35Batch>,
    store: &'static crate::Store,
    image_token: Option<u32>,
    vit: Option<(qwen35::vit::Vit, kernels::qwen35::Kernels)>,
    merge: usize,
    feat_cache: Vec<(u64, (usize, usize, usize), metal_rt::Buffer)>,
    _own: OwnedStore,
}

impl Drop for Qwen35 { fn drop(&mut self) { qwen35::prefix::forget(); } }

impl Qwen35 {
    /// Image inputs of a prompt: features at the pad rows (tower loaded on first use, features cached by content),
    /// the M-RoPE table ([len][3] t/h/w positions, [len, delta]), the prefix-cache key (pads -> image pseudo-ids) and the
    /// encode time.
    #[allow(clippy::type_complexity)]
    fn vision_inputs(&mut self, ids: &[u32], images: &[crate::vision::VImage], pad: u32)
        -> Result<(std::rc::Rc<qwen35::model::VisEmbed>, (metal_rt::Buffer, metal_rt::Buffer), Vec<u32>, f64), String> {
        let t0 = std::time::Instant::now();
        if self.vit.is_none() {
            let vit = qwen35::vit::Vit::load(&self.store.ck, &self.dev)?;
            if vit.out_hidden != qwen35::H { return Err(format!("vision tower outputs {} features, the model expects {}", vit.out_hidden, qwen35::H)); }
            let mut kv = kernels::qwen35::Kernels::new_vision(self.dev.clone());
            kv.share_packed(&self.kernels);   // speculative verify keeps the packed int4 copies
            self.vit = Some((vit, kv));
        }
        let (vit, kv) = self.vit.as_mut().unwrap();
        let h = qwen35::H;
        let total: usize = images.iter().map(|i| i.n_tokens).sum();
        let feats = self.dev.alloc(total.max(1) * h * 2)?;
        let (mut row, mut hits) = (0usize, 0usize);
        for im in images {
            let out = match self.feat_cache.iter().position(|e| e.0 == im.hash && e.1 == im.grid) {
                Some(i) => { hits += 1; let e = self.feat_cache.remove(i); let b = e.2.clone(); self.feat_cache.push(e); b }
                None => {
                    let out = self.dev.alloc(im.n_tokens * h * 2)?;
                    vit.forward(&self.dev, im, self.merge, &out, None)?;
                    self.feat_cache.push((im.hash, im.grid, out.clone()));
                    let cap: usize = std::env::var("BOZEN_VISION_CACHE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
                    while self.feat_cache.len() > cap { self.feat_cache.remove(0); }
                    out
                }
            };
            unsafe { std::ptr::copy_nonoverlapping(metal_rt::contents_ptr(&out) as *const u8, (metal_rt::contents_ptr(&feats) as *mut u8).add(row * h * 2), im.n_tokens * h * 2) };
            row += im.n_tokens;
        }
        let abs: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == pad).map(|(i, _)| i).collect();
        if abs.len() != total { return Err(format!("prompt has {} image tokens, images produce {total}", abs.len())); }
        let posb = self.dev.buffer_from_bytes(&abs.iter().flat_map(|&a| (a as u32).to_le_bytes()).collect::<Vec<u8>>())?;
        let grids: Vec<(usize, usize, usize)> = images.iter().map(|i| i.grid).collect();
        let (pos3, delta) = crate::vision::rope_index(ids, pad, &grids, self.merge);
        let tab = self.dev.buffer_from_bytes(&pos3.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>())?;
        let meta = self.dev.buffer_from_bytes(&[(pos3.len() as i32).to_le_bytes(), delta.to_le_bytes()].concat())?;
        let t_vis = t0.elapsed().as_secs_f64();
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[vision: {} images ({hits} cached), {total} tokens encoded in {:.1} ms, rope delta {delta}]", images.len(), t_vis * 1e3); }
        // prefix-cache key: image pads -> pseudo-ids from the image hash and pad index
        let mut key = ids.to_vec();
        let (mut img, mut left) = (0usize, images.first().map(|i| i.n_tokens).unwrap_or(0));
        for (i, t) in ids.iter().enumerate() {
            if *t != pad { continue; }
            while left == 0 && img + 1 < images.len() { img += 1; left = images[img].n_tokens; }
            let hh = images[img].hash.wrapping_add((images[img].n_tokens - left) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            key[i] = 0x8000_0000 | ((hh >> 33) as u32);
            left -= 1;
        }
        Ok((std::rc::Rc::new(qwen35::model::VisEmbed { feats, pos: posb, abs }), (tab, meta), key, t_vis))
    }
}

impl Engine for Qwen35 {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        tokenizer::chat_prompt(msgs, thinking, effort)
    }
    fn enable_prefix(&self, gb: Option<f64>) {
        qwen35::prefix::enable(gb.or_else(|| std::env::var("BOZEN_PREFIX_GB").ok().and_then(|v| v.parse().ok())).unwrap_or(24.0));
    }
    fn warmup(&mut self, tk: &tokenizer::Tokenizer, ctx: usize, thinking: bool, effort: tokenizer::Effort, long_prompt: bool) -> Result<(), String> {
        qwen35::prefix::disable();
        let mut warm = |text: &str| -> Result<(), String> {
            let ids = tk.encode(&self.render(&[("user", text)], thinking, effort));
            let n = ids.len().min(ctx.saturating_sub(64));
            self.generate(GenReq { ids: &ids[..n], max_tokens: 8, ctx, sampling: None }, &mut |_| {})?;
            Ok(())
        };
        warm("hello")?;
        if long_prompt { let text: String = (0..900).map(|i| format!("line {i}: the quick brown fox jumps over the lazy dog. ")).collect(); warm(&text)?; }
        Ok(())
    }
    fn enable_concurrency(&mut self, n: usize, cap: usize) -> Result<(), String> {
        if self.mtp.is_none() { return Err("--concurrency needs the MTP head (speculative decoding)".into()); }
        if !(1..=qwen35::batch::MAX_B).contains(&n) { return Err(format!("--concurrency must be 1..={}", qwen35::batch::MAX_B)); }
        let mut b = qwen35::batch::Q35Batch::new(&self.dev, n, cap)?;
        b.kb.share_packed(&self.kernels);   // 4..8 verify rows use the packed int4 copies the single-user path built
        self.batch = Some(b);
        Ok(())
    }
    fn image_token(&self) -> Option<u32> { self.image_token }
    fn generate_vision(&mut self, req: GenReq<'_>, images: &[crate::vision::VImage], emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        let (emb, (tab, meta), key, t_vis) = self.vision_inputs(req.ids, images, pad)?;
        let (_, kv) = self.vit.as_mut().unwrap();
        qwen35::set_prefix_key(Some(key));
        kv.set_rope(Some((tab, meta)));
        qwen35::set_vision(Some(emb));
        let mut sampler = match req.sampling {
            None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
            Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: seed as u64 | 1 },
        };
        let r = arch::qwen35::generate(&self.model, kv, &self.dev, &self.scratch, req.ids, req.max_tokens, req.ctx, &mut sampler, self.mtp.as_ref(), emit);
        kv.set_rope(None);
        qwen35::set_vision(None);
        qwen35::set_prefix_key(None);
        let mut st = r?;
        st.prefill += t_vis;
        Ok(st)
    }
    fn batch_slots(&self) -> usize { self.batch.as_ref().map(|b| b.slots()).unwrap_or(1) }
    fn batch_has_free(&self) -> bool { self.batch.as_ref().is_some_and(|b| b.has_free()) }
    fn batch_active(&self) -> usize { self.batch.as_ref().map(|b| b.active()).unwrap_or(0) }
    fn batch_admit(&mut self, ids: &[u32], max_tokens: usize, sampling: Option<Sampling>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
        self.batch.as_mut().ok_or("concurrency not enabled")?.admit(&self.model, mtp, &self.scratch, ids, max_tokens, sampling)
    }
    fn batch_chunked_admit(&self) -> bool { true }
    fn batch_admit_begin(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>) -> Result<Vec<SlotOut>, String> {
        let vis = if images.is_empty() { None } else {
            let pad = self.image_token.ok_or("this model does not accept images")?;
            let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
            Some((emb, rope, key))
        };
        self.batch.as_mut().ok_or("concurrency not enabled")?.admit_begin(&self.scratch, ids, max_tokens, sampling, vis)?;
        Ok(vec![])
    }
    fn batch_admit_advance(&mut self, max_rows: usize) -> Result<AdmitProgress, String> {
        let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
        let b = self.batch.as_mut().ok_or("concurrency not enabled")?;
        let vk = if b.admit_is_vis() { self.vit.as_mut().map(|(_, kv)| kv) } else { None };
        b.admit_advance(&self.model, mtp, &self.scratch, vk, max_rows)
    }
    fn batch_step(&mut self) -> Result<Vec<SlotOut>, String> {
        let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
        self.batch.as_mut().ok_or("concurrency not enabled")?.step(&self.model, mtp)
    }
    fn batch_admit_vision(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if self.batch.is_none() { return Err("concurrency not enabled".into()); }
        let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
        let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
        let (_, kv) = self.vit.as_mut().unwrap();
        self.batch.as_mut().unwrap().admit_vis(&self.model, mtp, &self.scratch, ids, max_tokens, sampling, Some((kv, emb, rope, key)))
    }
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        // req.sampling is None for greedy (temperature 0); otherwise (temperature, top_p, top_k, seed)
        let mut sampler = match req.sampling {
            None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
            Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: seed as u64 | 1 },
        };
        arch::qwen35::generate(&self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids,
                               req.max_tokens, req.ctx, &mut sampler, self.mtp.as_ref(), emit)
    }
}

struct Flash {
    model: model::Model<'static>,
    mode: FlashMode,
    kernels: kernels::qwen4_exp::Kernels,
    scratch: model::Scratch,
    dev: Device,
    /// `--concurrency`: slots + the shared MTP prefill state
    batch: Option<(crate::arch::qwen4_exp::batch_host::BatchState, mtp::MtpState)>,
    store: &'static crate::Store,
    /// vision: image token id (config), the tower + the M-RoPE kernel set (loaded on the first image request)
    image_token: Option<u32>,
    vit: Option<(crate::arch::qwen4_exp::vit::Vit, kernels::qwen4_exp::Kernels)>,
    merge: usize,
    /// image features by content hash (LRU, newest last): (hash, grid, [tokens, H] bf16)
    feat_cache: Vec<(u64, (usize, usize, usize), metal_rt::Buffer)>,
    _own: OwnedStore,
}
enum FlashMode {
    Spec(mtp::Mtp<'static>),
    Plain(Sampler),
    /// no MTP head in the checkpoint (e.g. a GGUF exported with --no-mtp): plain decode with each request's sampling
    NoMtp,
}

impl Drop for Flash { fn drop(&mut self) { arch::qwen4_exp::decode::release_pooled_state(); crate::prefix::clear(); } }

impl Flash {
    /// Image inputs of a prompt: features at the pad rows (tower loaded on first use, features cached by content),
    /// the M-RoPE table ([len][3] t/h/w positions, [len, delta]), the prefix-cache key (pads -> image pseudo-ids) and the
    /// encode time.
    #[allow(clippy::type_complexity)]
    fn vision_inputs(&mut self, ids: &[u32], images: &[crate::vision::VImage], pad: u32)
        -> Result<(std::rc::Rc<model::VisEmbed>, (metal_rt::Buffer, metal_rt::Buffer), Vec<u32>, f64), String> {
        let t0 = std::time::Instant::now();
        if self.vit.is_none() {
            let vit = crate::arch::qwen4_exp::vit::Vit::load(&self.store.ck, &self.dev)?;
            if vit.out_hidden != crate::arch::qwen4_exp::hc::H { return Err(format!("vision tower outputs {} features, the model expects {}", vit.out_hidden, crate::arch::qwen4_exp::hc::H)); }
            self.vit = Some((vit, kernels::qwen4_exp::Kernels::new_vision(self.dev.clone())));
        }
        let (vit, kv) = self.vit.as_mut().unwrap();
        // image features, concatenated in prompt order
        let total: usize = images.iter().map(|i| i.n_tokens).sum();
        let feats = self.dev.alloc(total.max(1) * crate::arch::qwen4_exp::hc::H * 2)?;
        let mut row = 0;
        let mut hits = 0;
        for im in images {
            // features of an image seen recently are reused (keyed by its bytes' hash + grid)
            let out = match self.feat_cache.iter().position(|e| e.0 == im.hash && e.1 == im.grid) {
                Some(i) => { hits += 1; let e = self.feat_cache.remove(i); let b = e.2.clone(); self.feat_cache.push(e); b }
                None => {
                    let out = self.dev.alloc(im.n_tokens * crate::arch::qwen4_exp::hc::H * 2)?;
                    vit.forward(&self.dev, im, self.merge, &out, None)?;
                    self.feat_cache.push((im.hash, im.grid, out.clone()));
                    let cap: usize = std::env::var("BOZEN_VISION_CACHE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
                    while self.feat_cache.len() > cap { self.feat_cache.remove(0); }
                    out
                }
            };
            unsafe { std::ptr::copy_nonoverlapping(metal_rt::contents_ptr(&out) as *const u8, (metal_rt::contents_ptr(&feats) as *mut u8).add(row * crate::arch::qwen4_exp::hc::H * 2), im.n_tokens * crate::arch::qwen4_exp::hc::H * 2) };
            row += im.n_tokens;
        }
        let abs: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == pad).map(|(i, _)| i).collect();
        if abs.len() != total { return Err(format!("prompt has {} image tokens, images produce {total}", abs.len())); }
        let posb = self.dev.buffer_from_bytes(&abs.iter().flat_map(|&a| (a as u32).to_le_bytes()).collect::<Vec<u8>>())?;
        // M-RoPE positions of the prompt + decode delta
        let grids: Vec<(usize, usize, usize)> = images.iter().map(|i| i.grid).collect();
        let (pos3, delta) = crate::vision::rope_index(ids, pad, &grids, self.merge);
        let tab = self.dev.buffer_from_bytes(&pos3.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>())?;
        let meta = self.dev.buffer_from_bytes(&[(pos3.len() as i32).to_le_bytes(), delta.to_le_bytes()].concat())?;
        let t_vis = t0.elapsed().as_secs_f64();
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[vision: {} images ({hits} cached), {total} tokens encoded in {:.1} ms, rope delta {delta}]", images.len(), t_vis * 1e3); }
        // prefix-cache key: each image's pad tokens become pseudo-ids derived from the image hash and the pad index
        let mut key = ids.to_vec();
        let (mut img, mut left) = (0usize, images.first().map(|i| i.n_tokens).unwrap_or(0));
        for (i, t) in ids.iter().enumerate() {
            if *t != pad { continue; }
            while left == 0 && img + 1 < images.len() { img += 1; left = images[img].n_tokens; }
            let h = images[img].hash.wrapping_add((images[img].n_tokens - left) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            key[i] = 0x8000_0000 | ((h >> 33) as u32);
            left -= 1;
        }
        Ok((std::rc::Rc::new(model::VisEmbed { feats, pos: posb, abs }), (tab, meta), key, t_vis))
    }
}

impl Engine for Flash {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        tokenizer::chat_prompt(msgs, thinking, effort)
    }
    fn enable_prefix(&self, gb: Option<f64>) {
        prefix::enable(gb.or_else(|| std::env::var("BOZEN_PREFIX_GB").ok().and_then(|v| v.parse().ok())).unwrap_or(24.0));
    }
    fn enable_concurrency(&mut self, n: usize, cap: usize) -> Result<(), String> {
        let FlashMode::Spec(mtp) = &self.mode else { return Err("--concurrency needs the MTP head (speculative decoding)".into()) };
        if mtp.draft.is_none() { return Err("--concurrency needs the MTP draft head (BOZEN_DRAFT_VOCAB != 0)".into()); }
        if !(1..=crate::arch::qwen4_exp::batch::MAX_B).contains(&n) { return Err(format!("--concurrency must be 1..={}", crate::arch::qwen4_exp::batch::MAX_B)); }
        let bs = crate::arch::qwen4_exp::batch_host::BatchState::new(&self.dev, &self.model, mtp, n, cap)?;
        let ms = crate::arch::qwen4_exp::batch_host::prefill_mtp_state(&self.dev, cap, self.scratch.max_t)?;
        self.batch = Some((bs, ms));
        Ok(())
    }
    fn batch_slots(&self) -> usize { self.batch.as_ref().map(|b| b.0.slots()).unwrap_or(1) }
    fn batch_has_free(&self) -> bool { self.batch.as_ref().is_some_and(|b| b.0.has_free()) }
    fn batch_active(&self) -> usize { self.batch.as_ref().map(|b| b.0.active()).unwrap_or(0) }
    fn batch_admit(&mut self, ids: &[u32], max_tokens: usize, sampling: Option<Sampling>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let FlashMode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.admit(&self.model, mtp, &self.scratch, ms, ids, max_tokens, sampling)
    }
    fn batch_admit_vision(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if self.batch.is_none() { return Err("concurrency not enabled".into()); }
        let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
        let FlashMode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (_, kv) = self.vit.as_mut().unwrap();
        let (bs, ms) = self.batch.as_mut().unwrap();
        bs.admit_vis(&self.model, mtp, &self.scratch, ms, ids, max_tokens, sampling, Some((kv, emb, rope, key)))
    }
    fn batch_chunked_admit(&self) -> bool { true }
    fn batch_admit_begin(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>) -> Result<Vec<SlotOut>, String> {
        let vis = if images.is_empty() { None } else {
            let pad = self.image_token.ok_or("this model does not accept images")?;
            let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
            Some((emb, rope, key))
        };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.admit_begin(&self.model, &self.scratch, ms, ids, max_tokens, sampling, vis)
    }
    fn batch_admit_advance(&mut self, max_rows: usize) -> Result<AdmitProgress, String> {
        let FlashMode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        let vk = if bs.admit_is_vis() { self.vit.as_mut().map(|(_, kv)| kv) } else { None };
        bs.admit_advance(&self.model, mtp, &self.scratch, ms, vk, max_rows)
    }
    fn batch_step(&mut self) -> Result<Vec<SlotOut>, String> {
        let FlashMode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, _) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.step(&self.model, mtp)
    }
    fn image_token(&self) -> Option<u32> { self.image_token }
    fn generate_vision(&mut self, req: GenReq<'_>, images: &[crate::vision::VImage], emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if !matches!(self.mode, FlashMode::Spec(_)) { return Err("vision requests need the MTP head (speculative decoding)".into()); }
        let (emb, (tab, meta), key, t_vis) = self.vision_inputs(req.ids, images, pad)?;
        let FlashMode::Spec(mtp) = &self.mode else { unreachable!() };
        let (_, kv) = self.vit.as_mut().unwrap();
        crate::arch::qwen4_exp::decode::set_prefix_key(Some(key));
        kv.set_rope(Some((tab, meta)));
        crate::arch::qwen4_exp::decode::set_vision(Some(emb));
        set_sampling(req.sampling);
        let r = spec_generate(&self.model, mtp, kv, &self.dev, req.ids, req.max_tokens, req.ctx, &self.scratch, None, emit);
        kv.set_rope(None);
        crate::arch::qwen4_exp::decode::set_vision(None);
        crate::arch::qwen4_exp::decode::set_prefix_key(None);
        let (n, rounds, prefill, decode) = r?;
        Ok(GenStats { n, rounds, prefill: prefill + t_vis, decode })
    }
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let mtp = match &mut self.mode {
            FlashMode::Spec(mtp) => mtp,
            FlashMode::Plain(sampler) => return crate::arch::qwen4_exp::plain::generate(
                &self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids, req.max_tokens,
                req.ctx, sampler, emit),
            FlashMode::NoMtp => {
                // greedy when the request has no sampling settings (spec_sampling's convention)
                let mut sampler = match req.sampling {
                    Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 },
                    None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
                };
                return crate::arch::qwen4_exp::plain::generate(
                    &self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids, req.max_tokens,
                    req.ctx, &mut sampler, emit);
            }
        };
        set_sampling(req.sampling);
        let (n, rounds, prefill, decode) = spec_generate(&self.model, mtp, &mut self.kernels,
            &self.dev, req.ids, req.max_tokens, req.ctx, &self.scratch, None, emit)?;
        Ok(GenStats { n, rounds, prefill, decode })
    }
}

/// Qwen4-35B-A3B (`qwen4_moe`): the Flash Next layer design at its own dimensions, with its own kernel set.
struct Flash4 {
    model: arch::qwen4_moe::model::Model<'static>,
    mode: Flash4Mode,
    kernels: kernels::qwen4_moe::Kernels,
    scratch: arch::qwen4_moe::model::Scratch,
    dev: Device,
    /// `--concurrency`: slots + the shared MTP prefill state
    batch: Option<(crate::arch::qwen4_moe::batch_host::BatchState, arch::qwen4_moe::mtp::MtpState)>,
    store: &'static crate::Store,
    /// vision: image token id (config), the tower + the M-RoPE kernel set (loaded on the first image request)
    image_token: Option<u32>,
    vit: Option<(crate::arch::qwen4_moe::vit::Vit, kernels::qwen4_moe::Kernels)>,
    merge: usize,
    /// image features by content hash (LRU, newest last): (hash, grid, [tokens, H] bf16)
    feat_cache: Vec<(u64, (usize, usize, usize), metal_rt::Buffer)>,
    _own: OwnedStore,
}
enum Flash4Mode {
    Spec(arch::qwen4_moe::mtp::Mtp<'static>),
    Plain(Sampler),
    /// no MTP head in the checkpoint (e.g. a GGUF exported with --no-mtp): plain decode with each request's sampling
    NoMtp,
}

impl Drop for Flash4 { fn drop(&mut self) { arch::qwen4_moe::decode::release_pooled_state(); arch::qwen4_moe::prefix::clear(); } }

impl Flash4 {
    /// Image inputs of a prompt: features at the pad rows (tower loaded on first use, features cached by content),
    /// the M-RoPE table ([len][3] t/h/w positions, [len, delta]), the prefix-cache key (pads -> image pseudo-ids) and the
    /// encode time.
    #[allow(clippy::type_complexity)]
    fn vision_inputs(&mut self, ids: &[u32], images: &[crate::vision::VImage], pad: u32)
        -> Result<(std::rc::Rc<arch::qwen4_moe::model::VisEmbed>, (metal_rt::Buffer, metal_rt::Buffer), Vec<u32>, f64), String> {
        let t0 = std::time::Instant::now();
        if self.vit.is_none() {
            let vit = crate::arch::qwen4_moe::vit::Vit::load(&self.store.ck, &self.dev)?;
            if vit.out_hidden != crate::arch::qwen4_moe::hc::H { return Err(format!("vision tower outputs {} features, the model expects {}", vit.out_hidden, crate::arch::qwen4_moe::hc::H)); }
            self.vit = Some((vit, kernels::qwen4_moe::Kernels::new_vision(self.dev.clone())));
        }
        let (vit, kv) = self.vit.as_mut().unwrap();
        // image features, concatenated in prompt order
        let total: usize = images.iter().map(|i| i.n_tokens).sum();
        let feats = self.dev.alloc(total.max(1) * crate::arch::qwen4_moe::hc::H * 2)?;
        let mut row = 0;
        let mut hits = 0;
        for im in images {
            // features of an image seen recently are reused (keyed by its bytes' hash + grid)
            let out = match self.feat_cache.iter().position(|e| e.0 == im.hash && e.1 == im.grid) {
                Some(i) => { hits += 1; let e = self.feat_cache.remove(i); let b = e.2.clone(); self.feat_cache.push(e); b }
                None => {
                    let out = self.dev.alloc(im.n_tokens * crate::arch::qwen4_moe::hc::H * 2)?;
                    vit.forward(&self.dev, im, self.merge, &out, None)?;
                    self.feat_cache.push((im.hash, im.grid, out.clone()));
                    let cap: usize = std::env::var("BOZEN_VISION_CACHE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
                    while self.feat_cache.len() > cap { self.feat_cache.remove(0); }
                    out
                }
            };
            unsafe { std::ptr::copy_nonoverlapping(metal_rt::contents_ptr(&out) as *const u8, (metal_rt::contents_ptr(&feats) as *mut u8).add(row * crate::arch::qwen4_moe::hc::H * 2), im.n_tokens * crate::arch::qwen4_moe::hc::H * 2) };
            row += im.n_tokens;
        }
        let abs: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == pad).map(|(i, _)| i).collect();
        if abs.len() != total { return Err(format!("prompt has {} image tokens, images produce {total}", abs.len())); }
        let posb = self.dev.buffer_from_bytes(&abs.iter().flat_map(|&a| (a as u32).to_le_bytes()).collect::<Vec<u8>>())?;
        // M-RoPE positions of the prompt + decode delta
        let grids: Vec<(usize, usize, usize)> = images.iter().map(|i| i.grid).collect();
        let (pos3, delta) = crate::vision::rope_index(ids, pad, &grids, self.merge);
        let tab = self.dev.buffer_from_bytes(&pos3.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect::<Vec<u8>>())?;
        let meta = self.dev.buffer_from_bytes(&[(pos3.len() as i32).to_le_bytes(), delta.to_le_bytes()].concat())?;
        let t_vis = t0.elapsed().as_secs_f64();
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[vision: {} images ({hits} cached), {total} tokens encoded in {:.1} ms, rope delta {delta}]", images.len(), t_vis * 1e3); }
        // prefix-cache key: each image's pad tokens become pseudo-ids derived from the image hash and the pad index
        let mut key = ids.to_vec();
        let (mut img, mut left) = (0usize, images.first().map(|i| i.n_tokens).unwrap_or(0));
        for (i, t) in ids.iter().enumerate() {
            if *t != pad { continue; }
            while left == 0 && img + 1 < images.len() { img += 1; left = images[img].n_tokens; }
            let h = images[img].hash.wrapping_add((images[img].n_tokens - left) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            key[i] = 0x8000_0000 | ((h >> 33) as u32);
            left -= 1;
        }
        Ok((std::rc::Rc::new(arch::qwen4_moe::model::VisEmbed { feats, pos: posb, abs }), (tab, meta), key, t_vis))
    }
}

impl Engine for Flash4 {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        arch::qwen4::prompt::chat_prompt(msgs, thinking, effort)
    }
    fn enable_prefix(&self, gb: Option<f64>) {
        arch::qwen4_moe::prefix::enable(gb.or_else(|| std::env::var("BOZEN_PREFIX_GB").ok().and_then(|v| v.parse().ok())).unwrap_or(24.0));
    }
    fn enable_concurrency(&mut self, n: usize, cap: usize) -> Result<(), String> {
        let Flash4Mode::Spec(mtp) = &self.mode else { return Err("--concurrency needs the MTP head (speculative decoding)".into()) };
        if mtp.draft.is_none() { return Err("--concurrency needs the MTP draft head (BOZEN_DRAFT_VOCAB != 0)".into()); }
        if !(1..=crate::arch::qwen4_moe::batch::MAX_B).contains(&n) { return Err(format!("--concurrency must be 1..={}", crate::arch::qwen4_moe::batch::MAX_B)); }
        let bs = crate::arch::qwen4_moe::batch_host::BatchState::new(&self.dev, &self.model, mtp, n, cap)?;
        let ms = crate::arch::qwen4_moe::batch_host::prefill_mtp_state(&self.dev, cap, self.scratch.max_t)?;
        self.batch = Some((bs, ms));
        Ok(())
    }
    fn batch_slots(&self) -> usize { self.batch.as_ref().map(|b| b.0.slots()).unwrap_or(1) }
    fn batch_has_free(&self) -> bool { self.batch.as_ref().is_some_and(|b| b.0.has_free()) }
    fn batch_active(&self) -> usize { self.batch.as_ref().map(|b| b.0.active()).unwrap_or(0) }
    fn batch_admit(&mut self, ids: &[u32], max_tokens: usize, sampling: Option<Sampling>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let Flash4Mode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.admit(&self.model, mtp, &self.scratch, ms, ids, max_tokens, sampling)
    }
    fn batch_admit_vision(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if self.batch.is_none() { return Err("concurrency not enabled".into()); }
        let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
        let Flash4Mode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (_, kv) = self.vit.as_mut().unwrap();
        let (bs, ms) = self.batch.as_mut().unwrap();
        bs.admit_vis(&self.model, mtp, &self.scratch, ms, ids, max_tokens, sampling, Some((kv, emb, rope, key)))
    }
    fn batch_chunked_admit(&self) -> bool { true }
    fn batch_admit_begin(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>) -> Result<Vec<SlotOut>, String> {
        let vis = if images.is_empty() { None } else {
            let pad = self.image_token.ok_or("this model does not accept images")?;
            let (emb, rope, key, _) = self.vision_inputs(ids, images, pad)?;
            Some((emb, rope, key))
        };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.admit_begin(&self.model, &self.scratch, ms, ids, max_tokens, sampling, vis)
    }
    fn batch_admit_advance(&mut self, max_rows: usize) -> Result<AdmitProgress, String> {
        let Flash4Mode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, ms) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        let vk = if bs.admit_is_vis() { self.vit.as_mut().map(|(_, kv)| kv) } else { None };
        bs.admit_advance(&self.model, mtp, &self.scratch, ms, vk, max_rows)
    }
    fn batch_step(&mut self) -> Result<Vec<SlotOut>, String> {
        let Flash4Mode::Spec(mtp) = &self.mode else { return Err("no MTP head".into()) };
        let (bs, _) = self.batch.as_mut().ok_or("concurrency not enabled")?;
        bs.step(&self.model, mtp)
    }
    fn image_token(&self) -> Option<u32> { self.image_token }
    fn generate_vision(&mut self, req: GenReq<'_>, images: &[crate::vision::VImage], emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if !matches!(self.mode, Flash4Mode::Spec(_)) { return Err("vision requests need the MTP head (speculative decoding)".into()); }
        let (emb, (tab, meta), key, t_vis) = self.vision_inputs(req.ids, images, pad)?;
        let Flash4Mode::Spec(mtp) = &self.mode else { unreachable!() };
        let (_, kv) = self.vit.as_mut().unwrap();
        crate::arch::qwen4_moe::decode::set_prefix_key(Some(key));
        kv.set_rope(Some((tab, meta)));
        crate::arch::qwen4_moe::decode::set_vision(Some(emb));
        arch::qwen4_moe::decode::set_sampling(req.sampling);
        let r = arch::qwen4_moe::decode::spec_generate(&self.model, mtp, kv, &self.dev, req.ids, req.max_tokens, req.ctx, &self.scratch, None, emit);
        kv.set_rope(None);
        crate::arch::qwen4_moe::decode::set_vision(None);
        crate::arch::qwen4_moe::decode::set_prefix_key(None);
        let (n, rounds, prefill, decode) = r?;
        Ok(GenStats { n, rounds, prefill: prefill + t_vis, decode })
    }
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let mtp = match &mut self.mode {
            Flash4Mode::Spec(mtp) => mtp,
            Flash4Mode::Plain(sampler) => return crate::arch::qwen4_moe::plain::generate(
                &self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids, req.max_tokens,
                req.ctx, sampler, emit),
            Flash4Mode::NoMtp => {
                // greedy when the request has no sampling settings (spec_sampling's convention)
                let mut sampler = match req.sampling {
                    Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 },
                    None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
                };
                return crate::arch::qwen4_moe::plain::generate(
                    &self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids, req.max_tokens,
                    req.ctx, &mut sampler, emit);
            }
        };
        arch::qwen4_moe::decode::set_sampling(req.sampling);
        let (n, rounds, prefill, decode) = arch::qwen4_moe::decode::spec_generate(&self.model, mtp, &mut self.kernels,
            &self.dev, req.ids, req.max_tokens, req.ctx, &self.scratch, None, emit)?;
        Ok(GenStats { n, rounds, prefill, decode })
    }
}

/// Qwen4 (dense): plain decode with each request's sampling (no MTP head, batching or vision yet).
struct Qwen4 {
    model: arch::qwen4::model::Model<'static>,
    kernels: kernels::qwen4::Kernels,
    scratch: arch::qwen4::model::Scratch,
    dev: Device,
    _own: OwnedStore,
}
impl Engine for Qwen4 {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String { arch::qwen4::prompt::chat_prompt(msgs, thinking, effort) }
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        // greedy when the request has no sampling settings (spec_sampling's convention)
        let mut sampler = match req.sampling {
            Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 },
            None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
        };
        arch::qwen4::plain::generate(&self.model, &mut self.kernels, &self.dev, &self.scratch, req.ids, req.max_tokens, req.ctx, &mut sampler, emit)
    }
}

struct Inkling {
    model: inkling2::Model<'static>,
    kernels: kernels::inkling2::Kernels,
    scratch: inkling2::Scratch,
    state: inkling2::State,
    dev: Device,
    /// DSpark drafter (`mtp.safetensors`; greedy requests speculate, BOZEN_NO_SPEC=1 disables)
    ds: Option<inkling2::dspark::DSpark<'static>>,
    store: &'static crate::Store,
    /// image placeholder id (checkpoints with a vision tower), the tower (loaded on the first image), feature cache
    image_token: Option<u32>,
    vit: Option<inkling2::vit::Vit>,
    feat_cache: Vec<(u64, metal_rt::Buffer, usize)>,
    /// prompt-prefix cache requested (chat / serve, after the warm-up): enabled at the next generation
    prefix_on: std::cell::Cell<bool>,
    /// `serve --concurrency`: sequence slots on the batch kernel set
    batch: Option<inkling2::batch::InkBatch>,
    _own: OwnedStore,
}

impl Inkling {
    /// Image features of a prompt (tower loaded on first use, features cached by content) in prompt order, the image
    /// placeholder positions, the prefix-cache key (placeholders keyed by image content), the cache boundary after the
    /// last image message, and the encode time.
    fn vision_inputs(&mut self, ids: &[u32], images: &[crate::vision::VImage], pad: u32)
        -> Result<(metal_rt::Buffer, Vec<u32>, Vec<u32>, Option<usize>, f64), String> {
        let t0 = std::time::Instant::now();
        if self.vit.is_none() {
            let vit = inkling2::vit::Vit::load(&self.store.ck, &self.dev)?;
            if vit.out_hidden != inkling2::H { return Err(format!("vision tower outputs {} features, the model expects {}", vit.out_hidden, inkling2::H)); }
            self.vit = Some(vit);
        }
        let total: usize = images.iter().map(|i| i.n_tokens).sum();
        let positions: Vec<u32> = ids.iter().enumerate().filter(|(_, t)| **t == pad).map(|(i, _)| i as u32).collect();
        if positions.len() != total { return Err(format!("{} image placeholders for {total} image tokens", positions.len())); }
        let row = inkling2::H * 2;
        let feat = self.dev.alloc((total * row).max(16))?;
        let mut off = 0usize;
        for im in images {
            let n = im.n_tokens * row;
            let cached = self.feat_cache.iter().position(|(h, _, len)| *h == im.hash && *len == n);
            let src = match cached {
                Some(i) => { let e = self.feat_cache.remove(i); self.feat_cache.push(e); self.feat_cache.last().unwrap().1.clone() }
                None => {
                    let b = self.dev.alloc(n)?;
                    self.vit.as_mut().unwrap().forward(&self.dev, im, &b, None)?;
                    self.feat_cache.push((im.hash, b.clone(), n));
                    if self.feat_cache.len() > 8 { self.feat_cache.remove(0); }
                    b
                }
            };
            unsafe { std::ptr::copy_nonoverlapping(metal_rt::contents_ptr(&src), metal_rt::contents_ptr(&feat).add(off), n) };
            off += n;
        }
        let enc = t0.elapsed().as_secs_f64();
        // prefix-cache key: image placeholders keyed by image content; boundary after the last image message
        let mut key = ids.to_vec();
        let mut at = 0usize;
        for im in images { for _ in 0..im.n_tokens { key[positions[at] as usize] = 0x8000_0000 | ((im.hash as u32) & 0x7fff_ffff); at += 1; } }
        let last = *positions.last().unwrap_or(&0) as usize;
        let boundary = (last + 2 < ids.len()).then_some(last + 2);
        Ok((feat, positions, key, boundary, enc))
    }
}

impl Engine for Inkling {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        inkling2::chat_prompt(msgs, thinking, effort)
    }
    fn image_token(&self) -> Option<u32> { self.image_token }
    fn enable_prefix(&self, _gb: Option<f64>) { self.prefix_on.set(true); }
    fn enable_concurrency(&mut self, n: usize, cap: usize) -> Result<(), String> {
        let ds = self.ds.as_ref().ok_or("--concurrency needs the DSpark drafter (mtp.safetensors)")?;
        let mut b = inkling2::batch::InkBatch::new(&self.dev, ds, n, cap + 8)?;
        if self.prefix_on.get() { b.prefix.enable(); }
        // the single-user KV is not used while batching (admission prefills straight into the slots)
        self.state = inkling2::State::new(&self.dev, 16)?;
        self.batch = Some(b);
        Ok(())
    }
    fn batch_slots(&self) -> usize { self.batch.as_ref().map_or(1, |b| b.slots()) }
    fn batch_has_free(&self) -> bool { self.batch.as_ref().is_some_and(|b| b.has_free()) }
    fn batch_active(&self) -> usize { self.batch.as_ref().map_or(0, |b| b.active()) }
    fn batch_admit(&mut self, ids: &[u32], max_tokens: usize, sampling: Option<Sampling>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.batch.as_mut().ok_or("concurrency not enabled")?.admit(&self.model, &self.scratch, ids, max_tokens, sampling)
    }
    fn batch_chunked_admit(&self) -> bool { true }
    fn batch_admit_begin(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>) -> Result<Vec<SlotOut>, String> {
        let vis = if images.is_empty() { None } else {
            let pad = self.image_token.ok_or("this model does not accept images")?;
            if self.batch.is_none() { return Err("concurrency not enabled".into()); }
            let (feat, positions, key, boundary, _) = self.vision_inputs(ids, images, pad)?;
            Some((feat, positions, key, boundary))
        };
        self.batch.as_mut().ok_or("concurrency not enabled")?.admit_begin(ids, max_tokens, sampling, vis)?;
        Ok(vec![])
    }
    fn batch_admit_advance(&mut self, max_rows: usize) -> Result<AdmitProgress, String> {
        self.batch.as_mut().ok_or("concurrency not enabled")?.admit_advance(&self.model, &self.scratch, max_rows)
    }
    fn batch_step(&mut self) -> Result<Vec<SlotOut>, String> {
        self.batch.as_mut().ok_or("concurrency not enabled")?.step(&self.model)
    }
    fn batch_admit_vision(&mut self, ids: &[u32], images: &[crate::vision::VImage], max_tokens: usize, sampling: Option<Sampling>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        if self.batch.is_none() { return Err("concurrency not enabled".into()); }
        let (feat, positions, key, boundary, _) = self.vision_inputs(ids, images, pad)?;
        self.batch.as_mut().unwrap().admit_vis(&self.model, &self.scratch, ids, max_tokens, sampling, Some((feat, positions, key, boundary)))
    }
    /// Encode the images (feature cache by content hash), then generate with their rows placed at the prompt's image
    /// placeholders (after the embedding norm, per prefill chunk).
    fn generate_vision(&mut self, req: GenReq<'_>, images: &[crate::vision::VImage], emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        let pad = self.image_token.ok_or("this model does not accept images")?;
        let (feat, positions, key, boundary, enc) = self.vision_inputs(req.ids, images, pad)?;
        self.state.key = Some(key);
        self.state.boundary = boundary;
        self.state.vis = Some((feat, positions));
        let r = self.generate(req, emit);
        self.state.vis = None; self.state.key = None; self.state.boundary = None;
        let mut st = r?;
        st.prefill += enc;
        Ok(st)
    }
    /// A short warm-up (pipelines for 1-row decode and full 16-row prefill chunks); the long-prompt pass of the default
    /// warm-up only exercises paths this architecture does not have.
    fn warmup(&mut self, tk: &tokenizer::Tokenizer, ctx: usize, thinking: bool, effort: tokenizer::Effort, _long_prompt: bool) -> Result<(), String> {
        let text: String = (0..12).map(|i| format!("warm-up line {i}. ")).collect();
        let ids = tk.encode(&self.render(&[("user", &text)], thinking, effort));
        let n = ids.len().min(ctx.saturating_sub(64));
        self.generate(GenReq { ids: &ids[..n], max_tokens: 4, ctx, sampling: None }, &mut |_| {})?;
        Ok(())
    }
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
        if self.prefix_on.get() && !self.state.prefix.enabled { self.state.prefix.enable(); }
        let mut sampler = match req.sampling {
            Some((temp, top_p, top_k, seed)) => Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 },
            None => Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rng: 1 },
        };
        if let Some(ds) = self.ds.as_mut() {
            return inkling2::generate_spec(&self.model, ds, &mut self.kernels, &self.scratch, &mut self.state, req.ids, req.max_tokens, &mut sampler, emit);
        }
        inkling2::generate(&self.model, &mut self.kernels, &self.scratch, &mut self.state, req.ids, req.max_tokens, &mut sampler, emit)
    }
}

pub fn load(path: &Path, dev: &Device, ctx: usize) -> Result<Box<dyn Engine>, String> {
    load_for_generate(path, dev, ctx, None)
}

pub fn load_for_generate(path: &Path, dev: &Device, ctx: usize, plain: Option<Sampler>) -> Result<Box<dyn Engine>, String> {
    crate::ensure_calibration(path)?;
    match config::arch(path) {
        Some((config::Arch::Qwen, _)) => {
            let (store, own) = OwnedStore::new(open_model(path, dev)?);
            let model = model::Model::load(store)?;
            let mode = match plain {
                Some(sampler) => FlashMode::Plain(sampler),
                None => match load_mtp(store, dev, path) {
                    Ok(m) => FlashMode::Spec(m),
                    Err(e) if store.ck.tensors.keys().all(|k| !k.starts_with("mtp.")) => {
                        eprintln!("[no MTP head in this checkpoint ({e}); plain decode without speculation]");
                        FlashMode::NoMtp
                    }
                    Err(e) => return Err(e),
                },
            };
            let mut scratch = model::Scratch::new(dev, prefill_chunk())?;
            scratch.ensure_prefill(dev, ctx)?;
            Ok(Box::new(Flash { model, mode, kernels: kernels::qwen4_exp::Kernels::new(dev.clone()), scratch, dev: dev.clone(), batch: None, store,
                                image_token: config::vision(path), vit: None, merge: crate::vision::VisionCfg::load(path).merge, feat_cache: Vec::new(), _own: own }))
        }
        Some((config::Arch::Qwen4Moe, _)) => {
            let (store, own) = OwnedStore::new(open_model(path, dev)?);
            let model = arch::qwen4_moe::model::Model::load(store)?;
            let mode = match plain {
                Some(sampler) => Flash4Mode::Plain(sampler),
                None => match arch::qwen4_moe::mtp::load_with_draft(store, dev, path) {
                    Ok(m) => Flash4Mode::Spec(m),
                    Err(e) if store.ck.tensors.keys().all(|k| !k.starts_with("mtp.")) => {
                        eprintln!("[no MTP head in this checkpoint ({e}); plain decode without speculation]");
                        Flash4Mode::NoMtp
                    }
                    Err(e) => return Err(e),
                },
            };
            let mut scratch = arch::qwen4_moe::model::Scratch::new(dev, arch::qwen4_moe::model::prefill_chunk())?;
            scratch.ensure_prefill(dev, ctx)?;
            Ok(Box::new(Flash4 { model, mode, kernels: kernels::qwen4_moe::Kernels::new(dev.clone()), scratch, dev: dev.clone(), batch: None, store,
                                 image_token: config::vision(path), vit: None, merge: crate::vision::VisionCfg::load(path).merge, feat_cache: Vec::new(), _own: own }))
        }
        Some((config::Arch::Qwen4, _)) => {
            let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(path.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let dims = arch::qwen4::dims::Dims::from_config(&cfg)?;
            let (store, own) = OwnedStore::new(open_model(path, dev)?);
            let model = arch::qwen4::model::Model::load(store, dims)?;
            let mut scratch = arch::qwen4::model::Scratch::new(dev, prefill_chunk().min(ctx.max(1)))?;
            scratch.ensure_prefill(dev, ctx)?;
            Ok(Box::new(Qwen4 { model, kernels: arch::qwen4::dims::new_kernels(dev.clone()), scratch, dev: dev.clone(), _own: own }))
        }
        Some((config::Arch::Qwen35, _)) => {
            let (store, own) = OwnedStore::new(open_model(path, dev)?);
            let model = arch::qwen35::model::Model::load(store)?;
            let chunk = prefill_chunk().min(ctx.max(1));
            let scratch = arch::qwen35::model::Scratch::new(dev, chunk)?;
            let mtp = if std::env::var("BOZEN_NO_SPEC").is_ok() { None } else {
                match arch::qwen35::mtp::Mtp::load(store) {
                    Ok(mut m) => {
                        // 4-bit draft head (drafts only; verification stays exact). BOZEN_MTP_BF16=1 keeps the bf16 head.
                        if std::env::var("BOZEN_MTP_BF16").is_err() { m.quantize4(dev)?; }
                        // reduced-vocabulary draft head (BOZEN_DRAFT_VOCAB rows; 0 = full lm_head)
                        let vd: usize = std::env::var("BOZEN_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
                        if vd > 0 && vd < arch::qwen35::VOCAB {
                            let rank = crate::draft_ranking(path)?;
                            m.build_draft_vocab(dev, &model.lm_head, &rank, vd)?;
                        }
                        Some(m)
                    }
                    Err(e) => { eprintln!("[no MTP head: {e}; plain decode]"); None }
                }
            };
            let mut kernels = kernels::qwen35::Kernels::new(dev.clone());
            if let Some(m) = &mtp {   // verify-row copies (speculation only): the target model and the 4-bit MTP head
                if let Some(r) = model.pack_verify(&mut kernels, dev)? { store.res.borrow_mut().push(r); }
                if std::env::var("Q35_NO_QVNAX").is_err() {
                    let bufs = kernels.pack_verify(&m.verify_weights())?;
                    if std::env::var("BOZEN_NO_RESIDENT").is_err() && !bufs.is_empty() { store.res.borrow_mut().push(dev.make_resident(&bufs)?); }
                }
            }
            Ok(Box::new(Qwen35 { model, kernels, scratch, mtp, dev: dev.clone(), batch: None, store, image_token: config::vision(path), vit: None,
                                 merge: crate::vision::VisionCfg::load(path).merge, feat_cache: Vec::new(), _own: own }))
        }
        Some((config::Arch::Inkling2, _)) => {
            let (store, own) = OwnedStore::new(open_model(path, dev)?);
            let model = inkling2::Model::load(store)?;
            let cap = ctx + 8;
            let scratch = inkling2::Scratch::new(dev, cap)?;
            let state = inkling2::State::new(dev, cap)?;
            let mut kernels = kernels::inkling2::Kernels::new(dev.clone());
            let ds = if std::env::var("BOZEN_NO_SPEC").is_err() && inkling2::dspark::DSpark::available(store) {
                Some(inkling2::dspark::DSpark::load(store, &model, &mut kernels, dev)?)
            } else { None };
            let image_token = if inkling2::vit::Vit::available(&store.ck) { config::vision(path) } else { None };
            Ok(Box::new(Inkling { model, kernels, scratch, state, dev: dev.clone(), ds, store, image_token, vit: None, feat_cache: Vec::new(), prefix_on: std::cell::Cell::new(false), batch: None, _own: own }))
        }
        Some((config::Arch::EmbeddingGemma2, mt)) => Err(format!("{}: {mt} is an embedding model, not a chat model; use `bozenai embed` or `bozenai serve` (POST /v1/embeddings)", path.display())),
        _ => match config::arch(path) {
            Some((a, mt)) => Err(format!("{}: {mt}: {} — no engine for it", path.display(), a.label())),
            None => Err(format!("{}: no readable config.json", path.display())),
        },
    }
}
