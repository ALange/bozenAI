//! Model discovery and generation for the user-facing commands.
use crate::arch::qwen35;
use crate::{arch, config, load_mtp, model, mtp, open_model, prefill_chunk, prefix,
            set_sampling, spec_generate, tokenizer, Sampler};
use metal_rt::Device;
use std::path::Path;

pub type Sampling = (f32, f32, u32, u32);

pub struct GenReq<'a> {
    pub ids: &'a [u32],
    pub max_tokens: usize,
    pub ctx: usize,
    pub sampling: Option<Sampling>,
}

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

pub trait Engine {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String;
    fn generate(&mut self, req: GenReq<'_>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String>;
    fn enable_prefix(&self) {}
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
}

impl Engine for Qwen35 {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        tokenizer::chat_prompt(msgs, thinking, effort)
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
}
enum FlashMode {
    Spec(mtp::Mtp<'static>),
    Plain(Sampler),
    /// no MTP head in the checkpoint (e.g. a GGUF exported with --no-mtp): plain decode with each request's sampling
    NoMtp,
}

impl Engine for Flash {
    fn render(&self, msgs: &[(&str, &str)], thinking: bool, effort: tokenizer::Effort) -> String {
        tokenizer::chat_prompt(msgs, thinking, effort)
    }
    fn enable_prefix(&self) {
        prefix::enable(std::env::var("BOZEN_PREFIX_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(24.0));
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

pub fn load(path: &Path, dev: &Device, ctx: usize) -> Result<Box<dyn Engine>, String> {
    load_for_generate(path, dev, ctx, None)
}

pub fn load_for_generate(path: &Path, dev: &Device, ctx: usize, plain: Option<Sampler>) -> Result<Box<dyn Engine>, String> {
    crate::ensure_calibration(path)?;
    match config::arch(path) {
        Some((config::Arch::Qwen, _)) => {
            let store = Box::leak(Box::new(open_model(path, dev)?));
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
            Ok(Box::new(Flash { model, mode, kernels: kernels::qwen4_exp::Kernels::new(dev.clone()), scratch, dev: dev.clone() }))
        }
        Some((config::Arch::Qwen35, _)) => {
            let store = Box::leak(Box::new(open_model(path, dev)?));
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
                model.pack_verify(&mut kernels, dev)?;
                if std::env::var("Q35_NO_QVNAX").is_err() {
                    let bufs = kernels.pack_verify(&m.verify_weights())?;
                    if std::env::var("BOZEN_NO_RESIDENT").is_err() && !bufs.is_empty() { dev.make_resident(&bufs)?; }
                }
            }
            Ok(Box::new(Qwen35 { model, kernels, scratch, mtp, dev: dev.clone() }))
        }
        _ => match config::arch(path) {
            Some((a, mt)) => Err(format!("{}: {mt}: {} — no engine for it", path.display(), a.label())),
            None => Err(format!("{}: no readable config.json", path.display())),
        },
    }
}
