//! MTP (multi-token prediction) head of the 27B: input fusion + one full-attention decoder layer, all **bf16**
//! (only the backbone is quantized), sharing the backbone's embedding and `lm_head`.
//!
//! A draft row pairs `(hidden at position p, token at position p+1)` and predicts the token at `p+2`, so the head is
//! chained: its own output hidden feeds the next row together with the token it just drafted.
use super::attn::KvCache;
use super::*;
use kernels::qwen35::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

/// Seed window of the spec loop when the prompt was NOT primed (`BOZEN_NO_MTP_PRIME`): the last positions it folds.
pub const MTP_PREFILL: usize = 64;
/// Rows of one head pass in the teacher-forced probe (q35-mtp-tf).
pub const MTP_ROWS: usize = 64;
/// Max rows per head pass: a whole prefill chunk is folded in one pass during priming (64-row passes gave the head's
/// flash attention 24 threadgroups over up to the whole prompt: +23 s on a 128k prefill); a round feeds at most 5.
pub const MTP_MAX_ROWS: usize = 2048;
/// scratch rows are padded to the GEMM tile height (the 4-bit head runs `qgemm` from 32 rows, which reads whole tiles)
const MTP_SCRATCH_ROWS: usize = if PAD > MTP_MAX_ROWS { PAD } else { MTP_MAX_ROWS };

/// A 4-bit g64 affine copy of one bf16 head matrix (MLX layout: packed u32 rows, bf16 scales/biases [n][k/64]).
pub struct Q4 { w: Buffer, s: Buffer, b: Buffer, n: usize, k: usize }
impl Q4 {
    pub fn qw(&self) -> QWeight<'_> {
        QWeight { w: View::new(&self.w), scales: View::new(&self.s), biases: View::new(&self.b), bits: 4, group_size: 64, n: self.n, k: self.k }
    }
    /// Quantize a bf16 [n][k] matrix: per 64-group bf16 scale = (max-min)/15 and bias = min, codes rounded against the
    /// stored (bf16) scale/bias. Only the drafts see this copy; verification stays exact.
    fn from_bf16(dev: &Device, v: View, n: usize, k: usize) -> Result<Self, String> {
        assert!(k % 64 == 0);
        let src = unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(v.buf) as *const u16).add(v.offset / 2), n * k) };
        let (w, s, b) = (dev.alloc(n * k / 2)?, dev.alloc(n * k / 64 * 2)?, dev.alloc(n * k / 64 * 2)?);
        let (wp, sp, bp) = (metal_rt::contents_ptr(&w) as usize, metal_rt::contents_ptr(&s) as usize, metal_rt::contents_ptr(&b) as usize);
        let f = |h: u16| f32::from_bits((h as u32) << 16);
        let bf = |x: f32| -> u16 { let u = x.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };   // round to nearest even
        let threads = 12usize;
        std::thread::scope(|sc| {
            for th in 0..threads {
                sc.spawn(move || {
                    let (wq, sq, bq) = (wp as *mut u32, sp as *mut u16, bp as *mut u16);
                    let mut r = th;
                    while r < n {
                        for g in 0..k / 64 {
                            let row = &src[r * k + g * 64..r * k + g * 64 + 64];
                            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                            for &h in row { let x = f(h); lo = lo.min(x); hi = hi.max(x); }
                            let sc_h = bf(((hi - lo) / 15.0).max(1e-8)); let bi_h = bf(lo);
                            let (scv, biv) = (f(sc_h), f(bi_h));
                            unsafe { *sq.add(r * (k / 64) + g) = sc_h; *bq.add(r * (k / 64) + g) = bi_h; }
                            for wi in 0..8 {
                                let mut word = 0u32;
                                for j in 0..8 { let q = ((f(row[wi * 8 + j]) - biv) / scv).round().clamp(0.0, 15.0) as u32; word |= q << (4 * j); }
                                unsafe { *wq.add(r * (k / 8) + g * 8 + wi) = word; }
                            }
                        }
                        r += threads;
                    }
                });
            }
        });
        Ok(Self { w, s, b, n, k })
    }
}
pub struct MtpQ4 { fc: Q4, q: Q4, k: Q4, v: Q4, o: Q4, gate: Q4, up: Q4, down: Q4 }

/// Reduced-vocabulary output head for drafting only: the lm_head rows of the `n` most frequent tokens (same 4-bit
/// quantization, copied) and the row -> token id map. Verification always uses the full lm_head, so a token outside
/// the draft vocabulary simply has q = 0 (never drafted) — exactness is unchanged.
pub struct DraftVocab { w: Buffer, s: Buffer, b: Buffer, pub map: Buffer, pub n: usize, k: usize, bits: u32, gs: u32 }
impl DraftVocab {
    pub fn qw(&self) -> QWeight<'_> {
        QWeight { w: View::new(&self.w), scales: View::new(&self.s), biases: View::new(&self.b), bits: self.bits, group_size: self.gs, n: self.n, k: self.k }
    }
}

pub struct Mtp<'a> {
    pub fc: View<'a>,
    pub norm_e: View<'a>, pub norm_h: View<'a>, pub norm: View<'a>,
    pub ln1: View<'a>, pub ln2: View<'a>,
    pub q: View<'a>, pub k: View<'a>, pub v: View<'a>, pub o: View<'a>, pub q_norm: View<'a>, pub k_norm: View<'a>,
    pub gate: View<'a>, pub up: View<'a>, pub down: View<'a>,
    /// 4-bit copy of the projections (drafting only; `quantize4`). None = bf16 `gemv_bf16` path.
    pub q4: Option<Box<MtpQ4>>,
    /// reduced-vocabulary draft head (`build_draft_vocab`); None = draft through the full lm_head
    pub draft: Option<DraftVocab>,
}

impl<'a> Mtp<'a> {
    pub fn load(st: &'a Store) -> Result<Self, String> {
        let p = "mtp.layers.0";
        let g = |s: &str| st.view(&format!("{p}.{s}.weight"));
        Ok(Self { fc: st.view("mtp.fc.weight")?,
                  norm_e: st.view("mtp.pre_fc_norm_embedding.weight")?, norm_h: st.view("mtp.pre_fc_norm_hidden.weight")?,
                  norm: st.view("mtp.norm.weight")?,
                  ln1: g("input_layernorm")?, ln2: g("post_attention_layernorm")?,
                  q: g("self_attn.q_proj")?, k: g("self_attn.k_proj")?, v: g("self_attn.v_proj")?, o: g("self_attn.o_proj")?,
                  q_norm: g("self_attn.q_norm")?, k_norm: g("self_attn.k_norm")?,
                  gate: g("mlp.gate_proj")?, up: g("mlp.up_proj")?, down: g("mlp.down_proj")?, q4: None, draft: None })
    }

    /// Draft head over the `n` highest-ranked token ids (`rank`, most frequent first): copy their lm_head rows.
    pub fn build_draft_vocab(&mut self, dev: &Device, lm: &QWeight, rank: &[u32], n: usize) -> Result<(), String> {
        let (k, bits, gs) = (lm.k, lm.bits, lm.group_size);
        let rowb = k * bits as usize / 8; let g = k / gs as usize;
        let mut ids: Vec<u32> = rank[..n].to_vec(); ids.sort();
        let mut w = vec![0u8; n * rowb]; let mut sc = vec![0u8; n * g * 2]; let mut bi = vec![0u8; n * g * 2];
        let (wp, sp, bp) = unsafe { (metal_rt::contents_ptr(lm.w.buf).add(lm.w.offset), metal_rt::contents_ptr(lm.scales.buf).add(lm.scales.offset),
                                     metal_rt::contents_ptr(lm.biases.buf).add(lm.biases.offset)) };
        for (r, &id) in ids.iter().enumerate() { unsafe {
            std::ptr::copy_nonoverlapping(wp.add(id as usize * rowb), w.as_mut_ptr().add(r * rowb), rowb);
            std::ptr::copy_nonoverlapping(sp.add(id as usize * g * 2), sc.as_mut_ptr().add(r * g * 2), g * 2);
            std::ptr::copy_nonoverlapping(bp.add(id as usize * g * 2), bi.as_mut_ptr().add(r * g * 2), g * 2);
        } }
        let map: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.draft = Some(DraftVocab { w: dev.buffer_from_bytes(&w)?, s: dev.buffer_from_bytes(&sc)?, b: dev.buffer_from_bytes(&bi)?,
                                       map: dev.buffer_from_bytes(&map)?, n, k, bits, gs });
        Ok(())
    }

    /// Build the 4-bit copy of the head's projections (~0.85 GB bf16 -> ~0.24 GB): every draft and commit pass then
    /// streams a quarter of the bytes through the tuned 4-bit matvec / GEMM kernels. Draft quality only.
    pub fn quantize4(&mut self, dev: &Device) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let q = |v: View, n: usize, k: usize| Q4::from_bf16(dev, v, n, k);
        self.q4 = Some(Box::new(MtpQ4 { fc: q(self.fc, H, 2 * H)?, q: q(self.q, NQ * 2 * HD, H)?, k: q(self.k, NKV * HD, H)?,
                                        v: q(self.v, NKV * HD, H)?, o: q(self.o, H, NQ * HD)?, gate: q(self.gate, INTER, H)?,
                                        up: q(self.up, INTER, H)?, down: q(self.down, H, INTER)? }));
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[MTP head quantized to 4-bit in {:.0} ms]", t0.elapsed().as_secs_f64() * 1e3); }
        Ok(())
    }
}

/// The head's own KV cache and its scratch, split so a pass can borrow the cache mutably and the scratch immutably
/// (all rows are bounded by `MTP_ROWS`).
pub struct MtpState { pub kv: KvCache, pub sc: MtpScratch }
pub struct MtpScratch {
    /// rows this scratch holds (a pass may not exceed it)
    pub rows: usize,
    pub ids: Buffer, e: Buffer, en: Buffer, hn: Buffer, cat: Buffer, fc: Buffer,
    qproj: Buffer, kproj: Buffer, vproj: Buffer, q: Buffer, attn: Buffer, gated: Buffer, part: Buffer,
    h: Buffer, normed: Buffer, mlp: Buffer, up: Buffer,
    logits_buf: Buffer, token_buf: Buffer,
    /// last output row of the most recent pass (the seed for the next draft)
    pub out: Buffer,
}

impl MtpState {
    /// `rows`: the largest pass this state will run (rounded up to the GEMM tile; >= the 5 rows of a round). Priming
    /// folds whole prefill chunks, so callers pass min(prompt, chunk) — the scratch is ~220 KB per row and is
    /// allocated per request (2048 rows for a short prompt cost ~35 ms of TTFT).
    pub fn new(dev: &Device, cap: usize, rows: usize) -> Result<Self, String> {
        Ok(Self { kv: KvCache::new(dev, cap)?, sc: MtpScratch::new(dev, rows)? })
    }
    pub fn reset(&mut self) { self.kv.len = 0; }
}

impl MtpScratch {
    pub fn new(dev: &Device, rows: usize) -> Result<Self, String> {
        let r = rows.clamp(1, MTP_SCRATCH_ROWS).div_ceil(PAD) * PAD;
        let a = |n: usize| dev.alloc(n * 2);
        Ok(Self { rows: r, ids: dev.alloc(r * 4)?, e: a(r * H)?, en: a(r * H)?, hn: a(r * H)?, cat: a(r * 2 * H)?, fc: a(r * H)?,
                  qproj: a(r * NQ * 2 * HD)?, kproj: a(r * NKV * HD)?, vproj: a(r * NKV * HD)?,
                  q: a(r * NQ * HD)?, attn: a(r * NQ * HD)?, gated: a(r * NQ * HD)?, part: dev.alloc(NKV * 2048 * (NQ / NKV) * (HD + 2) * 4)?,
                  h: a(r * H)?, normed: a(r * H)?, mlp: a(r * INTER)?, up: a(r * INTER)?,
                  logits_buf: a(VOCAB)?, token_buf: dev.alloc(16)?, out: a(H)? })
    }
    pub fn logits(&self) -> &Buffer { &self.logits_buf }
    /// Final-norm output rows of the most recent pass ([t, H] bf16).
    pub fn hidden_rows(&self) -> &Buffer { &self.h }
    pub fn token(&self) -> &Buffer { &self.token_buf }
    /// The greedy token the last pass drafted (read after the pass finished).
    pub fn read_token(&self) -> u32 { unsafe { *(metal_rt::contents_ptr(&self.token_buf) as *const u32) } }
}

impl Mtp<'_> {
    /// Process `t` rows (`t <= MTP_MAX_ROWS`): `ids` = the token that follows each position, `hidden` = the backbone's
    /// final-norm hidden at that position. Appends `t` rows to the MTP KV cache starting at `pos0`; the last output row
    /// is left in `st.out`.
    #[allow(clippy::too_many_arguments)]
    /// The 4-bit head's projections for `Kernels::pack_verify` (the commit pass runs up to 5 rows): fc, q+k+v, o,
    /// gate+up, down. Empty for the bf16 head.
    pub fn verify_weights(&self) -> Vec<Vec<QWeight<'_>>> {
        match self.q4.as_deref() {
            Some(q) => vec![vec![q.fc.qw()], vec![q.q.qw(), q.k.qw(), q.v.qw()], vec![q.o.qw()], vec![q.gate.qw(), q.up.qw()], vec![q.down.qw()]],
            None => Vec::new(),
        }
    }

    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, embed: &QWeight, ids: View, hidden: View, pos0: usize, kv: &mut KvCache, st: &MtpScratch) -> Result<(), String> {
        assert!(t >= 1 && t <= st.rows && pos0 + t <= kv.cap);
        fn v(b: &Buffer) -> View<'_> { View::new(b) }
        k.embed(p, t, H, embed, ids, v(&st.e))?;
        k.rmsnorm(p, t, H, EPS, v(&st.e), self.norm_e, v(&st.en))?;
        k.rmsnorm(p, t, H, EPS, hidden, self.norm_h, v(&st.hn))?;
        k.concat2(p, t, H, v(&st.en), v(&st.hn), v(&st.cat))?;
        let q4 = self.q4.as_deref();
        match q4 { Some(q) => linear(k, p, &q.fc.qw(), t, v(&st.cat), v(&st.fc))?, None => k.gemv_bf16(p, t, H, 2 * H, v(&st.cat), self.fc, v(&st.fc))? }
        // attention block
        k.rmsnorm(p, t, H, EPS, v(&st.fc), self.ln1, v(&st.normed))?;
        match q4 {
            Some(q) if t > 1 && qvnax_route(&q.q.qw(), t) && k.packed_of(&[q.q.qw(), q.k.qw(), q.v.qw()]).is_some() => {
                // commit rows: q + k + v in one packed dispatch (Kernels::pack_verify)
                k.qvnax_group(p, &[q.q.qw(), q.k.qw(), q.v.qw()], false, t, v(&st.normed), &[v(&st.qproj), v(&st.kproj), v(&st.vproj)])?;
            }
            Some(q) => { linear(k, p, &q.q.qw(), t, v(&st.normed), v(&st.qproj))?;
                         linear(k, p, &q.k.qw(), t, v(&st.normed), v(&st.kproj))?;
                         linear(k, p, &q.v.qw(), t, v(&st.normed), v(&st.vproj))?; }
            None => { k.gemv_bf16(p, t, NQ * 2 * HD, H, v(&st.normed), self.q, v(&st.qproj))?;
                      k.gemv_bf16(p, t, NKV * HD, H, v(&st.normed), self.k, v(&st.kproj))?;
                      k.gemv_bf16(p, t, NKV * HD, H, v(&st.normed), self.v, v(&st.vproj))?; }
        }
        k.attn_prep(p, t, kv.cap, pos0, ROPE_THETA, EPS, v(&st.qproj), v(&st.kproj), v(&st.vproj), self.q_norm, self.k_norm,
                    v(&st.q), v(&kv.k), v(&kv.v))?;
        kv.len = pos0 + t;
        let scale = (HD as f32).powf(-0.5) * std::f32::consts::LOG2_E;
        if t >= FLASH_MIN_T { k.attn_flash(p, t, kv.cap, pos0, scale, v(&st.q), v(&kv.k), v(&kv.v), v(&st.attn))?; }
        else if t <= 5 && std::env::var("Q35_NO_GQA").is_err() {
            k.attn_gqa(p, pos0, t, kv.cap, scale, v(&st.q), v(&kv.k), v(&kv.v), v(&st.part), v(&st.attn))?;
        }
        else if t == 1 { k.attn_decode(p, pos0 + 1, kv.cap, scale, v(&st.q), 1, v(&kv.k), v(&kv.v), v(&st.part), v(&st.attn))?; }
        else { k.attn_simple(p, t, kv.cap, pos0, scale, v(&st.q), v(&kv.k), v(&kv.v), v(&st.attn))?; }
        k.attn_gate(p, t, v(&st.attn), v(&st.qproj), v(&st.gated))?;
        match q4 { Some(q) => linear(k, p, &q.o.qw(), t, v(&st.gated), v(&st.mlp))?,   // o_proj lands in the mlp scratch (it is free here)
                   None => k.gemv_bf16(p, t, H, NQ * HD, v(&st.gated), self.o, v(&st.mlp))? }
        k.rmsnorm_add(p, t, H, EPS, v(&st.fc), v(&st.mlp), self.ln2, v(&st.normed))?;
        match q4 {
            Some(q) if t == 1 => k.qmv_gate_up(p, &q.gate.qw(), &q.up.qw(), 1, v(&st.normed), v(&st.mlp))?,
            Some(q) if qvnax_route(&q.gate.qw(), t) && k.packed_of(&[q.gate.qw(), q.up.qw()]).is_some() => {
                k.qvnax_group(p, &[q.gate.qw(), q.up.qw()], true, t, v(&st.normed), &[v(&st.mlp), v(&st.up)])?;
            }
            Some(q) if t < model::VERIFY_ROWS => k.qmv_gate_up_mt(p, &q.gate.qw(), &q.up.qw(), t, v(&st.normed), v(&st.mlp))?,
            Some(q) => { linear(k, p, &q.gate.qw(), t, v(&st.normed), v(&st.mlp))?;
                         linear(k, p, &q.up.qw(), t, v(&st.normed), v(&st.up))?;
                         k.swiglu(p, t * INTER, v(&st.mlp), v(&st.up), v(&st.mlp))?; }
            None => { k.gemv_bf16(p, t, INTER, H, v(&st.normed), self.gate, v(&st.mlp))?;
                      k.gemv_bf16(p, t, INTER, H, v(&st.normed), self.up, v(&st.up))?;
                      k.swiglu(p, t * INTER, v(&st.mlp), v(&st.up), v(&st.mlp))?; }
        }
        match q4 { Some(q) => linear(k, p, &q.down.qw(), t, v(&st.mlp), v(&st.normed))?,
                   None => k.gemv_bf16(p, t, H, INTER, v(&st.mlp), self.down, v(&st.normed))? }
        k.rmsnorm_add(p, t, H, EPS, v(&st.fc), v(&st.normed), self.norm, v(&st.h))?;
        // the last row is the seed for the next draft
        k.copy(p, H / 2, View { buf: &st.h, offset: (t - 1) * H * 2 }, v(&st.out))
    }

    /// One chained draft step: feed (draft token, previous output hidden) and return the next greedy draft token.
    pub fn step(&self, k: &mut Kernels, embed: &QWeight, lm_head: &QWeight, tok: u32, ms: &mut MtpState) -> Result<u32, String> {
        self.step_ex(k, embed, lm_head, tok, ms, None)
    }

    /// `step`, optionally also writing the top-`kk` candidates of the draft logits (`logits_topk`) into `topk`
    /// (ids, fp32 values) in the same command buffer, for GPU-side candidate extraction under sampling.
    pub fn step_ex(&self, k: &mut Kernels, embed: &QWeight, lm_head: &QWeight, tok: u32, ms: &mut MtpState,
                   topk: Option<(&Buffer, &Buffer, usize)>) -> Result<u32, String> {
        unsafe { *(metal_rt::contents_ptr(&ms.sc.ids) as *mut u32) = tok };
        let p = k.begin()?;
        let pos = ms.kv.len;
        self.forward(k, &p, 1, embed, View::new(&ms.sc.ids), View::new(&ms.sc.out), pos, &mut ms.kv, &ms.sc)?;
        // draft = argmax(lm_head(last row))
        k.qmv(&p, lm_head, 1, View::new(&ms.sc.out), View::new(&ms.sc.logits_buf))?;
        if let Some((ci, cv, kk)) = topk { k.logits_topk(&p, 1, VOCAB, kk, View::new(&ms.sc.logits_buf), View::new(ci), View::new(cv))?; }
        else { k.argmax_bf16(&p, VOCAB, View::new(&ms.sc.logits_buf), View::new(&ms.sc.token_buf))?; }
        p.finish()?;
        Ok(ms.sc.read_token())
    }
}
