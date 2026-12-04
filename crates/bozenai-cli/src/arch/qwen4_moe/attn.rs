//! Full-attention layer composition.
use super::gdn::{linear, PAD};
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

/// Weights of attention layer `layer` (checkpoint layout of the MLX conversions).
pub fn load<'a>(st: &'a crate::Store, layer: usize) -> Result<AttnWeights<'a>, String> { load_at(st, &format!("language_model.model.layers.{layer}.self_attn")) }

pub fn load_at<'a>(st: &'a crate::Store, pre: &str) -> Result<AttnWeights<'a>, String> {
    Ok(AttnWeights { q: st.qweight(&format!("{pre}.q_proj"))?, k: st.qweight(&format!("{pre}.k_proj"))?, v: st.qweight(&format!("{pre}.v_proj"))?,
        o: st.qweight(&format!("{pre}.o_proj"))?, q_norm: st.view(&format!("{pre}.q_norm.weight"))?, k_norm: st.view(&format!("{pre}.k_norm.weight"))?,
        idx: IndexerWeights { qk: st.qweight(&format!("{pre}.indexer.index_qk_proj"))?, q_ln: st.view(&format!("{pre}.indexer.q_layernorm.weight"))?, k_ln: st.view(&format!("{pre}.indexer.k_layernorm.weight"))? } })
}

pub const NQ: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
/// Token counts from which the tensor-unit flash kernel is used (smaller batches use the simple kernel).
pub const FLASH_MIN_T: usize = 16;

/// Sparse-indexer weights of one full-attention layer.
pub struct IndexerWeights<'a> { pub qk: QWeight<'a>, pub q_ln: View<'a>, pub k_ln: View<'a> }

pub struct AttnWeights<'a> { pub q: QWeight<'a>, pub k: QWeight<'a>, pub v: QWeight<'a>, pub o: QWeight<'a>, pub q_norm: View<'a>, pub k_norm: View<'a>, pub idx: IndexerWeights<'a> }

/// Indexer state of one layer: raw (un-pooled) keys, pooled block keys, block scores, selected-token list.
pub struct IdxCache { pub raw: Buffer, pub pooled: Buffer, pub scores: [Buffer; 4], pub toks: [Buffer; 4], pub ntoks: [Buffer; 4],
                     /// verification rows contiguous ([4][tk_n/4] token lists, [4] counts) for the tensor-unit kernel
                     pub toks_all: Buffer, pub ntoks_all: Buffer, pub ts: usize }
/// Dense attention is exact while there are at most this many complete blocks (budget 2048 tokens / block size 4).
pub const IDX_BUDGET_BLOCKS: usize = 512;
pub const IDX_MAX_TOKS: usize = 512 * 4 + 3;
/// Batches up to this many tokens use the per-row decode attention (decode and speculative verification).
pub const SMALL_T: usize = 8;

/// KV cache for one layer: K and V each [NKV][cap][HD] bf16.
pub struct KvCache { pub k: Buffer, pub v: Buffer, pub idx: IdxCache, pub cap: usize, pub len: usize }
impl KvCache {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        let sc_n = (cap / 4 + 256) * 4; let tk_n = IDX_MAX_TOKS.div_ceil(128) * 128 * 4 + 64;
        let idx = IdxCache { raw: dev.alloc(cap * 128 * 2)?, pooled: dev.alloc(cap / 4 * 128 * 2)?,
            scores: [dev.alloc(sc_n)?, dev.alloc(sc_n)?, dev.alloc(sc_n)?, dev.alloc(sc_n)?], toks: [dev.alloc(tk_n)?, dev.alloc(tk_n)?, dev.alloc(tk_n)?, dev.alloc(tk_n)?],
            ntoks: [dev.alloc(16)?, dev.alloc(16)?, dev.alloc(16)?, dev.alloc(16)?], toks_all: dev.alloc(4 * tk_n)?, ntoks_all: dev.alloc(64)?, ts: tk_n / 4 };
        let c = Self { k: dev.alloc(NKV * cap * HD * 2)?, v: dev.alloc(NKV * cap * HD * 2)?, idx, cap, len: 0 };
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&c.k), 0, NKV * cap * HD * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&c.v), 0, NKV * cap * HD * 2); }
        Ok(c)
    }
}

/// Scratch for sparse prefill: per-query block scores, selected-token lists.
pub struct PfBufs { pub scores: Buffer, pub toks: Buffer, pub ntoks: Buffer, pub utoks: Buffer, pub umask: Buffer, pub un: Buffer, pub qt: Buffer, pub ss: usize, pub ts: usize }
pub const PF_TS: usize = 2056;

pub struct AttnScratch { pub pf: Option<PfBufs>, pub idx_qk: Buffer, pub idx_q: Buffer, pub part: Buffer, pub part2: Buffer, pub part3: Buffer, pub part4: Buffer, pub qproj: Buffer, pub kproj: Buffer, pub vproj: Buffer, pub q: Buffer, pub attn: Buffer, pub gated: Buffer }
impl AttnScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { pf: None, idx_qk: dev.alloc(r * 640 * 2)?, idx_q: dev.alloc(r * 4 * 128 * 2)?, part: dev.alloc(NKV * 512 * (NQ / NKV) * (HD + 2) * 4)?, part2: dev.alloc(NKV * 512 * (NQ / NKV) * (HD + 2) * 4)?, part3: dev.alloc(NKV * 512 * (NQ / NKV) * (HD + 2) * 4)?, part4: dev.alloc(NKV * 512 * (NQ / NKV) * (HD + 2) * 4)?, qproj: dev.alloc(r * NQ * 2 * HD * 2)?, kproj: dev.alloc(r * NKV * HD * 2)?, vproj: dev.alloc(r * NKV * HD * 2)?,
                  q: dev.alloc(r * NQ * HD * 2)?, attn: dev.alloc(r * NQ * HD * 2)?, gated: dev.alloc(r * NQ * HD * 2)? })
    }
}
impl AttnScratch {
    /// Allocate the sparse-prefill buffers for chunks of up to `max_t` tokens and caches of capacity `cap`.
    pub fn ensure_prefill(&mut self, dev: &Device, max_t: usize, cap: usize) -> Result<(), String> {
        let r = max_t.div_ceil(PAD) * PAD;
        let ss = (cap / 4 + 64) / 64 * 64;
        self.pf = Some(PfBufs { scores: dev.alloc(r * ss * 4)?, toks: dev.alloc(r * PF_TS * 4)?, ntoks: dev.alloc(r * 4 + 64)?, utoks: dev.alloc((r + 8) * PF_TS * 4)?, umask: dev.alloc((r + 8) * PF_TS)?, un: dev.alloc(r * 4 + 64)?, qt: dev.alloc((r + 8) * 16384)?, ss, ts: PF_TS });
        Ok(())
    }
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl AttnWeights<'_> {
    /// Levels (decode, sparse): q/k/v + indexer projections | prep (norm, rope, cache writes; indexer prep) | block pooling | scores |
    /// top-k selection | attention over the selected tokens | combine | gate | out proj. Dense (exact) while <= 512 complete blocks.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &AttnScratch, cache: &mut KvCache, out: View) -> Result<(), String> {
        assert!(cache.len + t <= cache.cap);
        let (pos0, new_len) = (cache.len, cache.len + t);
        p.concurrent("attn");
        linear(k, p, &self.q, t, x, v(&sc.qproj))?;
        linear(k, p, &self.k, t, x, v(&sc.kproj))?;
        linear(k, p, &self.v, t, x, v(&sc.vproj))?;
        linear(k, p, &self.idx.qk, t, x, v(&sc.idx_qk))?;
        p.barrier();
        k.attn_prep(p, t, cache.cap, pos0, v(&sc.qproj), v(&sc.kproj), v(&sc.vproj), self.q_norm, self.k_norm, v(&sc.q), v(&cache.k), v(&cache.v))?;
        k.idx_prep(p, t, pos0, v(&sc.idx_qk), self.idx.q_ln, v(&sc.idx_q), v(&cache.idx.raw))?;
        p.barrier();
        // pool the blocks that became complete with this call
        let (b_old, b_new) = (pos0 / 4, new_len / 4);
        k.idx_pool(p, b_old, b_new - b_old, v(&cache.idx.raw), self.idx.k_ln, v(&cache.idx.pooled))?;
        p.barrier();
        let nax = std::env::var("BOZEN_SPEC_NAX").map(|x| x != "0").unwrap_or(true) && std::env::var("BOZEN_DENSE_ATTN").is_err();
        if t <= SMALL_T && nax {
            // decode / small batches on the tensor units, identical per-query math to the speculative verification path:
            // token lists (all tokens while dense, indexer top-k otherwise) -> one sparse attention call over all rows
            for r in 0..t {
                let pos_r = pos0 + r;
                let nb_r = (pos_r + 1) / 4;
                let all_dense = (pos0 + t) / 4 <= IDX_BUDGET_BLOCKS;
                if nb_r > IDX_BUDGET_BLOCKS {
                    let iq = View { buf: &sc.idx_q, offset: r * 4 * 128 * 2 };
                    k.idx_scores(p, nb_r, iq, v(&cache.idx.pooled), v(&cache.idx.scores[r % 4]))?;
                    p.barrier();
                }
                if !all_dense { k.idx_topk_ex(p, nb_r.max(1), pos_r, v(&cache.idx.scores[r % 4]), View { buf: &cache.idx.toks_all, offset: (r % 4) * cache.idx.ts * 4 }, View { buf: &cache.idx.ntoks_all, offset: (r % 4) * 4 }, None, 0)?;
                p.barrier(); }
                if r % 4 == 3 || r + 1 == t {
                    let r0 = r - r % 4; let n = r + 1 - r0;
                    let qv = View { buf: &sc.q, offset: r0 * 256 * 2 };
                    k.attn_sparse_pf_rows(p, n, t, pos0 + r0, cache.cap, cache.idx.ts, qv, v(&cache.k), v(&cache.v), v(&cache.idx.toks_all), v(&cache.idx.ntoks_all), View { buf: &sc.attn, offset: r0 * NQ * HD * 2 }, v(&sc.part), all_dense)?;
                    p.barrier();
                }
            }
        } else if t == 1 || t <= SMALL_T {
            // decode / verification batches: one attention (dense or sparse-indexed) per row, each with its own causal limit
            for r in 0..t {
                let pos_r = pos0 + r;
                let nb_r = (pos_r + 1) / 4;
                let qv = View { buf: &sc.q, offset: r * 256 * 2 };
                let ov = View { buf: &sc.attn, offset: r * NQ * HD * 2 };
                if nb_r > IDX_BUDGET_BLOCKS && std::env::var("BOZEN_DENSE_ATTN").is_err() {
                    let dsk = std::env::var("DEC_SKIP").unwrap_or_default();
                    let iq = View { buf: &sc.idx_q, offset: r * 4 * 128 * 2 };
                    if !dsk.contains("scores") { k.idx_scores(p, nb_r, iq, v(&cache.idx.pooled), v(&cache.idx.scores[0]))?; }
                    p.barrier();
                    if !dsk.contains("topk") { k.idx_topk(p, nb_r, pos_r, v(&cache.idx.scores[0]), v(&cache.idx.toks[0]), v(&cache.idx.ntoks[0]))?; }
                    p.barrier();
                    if !dsk.contains("attn") { k.attn_decode_ex(p, IDX_MAX_TOKS, cache.cap, qv, v(&cache.k), v(&cache.v), v(&sc.part), ov, Some((v(&cache.idx.toks[0]), v(&cache.idx.ntoks[0]))), t * 256)?; }
                } else {
                    k.attn_decode_ex(p, pos_r + 1, cache.cap, qv, v(&cache.k), v(&cache.v), v(&sc.part), ov, None, t * 256)?;
                }
                if r + 1 < t { p.barrier(); }
            }
        } else if let (true, Some(pf)) = (new_len / 4 > IDX_BUDGET_BLOCKS && std::env::var("BOZEN_DENSE_ATTN").is_err(), sc.pf.as_ref()) {
            // sparse prefill: per-query block scores -> top-512 token lists -> attention over the lists
            let skip = std::env::var("ATTN_SKIP").unwrap_or_default();
            if !skip.contains("scores") { k.idx_scores_pf(p, t, pos0, new_len / 4, pf.ss, v(&sc.idx_q), v(&cache.idx.pooled), v(&pf.scores))?; }
            p.barrier();
            if !skip.contains("topk") { k.idx_topk_pf(p, t, pos0, pf.ss, pf.ts, v(&pf.scores), v(&pf.toks), v(&pf.ntoks))?; }
            p.barrier();
            let genv = |n: &str, d: usize| std::env::var(n).ok().and_then(|x| x.parse().ok()).unwrap_or(d);
            let gr = genv("ATTN_SP_R", 1);   // grouped (union) variant is opt-in: slower in practice
            if !skip.contains("sparse") {
                if gr >= 2 || std::env::var("ATTN_SP_FORCEG").is_ok() { k.attn_sparse_pf_grouped(p, t, cache.cap, pf.ts, gr, genv("ATTN_SP_CHK", 32), genv("ATTN_SP_SG", 4), v(&sc.q), v(&cache.k), v(&cache.v), v(&pf.toks), v(&pf.ntoks), v(&pf.utoks), v(&pf.umask), v(&pf.un), v(&pf.qt), v(&sc.attn))?; }
                else { k.attn_sparse_pf(p, t, pos0, cache.cap, pf.ts, v(&sc.q), v(&cache.k), v(&cache.v), v(&pf.toks), v(&pf.ntoks), v(&sc.attn))?; }
            }
        } else if t >= FLASH_MIN_T && std::env::var("BOZEN_NO_FLASH").is_err() {
            k.attn_flash(p, t, cache.cap, pos0, v(&sc.q), v(&cache.k), v(&cache.v), v(&sc.attn))?;
        } else {
            k.attn_simple(p, t, cache.cap, pos0, v(&sc.q), v(&cache.k), v(&cache.v), v(&sc.attn))?;
        }
        p.barrier();
        k.attn_gate(p, t, v(&sc.attn), v(&sc.qproj), v(&sc.gated))?;
        p.barrier();
        cache.len = new_len;
        linear(k, p, &self.o, t, v(&sc.gated), out)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    /// Speculative batch (t = 1..4 rows) with every position taken from the GPU control buffer `ctrl` (ctrl[0] = committed position).
    /// `nb_max` bounds the grid of the block-score kernel. Both rows run their indexer/attention concurrently on separate scratch.
    /// Levels: projections | prep | pooling | scores x2 | top-k x2 | partial attention x2 | combine x2 | gate | out proj.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_spec(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &AttnScratch, cache: &KvCache, out: View, ctrl: View, nb_max: usize) -> Result<(), String> {
        assert!(t >= 1 && t <= 4);
        let skip = std::env::var("SPECA_SKIP").unwrap_or_default();
        p.concurrent("attn");
        linear(k, p, &self.q, t, x, v(&sc.qproj))?;
        linear(k, p, &self.k, t, x, v(&sc.kproj))?;
        linear(k, p, &self.v, t, x, v(&sc.vproj))?;
        linear(k, p, &self.idx.qk, t, x, v(&sc.idx_qk))?;
        p.barrier();
        k.attn_prep_ex(p, t, cache.cap, 0, v(&sc.qproj), v(&sc.kproj), v(&sc.vproj), self.q_norm, self.k_norm, v(&sc.q), v(&cache.k), v(&cache.v), Some(ctrl))?;
        k.idx_prep_ex(p, t, 0, v(&sc.idx_qk), self.idx.q_ln, v(&sc.idx_q), v(&cache.idx.raw), Some(ctrl))?;
        p.barrier();
        k.idx_pool_ctrl(p, t, v(&cache.idx.raw), self.idx.k_ln, v(&cache.idx.pooled), ctrl)?;
        p.barrier();
        let nax = std::env::var("BOZEN_SPEC_NAX").map(|x| x != "0").unwrap_or(true);
        // every row still in the dense regime (nb_max bounds all rows' complete blocks): no indexer scores / top-k lists needed
        let dense = nax && nb_max <= IDX_BUDGET_BLOCKS;
        for r in 0..t {
            if skip.contains("scores") || dense { break; }
            let iq = View { buf: &sc.idx_q, offset: r * 4 * 128 * 2 };
            k.idx_scores_ex(p, nb_max, iq, v(&cache.idx.pooled), v(&cache.idx.scores[r]), Some(ctrl), r as u32)?;
        }
        if !dense { p.barrier(); }
        for r in 0..t { if skip.contains("topk") || dense { break; }
            if nax { k.idx_topk_ex(p, nb_max, 0, v(&cache.idx.scores[r]), View { buf: &cache.idx.toks_all, offset: r * cache.idx.ts * 4 }, View { buf: &cache.idx.ntoks_all, offset: r * 4 }, Some(ctrl), r as u32)?; }
            else { k.idx_topk_ex(p, nb_max, 0, v(&cache.idx.scores[r]), v(&cache.idx.toks[r]), v(&cache.idx.ntoks[r]), Some(ctrl), r as u32)?; } }
        if !dense { p.barrier(); }
        if nax {
            if !skip.contains("partial") { k.attn_sparse_ctrl(p, t, cache.cap, cache.idx.ts, v(&sc.q), v(&cache.k), v(&cache.v), v(&cache.idx.toks_all), v(&cache.idx.ntoks_all), v(&sc.attn), ctrl, v(&sc.part), dense)?; }
            p.barrier();
            k.attn_gate(p, t, v(&sc.attn), v(&sc.qproj), v(&sc.gated))?;
            p.barrier();
            linear(k, p, &self.o, t, v(&sc.gated), out)?;
            p.barrier();
            p.set_auto_barrier(true);
            return Ok(());
        }
        let parts = [&sc.part, &sc.part2, &sc.part3, &sc.part4];
        for r in 0..t {
            if skip.contains("partial") { break; }
            let qv = View { buf: &sc.q, offset: r * 256 * 2 };
            k.attn_decode_partial_ex(p, IDX_MAX_TOKS, cache.cap, qv, v(&cache.k), v(&cache.v), v(parts[r]), Some((v(&cache.idx.toks[r]), v(&cache.idx.ntoks[r]))), t * 256)?;
        }
        p.barrier();
        for r in 0..t {
            let ov = View { buf: &sc.attn, offset: r * NQ * HD * 2 };
            k.attn_decode_combine_ex(p, IDX_MAX_TOKS, v(parts[r]), ov)?;
        }
        p.barrier();
        k.attn_gate(p, t, v(&sc.attn), v(&sc.qproj), v(&sc.gated))?;
        p.barrier();
        linear(k, p, &self.o, t, v(&sc.gated), out)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}

impl AttnWeights<'_> {
    /// Sparse prefill path with one timed pass per sub-stage (profiling only).
    pub fn forward_timed(&self, k: &mut Kernels, t: usize, x: View, sc: &AttnScratch, cache: &mut KvCache, out: View, acc: &mut std::collections::BTreeMap<String, f64>) -> Result<(), String> {
        let mut tm = |k: &mut Kernels, name: &str, f: &mut dyn FnMut(&mut Kernels, &Pass) -> Result<(), String>| -> Result<(), String> {
            let p = k.begin()?; f(k, &p)?; *acc.entry(format!("attn: {name}")).or_default() += p.finish_timed()?; Ok(()) };
        let (pos0, new_len) = (cache.len, cache.len + t);
        let pf = sc.pf.as_ref().ok_or("no prefill bufs")?;
        tm(k, "q proj (+gate)", &mut |k, p| linear(k, p, &self.q, t, x, v(&sc.qproj)))?;
        tm(k, "k+v proj", &mut |k, p| { linear(k, p, &self.k, t, x, v(&sc.kproj))?; linear(k, p, &self.v, t, x, v(&sc.vproj)) })?;
        tm(k, "indexer proj", &mut |k, p| linear(k, p, &self.idx.qk, t, x, v(&sc.idx_qk)))?;
        tm(k, "prep (norm, rope, cache)", &mut |k, p| { k.attn_prep(p, t, cache.cap, pos0, v(&sc.qproj), v(&sc.kproj), v(&sc.vproj), self.q_norm, self.k_norm, v(&sc.q), v(&cache.k), v(&cache.v))?;
            k.idx_prep(p, t, pos0, v(&sc.idx_qk), self.idx.q_ln, v(&sc.idx_q), v(&cache.idx.raw))?; k.idx_pool(p, pos0 / 4, new_len / 4 - pos0 / 4, v(&cache.idx.raw), self.idx.k_ln, v(&cache.idx.pooled)) })?;
        tm(k, "indexer scores", &mut |k, p| k.idx_scores_pf(p, t, pos0, new_len / 4, pf.ss, v(&sc.idx_q), v(&cache.idx.pooled), v(&pf.scores)))?;
        tm(k, "indexer topk", &mut |k, p| k.idx_topk_pf(p, t, pos0, pf.ss, pf.ts, v(&pf.scores), v(&pf.toks), v(&pf.ntoks)))?;
        tm(k, "sparse attention", &mut |k, p| k.attn_sparse_pf(p, t, pos0, cache.cap, pf.ts, v(&sc.q), v(&cache.k), v(&cache.v), v(&pf.toks), v(&pf.ntoks), v(&sc.attn)))?;
        tm(k, "gate", &mut |k, p| k.attn_gate(p, t, v(&sc.attn), v(&sc.qproj), v(&sc.gated)))?;
        cache.len = new_len;
        tm(k, "out proj", &mut |k, p| linear(k, p, &self.o, t, v(&sc.gated), out))?;
        Ok(())
    }
}
