//! Qwen3.5 full-attention layer (16 of the 64 decoder layers: every 4th).
use super::*;
use super::model::VERIFY_ROWS;

/// K-chunks the multi-row verify partials are sized for: 2048 * 128 = 262k context (the model's native window), so
/// speculative verify reads the KV once per round at every context (~250 MB of fp32 partials).
pub const ATTN_ROWS_CHUNKS: usize = 2048;
use kernels::qwen35::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub struct AttnWeights<'a> { pub q: QWeight<'a>, pub k: QWeight<'a>, pub v: QWeight<'a>, pub o: QWeight<'a>, pub q_norm: View<'a>, pub k_norm: View<'a> }

impl<'a> AttnWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        let p = format!("{pre}.self_attn");
        Ok(Self { q: st.qweight(&format!("{p}.q_proj"))?, k: st.qweight(&format!("{p}.k_proj"))?,
                  v: st.qweight(&format!("{p}.v_proj"))?, o: st.qweight(&format!("{p}.o_proj"))?,
                  q_norm: st.view(&format!("{p}.q_norm.weight"))?, k_norm: st.view(&format!("{p}.k_norm.weight"))? })
    }
}

/// K and V each [NKV][cap][HD] bf16.
pub struct KvCache { pub k: Buffer, pub v: Buffer, pub cap: usize, pub len: usize }
impl KvCache {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        Ok(Self { k: dev.alloc(NKV * cap * HD * 2)?, v: dev.alloc(NKV * cap * HD * 2)?, cap, len: 0 })
    }
    pub fn reset(&mut self) { self.len = 0; }
}

pub struct AttnScratch { pub qproj: Buffer, pub kproj: Buffer, pub vproj: Buffer, pub q: Buffer, pub attn: Buffer, pub gated: Buffer,
                         /// split-K partials for one decode row: [NKV][chunks][NGT][HD+2] fp32 (chunks sized for 262k tokens)
                         pub part: Buffer,
                         /// multi-row verify partials: [NKV][CHUNKS][VERIFY_ROWS][NGT][HD+2] fp32 (CHUNKS = 2048 covers
                         /// 262k context; ~250 MB)
                         pub part_rows: Buffer }
impl AttnScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        Ok(Self { qproj: dev.alloc(max_t * NQ * 2 * HD * 2)?, kproj: dev.alloc(max_t * NKV * HD * 2)?, vproj: dev.alloc(max_t * NKV * HD * 2)?,
                  q: dev.alloc(max_t * NQ * HD * 2)?, attn: dev.alloc(max_t * NQ * HD * 2)?, gated: dev.alloc(max_t * NQ * HD * 2)?,
                  part: dev.alloc(NKV * 2048 * (NQ / NKV) * (HD + 2) * 4)?,
                  part_rows: dev.alloc(NKV * ATTN_ROWS_CHUNKS * VERIFY_ROWS * (NQ / NKV) * (HD + 2) * 4)? })
    }
}

impl AttnWeights<'_> {
    /// x: [t, H] bf16 (normed). out: [t, H]. Appends t positions to `cache`.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &AttnScratch, cache: &mut KvCache, out: View) -> Result<(), String> {
        assert!(cache.len + t <= cache.cap);
        let pos0 = cache.len;
        if qvnax_route(&self.q, t) && k.qvnax_group(p, &[self.q, self.k, self.v], false, t, x, &[v(&sc.qproj), v(&sc.kproj), v(&sc.vproj)])? {
            // verify rows: q + k + v in one packed dispatch (Kernels::pack_verify)
        } else {
            linear(k, p, &self.q, t, x, v(&sc.qproj))?;
            if t >= GEMM_MIN_T || t > 1 { linear(k, p, &self.k, t, x, v(&sc.kproj))?; linear(k, p, &self.v, t, x, v(&sc.vproj))?; }
            else { k.qmv2(p, &self.k, &self.v, t, x, v(&sc.kproj), v(&sc.vproj))?; }
        }
        k.attn_prep(p, t, cache.cap, pos0, ROPE_THETA, EPS, v(&sc.qproj), v(&sc.kproj), v(&sc.vproj), self.q_norm, self.k_norm,
                    v(&sc.q), v(&cache.k), v(&cache.v))?;
        let scale = (HD as f32).powf(-0.5) * std::f32::consts::LOG2_E;   // softmax runs in log2 space
        if t >= FLASH_MIN_T { k.attn_flash(p, t, cache.cap, pos0, scale, v(&sc.q), v(&cache.k), v(&cache.v), v(&sc.attn))?; }
        else if std::env::var("Q35_ATTN_SIMPLE").is_ok() {   // reference kernel (diagnostics)
            k.attn_simple(p, t, cache.cap, pos0, scale, v(&sc.q), v(&cache.k), v(&cache.v), v(&sc.attn))?;
        }
        else if t <= VERIFY_ROWS && std::env::var("Q35_NO_GQA").is_err() {
            // (<= 5 rows = <= 30 query rows: the 32-row tile. A 64-row tile with the hi/lo P split needs 33.5 KB of
            // threadgroup memory, over the 32 KB limit — so 6..15-row prompts stay on the kernels below)
            // decode (1 row) and verify (2..=10 rows): tensor-unit GQA split-K attention, each K/V block read once for
            // all 6 q heads and all rows (2.4x the SIMT decode kernel at 262k; extra verify rows ~free)
            let part = if t == 1 { v(&sc.part) } else { v(&sc.part_rows) };
            k.attn_gqa(p, pos0, t, cache.cap, scale, v(&sc.q), v(&cache.k), v(&cache.v), part, v(&sc.attn))?;
        }
        else if t > 1 && pos0 + t <= ATTN_ROWS_CHUNKS * 128 {
            // all verify rows in ONE dispatch pair: every K/V line is read once and shared by the rows (the per-row
            // loop re-read the whole KV per row, which is what capped speculation at ~16k context)
            k.attn_decode_rows(p, pos0, t, cache.cap, scale, v(&sc.q), t, v(&cache.k), v(&cache.v), v(&sc.part_rows), v(&sc.attn))?;
        } else {
            // single decode row, or a verify batch beyond the partial buffer's 16k chunk budget: one row per pass.
            // The q view must carry the row offset (the kernel indexes heads by QS*HD and rows by the view offset).
            let part = View { buf: &sc.part, offset: 0 };
            for r in 0..t {
                let out = View { buf: &sc.attn, offset: r * NQ * HD * 2 };
                k.attn_decode(p, pos0 + r + 1, cache.cap, scale, View { buf: &sc.q, offset: r * HD * 2 }, t, v(&cache.k), v(&cache.v), part, out)?;
            }
        }
        k.attn_gate(p, t, v(&sc.attn), v(&sc.qproj), v(&sc.gated))?;
        cache.len += t;
        linear(k, p, &self.o, t, v(&sc.gated), out)?;
        Ok(())
    }
}
