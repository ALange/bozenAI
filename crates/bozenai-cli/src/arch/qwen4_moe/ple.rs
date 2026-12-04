//! PLE (per-layer n-gram embedding) layer: CPU-side hashing + quantized row gather, GPU-side gate / short conv.
use super::gdn::{linear, PAD};
use super::hc::{H, HC};
use crate::Store;
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

const NGRAM: usize = 3;
const HEADS_PER_NGRAM: usize = 8;
const NHEADS: usize = (NGRAM - 1) * HEADS_PER_NGRAM;
const ROW_DIM: usize = H / NHEADS; // 128
const DIL: usize = 3;
pub const EOS: i64 = 248044;
const MASK64: u128 = (1u128 << 64) - 1;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(0x9E3779B97F4A7C15);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D049BB133111EB);
    v ^ (v >> 31)
}
fn is_prime(v: u64) -> bool {
    if v < 2 { return false; }
    if v % 2 == 0 { return v == 2; }
    let mut d = 3; while d * d <= v { if v % d == 0 { return false; } d += 2; }
    true
}
fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count { p += 1; while !is_prime(p) { p += 1; } }
    p
}
pub fn bf16_bits(x: f32) -> u16 { let b = x.to_bits(); (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16 }

pub struct PleTable<'a> {
    st: &'a Store, mult: [i64; NGRAM], sizes: Vec<u64>, offsets: Vec<u64>, shard_offsets: Vec<u64>, layer: usize,
    /// bits per code (4 or 6) and scale groups per row of the quantized n-gram tables
    bits: usize, groups: usize,
    shards: Vec<(&'a [u8], &'a [u8], &'a [u8])>,   // (weights, scales, biases) of every shard, resolved once
}
impl<'a> PleTable<'a> {
    pub fn new(st: &'a Store, layer: usize, vocab: u64, ple_index: usize, seed: u64, base: u64) -> Self {
        let max_long: u64 = (1u64 << 63) - 1;
        let half_bound = std::cmp::max(1, (max_long / vocab) / 2);
        let base_seed = seed + 10007 * ple_index as u64;
        let mut mult = [0i64; NGRAM];
        for i in 0..NGRAM {
            let value = ((base_seed as u128 + 0x9E3779B97F4A7C15u128 * (i as u128 + 1)) & MASK64) as u64;
            mult[i] = (2 * (splitmix64(value) % half_bound) + 1) as i64;
        }
        let (mut sizes, mut offsets, mut total) = (Vec::new(), Vec::new(), 0u64);
        for h in 0..NHEADS {
            let size = nth_prime_after(base - 1, ple_index * NHEADS + h + 1);
            sizes.push(size); offsets.push(total); total += size;
        }
        let padded = total.div_ceil(512) * 512;   // make_ngram_vocab_size_divisible_by
        let (b, rem) = (padded / 128, padded % 128);
        let mut shard_offsets = vec![0u64];
        for i in 0..128u64 { let last = *shard_offsets.last().unwrap(); shard_offsets.push(last + b + if i < rem { 1 } else { 0 }); }
        let shards = (0..128).map(|i| {
            let name = format!("language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{i}");
            (st.ck.bytes(&st.ck.tensors[&format!("{name}.weight")]), st.ck.bytes(&st.ck.tensors[&format!("{name}.scales")]), st.ck.bytes(&st.ck.tensors[&format!("{name}.biases")]))
        }).collect();
        // the checkpoint carries the table geometry: refuse a layout the hashing above does not reproduce
        let i64s = |name: &str| -> Vec<i64> { st.ck.bytes(&st.ck.tensors[&format!("language_model.model.layers.{layer}.ple.ple_embedding.{name}")]).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect() };
        assert_eq!(i64s("ngram_heads_vocab_sizes"), sizes.iter().map(|&x| x as i64).collect::<Vec<_>>(), "PLE head sizes differ from the checkpoint");
        assert_eq!(i64s("layer_multipliers"), mult.to_vec(), "PLE hash multipliers differ from the checkpoint");
        let t0 = &st.ck.tensors[&format!("language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.0.weight")];
        let t1 = &st.ck.tensors[&format!("language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.0.scales")];
        let (bits, groups) = (t0.shape[1] * 32 / ROW_DIM, t1.shape[1]);
        assert!(bits == 4 || bits == 6, "PLE n-gram tables: {bits}-bit codes are not supported (4 or 6)");
        Self { st, mult, sizes, offsets, shard_offsets, layer, bits, groups, shards }
    }

    /// History-extended token ids -> per-position 16 global row ids (for the last `t` positions).
    pub fn row_ids(&self, history: &[i64]) -> Vec<Vec<u64>> {
        let n = history.len();
        let mut prev_eos_inc = vec![-1i64; n]; let mut cur = -1;
        for i in 0..n { if history[i] == EOS { cur = i as i64; } prev_eos_inc[i] = cur; }
        let shifted = |shift: usize, i: usize| -> i64 {
            if shift == 0 { return history[i]; }
            let prev_eos = if i == 0 { -1 } else { prev_eos_inc[i - 1] };
            let pos_in_seg = i as i64 - (prev_eos + 1);
            if pos_in_seg >= shift as i64 && i >= shift { history[i - shift] } else { EOS }
        };
        (0..n).map(|i| {
            let mut ids = Vec::with_capacity(NHEADS);
            for ngram in 2..=NGRAM {
                let start = (ngram - 2) * HEADS_PER_NGRAM;
                let mut mixed = shifted(0, i).wrapping_mul(self.mult[0]);
                for pos in 1..ngram { mixed ^= shifted(pos, i).wrapping_mul(self.mult[pos]); }
                for h in 0..HEADS_PER_NGRAM { ids.push((mixed as u64 % self.sizes[start + h]) + self.offsets[start + h]); }
            }
            ids
        }).collect()
    }

    /// Dequantize one 128-wide row (4- or 6-bit codes, `ng` scale groups) of global row `r` into bf16 bits.
    fn row(shard_offsets: &[u64], shards: &[(&[u8], &[u8], &[u8])], bits: usize, ng: usize, r: u64, out: &mut [u16]) {
        let shard = match shard_offsets.binary_search(&r) { Ok(i) => i, Err(i) => i - 1 }.min(127);
        let local = (r - shard_offsets[shard]) as usize;
        let (w, s, b) = shards[shard];
        let row_bytes = ROW_DIM * bits / 8;
        let wr = &w[local * row_bytes..(local + 1) * row_bytes];
        let (sg, bg) = (&s[local * ng * 2..(local * ng + ng) * 2], &b[local * ng * 2..(local * ng + ng) * 2]);
        for i in 0..ROW_DIM {
            let bit = i * bits; let (byte, sh) = (bit / 8, bit % 8);
            let v = (wr[byte] as u32 | ((*wr.get(byte + 1).unwrap_or(&0) as u32) << 8)) >> sh & ((1u32 << bits) - 1);
            let g = i / (ROW_DIM / ng);
            let sc = f32::from_bits((u16::from_le_bytes([sg[g * 2], sg[g * 2 + 1]]) as u32) << 16);
            let bi = f32::from_bits((u16::from_le_bytes([bg[g * 2], bg[g * 2 + 1]]) as u32) << 16);
            out[i] = bf16_bits(sc * v as f32 + bi);
        }
    }

    /// Fill `dst` ([t, 2048] bf16) for the tokens, given the previous 2 tokens of context. Returns the new context.
    pub fn gather(&self, ids: &[u32], ctx: [i64; 2], dst: &mut [u16]) -> [i64; 2] {
        let mut history: Vec<i64> = ctx.to_vec();
        history.extend(ids.iter().map(|&x| x as i64));
        let rows = self.row_ids(&history);
        let rows = &rows[2..];
        let nthreads = if rows.len() >= 64 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16) } else { 1 };
        let per = rows.len().div_ceil(nthreads).max(1);
        let (so, shards, bits, ng) = (&self.shard_offsets[..], &self.shards[..], self.bits, self.groups);
        std::thread::scope(|sc| {
            for (ci, dchunk) in dst[..rows.len() * H].chunks_mut(per * H).enumerate() {
                let rchunk = &rows[ci * per..((ci + 1) * per).min(rows.len())];
                sc.spawn(move || {
                    for (t, r) in rchunk.iter().enumerate() {
                        for (h, &row) in r.iter().enumerate() { Self::row(so, shards, bits, ng, row, &mut dchunk[t * H + h * ROW_DIM..t * H + (h + 1) * ROW_DIM]); }
                    }
                });
            }
        });
        [history[history.len() - 2], history[history.len() - 1]]
    }
}

/// Everything the GPU needs to gather PLE rows for a decode token without the CPU.
pub struct PleGpu { pub tab: Buffer, pub shard_ptrs: Buffer, pub ctx: Buffer, pub keep: Vec<Buffer> }

impl PleTable<'_> {
    pub fn gpu(&self, dev: &Device) -> Result<PleGpu, String> {
        let mut tab: Vec<i64> = Vec::new();
        tab.extend(self.mult); tab.push(EOS);
        tab.extend(self.sizes.iter().map(|&x| x as i64)); tab.extend(self.offsets.iter().map(|&x| x as i64)); tab.extend(self.shard_offsets.iter().map(|&x| x as i64));
        tab.push(self.bits as i64); tab.push(self.groups as i64);
        assert_eq!(tab.len(), 4 + 16 + 16 + 129 + 2);
        let tb = dev.buffer_from_bytes(&tab.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut keep: Vec<Buffer> = Vec::new(); let mut slot_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut tens: Vec<i64> = Vec::new();
        for sh in 0..128 {
            let name = format!("language_model.model.layers.{}.ple.ple_embedding.ngram_embedding.shards.{sh}", self.layer);
            for suf in ["weight", "scales", "biases"] {
                let t = &self.st.ck.tensors[&format!("{name}.{suf}")];
                let slot = *slot_of.entry(t.shard).or_insert_with(|| { keep.push(self.st.shard_buffer(t.shard).clone()); keep.len() - 1 });
                tens.push(slot as i64); tens.push(t.offset as i64);
            }
        }
        assert!(keep.len() <= 10, "PLE tables span {} shard files", keep.len());
        let pb = dev.buffer_from_bytes(&tens.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let ctx = dev.alloc(16)?;
        Ok(PleGpu { tab: tb, shard_ptrs: pb, ctx, keep })
    }
}

pub struct PleWeights<'a> { pub key_proj: QWeight<'a>, pub value_proj: QWeight<'a>, pub norm_key: View<'a>, pub norm_query: View<'a>, pub norm_conv: View<'a>, pub conv_w: View<'a> }
impl<'a> PleWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        Ok(Self { key_proj: st.qweight(&format!("{pre}.key_proj"))?, value_proj: st.qweight(&format!("{pre}.value_proj"))?, norm_key: st.view(&format!("{pre}.norm_key.weight"))?,
                  norm_query: st.view(&format!("{pre}.norm_query.weight"))?, norm_conv: st.view(&format!("{pre}.norm_conv.weight"))?, conv_w: st.view(&format!("{pre}.conv1d.weight"))? })
    }
}

pub struct PleScratch { pub emb: Buffer, pub keys_raw: Buffer, pub keys: Buffer, pub values: Buffer, pub queries: Buffer, pub gated: Buffer, pub normed: Buffer, pub delta: Buffer }
impl PleScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD; let a = |n: usize| dev.alloc(n * 2);
        Ok(Self { emb: a(r * H)?, keys_raw: a(r * HC * H)?, keys: a(r * HC * H)?, values: a(r * H)?, queries: a(r * HC * H)?, gated: a(r * HC * H)?, normed: a(r * HC * H)?, delta: a(r * HC * H)? })
    }
}
pub struct PleState { pub conv: [Buffer; 2], pub cur: usize, pub ctx: [i64; 2], pub conv_mid: Buffer, pub save_mid: bool, pub nmid: usize }
impl PleState {
    pub fn new(dev: &Device) -> Result<Self, String> {
        let s = Self { conv: [dev.alloc(3 * DIL * HC * H * 2)?, dev.alloc(3 * DIL * HC * H * 2)?], cur: 0, ctx: [EOS, EOS], conv_mid: dev.alloc(super::gdn::MAX_MID * 3 * DIL * HC * H * 2)?, save_mid: false, nmid: 1 };
        s.zero(); Ok(s)
    }
    pub fn zero(&self) { for b in &self.conv { unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(b), 0, 3 * DIL * HC * H * 2) } } }
}
fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl PleWeights<'_> {
    /// Computes delta = ple(hidden) into `sc.delta` ([t, 4H]); caller adds it to hidden. `sc.emb` must already hold the gathered rows.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, hidden: View, sc: &PleScratch, st: &mut PleState) -> Result<(), String> {
        linear(k, p, &self.key_proj, t, v(&sc.emb), v(&sc.keys_raw))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, v(&sc.keys_raw), self.norm_key, v(&sc.keys))?;
        linear(k, p, &self.value_proj, t, v(&sc.emb), v(&sc.values))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, hidden, self.norm_query, v(&sc.queries))?;
        k.ple_gated(p, t, H, HC, v(&sc.keys), v(&sc.queries), v(&sc.values), v(&sc.gated))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, v(&sc.gated), self.norm_conv, v(&sc.normed))?;
        let (cin, cout) = (st.cur, 1 - st.cur);
        k.ple_conv(p, t, HC * H, v(&sc.normed), v(&st.conv[cin]), self.conv_w, v(&sc.gated), v(&sc.delta), v(&st.conv[cout]), if st.save_mid { Some(v(&st.conv_mid)) } else { None }, st.nmid)?;
        st.cur = cout;
        Ok(())
    }
}
