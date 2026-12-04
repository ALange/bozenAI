//! Tokenizer of EmbeddingGemma 2 (Gemma SentencePiece-style BPE as an HF `tokenizer.json`): spaces become `▁`, there is no
//! pre-tokenization split, characters missing from the vocabulary fall back to `<0xNN>` byte tokens, added/special tokens are
//! matched in the raw text first, and the post-processor wraps the sequence as `<bos> ... <eos>`.
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;
use std::path::Path;

pub struct GemmaTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (left, right) -> (rank, merged id)
    byte_tok: [u32; 256],
    added: Vec<(String, u32)>,               // longest first
    pub bos: u32, pub eos: u32, unk: u32,
}

const SP: char = '\u{2581}';

impl GemmaTokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("tokenizer.json");
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
        let m = &j["model"];
        if m["type"].as_str() != Some("BPE") { return Err("tokenizer.json: model type is not BPE".into()); }
        let vocab: HashMap<String, u32> = m["vocab"].as_object().ok_or("tokenizer.json: no vocab")?.iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0) as u32)).collect();
        let mut merges = HashMap::new();
        for (rank, mg) in m["merges"].as_array().ok_or("tokenizer.json: no merges")?.iter().enumerate() {
            let (a, b) = match mg { serde_json::Value::Array(p) => (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string()),
                                    s => { let s = s.as_str().unwrap_or(""); let (a, b) = s.split_once(' ').unwrap_or((s, "")); (a.to_string(), b.to_string()) } };
            if let (Some(&x), Some(&y), Some(&z)) = (vocab.get(&a), vocab.get(&b), vocab.get(&format!("{a}{b}"))) { merges.entry((x, y)).or_insert((rank as u32, z)); }
        }
        let unk = vocab.get(m["unk_token"].as_str().unwrap_or("<unk>")).copied().unwrap_or(3);
        let mut byte_tok = [unk; 256];
        for (b, t) in byte_tok.iter_mut().enumerate() { if let Some(&id) = vocab.get(&format!("<0x{b:02X}>")) { *t = id; } }
        let mut added: Vec<(String, u32)> = j["added_tokens"].as_array().map(|a| a.iter().filter(|t| t["special"].as_bool().unwrap_or(false))
            .map(|t| (t["content"].as_str().unwrap_or("").to_string(), t["id"].as_u64().unwrap_or(0) as u32)).collect()).unwrap_or_default();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let sp = |n: &str, d: u32| vocab.get(n).copied().unwrap_or(d);
        Ok(Self { bos: sp("<bos>", 2), eos: sp("<eos>", 1), unk, vocab, merges, byte_tok, added })
    }

    /// Encode `text` as `<bos> ids <eos>`, truncating the content so the whole sequence has at most `max_len` tokens.
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut body = self.encode_plain(text);
        body.truncate(max_len.saturating_sub(2));
        let mut out = Vec::with_capacity(body.len() + 2);
        out.push(self.bos); out.extend(body); out.push(self.eos);
        out
    }

    /// Ids of `text` without the `<bos>`/`<eos>` wrapper (special tokens inside the text map to their ids).
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = 0usize;
        let mut i = 0usize;
        let b = text.as_bytes();
        while i < b.len() {
            if let Some((name, id)) = self.added.iter().find(|(n, _)| !n.is_empty() && b[i..].starts_with(n.as_bytes())) {
                if rest < i { self.bpe(&text[rest..i], &mut out); }
                out.push(*id); i += name.len(); rest = i;
            } else { i += 1; while i < b.len() && (b[i] & 0xC0) == 0x80 { i += 1; } }
        }
        if rest < b.len() { self.bpe(&text[rest..], &mut out); }
        out
    }

    fn bpe(&self, s: &str, out: &mut Vec<u32>) {
        // initial symbols: one per character, `<0xNN>` byte tokens for characters outside the vocabulary
        let mut syms: Vec<u32> = Vec::with_capacity(s.len());
        let mut buf = [0u8; 4];
        for c in s.chars() {
            let c = if c == ' ' { SP } else { c };
            if let Some(&id) = self.vocab.get(c.encode_utf8(&mut buf) as &str) { syms.push(id); }
            else { for &byte in c.to_string().as_bytes() { let id = self.byte_tok[byte as usize]; if id == self.unk && syms.last() == Some(&self.unk) { continue; } syms.push(id); } }
        }
        let n = syms.len();
        if n == 0 { return; }
        // doubly linked list + min-heap of adjacent pairs keyed by (rank, left index)
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64).map(|i| if i + 1 < n as i64 { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new(); // (rank, left, left id, right id)
        for i in 0..n.saturating_sub(1) { if let Some(&(r, _)) = self.merges.get(&(syms[i], syms[i + 1])) { heap.push(Reverse((r, i, syms[i], syms[i + 1]))); } }
        while let Some(Reverse((_, l, a, bb))) = heap.pop() {
            let r = next[l];
            if !alive[l] || r < 0 || syms[l] != a || syms[r as usize] != bb { continue; }
            let r = r as usize;
            let Some(&(_, id)) = self.merges.get(&(a, bb)) else { continue };
            syms[l] = id; alive[r] = false;
            next[l] = next[r]; if next[r] >= 0 { prev[next[r] as usize] = l as i64; }
            if prev[l] >= 0 { let p = prev[l] as usize; if let Some(&(rk, _)) = self.merges.get(&(syms[p], syms[l])) { heap.push(Reverse((rk, p, syms[p], syms[l]))); } }
            if next[l] >= 0 { let q = next[l] as usize; if let Some(&(rk, _)) = self.merges.get(&(syms[l], syms[q])) { heap.push(Reverse((rk, l, syms[l], syms[q]))); } }
        }
        let mut i = 0i64;
        while i >= 0 { out.push(syms[i as usize]); i = next[i as usize]; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny tokenizer.json: `▁hello` merges from `▁`+`h`.. ; characters outside the vocabulary use the `<0xNN>` byte tokens.
    fn tiny() -> GemmaTokenizer {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("eg2_tok_test_{}_{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let mut vocab: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "\u{2581}", "h", "e", "l", "o", "he", "ll", "hell", "hello", "\u{2581}hello", "<|image|>"].iter().map(|s| s.to_string()).collect();
        for b in 0..256 { vocab.push(format!("<0x{b:02X}>")); }
        let v: serde_json::Map<String, serde_json::Value> = vocab.iter().enumerate().map(|(i, t)| (t.clone(), serde_json::json!(i))).collect();
        let tj = serde_json::json!({"model": {"type": "BPE", "vocab": v, "unk_token": "<unk>", "merges": [["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o"], ["\u{2581}", "hello"]]},
            "added_tokens": [{"id": 14, "content": "<|image|>", "special": true}, {"id": 2, "content": "<bos>", "special": true}, {"id": 1, "content": "<eos>", "special": true}]});
        std::fs::write(dir.join("tokenizer.json"), tj.to_string()).unwrap();
        GemmaTokenizer::load(&dir).unwrap()
    }

    #[test]
    fn merges_in_rank_order_and_wraps_in_bos_eos() {
        let t = tiny();
        assert_eq!(t.encode("hello", 100), vec![2, 12, 1]);          // h e l l o -> he ll o -> hell o -> hello
        assert_eq!(t.encode(" hello", 100), vec![2, 13, 1]);         // the space becomes the word-start mark and merges
    }

    #[test]
    fn unknown_characters_fall_back_to_bytes() {
        let t = tiny();
        let ids = t.encode("\u{e9}", 100);                           // é = C3 A9
        assert_eq!(ids, vec![2, 15 + 0xC3, 15 + 0xA9, 1]);
    }

    #[test]
    fn special_tokens_are_matched_in_the_raw_text_and_truncation_keeps_the_wrapper() {
        let t = tiny();
        assert_eq!(t.encode("hello<|image|>hello", 100), vec![2, 12, 14, 12, 1]);
        assert_eq!(t.encode("hello<|image|>hello", 4), vec![2, 12, 14, 1]);
        assert_eq!(t.encode("", 100), vec![2, 1]);
    }
}
