//! Byte-level BPE tokenizer (Qwen2/3 family) + chat template. Written from scratch; reads HF `tokenizer.json`.
//! Pre-tokenization follows the model's regex by hand (no regex engine); Unicode classes use std approximations
//! (letters = alphabetic, numbers = numeric, marks = common combining ranges). Input is assumed NFC.
use std::collections::HashMap;
use std::path::Path;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_tok: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, merged id)
    added: Vec<(String, u32)>,               // added/special tokens, longest first
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    /// `\p{L}\p{M}` in the letter class (qwen4_exp) or plain `\p{L}` (qwen3_5: no combining marks).
    marks: bool,
    /// o200k-style pre-tokenizer (1-3 digit numbers, case-aware words): Inkling 2
    o200k: bool,
    /// `ignore_merges`: a piece that is itself a vocabulary entry is emitted whole (no merge walk)
    ignore_merges: bool,
}

fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; } }
    let mut enc = ['\0'; 256]; let mut dec = HashMap::new();
    for (b, c) in bs.iter().zip(&cs) { let ch = char::from_u32(*c).unwrap(); enc[*b as usize] = ch; dec.insert(ch, *b as u8); }
    (enc, dec)
}

fn is_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670
        | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0x3099..=0x309A | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F)
}
fn is_letter(c: char) -> bool { c.is_alphabetic() && !c.is_numeric() }
fn is_lm(c: char, marks: bool) -> bool { is_letter(c) || (marks && is_mark(c)) }
fn is_num(c: char) -> bool { c.is_numeric() }
fn is_nl(c: char) -> bool { c == '\r' || c == '\n' }

/// Split `s` following: (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` | \s*[\r\n]+ | \s+(?!\S) | \s+
/// `marks` selects the letter class of the model's pre-tokenizer: qwen4_exp has `[\p{L}\p{M}]+`, qwen3_5 `\p{L}+`.
pub fn pretokenize(s: &str, marks: bool) -> Vec<&str> {
    let ch: Vec<(usize, char)> = s.char_indices().collect();
    let n = ch.len();
    let at = |i: usize| ch[i].0;
    let end = |i: usize| if i < n { ch[i].0 } else { s.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = ch[i].1;
        // 1. contractions
        if c == '\'' {
            let lower = |k: usize| ch.get(k).map(|x| x.1.to_ascii_lowercase());
            let l1 = lower(i + 1); let l2 = lower(i + 2);
            let len = match (l1, l2) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
                (Some('s' | 't' | 'm' | 'd'), _) => 2,
                _ => 0,
            };
            if len > 0 { out.push(&s[at(i)..end(i + len)]); i += len; continue; }
        }
        // 2. optional prefix + letters/marks
        let mut j = i;
        if !is_nl(c) && !is_letter(c) && !is_num(c) { if i + 1 < n && is_lm(ch[i + 1].1, marks) { j = i + 1; } else if is_lm(c, marks) { j = i; } else { j = usize::MAX; } }
        else if !is_lm(c, marks) { j = usize::MAX; }
        if j != usize::MAX {
            let mut k = j; while k < n && is_lm(ch[k].1, marks) { k += 1; }
            if k > j { out.push(&s[at(i)..end(k)]); i = k; continue; }
        }
        // 3. single number
        if is_num(c) { let mut k = i + 1; out.push(&s[at(i)..end(k)]); i = k; continue; }
        // 4. optional space + symbols + newlines
        {
            let mut k = i; if c == ' ' { k += 1; }
            let st = k;
            while k < n && !ch[k].1.is_whitespace() && !is_lm(ch[k].1, marks) && !is_num(ch[k].1) { k += 1; }
            if k > st { while k < n && is_nl(ch[k].1) { k += 1; } out.push(&s[at(i)..end(k)]); i = k; continue; }
        }
        // whitespace rules
        if c.is_whitespace() {
            let mut k = i; while k < n && ch[k].1.is_whitespace() { k += 1; }
            // 5. \s*[\r\n]+ : through the last newline within the run
            if let Some(last_nl) = (i..k).rev().find(|&x| is_nl(ch[x].1)) { out.push(&s[at(i)..end(last_nl + 1)]); i = last_nl + 1; continue; }
            // 6. \s+(?!\S)
            if k == n { out.push(&s[at(i)..end(k)]); i = k; continue; }
            if k - i >= 2 { out.push(&s[at(i)..end(k - 1)]); i = k - 1; continue; }
            // 7. \s+
            out.push(&s[at(i)..end(k)]); i = k; continue;
        }
        out.push(&s[at(i)..end(i + 1)]); i += 1;
    }
    out
}

/// o200k-style split (Inkling 2's `tokenizer.json`):
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// | \p{N}{1,3} | ` ?[^\s\p{L}\p{N}]+[\r\n/]*` | \s*[\r\n]+ | \s+(?!\S) | \s+
/// Classes from std: "upper-ish" = letter that is not lowercase (Lu Lt Lm Lo) or a mark, "lower-ish" = letter that is
/// not uppercase (Ll Lm Lo) or a mark.
pub fn pretokenize_o200k(s: &str) -> Vec<&str> {
    let ch: Vec<(usize, char)> = s.char_indices().collect();
    let n = ch.len();
    let end = |i: usize| if i < n { ch[i].0 } else { s.len() };
    let up = |c: char| (is_letter(c) && !c.is_lowercase()) || is_mark(c);
    let lo = |c: char| (is_letter(c) && !c.is_uppercase()) || is_mark(c);
    let pre = |c: char| !is_nl(c) && !is_letter(c) && !is_num(c);
    // optional contraction after a letter run
    let contraction = |k: usize| -> usize {
        if k < n && ch[k].1 == '\'' {
            let l = |j: usize| ch.get(j).map(|x| x.1.to_ascii_lowercase());
            match (l(k + 1), l(k + 2)) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => return k + 3,
                (Some('s' | 't' | 'm' | 'd'), _) => return k + 2,
                _ => {}
            }
        }
        k
    };
    // alternative 1 from `j` (after the optional prefix): upper* lower+ with backtracking -> end index
    let alt1 = |j: usize| -> Option<usize> {
        let mut u = j; while u < n && up(ch[u].1) { u += 1; }
        let mut v = u;
        loop {
            if v < n && lo(ch[v].1) { let mut k = v; while k < n && lo(ch[k].1) { k += 1; } return Some(k); }
            if v == j { return None; }
            v -= 1;
            if !lo(ch[v].1) { // this char can only be upper: keep backtracking
                continue;
            }
            let k = v + 1; // lower+ = this single char (the next one is neither class, or we would have matched)
            let mut k2 = k; while k2 < n && lo(ch[k2].1) { k2 += 1; }
            return Some(k2);
        }
    };
    let alt2 = |j: usize| -> Option<usize> {
        let mut u = j; while u < n && up(ch[u].1) { u += 1; }
        if u == j { return None; }
        while u < n && lo(ch[u].1) { u += 1; }
        Some(u)
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = ch[i].1;
        // 1 / 2: letters with an optional one-char prefix (prefix tried first, then without)
        let mut hit = None;
        for alt in 0..2 {
            for &j in if pre(c) && i + 1 < n { &[1usize, 0][..] } else { &[0usize][..] } {
                let r = if alt == 0 { alt1(i + j) } else { alt2(i + j) };
                if let Some(k) = r { hit = Some(contraction(k)); break; }
            }
            if hit.is_some() { break; }
        }
        if let Some(k) = hit { out.push(&s[ch[i].0..end(k)]); i = k; continue; }
        // 3. up to three digits
        if is_num(c) { let mut k = i; while k < n && k < i + 3 && is_num(ch[k].1) { k += 1; } out.push(&s[ch[i].0..end(k)]); i = k; continue; }
        // 4. optional space + symbols (marks count as symbols here) + trailing \r \n /
        {
            let mut k = i; if c == ' ' { k += 1; }
            let st = k;
            while k < n && !ch[k].1.is_whitespace() && !is_letter(ch[k].1) && !is_num(ch[k].1) { k += 1; }
            if k > st { while k < n && (is_nl(ch[k].1) || ch[k].1 == '/') { k += 1; } out.push(&s[ch[i].0..end(k)]); i = k; continue; }
        }
        if c.is_whitespace() {
            let mut k = i; while k < n && ch[k].1.is_whitespace() { k += 1; }
            if let Some(last_nl) = (i..k).rev().find(|&x| is_nl(ch[x].1)) { out.push(&s[ch[i].0..end(last_nl + 1)]); i = last_nl + 1; continue; }
            if k == n { out.push(&s[ch[i].0..end(k)]); i = k; continue; }
            if k - i >= 2 { out.push(&s[ch[i].0..end(k - 1)]); i = k - 1; continue; }
            out.push(&s[ch[i].0..end(k)]); i = k; continue;
        }
        out.push(&s[ch[i].0..end(i + 1)]); i += 1;
    }
    out
}

impl Tokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        // Qwen4 checkpoints may ship no top-level tokenizer.json, only `tokenizer-compat/tokenizer.json`
        let path = if dir.join("tokenizer.json").is_file() { dir.join("tokenizer.json") }
                   else if dir.join("tokenizer-compat/tokenizer.json").is_file() { dir.join("tokenizer-compat/tokenizer.json") }
                   else { dir.join("tokenizer.json") };
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
        let m = &j["model"];
        let mut vocab = HashMap::new();
        let mut max_id = 0;
        for (t, id) in m["vocab"].as_object().ok_or("vocab")? { let id = id.as_u64().unwrap() as u32; vocab.insert(t.clone(), id); max_id = max_id.max(id); }
        let mut added = Vec::new();
        for a in j["added_tokens"].as_array().ok_or("added")? { let id = a["id"].as_u64().unwrap() as u32; let c = a["content"].as_str().unwrap().to_string(); max_id = max_id.max(id); added.push((c.clone(), id)); vocab.insert(c, id); }
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let mut id_to_tok = vec![String::new(); max_id as usize + 1];
        for (t, id) in &vocab { id_to_tok[*id as usize] = t.clone(); }
        let mut merges = HashMap::new();
        for (rank, mg) in m["merges"].as_array().ok_or("merges")?.iter().enumerate() {
            let (a, b) = match mg { serde_json::Value::String(s) => { let mut it = s.splitn(2, ' '); (it.next().unwrap().to_string(), it.next().unwrap_or("").to_string()) }
                                    serde_json::Value::Array(v) => (v[0].as_str().unwrap().to_string(), v[1].as_str().unwrap().to_string()), _ => return Err("merge format".into()) };
            if let (Some(&ia), Some(&ib), Some(&im)) = (vocab.get(&a), vocab.get(&b), vocab.get(&format!("{a}{b}"))) { merges.insert((ia, ib), (rank as u32, im)); }
        }
        let (byte_enc, byte_dec) = bytes_to_unicode();
        let marks = !matches!(crate::config::arch(dir), Some((crate::config::Arch::Qwen35, _)));
        let o200k = j["pre_tokenizer"].to_string().contains("\\\\p{N}{1,3}");
        let ignore_merges = m["ignore_merges"].as_bool().unwrap_or(false);
        Ok(Self { vocab, id_to_tok, merges, added, byte_enc, byte_dec, marks, o200k, ignore_merges })
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        if self.ignore_merges {
            let enc: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&enc) { out.push(id); return; }
        }
        let mut syms: Vec<u32> = piece.bytes().map(|b| self.vocab[&self.byte_enc[b as usize].to_string()]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) { if best.is_none_or(|b| rank < b.0) { best = Some((rank, i, merged)); } }
            }
            match best { Some((_, i, merged)) => { syms[i] = merged; syms.remove(i + 1); } None => break }
        }
        out.extend(syms);
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest added-token occurrence
            let hit = self.added.iter().filter_map(|(t, id)| rest.find(t.as_str()).map(|p| (p, t.len(), *id))).min_by_key(|h| (h.0, std::cmp::Reverse(h.1)));
            let (chunk, tok, next) = match hit { Some((p, l, id)) => (&rest[..p], Some(id), &rest[p + l..]), None => (rest, None, "") };
            let pieces = if self.o200k { pretokenize_o200k(chunk) } else { pretokenize(chunk, self.marks) };
            for piece in pieces { self.bpe(piece, &mut out); }
            if let Some(id) = tok { out.push(id); }
            rest = next;
        }
        out
    }

    /// Token bytes of one id (special tokens give their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.id_to_tok[id as usize];
        if self.added.iter().any(|(c, i)| *i == id && c == t) { return t.as_bytes().to_vec(); }
        t.chars().map(|c| *self.byte_dec.get(&c).unwrap_or(&b'?')).collect()
    }
    pub fn decode(&self, ids: &[u32]) -> String { String::from_utf8_lossy(&ids.iter().flat_map(|&i| self.token_bytes(i)).collect::<Vec<u8>>()).into_owned() }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Effort { Xhigh, High, Medium, Low }

impl Effort {
    /// A request's `reasoning_effort`: (thinking, effort). `none` turns thinking off.
    pub fn parse(v: &str) -> Option<(bool, Effort)> {
        Some(match v.trim() {
            "none" | "off" => (false, Effort::Low),
            "minimal" | "low" => (true, Effort::Low),
            "medium" => (true, Effort::Medium),
            "high" => (true, Effort::High),
            "xhigh" | "max" => (true, Effort::Xhigh),
            _ => return None,
        })
    }
}

/// Qwen3.8 chat template (text-only subset): optional system message, user/assistant turns, thinking mode.
pub fn chat_prompt(messages: &[(&str, &str)], thinking: bool, effort: Effort) -> String {
    use crate::chat::{py_json, split_assistant, TOOLS_ROLE};
    let instr = if !thinking { "" } else { match effort {
        Effort::Xhigh | Effort::High => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
        Effort::Low => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
        Effort::Medium => "" } };
    let tools: Vec<serde_json::Value> = messages.iter().filter(|(r, _)| *r == TOOLS_ROLE)
        .flat_map(|(_, c)| serde_json::from_str::<Vec<serde_json::Value>>(c).unwrap_or_default()).collect();
    let msgs: Vec<(&str, &str)> = messages.iter().copied().filter(|(r, _)| *r != TOOLS_ROLE).collect();
    let mut s = String::new();
    let mut rest: &[(&str, &str)] = &msgs;
    let sys = match rest.first().copied() { Some(("system", c)) => { rest = &rest[1..]; Some(c.trim()) } _ => None };
    if !tools.is_empty() {
        s += "<|im_start|>system\n";
        if !instr.is_empty() { s += instr; s += "\n\n"; }
        s += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for t in &tools { s += "\n"; s += &py_json(t); }
        s += "\n</tools>";
        s += QWEN_TOOL_INSTR;
        if let Some(c) = sys.filter(|c| !c.is_empty()) { s += "\n\n"; s += c; }
        s += "<|im_end|>\n";
    } else if let Some(c) = sys.filter(|c| !c.is_empty()) {
        s += &format!("<|im_start|>system\n{}{c}<|im_end|>\n", if instr.is_empty() { String::new() } else { format!("{instr}\n\n") });
    } else if !instr.is_empty() { s += &format!("<|im_start|>system\n{instr}<|im_end|>\n"); }
    for (i, (role, content)) in rest.iter().enumerate() {
        let base = role.split(':').next().unwrap_or(role);
        match base {
            "user" => s += &format!("<|im_start|>user\n{}<|im_end|>\n", content.trim()),
            "assistant" => {
                let (reasoning, text, calls) = split_assistant(content);
                let c = crate::reasoning::assistant_content(text).trim();
                s += &format!("<|im_start|>assistant\n<think>\n{}\n</think>\n\n{c}", reasoning.trim());
                for (j, (name, args)) in calls.iter().enumerate() {
                    s += if j > 0 { "\n<tool_call>\n<function=" } else if !c.is_empty() { "\n\n<tool_call>\n<function=" } else { "<tool_call>\n<function=" };
                    s += name; s += ">\n";
                    if let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(args) {
                        for (k, v) in &m {
                            s += "<parameter="; s += k; s += ">\n";
                            match v { serde_json::Value::String(x) => s += x, x => s += &py_json(x) }
                            s += "\n</parameter>\n";
                        }
                    }
                    s += "</function>\n</tool_call>";
                }
                s += "<|im_end|>\n";
            }
            "tool" => {
                let prev_tool = i > 0 && rest[i - 1].0.split(':').next() == Some("tool");
                let next_tool = rest.get(i + 1).map_or(false, |(r, _)| r.split(':').next() == Some("tool"));
                if !prev_tool { s += "<|im_start|>user"; }
                s += "\n<tool_response>\n"; s += content.trim(); s += "\n</tool_response>";
                if !next_tool { s += "<|im_end|>\n"; }
            }
            _ => {}
        }
    }
    s += "<|im_start|>assistant\n";
    s += if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
    s
}

/// The Qwen3.8 template's fixed tool-calling instructions (after `</tools>`).
const QWEN_TOOL_INSTR: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";


/// Retain incomplete UTF-8 across tokenizer byte fragments.
#[derive(Default)]
pub struct Utf8Stream { pending: Vec<u8> }

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8], mut emit: impl FnMut(&str)) {
        self.pending.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => { if !text.is_empty() { emit(text); } self.pending.clear(); break; }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 { emit(std::str::from_utf8(&self.pending[..valid]).unwrap()); }
                    if let Some(bad) = err.error_len() {
                        emit("�");
                        self.pending.drain(..valid + bad);
                    } else {
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_tokenizer_compat_when_there_is_no_top_level_file() {
        let dir = std::env::temp_dir().join(format!("bozen-tk-compat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        let tj = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[],"ignore_merges":true},"added_tokens":[{"id":2,"content":"<|im_start|>"}]}"#;
        assert!(Tokenizer::load(&dir).is_err(), "no tokenizer anywhere");
        std::fs::write(dir.join("tokenizer-compat/tokenizer.json"), tj).unwrap();
        let t = Tokenizer::load(&dir).expect("falls back to tokenizer-compat/tokenizer.json");
        assert!(t.ignore_merges);
        // a top-level file wins over the compat copy
        std::fs::write(dir.join("tokenizer.json"), tj.replace("\"ignore_merges\":true", "\"ignore_merges\":false")).unwrap();
        assert!(!Tokenizer::load(&dir).unwrap().ignore_merges);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn letter_class_differs_by_architecture() {
        // "e" + combining acute: a mark. qwen4_exp keeps marks inside a word, qwen3_5 splits them off.
        let s = "cafe\u{301} bar";
        let with = pretokenize(s, true);
        let without = pretokenize(s, false);
        assert_eq!(with, vec!["cafe\u{301}", " bar"]);
        assert_eq!(without, vec!["cafe", "\u{301}", " bar"]);
    }
}
