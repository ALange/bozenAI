//! Split the single reasoning block opened by the chat template.
const CLOSE: &str = "</think>";

pub fn prompt_opens_thinking(prompt: &str) -> bool {
    prompt.rfind("<think>") > prompt.rfind(CLOSE)
}

pub fn assistant_content(text: &str) -> &str {
    text.trim_start().strip_prefix("<think>")
        .and_then(|s| s.split_once(CLOSE)).map_or(text, |(_, answer)| answer.trim_start())
}

#[derive(Clone, Copy, PartialEq)]
pub enum Format { Separate, Inline }

impl Format {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "separate" => Ok(Self::Separate),
            "inline" => Ok(Self::Inline),
            _ => Err(format!("unknown reasoning format {value:?}; use separate or inline")),
        }
    }
}

pub struct ThinkSplit {
    thinking: bool,
    trim_answer: bool,
    pending: String,
    reasoning: String,
    emitted: usize,
    // Byte offset at which each generated token started, including fragmented UTF-8.
    token_starts: Vec<usize>,
    bytes: usize,
    pub reasoning_tokens: usize,
}

impl ThinkSplit {
    pub fn new(open: bool) -> Self {
        Self { thinking: open, trim_answer: false, pending: String::new(), reasoning: String::new(),
               emitted: 0, token_starts: Vec::new(), bytes: 0, reasoning_tokens: 0 }
    }

    pub fn token(&mut self, bytes: usize) {
        if self.thinking {
            self.token_starts.push(self.bytes);
            self.bytes += bytes;
        }
    }

    /// Calls emit(true, text) for reasoning and emit(false, text) for the answer.
    pub fn push(&mut self, piece: &str, mut emit: impl FnMut(bool, &str)) {
        if !self.thinking {
            self.answer(piece, emit);
            return;
        }
        self.pending.push_str(piece);
        let (end, closed) = match self.pending.find(CLOSE) {
            Some(i) => (i, true),
            None => {
                let keep = (1..CLOSE.len()).rev().find(|&n| self.pending.ends_with(&CLOSE[..n])).unwrap_or(0);
                (self.pending.len() - keep, false)
            }
        };
        self.reasoning.push_str(&self.pending[..end]);
        self.pending.drain(..end);
        // Only defer trailing whitespace. This preserves internal whitespace across token boundaries.
        let ready = self.reasoning[self.emitted..].trim_end().len();
        if ready != 0 {
            emit(true, &self.reasoning[self.emitted..self.emitted + ready]);
            self.emitted += ready;
        }
        if closed {
            self.thinking = false;
            self.reasoning_tokens = self.token_starts.partition_point(|&offset| offset < self.reasoning.len());
            self.trim_answer = true;
            let tail = std::mem::take(&mut self.pending);
            self.answer(&tail[CLOSE.len()..], emit);
        }
    }

    fn answer(&mut self, piece: &str, mut emit: impl FnMut(bool, &str)) {
        let text = if self.trim_answer { piece.trim_start() } else { piece };
        if !text.is_empty() {
            self.trim_answer = false;
            emit(false, text);
        }
    }

    pub fn finish(&mut self, truncated: bool, mut emit: impl FnMut(bool, &str)) {
        if self.thinking {
            self.reasoning.push_str(&self.pending);
            let tail = &self.reasoning[self.emitted..];
            if !tail.is_empty() { emit(true, tail); }
            self.reasoning_tokens = self.token_starts.len();
            if !truncated && !self.reasoning.is_empty() { emit(false, self.reasoning.trim()); }
        }
    }
}

/// Inkling 2 reply format (the checkpoint's `response_template`): a sequence of messages
/// `<|message_model|>[name]<|content_X|>...<|end_message|>`, ended by `<|content_model_end_sampling|>`.
/// `content_thinking` is reasoning; `content_text` / `content_tool_error` / `content_invoke_tool_text` (and the raw
/// `content_invoke_tool_json` / `content_xml` payloads) are answer text. Markers never reach the output.
pub fn prompt_uses_channels(prompt: &str) -> bool {
    prompt.contains("<|message_user|>") || prompt.contains("<|message_system|>")
}

#[derive(Clone, Copy, PartialEq)]
enum Chan { Start, Header, Thinking, Text, Tool, Out }

/// `calls`: finished `<|content_invoke_tool_json|>` messages as (header name, JSON payload).
pub struct ChannelSplit { state: Chan, pending: String, pub reasoning_tokens: usize, name: String, call: String, pub calls: Vec<(String, String)> }

impl ChannelSplit {
    pub fn new() -> Self { Self { state: Chan::Start, pending: String::new(), reasoning_tokens: 0, name: String::new(), call: String::new(), calls: Vec::new() } }
    pub fn token(&mut self, _bytes: usize) { if self.state == Chan::Thinking { self.reasoning_tokens += 1; } }
    fn marker(&mut self, m: &str) -> bool {
        let next = match m {
            "<|message_model|>" => Chan::Header,
            "<|content_thinking|>" => Chan::Thinking,
            "<|content_invoke_tool_json|>" => Chan::Tool,
            "<|content_text|>" | "<|content_tool_error|>" | "<|content_invoke_tool_text|>" | "<|content_xml|>" => Chan::Text,
            "<|end_message|>" | "<|content_model_end_sampling|>" | "<|endoftext|>" => Chan::Out,
            _ => return false,
        };
        if self.state == Chan::Tool { self.flush_call(); }
        if next == Chan::Header { self.name.clear(); }
        self.state = next;
        true
    }
    fn flush_call(&mut self) {
        let c = std::mem::take(&mut self.call);
        if !c.trim().is_empty() { self.calls.push((self.name.trim().to_string(), c)); }
    }
    fn text(&mut self, t: &str, emit: &mut impl FnMut(bool, &str)) {
        if t.is_empty() { return; }
        match self.state {
            Chan::Thinking => emit(true, t),
            Chan::Text | Chan::Start => emit(false, t),
            Chan::Header => self.name.push_str(t),
            Chan::Tool => self.call.push_str(t),
            Chan::Out => {}
        }
    }
    pub fn push(&mut self, piece: &str, mut emit: impl FnMut(bool, &str)) {
        self.pending.push_str(piece);
        loop {
            let Some(a) = self.pending.find("<|") else {
                // a trailing '<' may start a marker
                let keep = if self.pending.ends_with('<') { 1 } else { 0 };
                let cut = self.pending.len() - keep;
                let t: String = self.pending.drain(..cut).collect();
                self.text(&t, &mut emit);
                return;
            };
            let before: String = self.pending.drain(..a).collect();
            self.text(&before, &mut emit);
            // a marker is <|name|> with name in [a-z0-9_]; anything else after "<|" is ordinary text
            let name_len = self.pending[2..].bytes().take_while(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_').count();
            let rest = &self.pending[2 + name_len..];
            let closes = rest.starts_with("|>");
            let maybe = rest.is_empty() || rest == "|";
            match (closes, maybe) {
                (true, _) if name_len > 0 && name_len <= 40 => {
                    let b = name_len;
                    let m: String = self.pending.drain(..b + 4).collect();
                    if !self.marker(&m) { self.text(&m, &mut emit); }
                }
                (false, true) if name_len <= 40 => return,   // incomplete marker: wait for more text
                _ => { let t: String = self.pending.drain(..2).collect(); self.text(&t, &mut emit); }
            }
        }
    }
    pub fn finish(&mut self, mut emit: impl FnMut(bool, &str)) {
        let t = std::mem::take(&mut self.pending);
        self.text(&t, &mut emit);
        if self.state == Chan::Tool { self.flush_call(); self.state = Chan::Out; }
    }
}

/// The reply splitter a prompt needs: Inkling channels, or the single `<think>` block of the Qwen templates.
/// With `inline`, channel reasoning is wrapped in `<think>`...`</think>` inside the answer text.
pub enum Splitter { Think(ThinkSplit), Chan { s: ChannelSplit, inline: bool, open: bool }, Xml { t: ThinkSplit, x: XmlTools } }

/// Qwen tool calls in the answer: `<tool_call>..</tool_call>` blocks are held back from the content and collected as
/// (name, `{"name":..,"args":{param: raw string}}`); the server types the values from the tool schemas.
#[derive(Default)]
pub struct XmlTools { pend: String, inside: bool, pub calls: Vec<(String, String)> }

const TC_OPEN: &str = "<tool_call>";
const TC_CLOSE: &str = "</tool_call>";

impl XmlTools {
    pub fn push(&mut self, piece: &str, mut emit: impl FnMut(&str)) {
        self.pend.push_str(piece);
        loop {
            if self.inside {
                let Some(i) = self.pend.find(TC_CLOSE) else { return };
                let blk: String = self.pend.drain(..i + TC_CLOSE.len()).collect();
                self.add(&blk);
                self.inside = false;
                continue;
            }
            if let Some(i) = self.pend.find(TC_OPEN) {
                // text before the call (its trailing whitespace is the separator the template puts there)
                let before = self.pend[..i].trim_end().to_string();
                if !before.is_empty() { emit(&before); }
                self.pend.drain(..i + TC_OPEN.len());
                self.inside = true;
                continue;
            }
            // hold back a possible start of the tag and trailing whitespace
            let keep = (1..TC_OPEN.len()).rev().find(|&n| self.pend.ends_with(&TC_OPEN[..n])).unwrap_or(0);
            let body = &self.pend[..self.pend.len() - keep];
            let cut = body.trim_end().len();
            if cut > 0 { let out = self.pend[..cut].to_string(); emit(&out); self.pend.drain(..cut); }
            return;
        }
    }
    fn add(&mut self, blk: &str) -> bool {
        match crate::chat::parse_qwen_call(blk) {
            Some((name, params)) => {
                let args: serde_json::Map<String, serde_json::Value> = params.into_iter().map(|(k, v)| (k, serde_json::Value::String(v))).collect();
                self.calls.push((name.clone(), serde_json::json!({"name": name, "args": args}).to_string()));
                true
            }
            None => false,
        }
    }
    pub fn finish(&mut self, mut emit: impl FnMut(&str)) {
        let rest = std::mem::take(&mut self.pend);
        if self.inside {
            // cut off inside a call: keep it if it parses, else return the raw text
            if !self.add(&rest) { emit(&format!("{TC_OPEN}{rest}")); }
            self.inside = false;
        } else if !rest.is_empty() { emit(&rest); }
    }
}

impl Splitter {
    pub fn for_prompt(prompt: &str, inline: bool) -> Self {
        Self::new(prompt_opens_thinking(prompt), prompt_uses_channels(prompt), inline)
    }
    /// `open`: the prompt opened a `<think>` block; `chan`: Inkling channel replies.
    pub fn new(open: bool, chan: bool, inline: bool) -> Self {
        if chan { Self::Chan { s: ChannelSplit::new(), inline, open: false } } else { Self::Think(ThinkSplit::new(open)) }
    }
    /// Collect Qwen `<tool_call>` XML from the answer (requests that declare tools; no effect on channel replies).
    pub fn with_xml_tools(self) -> Self { match self { Self::Think(t) => Self::Xml { t, x: XmlTools::default() }, s => s } }
    pub fn channels(&self) -> bool { matches!(self, Self::Chan { .. }) }
    pub fn token(&mut self, bytes: usize) { match self { Self::Think(t) | Self::Xml { t, .. } => t.token(bytes), Self::Chan { s, .. } => s.token(bytes) } }
    pub fn reasoning_tokens(&self) -> usize { match self { Self::Think(t) | Self::Xml { t, .. } => t.reasoning_tokens, Self::Chan { s, .. } => s.reasoning_tokens } }
    /// Tool calls of the reply: (function name, JSON payload `{"name":..,"args":{..}}`; Qwen XML args are raw strings).
    pub fn tool_calls(&self) -> &[(String, String)] { match self { Self::Think(_) => &[], Self::Chan { s, .. } => &s.calls, Self::Xml { x, .. } => &x.calls } }
    pub fn push(&mut self, piece: &str, mut emit: impl FnMut(bool, &str)) {
        match self {
            Self::Think(t) => t.push(piece, emit),
            Self::Xml { t, x } => t.push(piece, |r, txt| if r { emit(true, txt) } else { x.push(txt, |a| emit(false, a)) }),
            Self::Chan { s, inline: false, .. } => s.push(piece, emit),
            Self::Chan { s, inline: true, open } => s.push(piece, |r, t| {
                if r && !*open { *open = true; emit(false, "<think>\n"); }
                if !r && *open { *open = false; emit(false, "\n</think>\n\n"); }
                emit(false, t);
            }),
        }
    }
    pub fn finish(&mut self, truncated: bool, mut emit: impl FnMut(bool, &str)) {
        match self {
            Self::Think(t) => t.finish(truncated, emit),
            Self::Xml { t, x } => {
                t.finish(truncated, |r, txt| if r { emit(true, txt) } else { x.push(txt, |a| emit(false, a)) });
                x.finish(|a| emit(false, a));
            }
            Self::Chan { s, inline, open } => {
                let (inl, op) = (*inline, open);
                s.finish(|r, t| { if inl { emit(false, t) } else { emit(r, t) } });
                if inl && *op { *op = false; emit(false, "\n</think>"); }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn split(parts: &[&str], open: bool, truncated: bool) -> (String, String, usize) {
        let mut s = ThinkSplit::new(open);
        let (mut r, mut a) = (String::new(), String::new());
        let mut emit = |thinking, text: &str| if thinking { r.push_str(text) } else { a.push_str(text) };
        for part in parts { s.token(part.len()); s.push(part, &mut emit); }
        s.finish(truncated, &mut emit);
        (r,a,s.reasoning_tokens)
    }
    #[test]
    fn qwen_xml_tools() {
        let full = "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nKraków\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=f>\n</function>\n</tool_call>";
        for i in 0..=full.len() {
            if !full.is_char_boundary(i) { continue; }
            let mut sp = Splitter::new(false, false, false).with_xml_tools();
            let mut a = String::new();
            for part in [&full[..i], &full[i..]] { sp.push(part, |r, t| { assert!(!r); a.push_str(t) }); }
            sp.finish(false, |_, t| a.push_str(t));
            assert_eq!(a, "Let me check.");
            let c = sp.tool_calls();
            assert_eq!(c.len(), 2, "split at {i}");
            assert_eq!(c[0].1, r#"{"name":"get_weather","args":{"city":"Kraków"}}"#);
            assert_eq!(c[1].0, "f");
        }
        let mut sp = Splitter::new(false, false, false).with_xml_tools();
        let mut a = String::new();
        sp.push("a < b <tool", |_, t| a.push_str(t)); sp.push("box>", |_, t| a.push_str(t)); sp.finish(false, |_, t| a.push_str(t));
        assert_eq!(a, "a < b <toolbox>");
        assert!(sp.tool_calls().is_empty());
    }
    #[test]
    fn every_boundary() {
        let full = "one two \n</think> \nanswer </think>";
        for i in 0..=full.len() {
            let (r,a,_) = split(&[&full[..i], &full[i..]], true, false);
            assert_eq!(r,"one two"); assert_eq!(a,"answer </think>");
        }
        assert_eq!(split(&["one"," two","</th","ink>","answer"],true,false).2,2);
    }
    #[test]
    fn end_conditions() {
        assert_eq!(split(&["x</th"],true,true),("x</th".into(),"".into(),1));
        assert_eq!(split(&["hello"],true,false),("hello".into(),"hello".into(),1));
        assert_eq!(split(&["x</think>"],false,false),("".into(),"x</think>".into(),0));
        assert!(prompt_opens_thinking("</think><think>\n"));
        assert!(!prompt_opens_thinking("<think></think>\n"));
        assert_eq!(assistant_content("<think>old</think> yes"),"yes");
        assert_eq!(assistant_content("literal </think>"),"literal </think>");
    }
    #[test]
    fn inkling_channels() {
        let full = "<|message_model|><|content_thinking|>plan it<|end_message|><|message_model|><|content_text|>Hi <b> a<|x|b<|end_message|><|content_model_end_sampling|>";
        for i in 0..=full.len() {
            if !full.is_char_boundary(i) { continue; }
            let mut c = ChannelSplit::new();
            let (mut r, mut a) = (String::new(), String::new());
            let mut emit = |th: bool, t: &str| if th { r.push_str(t) } else { a.push_str(t) };
            c.push(&full[..i], &mut emit); c.push(&full[i..], &mut emit); c.finish(&mut emit);
            assert_eq!(r, "plan it"); assert_eq!(a, "Hi <b> a<|x|b");
        }
        assert!(prompt_uses_channels("<|message_user|><|content_text|>hi<|end_message|>"));
        assert!(!prompt_uses_channels("<|im_start|>user"));
    }
    #[test]
    fn inkling_tool_calls() {
        let full = "<|message_model|><|content_thinking|>use the tool<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Krak\u{f3}w\"}}<|end_message|><|content_model_end_sampling|>";
        for i in 0..=full.len() {
            if !full.is_char_boundary(i) { continue; }
            let mut c = ChannelSplit::new();
            let (mut r, mut a) = (String::new(), String::new());
            let mut emit = |th: bool, t: &str| if th { r.push_str(t) } else { a.push_str(t) };
            c.push(&full[..i], &mut emit); c.push(&full[i..], &mut emit); c.finish(&mut emit);
            assert_eq!(r, "use the tool"); assert_eq!(a, "");
            assert_eq!(c.calls, vec![("get_weather".to_string(), "{\"name\":\"get_weather\",\"args\":{\"city\":\"Krak\u{f3}w\"}}".to_string())]);
        }
    }
}
