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
}
