//! Qwen4 chat template (the HF `chat_template` of Qwen4-35B-A3B, as shipped in llama.cpp PR #33626; the reference copy is
//! `oracle/qwen4_chat_template.jinja`). It differs from the Qwen3.5 / Flash Next template in several places:
//!   * the system block always carries `Reasoning effort is set to <xhigh|high|low|off>.`; tool declarations follow in the same block;
//!   * thinking is compact: `<think>reasoning</think>answer`, the generation prompt ends in `<think>` (or `<think></think>` when off);
//!   * system / user content is not trimmed, assistant reasoning and content are;
//!   * several tool calls are concatenated without separators and follow the content directly;
//!   * a tool result is its own `tool` turn (`<|im_start|>tool\n...\n<|im_end|>`), not a wrapped user turn.
//! Not reproduced (the template documents them as compatibility limits): reordering of tool results by `tool_call_id`
//! (they stay in request order) and media placeholders (no vision path for Qwen4 yet).
//! `cargo test` renders `oracle/qwen4_chat_golden.json` (made by `oracle/dump_qwen4_chat.py` from the template itself).
use crate::chat::{py_json, split_assistant, TOOLS_ROLE};
use crate::tokenizer::Effort;
use serde_json::{json, Value};

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// The template's tool spec normalisation: a bare function schema is wrapped as `{"type": "function", "function": ...}`.
fn tool_spec(t: &Value) -> Value {
    match t.get("function") {
        Some(_) if t.get("type").and_then(Value::as_str) == Some("function") => t.clone(),
        Some(f) => json!({"type": "function", "function": f}),
        None => json!({"type": "function", "function": t}),
    }
}

pub fn effort_name(thinking: bool, effort: Effort) -> &'static str {
    if !thinking { return "off"; }
    match effort { Effort::Xhigh => "xhigh", Effort::High | Effort::Medium => "high", Effort::Low => "low" }
}

pub fn chat_prompt(messages: &[(&str, &str)], thinking: bool, effort: Effort) -> String {
    let tools: Vec<Value> = messages.iter().filter(|(r, _)| *r == TOOLS_ROLE)
        .flat_map(|(_, c)| serde_json::from_str::<Vec<Value>>(c).unwrap_or_default()).collect();
    let eff = effort_name(thinking, effort);
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {eff}.");
    if !tools.is_empty() {
        s += "\n\n"; s += TOOLS_HEAD;
        for t in &tools { s += &py_json(&tool_spec(t)); s += "\n"; }
        s += TOOLS_TAIL;
    }
    s += "<|im_end|>\n";
    for (role, content) in messages.iter().filter(|(r, _)| *r != TOOLS_ROLE) {
        match role.split(':').next().unwrap_or(role) {
            "system" | "developer" => { s += "<|im_start|>system\n"; s += content; s += "<|im_end|>\n"; }
            "user" => { s += "<|im_start|>user\n"; s += content; s += "<|im_end|>\n"; }
            "assistant" => {
                let (reasoning, text, calls) = split_assistant(content);
                let text = crate::reasoning::assistant_content(text).trim();
                s += "<|im_start|>assistant\n<think>"; s += reasoning.trim(); s += "</think>"; s += text;
                for (name, args) in calls {
                    s += "<tool_call>\n<function="; s += name; s += ">\n";
                    if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(args) {
                        for (k, v) in &m {
                            s += "<parameter="; s += k; s += ">\n";
                            match v { Value::String(x) => s += x, x => s += &py_json(x) }
                            s += "\n</parameter>\n";
                        }
                    }
                    s += "</function>\n</tool_call>";
                }
                s += "<|im_end|>\n";
            }
            "tool" => { s += "<|im_start|>tool\n"; s += content; s += "\n<|im_end|>\n"; }
            _ => {}
        }
    }
    s += "<|im_start|>assistant\n<think>";
    if !thinking { s += "</think>"; }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_official_template() {
        let cases: Vec<Value> = serde_json::from_str(include_str!("../../../../../oracle/qwen4_chat_golden.json")).expect("golden json");
        assert!(cases.len() >= 8);
        for c in &cases {
            let thinking = c["thinking"].as_bool().unwrap();
            let effort = match c["effort"].as_str().unwrap() { "xhigh" => Effort::Xhigh, "low" => Effort::Low, _ => Effort::High };
            let msgs: Vec<(String, String)> = c["bozen"].as_array().unwrap().iter()
                .map(|m| (m[0].as_str().unwrap().to_string(), m[1].as_str().unwrap().to_string())).collect();
            let refs: Vec<(&str, &str)> = msgs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
            let got = chat_prompt(&refs, thinking, effort);
            assert_eq!(got, c["expected"].as_str().unwrap(), "case {:?}", c["name"]);
        }
    }

    #[test]
    fn thinking_state_is_visible_to_the_reply_splitter() {
        let msgs = [("user", "hi")];
        assert!(crate::reasoning::prompt_opens_thinking(&chat_prompt(&msgs, true, Effort::High)));
        assert!(!crate::reasoning::prompt_opens_thinking(&chat_prompt(&msgs, false, Effort::High)));
        // a history that already contains closed think blocks still ends in an open one when thinking
        let hist = [("user", "a"), ("assistant", "\u{E002}why\u{E002}b"), ("user", "c")];
        assert!(crate::reasoning::prompt_opens_thinking(&chat_prompt(&hist, true, Effort::Low)));
    }
}
