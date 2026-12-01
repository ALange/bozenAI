//! Chat structure shared by the templates: the server encodes tool declarations, tool results and assistant
//! reasoning / tool calls into the plain (role, content) list with these sentinels, and each architecture's
//! `chat_prompt` renders them in its checkpoint's own format. Also the JSON helpers the templates need and the
//! Qwen XML tool-call parser.
use serde_json::Value;

/// `(TOOLS_ROLE, <JSON array of tool specs>)` declares the tools (format depends on the template, see `ToolFmt`).
pub const TOOLS_ROLE: &str = "tools";
/// Assistant content: `REASON`..`REASON` reasoning first, then the text, then `CALL` NAME `SEP` ARGS-JSON `CALL` blocks.
pub const REASON: char = '\u{E002}';
pub const CALL: char = '\u{E001}';
pub const SEP: char = '\u{E003}';

/// How a model's template declares and emits tool calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToolFmt {
    /// Inkling 2: `tool_declare` block of sorted-keys compact JSON, calls as `content_invoke_tool_json` messages
    Inkling,
    /// Qwen3.8 (Flash Next, 27B): `<tools>` JSON lines (Python json.dumps), calls as `<tool_call><function=..>` XML
    QwenXml,
}

/// Split assistant content into (reasoning, text, [(name, args JSON)]).
pub fn split_assistant(content: &str) -> (&str, &str, Vec<(&str, &str)>) {
    let mut text = content;
    let mut reasoning = "";
    if let Some(rest) = text.strip_prefix(REASON) { if let Some((r, t)) = rest.split_once(REASON) { reasoning = r; text = t; } }
    let mut calls = Vec::new();
    if let Some(k) = text.find(CALL) {
        for blk in text[k..].split(CALL).filter(|b| !b.is_empty()) { if let Some((n, a)) = blk.split_once(SEP) { calls.push((n, a)); } }
        text = &text[..k];
    }
    (reasoning, text, calls)
}

/// A copy with every object's keys sorted (recursively).
pub fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), sorted(&m[k]))).collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        x => x.clone(),
    }
}

/// Python `json.dumps(v, ensure_ascii=False)`: `", "` / `": "` separators, keys in their order, Python float repr.
pub fn py_json(v: &Value) -> String { let mut s = String::new(); py_into(v, &mut s); s }

fn py_into(v: &Value, s: &mut String) {
    match v {
        Value::Null => s.push_str("null"),
        Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() { s.push_str(&n.to_string()); } else { s.push_str(&py_float(n.as_f64().unwrap_or(0.0))); }
        }
        Value::String(t) => py_str(t, s),
        Value::Array(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() { if i > 0 { s.push_str(", "); } py_into(x, s); }
            s.push(']');
        }
        Value::Object(m) => {
            s.push('{');
            for (i, (k, x)) in m.iter().enumerate() { if i > 0 { s.push_str(", "); } py_str(k, s); s.push_str(": "); py_into(x, s); }
            s.push('}');
        }
    }
}

fn py_str(t: &str, s: &mut String) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""), '\\' => s.push_str("\\\\"), '\n' => s.push_str("\\n"), '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"), '\u{8}' => s.push_str("\\b"), '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
}

/// Python `repr(float)`: shortest round-trip digits, scientific below 1e-4 / from 1e16 with a signed 2+ digit exponent.
fn py_float(f: f64) -> String {
    if f.is_nan() { return "NaN".into(); }
    if f.is_infinite() { return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() }; }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let e = format!("{f:e}");   // e.g. 1.5e-5, 1e20
        let (m, x) = e.split_once('e').unwrap();
        let x: i32 = x.parse().unwrap();
        return format!("{m}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs());
    }
    format!("{f:?}")   // shortest repr, always with a fraction (1.0)
}

/// One `<tool_call>` block of Qwen output: `<function=NAME>` then `<parameter=K>\nV\n</parameter>` (mlx_lm qwen3_coder).
/// Returns (name, [(param, raw value)]).
pub fn parse_qwen_call(block: &str) -> Option<(String, Vec<(String, String)>)> {
    let f = block.find("<function=")? + "<function=".len();
    let body = &block[f..];
    let body = &body[..body.rfind("</function>").unwrap_or(body.len())];
    let name_of = |s: &str| -> Option<(String, usize)> {
        let t = s.trim_start();
        let lead = s.len() - t.len();
        let end = t.find(|c: char| c.is_whitespace() || c == '<' || c == '>').unwrap_or(t.len());
        if end == 0 { return None; }
        let mut used = lead + end;
        if s[used..].starts_with('>') { used += 1; }
        Some((t[..end].to_string(), used))
    };
    let (name, used) = name_of(body)?;
    let mut params = Vec::new();
    let mut rest = &body[used..];
    while let Some(i) = rest.find("<parameter=") {
        let after = &rest[i + "<parameter=".len()..];
        let Some(j) = after.find("</parameter>") else { break };
        let inner = &after[..j];
        rest = &after[j + "</parameter>".len()..];
        let Some((pname, pu)) = name_of(inner) else { continue };
        let mut val = &inner[pu..];
        if let Some(x) = val.strip_prefix('\n') { val = x; }
        if let Some(x) = val.strip_suffix('\n') { val = x; }
        params.push((pname, val.to_string()));
    }
    Some((name, params))
}

/// Typed value of a Qwen XML parameter from the tool's JSON-schema `properties` (mlx_lm `_convert_param_value`).
pub fn convert_param(raw: &str, schema: Option<&Value>) -> Value {
    if raw.eq_ignore_ascii_case("null") { return Value::Null; }
    let Some(p) = schema.filter(|p| p.is_object()) else { return Value::String(raw.into()) };
    let Some(ty) = p["type"].as_str().map(|t| t.trim().to_lowercase()) else {
        return match serde_json::from_str::<Value>(raw) { Ok(v) if v.is_object() || v.is_array() => v, _ => Value::String(raw.into()) };
    };
    let num = || raw.trim().parse::<f64>().ok();
    if ["string", "str", "text", "varchar", "char", "enum"].contains(&ty.as_str()) { return Value::String(raw.into()); }
    if ["int", "uint", "long", "short", "unsigned"].iter().any(|x| ty.starts_with(x)) {
        return match num() { Some(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Value::from(f as i64), _ => Value::String(raw.into()) };
    }
    if ty.starts_with("num") || ty.starts_with("float") {
        return match num() { Some(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Value::from(f as i64), Some(f) => Value::from(f), None => Value::String(raw.into()) };
    }
    if ["boolean", "bool", "binary"].contains(&ty.as_str()) { return Value::Bool(raw.eq_ignore_ascii_case("true")); }
    if let Ok(v) = serde_json::from_str::<Value>(raw) { return v; }
    Value::String(raw.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_json() {
        let v: Value = serde_json::from_str(r#"{"b": 1, "a": [1.0, 0.5, 1e20, 1.5e-5, "ł\n\"x"], "c": {"z": null, "y": true}}"#).unwrap();
        assert_eq!(py_json(&v), r#"{"b": 1, "a": [1.0, 0.5, 1e+20, 1.5e-05, "ł\n\"x"], "c": {"z": null, "y": true}}"#);
        assert_eq!(serde_json::to_string(&sorted(&v)).unwrap(), r#"{"a":[1.0,0.5,1e+20,0.000015,"ł\n\"x"],"b":1,"c":{"y":true,"z":null}}"#);
    }
    #[test]
    fn qwen_call() {
        let (n, p) = parse_qwen_call("<tool_call>\n<function=get_weather>\n<parameter=city>\nKraków\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=note>\nline1\nline2\n</parameter>\n</function>\n</tool_call>").unwrap();
        assert_eq!(n, "get_weather");
        assert_eq!(p, vec![("city".into(), "Kraków".into()), ("days".into(), "3".into()), ("note".into(), "line1\nline2".into())]);
        let sch: Value = serde_json::json!({"type": "integer"});
        assert_eq!(convert_param("3", Some(&sch)), Value::from(3));
        assert_eq!(convert_param("x", None), Value::String("x".into()));
        assert_eq!(convert_param("[1,2]", Some(&serde_json::json!({"type": "array"}))), serde_json::json!([1, 2]));
    }
}
