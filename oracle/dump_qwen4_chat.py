"""Qwen4 chat-template goldens: renders conversations through the official Qwen4 Jinja template and writes
oracle/qwen4_chat_golden.json, which `arch::qwen4::prompt` (cargo test) must reproduce byte for byte.

The template is `models/templates/Qwen4-35B-A3B.jinja` from llama.cpp PR #33626 (MIT), saved as oracle/qwen4_chat_template.jinja.
Needs only jinja2:  python oracle/dump_qwen4_chat.py
Each case: the OpenAI-style conversation, the (thinking, effort) the server derives, the bozen message list (sentinels of
chat.rs) and the expected prompt text."""
import json, os, re
import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
REASON, CALL, SEP = "", "", ""

def tojson(x, **kw):  # HF's `tojson`: json.dumps(ensure_ascii=False) with Python's default separators
    return json.dumps(x, ensure_ascii=False)

def raise_exception(msg):
    raise jinja2.TemplateError(msg)

src = open(os.path.join(HERE, "qwen4_chat_template.jinja"), encoding="utf-8").read()
src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)          # HF-only block tag; renders nothing
env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = tojson
tpl = env.from_string(src)

def render(messages, tools, thinking, effort):
    kw = dict(messages=messages, tools=tools or None, add_generation_prompt=True)
    kw["enable_thinking"] = bool(thinking)
    if thinking: kw["reasoning_effort"] = effort
    return tpl.render(**kw, raise_exception=raise_exception)

def to_bozen(messages, tools):
    out = []
    if tools: out.append(["tools", json.dumps(tools, ensure_ascii=False)])
    for m in messages:
        if m["role"] == "assistant":
            c = (REASON + m["reasoning_content"] + REASON) if m.get("reasoning_content") else ""
            c += m.get("content") or ""
            for tc in m.get("tool_calls") or []:
                f = tc["function"]; c += CALL + f["name"] + SEP + json.dumps(f["arguments"], ensure_ascii=False) + CALL
            out.append(["assistant", c])
        elif m["role"] == "tool":
            out.append(["tool:" + m.get("tool_call_id", ""), m["content"]])
        else:
            out.append([m["role"], m["content"]])
    return out

weather = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
calc = {"type": "function", "function": {"name": "add", "description": "Add numbers: zażółć", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}}
CASES = [
  ("user only, thinking high", [{"role": "user", "content": "What is 2+2?"}], None, True, "high"),
  ("system + user, thinking off", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, False, None),
  ("user content keeps its whitespace", [{"role": "user", "content": "  padded \n"}], None, True, "xhigh"),
  ("multi-turn with reasoning, low", [{"role": "user", "content": "Capital of Poland?"},
        {"role": "assistant", "reasoning_content": "  The capital is Warsaw.  ", "content": "  Warsaw.  "},
        {"role": "user", "content": "And of Czechia?"}], None, True, "low"),
  ("assistant without reasoning", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}], None, True, "high"),
  ("tools declared", [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Weather in Kraków?"}], [weather, calc], True, "xhigh"),
  ("tool calls and results", [{"role": "user", "content": "Weather in Kraków and 2+3?"},
        {"role": "assistant", "reasoning_content": "Need two tools.", "content": "Checking.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Kraków", "units": "c"}}},
            {"id": "c2", "type": "function", "function": {"name": "add", "arguments": {"a": 2, "b": 3.5}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "12 degrees, cloudy"},
        {"role": "tool", "tool_call_id": "c2", "content": "5.5"},
        {"role": "assistant", "reasoning_content": "", "content": "It is 12 °C and the sum is 5.5."},
        {"role": "user", "content": "Thanks"}], [weather, calc], True, "high"),
  ("tool call with no content or arguments", [{"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "ping", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "x", "content": "pong"}], None, False, None),
]
out = []
for name, msgs, tools, thinking, effort in CASES:
    out.append({"name": name, "thinking": thinking, "effort": effort or "off", "messages": msgs, "tools": tools or [],
                "bozen": to_bozen(msgs, tools), "expected": render(msgs, tools, thinking, effort)})
json.dump(out, open(os.path.join(HERE, "qwen4_chat_golden.json"), "w"), ensure_ascii=False, indent=1)
print(len(out), "cases written")
print(out[6]["expected"])
