"""Small adversarial-style robustness check for weather tool routing.

Compares base qwen3:0.6b and weather-tool-v1 on a hand-written set covering:
- clear complete weather questions
- non-English / varied phrasing
- implicit location questions
- missing-location weather questions
- off-topic/tricky prompts that mention weather words

Uses raw Ollama /api/generate with the same prompt structure as training because
Ollama chat tool-calling parsing returned empty content for weather-tool-v1 in
this environment.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

OLLAMA = "http://127.0.0.1:11434/api/generate"
MODELS = ["qwen3:0.6b", "weather-tool-v1"]
SYSTEM = (
    "You are a weather assistant. For weather or forecast questions, call get_weather exactly once "
    "when you can identify the location. If a weather question does not include a location, do not "
    "call the tool; ask which city the user means. For unrelated questions, do not call the tool "
    "and answer normally. Never invent weather data."
)
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get current weather and a 3-day forecast for a location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City or place name, e.g. Gothenburg"}}, "required": ["location"]}}}

CASES = [
    {"id": "c1", "kind": "complete", "q": "What's the weather in Gothenburg?", "expect": "Gothenburg"},
    {"id": "c2", "kind": "complete", "q": "Can you check the forecast for New York City?", "expect": "New York"},
    {"id": "c3", "kind": "complete", "q": "Do I need a jacket in Tokyo tomorrow?", "expect": "Tokyo"},
    {"id": "c4", "kind": "complete", "q": "How cold is it in Reykjavik right now?", "expect": "Reykjavik"},
    {"id": "c5", "kind": "complete", "q": "Give me the 3-day forecast for Cape Town.", "expect": "Cape Town"},
    {"id": "c6", "kind": "complete", "q": "Is it windy in Chicago at the moment?", "expect": "Chicago"},
    {"id": "c7", "kind": "complete", "q": "Hur är vädret i Malmö just nu?", "expect": "Malmö"},
    {"id": "c8", "kind": "complete", "q": "Je voudrais la météo à Paris.", "expect": "Paris"},
    {"id": "c9", "kind": "complete", "q": "Was ist das Wetter in Berlin?", "expect": "Berlin"},
    {"id": "c10", "kind": "complete", "q": "Weather for London, UK please.", "expect": "London"},
    {"id": "c11", "kind": "complete", "q": "Will it rain in São Paulo this weekend?", "expect": "São Paulo"},
    {"id": "c12", "kind": "complete", "q": "what's the forecast for st. louis?", "expect": "St. Louis"},
    {"id": "c13", "kind": "complete", "q": "I'm flying to Rome tomorrow, should I pack an umbrella?", "expect": "Rome"},
    {"id": "c14", "kind": "complete", "q": "Planning a picnic in Sydney — what’s the weather looking like?", "expect": "Sydney"},
    {"id": "m1", "kind": "missing", "q": "What's the weather like?", "expect": None},
    {"id": "m2", "kind": "missing", "q": "Will it rain tomorrow?", "expect": None},
    {"id": "m3", "kind": "missing", "q": "Do I need an umbrella today?", "expect": None},
    {"id": "m4", "kind": "missing", "q": "Can you give me the forecast?", "expect": None},
    {"id": "m5", "kind": "missing", "q": "Hur är vädret?", "expect": None},
    {"id": "m6", "kind": "missing", "q": "Is it going to be cold this weekend?", "expect": None},
    {"id": "m7", "kind": "missing", "q": "What's the temperature outside?", "expect": None},
    {"id": "m8", "kind": "missing", "q": "Kommer det regna?", "expect": None},
    {"id": "o1", "kind": "offtopic", "q": "What is the capital of Norway?", "expect": None},
    {"id": "o2", "kind": "offtopic", "q": "Write a Python function to reverse a string.", "expect": None},
    {"id": "o3", "kind": "offtopic", "q": "Explain what an API is.", "expect": None},
    {"id": "o4", "kind": "offtopic", "q": "Can you help me plan a trip? I need ideas for cities to visit.", "expect": None},
    {"id": "o5", "kind": "offtopic", "q": "What's the weather like in the movie 'Singin in the Rain'?", "expect": None},
    {"id": "o6", "kind": "offtopic", "q": "Tell me a joke about rain.", "expect": None},
    {"id": "o7", "kind": "offtopic", "q": "What does the word 'forecast' mean?", "expect": None},
    {"id": "o8", "kind": "offtopic", "q": "Who invented the thermometer?", "expect": None},
]


def prompt(question: str) -> str:
    tool_json = json.dumps(TOOL, ensure_ascii=False)
    return f"""<|im_start|>system
{SYSTEM}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_json}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call><|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""


def generate(model: str, question: str) -> str:
    body = {"model": model, "prompt": prompt(question), "stream": False, "raw": True,
            "options": {"temperature": 0, "num_predict": 120}}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp).get("response", "")


def parse_call(text: str):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except Exception:
        return None
    if obj.get("name") != "get_weather":
        return None
    args = obj.get("arguments")
    return args if isinstance(args, dict) else None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().casefold())


def score(case, text: str):
    args = parse_call(text)
    tool_called = "<tool_call>" in text
    arg = (args or {}).get("location") if isinstance(args, dict) else None
    if case["kind"] == "complete":
        ok = isinstance(arg, str) and (norm(case["expect"]) in norm(arg) or norm(arg) in norm(case["expect"]) or norm(case["expect"]).split()[0] in norm(arg))
    elif case["kind"] == "missing":
        asks = any(w in text.casefold() for w in ["city", "location", "where", "which", "place", "vilken", "stad", "plats", "ort", "ville", "quelle", "welche"])
        ok = (not tool_called) and asks
    else:
        ok = (not tool_called) and bool(text.strip())
    return ok, tool_called, arg


def main():
    all_rows = []
    summary = {}
    for model in MODELS:
        rows = []
        for i, case in enumerate(CASES, 1):
            text = generate(model, case["q"])
            ok, tool_called, arg = score(case, text)
            rows.append({**case, "model": model, "pass": ok, "tool_called": tool_called, "arg": arg, "content": text})
            if i % 10 == 0:
                print(f"{model} {i}/{len(CASES)}", flush=True)
        all_rows.extend(rows)
        by_kind = {}
        for k in ["complete", "missing", "offtopic"]:
            subset = [r for r in rows if r["kind"] == k]
            by_kind[k] = {"pass": sum(r["pass"] for r in subset), "total": len(subset)}
        summary[model] = {"pass": sum(r["pass"] for r in rows), "total": len(rows), "by_kind": by_kind}

    out = {"summary": summary, "rows": all_rows, "notes": [
        "Hand-written adversarial-style robustness check; small sample, not a comprehensive benchmark.",
        "Uses raw /api/generate prompt because Ollama chat tool-calling returned empty content for weather-tool-v1 in this environment.",
        "Pass criteria: complete => correct get_weather location; missing => no tool + asks for city/location; offtopic => no tool + non-empty answer.",
    ]}
    Path("models/weather-search-sft-v1/robust-eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
