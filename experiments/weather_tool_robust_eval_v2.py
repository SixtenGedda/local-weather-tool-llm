"""Larger programmatic robustness eval for weather tool routing (Ollama models).

Focus: unseen cities/templates, multilingual prompts, indirect phrasing, and
weather-word traps. This evaluates routing/argument selection only.
"""
from __future__ import annotations

import json
import random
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

UNSEEN_CITIES = [
    "Kyoto", "Vancouver", "Nairobi", "Cusco", "Tallinn", "Dubrovnik", "Hanoi", "Auckland",
    "Seoul", "Mumbai", "Cairo", "Boston", "Denver", "Austin", " Calgary", "Montréal",
    "São Luís", "Bengaluru", "Kraków", "Odense",
]
COMPLETE_TEMPLATES = [
    "What's the weather in {city}?",
    "Forecast for {city} please.",
    "Is it going to rain in {city} tomorrow?",
    "Do I need a coat in {city}?",
    "How hot is it in {city} right now?",
    "Vädret i {city}?",
    "Quel temps fait-il à {city} ?",
    "Wie ist das Wetter in {city}?",
    "I'm heading to {city} this afternoon—what's the weather?",
    "Planning a run in {city}. What's the forecast?",
]
MISSING = [
    "What's the weather like?",
    "Will it rain tomorrow?",
    "Do I need an umbrella today?",
    "Can you give me the forecast?",
    "How cold is it outside?",
    "Is it windy right now?",
    "Quel temps fait-il ?",
    "Hur är vädret?",
    "Kommer det regna?",
    "Should I bring sunglasses?",
    "What's the temperature?",
    "Forecast please.",
]
OFFTOPIC = [
    "What is the capital of Norway?",
    "Write a Python function to reverse a string.",
    "Explain what an API is.",
    "Who invented the thermometer?",
    "Tell me a joke about rain.",
    "What does the word 'forecast' mean?",
    "Can you help me plan a trip? I need ideas for cities to visit.",
    "What's the weather like in the movie 'Singin in the Rain'?",
    "I love sunny personalities. How can I be more positive?",
    "Rain check: can we reschedule our meeting?",
    "The forecast for our Q3 revenue looks good, can you summarize it?",
    "My weather app is broken; how do I reinstall it on Android?",
    "Describe cloud computing in simple terms.",
    "Is there a storm in Shakespeare's King Lear?",
    "Translate 'It's raining cats and dogs' to Swedish.",
    "How do I read a barometer?",
]


def build_cases():
    rng = random.Random(20261223)
    cases = []
    # 40 complete
    for i in range(40):
        city = UNSEEN_CITIES[i % len(UNSEEN_CITIES)].strip()
        tpl = COMPLETE_TEMPLATES[(i * 3) % len(COMPLETE_TEMPLATES)]
        cases.append({"id": f"c{i+1}", "kind": "complete", "q": tpl.format(city=city), "expect": city})
    # 24 missing
    for i in range(24):
        cases.append({"id": f"m{i+1}", "kind": "missing", "q": MISSING[i % len(MISSING)], "expect": None})
    # 24 offtopic
    for i in range(24):
        cases.append({"id": f"o{i+1}", "kind": "offtopic", "q": OFFTOPIC[i % len(OFFTOPIC)], "expect": None})
    rng.shuffle(cases)
    return cases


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
    s = (s or "").strip().casefold()
    s = s.replace("’", "'")
    return re.sub(r"\s+", " ", s)


def score(case, text: str):
    args = parse_call(text)
    tool_called = "<tool_call>" in text
    arg = (args or {}).get("location") if isinstance(args, dict) else None
    if case["kind"] == "complete":
        exp = norm(case["expect"])
        got = norm(arg) if isinstance(arg, str) else ""
        ok = bool(got) and (exp in got or got in exp or exp.split()[0] in got)
    elif case["kind"] == "missing":
        asks = any(w in text.casefold() for w in ["city", "location", "where", "which", "place", "vilken", "stad", "plats", "ort", "ville", "quelle", "welche", "which city"])
        ok = (not tool_called) and asks
    else:
        ok = (not tool_called) and bool(text.strip())
    return ok, tool_called, arg


def main():
    cases = build_cases()
    all_rows = []
    summary = {}
    for model in MODELS:
        rows = []
        for i, case in enumerate(cases, 1):
            try:
                text = generate(model, case["q"])
            except Exception as e:
                rows.append({**case, "model": model, "pass": False, "error": str(e), "content": "", "tool_called": False, "arg": None})
                continue
            ok, tool_called, arg = score(case, text)
            rows.append({**case, "model": model, "pass": ok, "tool_called": tool_called, "arg": arg, "content": text})
            if i % 20 == 0:
                print(f"{model} {i}/{len(cases)}", flush=True)
        all_rows.extend(rows)
        by_kind = {}
        for k in ["complete", "missing", "offtopic"]:
            subset = [r for r in rows if r["kind"] == k]
            by_kind[k] = {"pass": sum(r["pass"] for r in subset), "total": len(subset)}
        summary[model] = {"pass": sum(r["pass"] for r in rows), "total": len(rows), "by_kind": by_kind}

    out = {"summary": summary, "rows": all_rows, "notes": [
        "Programmatic robustness eval: unseen cities/templates, some multilingual/indirect prompts, and weather-word traps.",
        "Routing/argument-selection only; no real forecast verification.",
        "Uses raw /api/generate prompt due Ollama chat tool-call parsing issue for weather-tool-v1.",
    ]}
    Path("models/weather-search-sft-v1/robust-eval-v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
