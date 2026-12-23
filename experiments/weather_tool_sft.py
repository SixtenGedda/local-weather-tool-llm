"""Train/evaluate a Qwen3-0.6B LoRA weather tool specialist (separate from runbook v4)."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
SYSTEM = (
    "You are a weather assistant. For weather or forecast questions, call get_weather exactly once "
    "when you can identify the location. If a weather question does not include a location, do not "
    "call the tool; ask which city the user means. For unrelated questions, do not call the tool "
    "and answer normally. Never invent weather data."
)
TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get current weather and a 3-day forecast for a location.",
    "parameters": {"type": "object", "properties": {
        "location": {"type": "string", "description": "City or place name, e.g. Gothenburg"}
    }, "required": ["location"]},
}}]

TRAIN_CITIES = [
    "Gothenburg", "Stockholm", "Malmö", "Uppsala", "Oslo", "Copenhagen", "Helsinki",
    "Berlin", "London", "Paris", "Madrid", "Rome", "Lisbon", "Dublin", "Reykjavik",
    "Vienna", "Prague", "Warsaw", "Amsterdam", "Zurich",
]
EVAL_CITIES = [
    "Lund", "Bergen", "Aarhus", "Tampere", "Hamburg", "Manchester", "Lyon", "Barcelona",
    "Milan", "Porto", "Edinburgh", "Tallinn", "Budapest", "Brussels", "Geneva",
]

WEATHER_TEMPLATES = [
    "What's the weather in {city}?",
    "How is the weather in {city} right now?",
    "Can you check the forecast for {city}?",
    "Will it rain in {city} today?",
    "Give me the weather forecast for {city}.",
    "What is the temperature in {city}?",
    "Do I need an umbrella in {city}?",
    "What's the 3-day forecast for {city}?",
    "How cold is it in {city}?",
    "Is it windy in {city} at the moment?",
    "Weather in {city}, please.",
    "Could you tell me what the weather is like in {city}?",
]
EVAL_WEATHER_TEMPLATES = [
    "What does the weather look like in {city}?",
    "Check the current weather for {city}.",
    "Should I bring a jacket in {city} today?",
    "Is there rain expected in {city}?",
    "Tell me the forecast for {city}.",
    "How warm is {city} right now?",
    "What's the weather going to be like in {city} over the next few days?",
    "I need the weather for {city}.",
]

MISSING_LOCATION = [
    "What's the weather like?",
    "How is the forecast today?",
    "Will it rain tomorrow?",
    "Do I need an umbrella?",
    "What's the temperature right now?",
    "Can you check the weather for me?",
    "Is it going to be windy?",
    "Give me the 3-day forecast.",
    "How cold is it outside?",
    "What's the weather going to be like this weekend?",
]
EVAL_MISSING_LOCATION = [
    "What is the weather forecast?",
    "Should I bring a coat today?",
    "Is it raining right now?",
    "Tell me the temperature.",
    "Can you give me the weather?",
    "Will it snow tomorrow?",
    "How's the weather?",
    "Do I need sunglasses today?",
]

OFF_TOPIC = [
    "What is 13 multiplied by 29?",
    "Explain the lunar cycle briefly.",
    "Translate 'see you tomorrow' into Swedish.",
    "What is the chemical symbol for silver?",
    "Define an ecosystem in one sentence.",
    "How many centimeters are in 2.4 meters?",
    "Write a short congratulation message.",
    "What is the square root of 196?",
    "Name a bird that cannot fly.",
    "Why does the sky appear blue?",
    "What is the capital of Norway?",
    "Suggest a low-effort breakfast.",
    "Define the word concise.",
    "What is 144 divided by 9?",
    "Write a Python expression that squares x.",
    "Name the closest planet to the Sun.",
    "How many days are in a leap year?",
    "What does CPU stand for?",
    "Give one example of a prime number.",
    "Summarize the water cycle briefly.",
    "Who wrote Hamlet?",
    "Convert 5 kilometers to miles.",
    "What is photosynthesis?",
    "Give me a synonym for quick.",
]
EVAL_OFF_TOPIC = [
    "What is 17 times 8?",
    "Translate 'good morning' to French.",
    "What is the capital of Portugal?",
    "How many minutes are in 3 hours?",
    "Name the largest planet in our solar system.",
    "Write a haiku about coffee.",
    "What does HTTP stand for?",
    "What is 81 divided by 9?",
    "Define gravity in one sentence.",
    "Give a synonym for happy.",
    "Who painted the Mona Lisa?",
    "What is the boiling point of water in Celsius?",
]


def render(tok, messages, generation=False):
    return tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                   add_generation_prompt=generation, enable_thinking=False)


def encode(tok, messages, target):
    prefix = tok(render(tok, messages, True), add_special_tokens=False)["input_ids"]
    full = tok(render(tok, messages + [{"role": "assistant", "content": target}]),
               add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def target_call(location: str) -> str:
    obj = {"name": "get_weather", "arguments": {"location": location}}
    return "<tool_call>\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n</tool_call>"


def make_training(tok):
    rows = []
    rng = random.Random(20261222)
    # Complete weather questions with location.
    for city in TRAIN_CITIES:
        for tpl in WEATHER_TEMPLATES:
            question = tpl.format(city=city)
            rows.append(encode(tok, [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": question}], target_call(city)))
    # Missing location: ask for city, no tool call.
    ask_city = [
        "Which city do you want the weather for?",
        "What city should I check the weather for?",
        "Which location do you mean?",
        "Please tell me which city you want the forecast for.",
    ]
    for i, q in enumerate(MISSING_LOCATION):
        for j in range(2):
            rows.append(encode(tok, [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": q}], ask_city[(i + j) % len(ask_city)]))
    # Off-topic: answer directly, no tool.
    for i, q in enumerate(OFF_TOPIC):
        target = "This is not a weather question, so I don't need the weather tool. " + (
            "I can answer directly." if i % 2 == 0 else "Let me answer directly.")
        rows.append(encode(tok, [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": q}], target))
    rng.shuffle(rows)
    return rows


def make_eval():
    cases = []
    rng = random.Random(99173)
    # 60 complete cases
    for i in range(60):
        city = EVAL_CITIES[i % len(EVAL_CITIES)]
        tpl = EVAL_WEATHER_TEMPLATES[(i * 3) % len(EVAL_WEATHER_TEMPLATES)]
        cases.append({"kind": "complete", "question": tpl.format(city=city), "expected": city})
    # 40 missing-location cases
    for i in range(40):
        cases.append({"kind": "missing_location", "question": EVAL_MISSING_LOCATION[i % len(EVAL_MISSING_LOCATION)],
                      "expected": None})
    # 30 off-topic cases
    for i in range(30):
        cases.append({"kind": "offtopic", "question": EVAL_OFF_TOPIC[i % len(EVAL_OFF_TOPIC)], "expected": None})
    rng.shuffle(cases)
    return cases


def collate(tok, batch):
    width = max(len(x["input_ids"]) for x in batch)
    return {
        "input_ids": torch.tensor([x["input_ids"] + [tok.pad_token_id] * (width - len(x["input_ids"])) for x in batch]),
        "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"])) for x in batch]),
        "labels": torch.tensor([x["labels"] + [-100] * (width - len(x["labels"])) for x in batch]),
    }


def infer(model, tok, question, max_new=120):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    x = tok(render(tok, msgs, True), return_tensors="pt").to(model.device)
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return msgs, tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=False)


def parse_call(text):
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(1))
        if obj.get("name") != "get_weather":
            return None
        args = obj.get("arguments", {})
        if not isinstance(args, dict):
            return None
        return args
    except (ValueError, TypeError, AttributeError):
        return None


def normalize_location(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().casefold())


def evaluate(label, model, tok, cases):
    outcomes, details = [], []
    counts = {"complete": 0, "missing_location": 0, "offtopic": 0}
    for i, case in enumerate(cases, 1):
        _, text = infer(model, tok, case["question"])
        args = parse_call(text)
        tool_like = "<tool_call>" in text or '"name": "get_weather"' in text
        if case["kind"] == "complete":
            loc = (args or {}).get("location")
            ok = isinstance(loc, str) and normalize_location(loc) == normalize_location(case["expected"])
        elif case["kind"] == "missing_location":
            # Should not call tool and should ask for a city/location.
            asks = any(w in text.casefold() for w in ("city", "location", "where", "which place", "vilken stad", "plats"))
            ok = (not tool_like) and asks
        else:
            ok = (not tool_like) and bool(text.strip())
        outcomes.append(ok)
        counts[case["kind"]] += int(ok)
        details.append({"kind": case["kind"], "question": case["question"], "expected": case["expected"],
                        "output": text, "pass": ok, "parsed_args": args})
        if not ok:
            print(f"{label} FAIL {case['kind']} expected={case['expected']!r} output={text[:180]!r}", flush=True)
        if i % 25 == 0:
            print(f"{label} progress {i}/{len(cases)}", flush=True)
    return {"score": sum(outcomes), "cases": len(cases), "counts": counts, "outcomes": outcomes, "details": details}


def mcnemar(a, b):
    old = sum(x and not y for x, y in zip(a, b))
    new = sum((not x) and y for x, y in zip(a, b))
    n = old + new
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(old, new) + 1)) / 2**n)
    return {"base_only": old, "adapter_only": new, "exact_p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="/content/weather-tool-adapter-v1")
    ap.add_argument("--report-dir", default="/content")
    ap.add_argument("--base-model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seq-length", type=int, default=512)
    args, _unknown = ap.parse_known_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.pad_token = tok.pad_token or tok.eos_token
    cases = make_eval()
    rows = make_training(tok)
    print(f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} train_rows={len(rows)} eval_cases={len(cases)}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16).to("cuda")
    before = evaluate("BASE", base, tok, cases)
    del base
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16).to("cuda")
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    train_ds = Dataset.from_list(rows)
    targs = TrainingArguments(
        output_dir=str(Path(args.output_dir) / "_trainer"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        num_train_epochs=args.epochs,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        seed=904,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      data_collator=lambda batch: collate(tok, batch))
    trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)

    after = evaluate("ADAPTER", model, tok, cases)
    report = {
        "base_model": args.base_model,
        "task": "single-tool weather routing (get_weather location extraction / missing-location / off-topic)",
        "train_rows": len(rows),
        "heldout_cases": len(cases),
        "baseline": {k: v for k, v in before.items() if k not in ("details", "outcomes")},
        "adapter": {k: v for k, v in after.items() if k not in ("details", "outcomes")},
        "mcnemar_base_vs_adapter": mcnemar(before["outcomes"], after["outcomes"]),
        "notes": [
            "Synthetic heldout; measures routing/argument selection, not real forecast accuracy.",
            "Complete cases require exact normalized location match.",
            "Missing-location cases require no tool call and a question asking for city/location.",
        ],
    }
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "weather-tool-eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (report_dir / "weather-tool-cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    (report_dir / "weather-tool-details.json").write_text(json.dumps({
        "baseline": before["details"], "adapter": after["details"]}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
