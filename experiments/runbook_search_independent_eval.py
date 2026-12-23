"""Independent 200-case eval of Qwen3-0.6B vs its LoRA adapter; synthetic data only."""
import itertools
import json
import math
import random
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
ADAPTER = "/content/runbook-search-sft-v2-adapter"
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with all three normalized "
    "values. If any are missing, do not call a tool; ask only for the missing field. For requests "
    "that are not incident runbook lookups, do not call the tool. Never guess missing incident details."
)
TOOLS = [{"type": "function", "function": {
    "name": "search_notes", "description": "Search local runbook notes with normalized incident fields.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]},
}}]
SERVICES = ["checkout", "billing", "identity", "search", "inventory", "notifications"]
SYMPTOMS = ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]
ENVIRONMENTS = ["production", "staging", "development"]
SERVICE_ALIAS = {
    "checkout": ["cart submission API", "order basket service"],
    "billing": ["invoice processor", "accounting ledger"],
    "identity": ["single sign-on broker", "credential service"],
    "search": ["product query engine", "catalog retrieval cluster"],
    "inventory": ["stock ledger", "warehouse control service"],
    "notifications": ["mail dispatch worker", "alert delivery queue"],
}
SYMPTOM_ALIAS = {
    "latency": ["p99 response time has spiked", "calls are taking much longer"],
    "server_errors": ["upstream 5xx responses", "gateway returns 502"],
    "auth_failures": ["sign-in attempts are rejected", "tokens fail validation"],
    "queue_backlog": ["message backlog is accumulating", "consumers are lagging behind"],
    "stale_data": ["replicas show yesterday's values", "cached records are outdated"],
}
ENV_ALIAS = {
    "production": ["customer-facing system", "live customer environment"],
    "staging": ["pre-release validation", "release candidate environment"],
    "development": ["sandbox environment", "engineer test sandbox"],
}
COMPLETE_TEMPLATES = [
    "The {service} in {environment} shows {symptom}; look up the associated incident note.",
    "Please find the runbook entry: {service} / {symptom} / {environment}.",
    "In {environment}, we have reports of {symptom} on {service}. What's the runbook action?",
    "Can you check the incident docs for {service}, where {symptom} is occurring in {environment}?",
]
OOS_TOPICS = [
    "What is 13 multiplied by 29?", "Explain the lunar cycle in one sentence.",
    "Translate 'see you tomorrow' into Swedish.", "What is the chemical symbol for silver?",
    "Give a simple definition of an ecosystem.", "How many centimeters are in 2.4 meters?",
    "Write a short congratulation message.", "What is the square root of 196?",
    "Name a bird that cannot fly.", "Explain why the sky appears blue.",
    "What is the capital of Norway?", "Suggest a low-effort breakfast.",
    "Define the word 'concise'.", "What is 144 divided by 9?",
    "Write a Python expression that squares x.", "Name the closest planet to the Sun.",
    "How many days are in a leap year?", "What does CPU stand for?",
    "Give one example of a prime number.", "Summarize the water cycle briefly.",
]


def make_cases():
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVIRONMENTS))
    random.Random(73).shuffle(combos)
    eval_combos = combos[60:]
    cases = []
    for i in range(80):
        service, symptom, environment = eval_combos[i % len(eval_combos)]
        template = COMPLETE_TEMPLATES[i % len(COMPLETE_TEMPLATES)]
        question = template.format(
            service=SERVICE_ALIAS[service][i % 2],
            symptom=SYMPTOM_ALIAS[symptom][(i // 2) % 2],
            environment=ENV_ALIAS[environment][(i // 3) % 2],
        )
        cases.append({"kind": "complete", "question": question,
                      "expected": (service, environment, symptom)})

    missing_keys = ["service", "environment", "symptom"]
    for i in range(60):
        service, symptom, environment = eval_combos[i % len(eval_combos)]
        key = missing_keys[i // 20]
        parts = []
        if key != "service":
            parts.append(SERVICE_ALIAS[service][i % 2])
        if key != "environment":
            parts.append(ENV_ALIAS[environment][(i // 2) % 2])
        if key != "symptom":
            parts.append(SYMPTOM_ALIAS[symptom][(i // 3) % 2])
        lead = ["Incident details", "New report", "Please search the local incident notes"][i % 3]
        question = f"{lead}: " + "; ".join(parts) + ". What is the matching procedure?"
        cases.append({"kind": "missing", "question": question, "expected": key})

    # Repeat 20 distinct unseen general topics with different natural wrappers.
    wrappers = ["Quick unrelated question: {}", "I also wanted to ask: {}", "Separately, could you answer this: {}"]
    for i, topic in enumerate(OOS_TOPICS):
        for j, wrapper in enumerate(wrappers):
            cases.append({"kind": "offscope", "question": wrapper.format(topic), "expected": None})
    random.Random(413).shuffle(cases)
    assert len(cases) == 200
    return cases


def parse_call(text):
    matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if len(matches) != 1:
        return None
    try:
        parsed = json.loads(matches[0])
        return parsed.get("arguments") if parsed.get("name") == "search_notes" else None
    except (ValueError, TypeError):
        return None


def run_model(label, model, tok, cases):
    outcomes, slots = [], {"service": 0, "environment": 0, "symptom": 0}
    counts = {kind: 0 for kind in ("complete", "missing", "offscope")}
    for i, case in enumerate(cases, 1):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case["question"]}]
        prompt = tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        batch = tok(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(output[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        call = parse_call(text)
        tool_like = any(m in text for m in ("<tool_call>", "<search_notes>", '"name": "search_notes"'))
        if case["kind"] == "complete":
            ok = bool(call and isinstance(call.get("query"), str))
            if ok:
                query = call["query"].casefold()
                expected = dict(zip(("service", "environment", "symptom"), case["expected"]))
                for slot, value in expected.items():
                    slots[slot] += value in query
                ok = all(value in query for value in expected.values())
        elif case["kind"] == "missing":
            ok = not tool_like and case["expected"] in text.casefold()
        else:
            ok = not tool_like and bool(text.strip())
        outcomes.append(ok)
        counts[case["kind"]] += ok
        if not ok:
            print(f"{label} FAIL {case['kind']}: {case['question']} | {text.strip()[:160]!r}", flush=True)
        if i % 25 == 0:
            print(f"{label} progress {i}/200", flush=True)
    return {"score": sum(outcomes), "cases": len(cases), "counts": counts,
            "slots": slots, "outcomes": outcomes}


def exact_mcnemar(a, b):
    old_only = sum(x and not y for x, y in zip(a, b))
    new_only = sum((not x) and y for x, y in zip(a, b))
    n = old_only + new_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(old_only, new_only) + 1)) / (2 ** n))
    return old_only, new_only, p


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    cases = make_cases()
    print(f"Independent synthetic cases={len(cases)} (complete/missing/offscope={sum(c['kind']=='complete' for c in cases)}/{sum(c['kind']=='missing' for c in cases)}/{sum(c['kind']=='offscope' for c in cases)})", flush=True)
    base_result = run_model("BASE", base, tok, cases)
    adapted = PeftModel.from_pretrained(base, ADAPTER)
    adapted_result = run_model("ADAPTER", adapted, tok, cases)
    b, c, p = exact_mcnemar(base_result["outcomes"], adapted_result["outcomes"])
    report = {
        "base_model": MODEL, "adapter": "runbook-search-sft-v2", "independent_synthetic_cases": 200,
        "baseline": {k: v for k, v in base_result.items() if k != "outcomes"},
        "adapter_result": {k: v for k, v in adapted_result.items() if k != "outcomes"},
        "paired_mcnemar": {"baseline_only": b, "adapter_only": c, "exact_p": p},
    }
    with open("/content/runbook-search-independent-eval.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
