"""Train/test a structured single-tool runbook agent; all examples are synthetic."""
import itertools
import json
import math
import random
import re

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
SERVICES = ["checkout", "billing", "identity", "search", "inventory", "notifications"]
SYMPTOMS = ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]
ENVS = ["production", "staging", "development"]
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with normalized values. "
    "If a field is missing, do not call the tool; ask only for that field. For unrelated questions "
    "do not call the tool. Never guess incident details."
)
TOOLS = [{"type": "function", "function": {
    "name": "search_notes", "description": "Search runbooks by normalized incident fields.",
    "parameters": {"type": "object", "properties": {
        "service": {"type": "string", "enum": SERVICES},
        "environment": {"type": "string", "enum": ENVS},
        "symptom": {"type": "string", "enum": SYMPTOMS},
    }, "required": ["service", "environment", "symptom"]},
}}]
SERVICE_ALIASES = {
    "checkout": ["checkout API", "basket service", "payments front end"],
    "billing": ["billing backend", "invoice API", "payments ledger"],
    "identity": ["identity gateway", "login service", "authentication API"],
    "search": ["search indexer", "catalog lookup", "search backend"],
    "inventory": ["inventory service", "stock API", "warehouse system"],
    "notifications": ["notification worker", "messaging service", "email dispatcher"],
}
SYMPTOM_ALIASES = {
    "latency": ["slow responses", "p95 is elevated", "requests timing out"],
    "server_errors": ["HTTP 503s", "5xx responses", "gateway errors"],
    "auth_failures": ["users cannot log in", "401s", "tokens rejected"],
    "queue_backlog": ["jobs are stuck", "queue is growing", "messages delayed"],
    "stale_data": ["old values are served", "results are outdated", "cached data is stale"],
}
ENV_ALIASES = {
    "production": ["production", "prod", "live environment"],
    "staging": ["staging", "preprod", "test environment"],
    "development": ["development", "dev", "local sandbox"],
}
TRAIN_TEMPLATES = [
    "In {env}, {service} is affected by {symptom}. What does its runbook say?",
    "Incident: {service}; {symptom}; environment is {env}. Find the matching procedure.",
]
TEST_SERVICE_ALIASES = {
    "checkout": ["cart submission API", "order basket service"],
    "billing": ["invoice processor", "accounting ledger"],
    "identity": ["single sign-on broker", "credential service"],
    "search": ["product query engine", "catalog retrieval cluster"],
    "inventory": ["stock ledger", "warehouse control service"],
    "notifications": ["mail dispatch worker", "alert delivery queue"],
}
TEST_SYMPTOM_ALIASES = {
    "latency": ["p99 response time has spiked", "calls are taking much longer"],
    "server_errors": ["upstream 5xx responses", "gateway returns 502"],
    "auth_failures": ["sign-in attempts are rejected", "tokens fail validation"],
    "queue_backlog": ["message backlog is accumulating", "consumers are lagging behind"],
    "stale_data": ["replicas show yesterday's values", "cached records are outdated"],
}
TEST_ENV_ALIASES = {
    "production": ["customer-facing system", "live customer environment"],
    "staging": ["pre-release validation", "release candidate environment"],
    "development": ["sandbox environment", "engineer test sandbox"],
}
TEST_TEMPLATES = [
    "The {service} in {environment} shows {symptom}; look up the associated incident note.",
    "Please find the runbook entry: {service} / {symptom} / {environment}.",
    "In {environment}, we have reports of {symptom} on {service}. What's the runbook action?",
    "Can you check the incident docs for {service}, where {symptom} is occurring in {environment}?",
]
OOS = [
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


def render(tok, messages, generation=False):
    return tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                   add_generation_prompt=generation, enable_thinking=False)


def encode(tok, question, target):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prefix = tok(render(tok, messages, True), add_special_tokens=False)["input_ids"]
    full = tok(render(tok, messages + [{"role": "assistant", "content": target}]), add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def call_target(service, environment, symptom):
    call = {"name": "search_notes", "arguments": {
        "service": service, "environment": environment, "symptom": symptom}}
    return "<tool_call>\n" + json.dumps(call, separators=(",", ":")) + "\n</tool_call>"


def question_with_missing(service, symptom, environment, missing, i):
    parts = []
    if missing != "service": parts.append(SERVICE_ALIASES[service][i % 3])
    if missing != "environment": parts.append(ENV_ALIASES[environment][(i + 1) % 3])
    if missing != "symptom": parts.append(SYMPTOM_ALIASES[symptom][(i + 2) % 3])
    lead = ["Incident report", "Runbook lookup", "Please check the incident notes"][i % 3]
    return lead + ": " + "; ".join(parts) + ". What is the documented response?"


def collate(tok, rows):
    width = max(len(row["input_ids"]) for row in rows)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tok.pad_token_id] * (width-len(r["input_ids"])) for r in rows]),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (width-len(r["input_ids"])) for r in rows]),
        "labels": torch.tensor([r["labels"] + [-100] * (width-len(r["labels"])) for r in rows]),
    }


def make_data():
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVS))
    random.Random(73).shuffle(combos)
    train_combos, eval_combos = combos[:60], combos[60:]
    train, cases = [], []
    for i, (service, symptom, environment) in enumerate(train_combos[:45]):
        for j, template in enumerate(TRAIN_TEMPLATES):
            question = template.format(service=SERVICE_ALIASES[service][(i+j)%3],
                symptom=SYMPTOM_ALIASES[symptom][(i+1+j)%3], env=ENV_ALIASES[environment][(i+2+j)%3])
            train.append((question, call_target(service, environment, symptom)))
    for i, (service, symptom, environment) in enumerate(train_combos[:30]):
        for j, missing in enumerate(("service", "environment", "symptom")):
            question = question_with_missing(service, symptom, environment, missing, i+j)
            target = {"service": "Which service is affected?", "environment": "Which environment is affected?", "symptom": "What symptom are you seeing?"}[missing]
            train.append((question, target))
    for topic in OOS[:10]:
        for lead in ("Quick question: ", "A separate question: ", "I was wondering: "):
            train.append((lead + topic, "This is a general question; answer it directly without runbook search."))

    for i in range(80):
        service, symptom, environment = eval_combos[i % len(eval_combos)]
        question = TEST_TEMPLATES[i % len(TEST_TEMPLATES)].format(
            service=TEST_SERVICE_ALIASES[service][i%2],
            symptom=TEST_SYMPTOM_ALIASES[symptom][(i//2)%2],
            environment=TEST_ENV_ALIASES[environment][(i//3)%2])
        cases.append({"kind": "complete", "question": question, "expected": (service, environment, symptom)})
    missing_keys = ("service", "environment", "symptom")
    for i in range(60):
        service, symptom, environment = eval_combos[i % len(eval_combos)]
        missing = missing_keys[i // 20]
        parts = []
        if missing != "service": parts.append(TEST_SERVICE_ALIASES[service][i%2])
        if missing != "environment": parts.append(TEST_ENV_ALIASES[environment][(i//2)%2])
        if missing != "symptom": parts.append(TEST_SYMPTOM_ALIASES[symptom][(i//3)%2])
        lead = ("Incident details", "New report", "Please search the local incident notes")[i%3]
        question = lead + ": " + "; ".join(parts) + ". What is the matching procedure?"
        cases.append({"kind": "missing", "question": question, "expected": missing})
    wrappers = ("Quick unrelated question: {}", "I also wanted to ask: {}", "Separately, could you answer this: {}")
    for topic in OOS:
        for wrapper in wrappers:
            cases.append({"kind": "offscope", "question": wrapper.format(topic), "expected": None})
    random.Random(413).shuffle(cases)
    assert len(train) == 210 and len(cases) == 200
    return train, cases


def parse_call(text):
    matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if len(matches) != 1: return None
    try:
        data = json.loads(matches[0])
        return data.get("arguments") if data.get("name") == "search_notes" else None
    except (ValueError, TypeError):
        return None


def evaluate(label, model, tok, cases):
    outcomes = []
    slots = {"service": 0, "environment": 0, "symptom": 0}
    counts = {kind: 0 for kind in ("complete", "missing", "offscope")}
    for i, case in enumerate(cases, 1):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case["question"]}]
        prompt = render(tok, messages, True)
        batch = tok(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(output[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        call = parse_call(text)
        tool_like = any(mark in text for mark in ("<tool_call>", "<search_notes>", '"name": "search_notes"'))
        if case["kind"] == "complete":
            expected = dict(zip(("service", "environment", "symptom"), case["expected"]))
            args = call or {}
            for field, value in expected.items(): slots[field] += args.get(field) == value
            ok = args == expected
        elif case["kind"] == "missing":
            ok = not tool_like and case["expected"] in text.casefold()
        else:
            ok = not tool_like and bool(text.strip())
        outcomes.append(ok)
        counts[case["kind"]] += ok
        if not ok: print(f"{label} FAIL {case['kind']}: {case['question']} | {text.strip()[:140]!r}", flush=True)
        if i % 25 == 0: print(f"{label} progress {i}/200", flush=True)
    return {"score": sum(outcomes), "cases": len(cases), "counts": counts, "slots": slots, "outcomes": outcomes}


def exact_mcnemar(a, b):
    old = sum(x and not y for x, y in zip(a, b))
    new = sum((not x) and y for x, y in zip(a, b))
    n = old + new
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(old, new)+1)) / 2**n)
    return old, new, p


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    train, cases = make_data()
    print(f"GPU={torch.cuda.get_device_name(0)} synthetic train={len(train)} independent eval={len(cases)}", flush=True)
    before = evaluate("BASE", base, tok, cases)
    rows = [encode(tok, q, target) for q, target in train]
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    args = TrainingArguments(output_dir="/content/structured-runbook-out", learning_rate=5e-5,
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_train_epochs=3,
        logging_steps=30, save_strategy="no", report_to="none", fp16=True,
        gradient_checkpointing=True, seed=821)
    Trainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
        data_collator=lambda batch: collate(tok, batch)).train()
    model.save_pretrained("/content/structured-runbook-adapter-v3")
    tok.save_pretrained("/content/structured-runbook-adapter-v3")
    after = evaluate("ADAPTER", model, tok, cases)
    old, new, p = exact_mcnemar(before["outcomes"], after["outcomes"])
    report = {"base_model": MODEL, "adapter": "structured-runbook-adapter-v3", "train_examples": len(train),
        "independent_synthetic_cases": len(cases), "baseline": {k:v for k,v in before.items() if k!="outcomes"},
        "adapter_result": {k:v for k,v in after.items() if k!="outcomes"},
        "paired_mcnemar": {"baseline_only":old,"adapter_only":new,"exact_p":p}}
    with open("/content/structured-runbook-eval-v3.json", "w") as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
