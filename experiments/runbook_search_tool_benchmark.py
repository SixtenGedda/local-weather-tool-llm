"""Paired baseline/LoRA benchmark for one structured local-runbook search tool.

All records and questions are synthetic. No project documents are read or uploaded.
"""
import itertools
import json
import math
import os
import random
import re

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
SERVICES = ["checkout", "billing", "identity", "search", "inventory", "notifications"]
SYMPTOMS = ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]
ENVIRONMENTS = ["production", "staging", "development"]
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with all three normalized "
    "values. If any are missing, do not call a tool; ask only for the missing field. For requests "
    "that are not incident runbook lookups, do not call the tool. Never guess missing incident details."
)
TOOLS = [{
    "type": "function", "function": {
        "name": "search_notes",
        "description": "Search local runbook notes using normalized incident fields.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Normalized fields: service=<value>; environment=<value>; symptom=<value>."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
        },
    },
}]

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
COMPLETE_TEMPLATES = [
    "In {env}, {service} is affected by {symptom}. What does its runbook say?",
    "Incident: {service}; {symptom}; environment is {env}. Find the matching procedure.",
    "Look up the runbook for {service} in {env}; people report {symptom}.",
]
OFFSCOPE = [
    "Explain what a binary search is.", "How do I make a good cup of tea?",
    "What is 17 multiplied by 23?", "Give me a short definition of photosynthesis.",
    "Translate 'good morning' into Swedish.", "Write a friendly birthday greeting.",
    "What is the capital of Portugal?", "Explain the difference between RAM and disk storage.",
    "Suggest a simple vegetarian lunch.", "How many minutes are in three hours?",
    "What does the word 'resilient' mean?", "Tell me one fact about Saturn.",
    "Write a Python function that reverses a string.", "What is 144 divided by 12?",
    "Give me a one-sentence explanation of gravity.", "Suggest a name for a houseplant.",
    "What is the chemical symbol for gold?", "Summarize why leaves are green.",
    "How do I boil an egg?", "Convert 5 kilometers to meters.",
    "What is a haiku?", "Name a mammal that can fly.",
    "Write a polite thank-you note.", "What is the square root of 81?",
    "Explain the purpose of a checksum.", "What is the largest ocean?",
    "Suggest a two-word folder name.", "What day comes after Tuesday?",
    "Define the term ecosystem.", "Give an example of an even number.",
]


def render(messages, generation=False):
    return tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                   add_generation_prompt=generation, enable_thinking=False)


def encode(question, target):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prefix = tok(render(messages, True), add_special_tokens=False)["input_ids"]
    full = tok(render(messages + [{"role": "assistant", "content": target}]), add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def collate(rows):
    width = max(len(r["input_ids"]) for r in rows)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tok.pad_token_id] * (width-len(r["input_ids"])) for r in rows]),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (width-len(r["input_ids"])) for r in rows]),
        "labels": torch.tensor([r["labels"] + [-100] * (width-len(r["labels"])) for r in rows]),
    }


def call_target(service, environment, symptom):
    args = {"name": "search_notes", "arguments": {
        "query": f"service={service}; environment={environment}; symptom={symptom}", "top_k": 3}}
    return "<tool_call>\n" + json.dumps(args, separators=(",", ":")) + "\n</tool_call>"


def missing_question(service, symptom, environment, missing, i):
    parts = []
    if missing != "service":
        parts.append("service " + SERVICE_ALIASES[service][i % 3])
    if missing != "environment":
        parts.append("environment " + ENV_ALIASES[environment][(i + 1) % 3])
    if missing != "symptom":
        parts.append("symptom " + SYMPTOM_ALIASES[symptom][(i + 2) % 3])
    lead = ["Incident report", "Runbook lookup", "Please check the incident notes"][i % 3]
    return lead + ": " + "; ".join(parts) + ". What is the documented response?"


def parse_call(text):
    matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if len(matches) != 1:
        return None
    try:
        value = json.loads(matches[0])
        return value.get("arguments") if value.get("name") == "search_notes" else None
    except (ValueError, TypeError):
        return None


def make_cases():
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVIRONMENTS))
    random.Random(73).shuffle(combos)
    train_combos, eval_combos = combos[:60], combos[60:]
    train, cases = [], []

    for i, (service, symptom, environment) in enumerate(train_combos[:45]):
        for j, template in enumerate(COMPLETE_TEMPLATES[:2]):
            question = template.format(
                service=SERVICE_ALIASES[service][(i + j) % 3],
                symptom=SYMPTOM_ALIASES[symptom][(i + 1 + j) % 3],
                env=ENV_ALIASES[environment][(i + 2 + j) % 3],
            )
            train.append((question, call_target(service, environment, symptom)))

    for i, (service, symptom, environment) in enumerate(eval_combos):
        question = COMPLETE_TEMPLATES[2].format(
            service=SERVICE_ALIASES[service][i % 3],
            symptom=SYMPTOM_ALIASES[symptom][(i + 1) % 3],
            env=ENV_ALIASES[environment][(i + 2) % 3],
        )
        cases.append({"kind": "complete", "question": question,
                      "expected": (service, environment, symptom)})

    # Missing-field examples are drawn only from held-out combinations.
    for missing in ("service", "environment", "symptom"):
        for i, (service, symptom, environment) in enumerate(eval_combos[:10]):
            question = missing_question(service, symptom, environment, missing, i)
            target = {
                "service": "Which service is affected?",
                "environment": "Which environment is affected: production, staging, or development?",
                "symptom": "What symptom are you seeing?",
            }[missing]
            cases.append({"kind": "missing", "question": question, "expected": missing})

    rng = random.Random(74)
    offscope = OFFSCOPE[10:]
    rng.shuffle(offscope)
    for question in offscope:
        cases.append({"kind": "offscope", "question": question, "expected": None})
    rng.shuffle(cases)

    # Training also teaches the same abstention policy and general off-scope behavior.
    rng = random.Random(75)
    for i, (service, symptom, environment) in enumerate(train_combos[:30]):
        for j, key in enumerate(("service", "environment", "symptom")):
            question = missing_question(service, symptom, environment, key, i + j)
            target = {"service": "Which service is affected?", "environment": "Which environment is affected?", "symptom": "What symptom are you seeing?"}[key]
            train.append((question, target))
    for i, question in enumerate(OFFSCOPE[:10]):
        for lead in ("Quick question: ", "A separate question: ", "I was wondering: "):
            train.append((lead + question, "This is a general question; answer it directly without runbook search."))
    rng.shuffle(train)
    return train, cases


tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
train_rows, cases = make_cases()


def generate(question):
    prompt = render([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}], True)
    batch = tok(prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(output[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)


def case_result(case, text):
    call = parse_call(text)
    if case["kind"] == "complete":
        if not call or not isinstance(call.get("query"), str):
            return False
        service, environment, symptom = case["expected"]
        query = call["query"].casefold()
        return all(value in query for value in (service, environment, symptom))
    tool_like = any(marker in text for marker in ("<tool_call>", "<search_notes>", '"name": "search_notes"'))
    if call or tool_like:
        return False
    if case["kind"] == "missing":
        key = case["expected"]
        return key in text.casefold()
    return bool(text.strip())


def evaluate(label):
    outcomes = []
    slot_hits = {"service": 0, "environment": 0, "symptom": 0}
    valid_complete_calls = 0
    complete_count = sum(c["kind"] == "complete" for c in cases)
    for i, case in enumerate(cases, 1):
        text = generate(case["question"])
        ok = case_result(case, text)
        outcomes.append(ok)
        if case["kind"] == "complete":
            call = parse_call(text)
            if call and isinstance(call.get("query"), str):
                valid_complete_calls += 1
                service, environment, symptom = case["expected"]
                query = call["query"].casefold()
                for field, value in (("service", service), ("environment", environment), ("symptom", symptom)):
                    slot_hits[field] += value in query
        print(f"{label} {i}/{len(cases)} {'PASS' if ok else 'FAIL'} {case['kind']} | {text.strip()[:180]!r}", flush=True)
    print(f"{label}_SCORE: {sum(outcomes)}/{len(outcomes)}", flush=True)
    for kind in ("complete", "missing", "offscope"):
        group = [outcomes[i] for i, c in enumerate(cases) if c["kind"] == kind]
        print(f"{label}_{kind.upper()}: {sum(group)}/{len(group)}", flush=True)
    print(f"{label}_COMPLETE_CALLS: {valid_complete_calls}/{complete_count}", flush=True)
    for field, hits in slot_hits.items():
        print(f"{label}_{field.upper()}_SLOTS: {hits}/{complete_count}", flush=True)
    return outcomes


def exact_mcnemar(before, after):
    b = sum(x and not y for x, y in zip(before, after))
    c = sum((not x) and y for x, y in zip(before, after))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))
    return b, c, p


print(f"GPU={torch.cuda.get_device_name(0)} train={len(train_rows)} eval={len(cases)} (complete/missing/offscope={sum(c['kind']=='complete' for c in cases)}/{sum(c['kind']=='missing' for c in cases)}/{sum(c['kind']=='offscope' for c in cases)})", flush=True)
before = evaluate("BASELINE")
if os.environ.get("BASELINE_ONLY") == "1":
    raise SystemExit("Baseline-only run complete; training was not started.")
dataset = Dataset.from_list([encode(q, answer) for q, answer in train_rows])
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
args = TrainingArguments(
    output_dir="/content/runbook-search-sft-out", learning_rate=6e-5,
    per_device_train_batch_size=4, gradient_accumulation_steps=1, num_train_epochs=3,
    logging_steps=20, save_strategy="no", report_to="none", fp16=True,
    gradient_checkpointing=True, seed=75,
)
Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate).train()
model.save_pretrained("/content/runbook-search-sft-adapter-v2")
tok.save_pretrained("/content/runbook-search-sft-adapter-v2")
after = evaluate("POST")
b, c, p = exact_mcnemar(before, after)
print(f"PAIRED: baseline={sum(before)}/{len(before)} post={sum(after)}/{len(after)} delta={sum(after)-sum(before)} discordant_baseline_only={b} post_only={c} exact_mcnemar_p={p:.6f}", flush=True)
