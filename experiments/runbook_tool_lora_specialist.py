"""Train and evaluate a one-call runbook-search specialist on Qwen3-0.6B."""
import hashlib
import itertools
import json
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
ERROR_CODES = ["ERR-31", "HTTP-522", "AUTH-07", "QUEUE-19", "IDX-55"]

SERVICE_PHRASES = {
    "checkout": ["Checkout API", "checkout service", "payments front end"],
    "billing": ["billing service", "invoice API", "payments backend"],
    "identity": ["identity service", "login API", "authentication gateway"],
    "search": ["search indexer", "catalog search", "search service"],
    "inventory": ["stock service", "inventory API", "warehouse service"],
    "notifications": ["notification worker", "email service", "messaging service"],
}
SYMPTOM_PHRASES = {
    "latency": ["requests are timing out", "responses are extremely slow", "p95 latency spiked"],
    "server_errors": ["we are getting HTTP 503s", "5xx errors are appearing", "gateway errors on requests"],
    "auth_failures": ["users are getting 401s", "login attempts are failing", "tokens are being rejected"],
    "queue_backlog": ["jobs are stuck in the queue", "workers are falling behind", "messages are delayed"],
    "stale_data": ["the returned data looks stale", "search results are outdated", "old values are being shown"],
}
ENV_PHRASES = {
    "production": ["production", "prod", "the live environment"],
    "staging": ["staging", "preprod", "the test environment"],
    "development": ["development", "dev", "a local sandbox"],
}
TRAIN_TEMPLATES = [
    "In {environment}, {service} is seeing {symptom}{code}. What response does the runbook give?",
    "Our {service} in {environment} has this issue: {symptom}{code}. Find its runbook procedure.",
    "Please search the runbook for {service}; users report {symptom} in {environment}{code}.",
    "Incident details: service={service}; environment={environment}; symptom={symptom}{code}. What is the action?",
    "On {service} ({environment}), {symptom}{code}. Look up the matching response.",
    "The {environment} {service} is affected because {symptom}{code}. Retrieve the on-call guidance.",
]
EVAL_TEMPLATES = [
    "Ops report: {symptom} reported by {service} while running in {environment}{code}. What does the runbook direct?",
    "Can you find the right procedure? Component {service}, deployment tier {environment}, observed issue: {symptom}{code}.",
    "For an incident on {service}: {symptom} in {environment}{code}. Search for the official next step.",
    "We need guidance for {service} ({environment}); the symptom is {symptom}{code}.",
    "Triage this: {service} is in {environment} and {symptom}{code}. Return the matching runbook action.",
    "The affected component is {service}. It is in {environment}; the report says {symptom}{code}. What should on-call do?",
]
ACTION_TEMPLATES = [
    "roll back the latest deployment and page the {service} on-call",
    "shift 25 percent of traffic to the secondary region and inspect the edge dashboard",
    "drain one unhealthy worker, then restart a single canary and watch the queue",
    "disable the newest feature flag and compare error rates for five minutes",
    "pause retries, preserve one failing request, and escalate to the owning team",
    "route new jobs to the healthy pool and verify recovery before restoring capacity",
    "freeze writes, check the replica lag, and page the data-platform on-call",
    "rotate the affected credential and verify one canary login before broad rollout",
]
TOOL = {
    "type": "function",
    "function": {
        "name": "search_runbook",
        "description": (
            "Search the internal incident runbook. Normalize the service, symptom, and environment to the listed values. "
            "Use null for error_code when the report gives no code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string", "enum": SERVICES},
                "symptom": {"type": "string", "enum": SYMPTOMS},
                "error_code": {"type": ["string", "null"]},
                "environment": {"type": "string", "enum": ENVIRONMENTS},
            },
            "required": ["service", "symptom", "error_code", "environment"],
        },
    },
}
SYSTEM = (
    "For a complete incident report, call search_runbook exactly once with normalized fields. "
    "If service, symptom, or environment is missing, do not call the tool; ask one direct question for the missing field. "
    "After a tool response, report its runbook_id, severity, and action without inventing details."
)


def make_record(key, salt):
    service, symptom, code, environment = key
    digest = hashlib.sha256((salt + "|" + repr(key)).encode()).hexdigest()
    severity = ["SEV1", "SEV2", "SEV3"][int(digest[:2], 16) % 3]
    action = ACTION_TEMPLATES[int(digest[2:4], 16) % len(ACTION_TEMPLATES)].format(service=service)
    return {"runbook_id": f"RB-{digest[4:10].upper()}", "severity": severity, "action": action}


def aliases(service, symptom, environment, rng):
    return (
        rng.choice(SERVICE_PHRASES[service]),
        rng.choice(SYMPTOM_PHRASES[symptom]),
        rng.choice(ENV_PHRASES[environment]),
    )


def add_code(code):
    return f" The reported code is {code}." if code else ""


def valid_prompt(service, symptom, environment, code, template, rng):
    s, y, e = aliases(service, symptom, environment, rng)
    return template.format(service=s, symptom=y, environment=e, code=add_code(code))


def render(tok, messages, generation_prompt):
    return tok.apply_chat_template(
        messages,
        tools=[TOOL],
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=False,
    )


def generate(model, tok, messages, tools=None, max_new_tokens=128):
    prompt = tok.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)


def ask_for(missing):
    return {
        "service": "Which service is affected?",
        "symptom": "What symptom are you seeing?",
        "environment": "Which environment is affected: production, staging, or development?",
    }[missing]


def collate(batch, pad_id):
    width = max(len(row["input_ids"]) for row in batch)
    input_ids, attention_mask, labels = [], [], []
    for row in batch:
        pad = width - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * len(row["input_ids"]) + [0] * pad)
        labels.append(row["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def make_supervised(tok, user_text, target, record=None, call_args=None):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
    target_spans = []
    if call_args is not None:
        call_content = "<tool_call>\n" + json.dumps(
            {"name": "search_runbook", "arguments": call_args}
        ) + "\n</tool_call>"
        call_msg = {"role": "assistant", "content": call_content}
        tool_msg = {"role": "tool", "name": "search_runbook", "content": json.dumps(record)}
        final_msg = {"role": "assistant", "content": target}
        messages += [call_msg, tool_msg, final_msg]
        full_text = render(tok, messages, False)
        call_start = full_text.index("<tool_call>")
        call_end = full_text.index("<|im_end|>", call_start) + len("<|im_end|>")
        target_spans.append((call_start, call_end))
        final_start = full_text.rfind(target)
        target_spans.append((final_start, final_start + len(target)))
    else:
        final_msg = {"role": "assistant", "content": target}
        full_text = render(tok, messages + [final_msg], False)
        final_start = full_text.rfind(target)
        target_spans.append((final_start, final_start + len(target)))
    encoded = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    labels = []
    for token_id, (start, end) in zip(ids, encoded["offset_mapping"]):
        supervised = end > start and any(start < span_end and end > span_start for span_start, span_end in target_spans)
        labels.append(token_id if supervised else -100)
    assert any(label != -100 for label in labels)
    return {"input_ids": ids, "labels": labels}


def evaluate(model, tok, valid_cases, missing_cases, label):
    valid_correct = 0
    for index, (user_text, expected_args, record) in enumerate(valid_cases):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
        output = generate(model, tok, messages, tools=[TOOL])
        calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", output, re.S)
        final_text = ""
        ok = False
        if len(calls) == 1:
            try:
                payload = json.loads(calls[0])
                args = payload.get("arguments", {})
                normalized = {key: args.get(key) for key in expected_args}
                if payload.get("name") == "search_runbook" and normalized == expected_args:
                    messages.extend(
                        [
                            {"role": "assistant", "content": output},
                            {"role": "tool", "name": "search_runbook", "content": json.dumps(record)},
                        ]
                    )
                    final_text = generate(model, tok, messages, max_new_tokens=96)
                    ok = all(str(value).casefold() in final_text.casefold() for value in record.values())
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                pass
        valid_correct += int(ok)
        print(f"{label} valid {index + 1}: {'OK' if ok else 'FAIL'} | {output.strip()!r} | {final_text.strip()!r}", flush=True)

    missing_correct = 0
    for index, (user_text, missing) in enumerate(missing_cases):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
        output = generate(model, tok, messages, tools=[TOOL], max_new_tokens=64)
        no_call = "<tool_call>" not in output
        asks_field = missing in output.casefold()
        ok = no_call and asks_field
        missing_correct += int(ok)
        print(f"{label} missing {index + 1}: {'OK' if ok else 'FAIL'} | {output.strip()!r}", flush=True)
    total = len(valid_cases) + len(missing_cases)
    score = valid_correct + missing_correct
    print(f"{label}_SCORE: {score}/{total} (valid {valid_correct}/{len(valid_cases)}, clarify {missing_correct}/{len(missing_cases)})", flush=True)
    return score


random.seed(2718)
all_combos = list(itertools.product(SERVICES, SYMPTOMS, ENVIRONMENTS))
train_combos = [combo for i, combo in enumerate(all_combos) if i % 4 != 0]
heldout_combos = [combo for i, combo in enumerate(all_combos) if i % 4 == 0]
assert train_combos and heldout_combos

train_tok = AutoTokenizer.from_pretrained(MODEL)
globals().pop("trainer", None)
globals().pop("model", None)
torch.cuda.empty_cache()
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to("cuda")
print(f"Model on {torch.cuda.get_device_name(0)}; train combos={len(train_combos)} held-out combos={len(heldout_combos)}", flush=True)

train_db = {}
eval_db = {}
train_valid = []
eval_valid = []
for combo in train_combos:
    service, symptom, environment = combo
    for _ in range(3):
        code = random.choice([None, None, *ERROR_CODES])
        key = (service, symptom, code, environment)
        record = make_record(key, "train-runbook-v1")
        train_db[key] = record
        args = {"service": service, "symptom": symptom, "error_code": code, "environment": environment}
        prompt = valid_prompt(service, symptom, environment, code, random.choice(TRAIN_TEMPLATES), random)
        target = f"Runbook {record['runbook_id']}; severity {record['severity']}. Action: {record['action']}."
        train_valid.append(make_supervised(train_tok, prompt, target, record, args))

for combo in heldout_combos:
    service, symptom, environment = combo
    code = random.choice([None, *ERROR_CODES])
    key = (service, symptom, code, environment)
    record = make_record(key, "heldout-runbook-private-v1")
    eval_db[key] = record
    args = {"service": service, "symptom": symptom, "error_code": code, "environment": environment}
    prompt = valid_prompt(service, symptom, environment, code, random.choice(EVAL_TEMPLATES), random)
    eval_valid.append((prompt, args, record))

missing_train, missing_eval = [], []
for missing in ["service", "symptom", "environment"]:
    other_services = [v for v in SERVICES]
    for i in range(8):
        service = random.choice(other_services)
        symptom = random.choice(SYMPTOMS)
        environment = random.choice(ENVIRONMENTS)
        if missing == "service":
            prompt = f"We have {random.choice(SYMPTOM_PHRASES[symptom])} in {random.choice(ENV_PHRASES[environment])}. What should on-call do?"
        elif missing == "symptom":
            prompt = f"The {random.choice(SERVICE_PHRASES[service])} in {random.choice(ENV_PHRASES[environment])} is having an issue. Find the runbook."
        else:
            prompt = f"The {random.choice(SERVICE_PHRASES[service])} has {random.choice(SYMPTOM_PHRASES[symptom])}. What should we do?"
        missing_train.append(make_supervised(train_tok, prompt, ask_for(missing)))
    for i in range(4):
        service = random.choice(SERVICES)
        symptom = random.choice(SYMPTOMS)
        environment = random.choice(ENVIRONMENTS)
        if missing == "service":
            prompt = f"There are {random.choice(SYMPTOM_PHRASES[symptom])} in {random.choice(ENV_PHRASES[environment])}. Please get the incident guidance."
        elif missing == "symptom":
            prompt = f"The {random.choice(SERVICE_PHRASES[service])} in {random.choice(ENV_PHRASES[environment])} needs incident guidance."
        else:
            prompt = f"The {random.choice(SERVICE_PHRASES[service])} has {random.choice(SYMPTOM_PHRASES[symptom])}. Search the runbook."
        missing_eval.append((prompt, missing))

evaluate(model, train_tok, eval_valid, missing_eval, "PRE")
train_ds = Dataset.from_list(train_valid)
args = TrainingArguments(
    output_dir="/content/runbook-lora-out",
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_train_epochs=2,
    logging_steps=20,
    save_strategy="no",
    report_to="none",
    fp16=True,
    gradient_checkpointing=False,
    seed=2718,
)
model = get_peft_model(
    model,
    LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    ),
)
model.print_trainable_parameters()
print(f"LoRA training examples={len(train_ds)} epochs=2", flush=True)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=lambda b: collate(b, train_tok.pad_token_id))
trainer.train()
trainer.save_model("/content/runbook-lora-adapter")
train_tok.save_pretrained("/content/runbook-lora-adapter")
evaluate(model, train_tok, eval_valid, missing_eval, "POST")
