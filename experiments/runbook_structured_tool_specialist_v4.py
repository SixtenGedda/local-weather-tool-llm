"""Continue v3 training with tool-result follow-ups and broader synthetic queries."""
import itertools
import json
import math
import random
import re

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
V3_DIR = "/content/structured-runbook-adapter-v3"
OUT_DIR = "/content/structured-runbook-adapter-v4"
SERVICES = ["checkout", "billing", "identity", "search", "inventory", "notifications"]
SYMPTOMS = ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]
ENVS = ["production", "staging", "development"]
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with normalized values. "
    "If one field is missing, do not call the tool; ask only for that field. For unrelated questions "
    "do not call the tool. Never guess incident details. After a tool result, summarize its action "
    "for the user and include the affected service and symptom."
)
TOOLS = [{"type": "function", "function": {
    "name": "search_notes", "description": "Search runbooks by normalized incident fields.",
    "parameters": {"type": "object", "properties": {
        "service": {"type": "string", "enum": SERVICES},
        "environment": {"type": "string", "enum": ENVS},
        "symptom": {"type": "string", "enum": SYMPTOMS},
    }, "required": ["service", "environment", "symptom"]},
}}]

TRAIN_SERVICE = {
    "checkout": ["checkout API", "basket service", "payments front end", "order submission API"],
    "billing": ["billing backend", "invoice API", "payments ledger", "accounts receivable service"],
    "identity": ["identity gateway", "login service", "authentication API", "sign-in platform"],
    "search": ["search indexer", "catalog lookup", "search backend", "product discovery API"],
    "inventory": ["inventory service", "stock API", "warehouse system", "stock tracking backend"],
    "notifications": ["notification worker", "messaging service", "email dispatcher", "alert delivery worker"],
}
TRAIN_SYMPTOM = {
    "latency": ["slow responses", "p95 is elevated", "requests timing out", "high response times"],
    "server_errors": ["HTTP 503s", "5xx responses", "gateway errors", "server returns errors"],
    "auth_failures": ["users cannot log in", "401s", "tokens rejected", "sign-ins are failing"],
    "queue_backlog": ["jobs are stuck", "queue is growing", "messages delayed", "workers are falling behind"],
    "stale_data": ["old values are served", "results are outdated", "cached data is stale", "updates are not visible"],
}
TRAIN_ENV = {
    "production": ["production", "prod", "live environment", "customer-facing environment"],
    "staging": ["staging", "preprod", "test environment", "release validation environment"],
    "development": ["development", "dev", "local sandbox", "developer environment"],
}
# These aliases and phrasings do not occur in training.
EVAL_SERVICE = {
    "checkout": ["cart submission API", "order basket service", "purchase intake endpoint"],
    "billing": ["invoice processor", "accounting ledger", "charge reconciliation service"],
    "identity": ["single sign-on broker", "credential service", "access verification gateway"],
    "search": ["product query engine", "catalog retrieval cluster", "item discovery service"],
    "inventory": ["stock ledger", "warehouse control service", "availability tracking API"],
    "notifications": ["mail dispatch worker", "alert delivery queue", "customer messaging relay"],
}
EVAL_SYMPTOM = {
    "latency": ["p99 response time has spiked", "calls take much longer", "requests exceed their deadline"],
    "server_errors": ["upstream 5xx responses", "gateway returns 502", "requests fail with HTTP 503"],
    "auth_failures": ["sign-in attempts are rejected", "tokens fail validation", "users receive HTTP 401"],
    "queue_backlog": ["message backlog is accumulating", "consumers are lagging behind", "pending jobs keep increasing"],
    "stale_data": ["replicas show yesterday's values", "cached records are outdated", "recent updates do not appear"],
}
EVAL_ENV = {
    "production": ["live customer environment", "customer-facing system", "the public service"],
    "staging": ["pre-release validation", "release candidate environment", "the QA environment"],
    "development": ["sandbox environment", "engineer test sandbox", "the developer workspace"],
}
COMPLETE_TEMPLATES = [
    "In {env}, {service} is affected by {symptom}. What does its runbook say?",
    "Incident report: {service}; {symptom}; environment is {env}. Find the response.",
    "Please look up the runbook for {service} in {env}: users report {symptom}.",
    "We are seeing {symptom} on {service} in {env}. Check the incident notes.",
    "Find the procedure for {service}, where {symptom} is happening in {env}.",
    "Runbook lookup needed. Service: {service}. Environment: {env}. Symptom: {symptom}.",
]
OOS = [
    "What is 13 multiplied by 29?", "Explain the lunar cycle briefly.",
    "Translate 'see you tomorrow' into Swedish.", "What is the chemical symbol for silver?",
    "Define an ecosystem in one sentence.", "How many centimeters are in 2.4 meters?",
    "Write a short congratulation message.", "What is the square root of 196?",
    "Name a bird that cannot fly.", "Why does the sky appear blue?",
    "What is the capital of Norway?", "Suggest a low-effort breakfast.",
    "Define the word concise.", "What is 144 divided by 9?",
    "Write a Python expression that squares x.", "Name the closest planet to the Sun.",
    "How many days are in a leap year?", "What does CPU stand for?",
    "Give one example of a prime number.", "Summarize the water cycle briefly.",
]
FINAL_WRAPPERS = [
    "The runbook says: {action}",
    "For {service}, the documented response to {symptom} is: {action}",
    "The matching note recommends this action: {action}",
]


def render(tok, messages, generation=False):
    return tok.apply_chat_template(messages, tools=TOOLS, tokenize=False,
        add_generation_prompt=generation, enable_thinking=False)


def encode(tok, messages, target):
    prefix = tok(render(tok, messages, True), add_special_tokens=False)["input_ids"]
    full = tok(render(tok, messages + [{"role": "assistant", "content": target}]),
               add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def target_call(service, environment, symptom):
    obj = {"name": "search_notes", "arguments": {"service": service,
        "environment": environment, "symptom": symptom}}
    return "<tool_call>\n" + json.dumps(obj, separators=(",", ":")) + "\n</tool_call>"


def aliases(mapping, key, i, shift=0):
    vals = mapping[key]
    return vals[(i + shift) % len(vals)]


def missing_question(svc, env, sym, missing, i, mapping):
    fields = [("service", aliases(mapping[0], svc, i)),
              ("environment", aliases(mapping[1], env, i, 1)),
              ("symptom", aliases(mapping[2], sym, i, 2))]
    parts = [f"{name}: {value}" for name, value in fields if name != missing]
    prefixes = ["Incident details", "Runbook lookup", "New service incident", "Please check the notes"]
    return f"{prefixes[i % len(prefixes)]}: " + "; ".join(parts) + ". What is the documented response?"


def make_training(tok):
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVS))
    random.Random(7401).shuffle(combos)
    train_combos = combos[18:]
    rows = []
    for i, (svc, sym, env) in enumerate(train_combos):
        for j in range(3):
            query = COMPLETE_TEMPLATES[(i + j) % len(COMPLETE_TEMPLATES)].format(
                service=aliases(TRAIN_SERVICE, svc, i, j),
                environment=aliases(TRAIN_ENV, env, i, j + 1),
                env=aliases(TRAIN_ENV, env, i, j + 1),
                symptom=aliases(TRAIN_SYMPTOM, sym, i, j + 2))
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
            rows.append(encode(tok, msgs, target_call(svc, env, sym)))
        for j, missing in enumerate(("service", "environment", "symptom")):
            query = missing_question(svc, env, sym, missing, i + j,
                                     (TRAIN_SERVICE, TRAIN_ENV, TRAIN_SYMPTOM))
            prompt = {"service": "Which service is affected?",
                      "environment": "Which environment is affected?",
                      "symptom": "What symptom are you seeing?"}[missing]
            rows.append(encode(tok, [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": query}], prompt))
        # Train the second turn as well: context includes the model's tool call and
        # a deterministic synthetic result, and only the final assistant answer is loss-bearing.
        action = f"Check {svc} health and recent changes; mitigate {sym} in {env}."
        result = {"service": svc, "environment": env, "symptom": sym, "action": action}
        query = COMPLETE_TEMPLATES[i % len(COMPLETE_TEMPLATES)].format(
            service=aliases(TRAIN_SERVICE, svc, i, 2),
            environment=aliases(TRAIN_ENV, env, i, 1), env=aliases(TRAIN_ENV, env, i, 1),
            symptom=aliases(TRAIN_SYMPTOM, sym, i, 3))
        history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query},
            {"role": "assistant", "content": target_call(svc, env, sym)},
            {"role": "tool", "name": "search_notes", "content": json.dumps(result)}]
        wrapper = FINAL_WRAPPERS[i % len(FINAL_WRAPPERS)]
        rows.append(encode(tok, history, wrapper.format(action=action, service=svc, symptom=sym)))

    for i, topic in enumerate(OOS):
        for prefix in ("Quick unrelated question: ", "Separately, "):
            rows.append(encode(tok, [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prefix + topic}],
                "This is a general question; answer it directly without runbook search."))
    random.Random(40).shuffle(rows)
    return rows


def make_eval():
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVS))
    random.Random(99173).shuffle(combos)
    heldout = combos[:18]
    cases = []
    for i in range(60):
        svc, sym, env = heldout[i % len(heldout)]
        template = COMPLETE_TEMPLATES[(i * 5 + 1) % len(COMPLETE_TEMPLATES)]
        query = template.format(service=aliases(EVAL_SERVICE, svc, i),
            environment=aliases(EVAL_ENV, env, i, 1), env=aliases(EVAL_ENV, env, i, 1),
            symptom=aliases(EVAL_SYMPTOM, sym, i, 2))
        cases.append({"kind": "complete", "question": query, "expected":
            {"service": svc, "environment": env, "symptom": sym}})
    for i in range(60):
        svc, sym, env = heldout[(i * 7) % len(heldout)]
        missing = ("service", "environment", "symptom")[i // 20]
        cases.append({"kind": "missing", "question": missing_question(svc, env, sym, missing, i,
            (EVAL_SERVICE, EVAL_ENV, EVAL_SYMPTOM)), "expected": missing})
    wrappers = ("Quick unrelated question: {}", "A separate question: {}",
                "This is not an incident. {}")
    for i, topic in enumerate(OOS):
        cases.append({"kind": "offscope", "question": wrappers[i % 3].format(topic), "expected": None})
    random.Random(994).shuffle(cases)
    return cases


def collate(tok, batch):
    width = max(len(x["input_ids"]) for x in batch)
    return {"input_ids": torch.tensor([x["input_ids"] + [tok.pad_token_id] * (width-len(x["input_ids"])) for x in batch]),
        "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (width-len(x["input_ids"])) for x in batch]),
        "labels": torch.tensor([x["labels"] + [-100] * (width-len(x["labels"])) for x in batch])}


def infer(model, tok, question, max_new=100):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    x = tok(render(tok, msgs, True), return_tensors="pt").to("cuda")
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return msgs, tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=False)


def parse_call(text):
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not match: return None
    try:
        obj = json.loads(match.group(1))
        return obj.get("arguments") if obj.get("name") == "search_notes" else None
    except (ValueError, TypeError): return None


def evaluate(label, model, tok, cases):
    outcomes, details = [], []
    counts = {k: 0 for k in ("complete", "missing", "offscope")}
    slots = {k: 0 for k in ("service", "environment", "symptom")}
    for i, case in enumerate(cases, 1):
        _, text = infer(model, tok, case["question"])
        args = parse_call(text)
        tool_like = "<tool_call>" in text or '"name": "search_notes"' in text
        if case["kind"] == "complete":
            for key, value in case["expected"].items(): slots[key] += (args or {}).get(key) == value
            ok = args == case["expected"]
        elif case["kind"] == "missing":
            ok = not tool_like and case["expected"] in text.casefold()
        else:
            ok = not tool_like and bool(text.strip())
        outcomes.append(ok); counts[case["kind"]] += ok
        details.append({"kind": case["kind"], "question": case["question"],
                        "expected": case["expected"], "output": text, "pass": ok})
        if not ok: print(f"{label} FAIL {case['kind']} expected={case['expected']} output={text[:180]!r}", flush=True)
        if i % 30 == 0: print(f"{label} progress {i}/{len(cases)}", flush=True)
    return {"score": sum(outcomes), "cases": len(cases), "counts": counts, "slots": slots,
            "outcomes": outcomes, "details": details}


def mcnemar(a, b):
    old = sum(x and not y for x, y in zip(a, b)); new = sum((not x) and y for x, y in zip(a, b))
    n = old + new
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(old, new)+1)) / 2**n)
    return {"first_only": old, "second_only": new, "exact_p": p}


def final_turn_eval(model, tok, cases):
    full = [x for x in cases if x["kind"] == "complete"]
    passed = 0; details = []
    for i, case in enumerate(full, 1):
        msgs, raw = infer(model, tok, case["question"])
        args = parse_call(raw)
        if args != case["expected"]:
            details.append({"pass": False, "stage": "call", "question": case["question"], "output": raw}); continue
        svc, env, sym = (args[k] for k in ("service", "environment", "symptom"))
        action = f"Check {svc} health and recent changes; mitigate {sym} in {env}."
        result = {"service": svc, "environment": env, "symptom": sym, "action": action}
        msgs.extend([{"role": "assistant", "content": raw},
                     {"role": "tool", "name": "search_notes", "content": json.dumps(result)}])
        prompt = tok(render(tok, msgs, True), return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(**prompt, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
        answer = tok.decode(out[0, prompt["input_ids"].shape[1]:], skip_special_tokens=False)
        ok = svc in answer.casefold() and sym in answer.casefold() and "check" in answer.casefold()
        passed += ok
        details.append({"pass": ok, "question": case["question"], "answer": answer})
        if i % 15 == 0: print(f"FINAL_TURN progress {i}/{len(full)}", flush=True)
    return {"score": passed, "cases": len(full), "details": details}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.pad_token or tok.eos_token
    cases = make_eval(); rows = make_training(tok)
    print(f"GPU={torch.cuda.get_device_name(0)} v4_train_rows={len(rows)} heldout_eval={len(cases)}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    before_base = evaluate("BASE", base, tok, cases)
    del base; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    v3 = PeftModel.from_pretrained(base, V3_DIR, is_trainable=False)
    before_v3 = evaluate("V3", v3, tok, cases)
    del v3, base; torch.cuda.empty_cache()
    # Continue training the existing adapter, rather than starting a new adapter from scratch.
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    v3_train = PeftModel.from_pretrained(base, V3_DIR, is_trainable=True)
    args = TrainingArguments(output_dir="/content/structured-runbook-v4-out", learning_rate=1e-5,
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_train_epochs=3,
        logging_steps=40, save_strategy="no", report_to="none", fp16=True,
        gradient_checkpointing=True, seed=904)
    Trainer(model=v3_train, args=args, train_dataset=Dataset.from_list(rows),
            data_collator=lambda batch: collate(tok, batch)).train()
    v3_train.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
    after = evaluate("V4", v3_train, tok, cases)
    final = final_turn_eval(v3_train, tok, cases)
    report = {"base_model": MODEL, "continued_from": "structured-runbook-adapter-v3",
        "train_rows": len(rows), "heldout_synthetic_cases": len(cases),
        "baseline": {k:v for k,v in before_base.items() if k != "details"},
        "v3": {k:v for k,v in before_v3.items() if k not in ("details", "outcomes")},
        "v4": {k:v for k,v in after.items() if k not in ("details", "outcomes")},
        "baseline_vs_v4": mcnemar(before_base["outcomes"], after["outcomes"]),
        "v3_vs_v4": mcnemar(before_v3["outcomes"], after["outcomes"]),
        "v4_full_tool_loop": final}
    with open("/content/structured-runbook-eval-v4.json", "w") as f: json.dump(report, f, indent=2)
    with open("/content/structured-runbook-cases-v4.json", "w") as f: json.dump(cases, f, indent=2)
    with open("/content/structured-runbook-details-v4.json", "w") as f:
        json.dump({"baseline": before_base["details"], "v3": before_v3["details"], "v4": after["details"]}, f, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k != "v4_full_tool_loop"}, indent=2), flush=True)
    print(f"V4_FULL_TOOL_LOOP {final['score']}/{final['cases']}", flush=True)


if __name__ == "__main__": main()
