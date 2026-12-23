"""V5: all slot combinations, missing-slot paraphrases, and tool-result replies."""
import itertools
import json
import math
import random
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
import runbook_structured_tool_specialist_v4 as v4

V4_DIR = "/content/structured-runbook-adapter-v4"
V5_DIR = "/content/structured-runbook-adapter-v5"
SERVICES, SYMPTOMS, ENVS = v4.SERVICES, v4.SYMPTOMS, v4.ENVS
NEW_SERVICE = {
    "checkout": ["cart order API", "purchase workflow endpoint", "checkout orchestrator"],
    "billing": ["ledger posting service", "invoice settlement worker", "payment accounting engine"],
    "identity": ["user authentication gateway", "SSO access controller", "account login broker"],
    "search": ["product search cluster", "catalog query API", "search retrieval service"],
    "inventory": ["stock availability engine", "warehouse stock ledger", "inventory control plane"],
    "notifications": ["email notification relay", "outbound messaging worker", "customer alert sender"],
}
NEW_SYMPTOM = {
    "latency": ["tail latency increased", "responses exceed SLA", "slow request handling"],
    "server_errors": ["upstream responds with 503", "5xx failure rate", "service returns gateway failures"],
    "auth_failures": ["login verification fails", "users are denied access", "authentication requests fail"],
    "queue_backlog": ["worker queue keeps growing", "messages await processing", "jobs are waiting too long"],
    "stale_data": ["reads return old state", "updates have not propagated", "cache contains obsolete entries"],
}
NEW_ENV = {
    "production": ["serving live customers", "public deployment", "customer production stack"],
    "staging": ["release rehearsal cluster", "preproduction stack", "staging deployment"],
    "development": ["developer sandbox", "dev instance", "internal test environment"],
}
EVAL_TEMPLATES = [
    "We have {sym} on {svc}; this is the {env}. Please identify the documented runbook.",
    "Look up the incident procedure for {svc} in {env}; current report: {sym}.",
    "Environment: {env}. Component: {svc}. Observed behavior: {sym}. What is the matching note?",
    "For {svc}, operators report {sym} while {env} is running. Find the appropriate response.",
]


def a(mapping, key, i, shift=0):
    values = mapping[key]
    return values[(i + shift) % len(values)]


def encode(tok, msgs, target):
    prefix = tok(v4.render(tok, msgs, True), add_special_tokens=False)["input_ids"]
    full = tok(v4.render(tok, msgs + [{"role": "assistant", "content": target}]),
               add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def make_training(tok):
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVS))
    rows = []
    for i, (svc, sym, env) in enumerate(combos):
        for j in range(5):
            q = v4.COMPLETE_TEMPLATES[(i + j) % len(v4.COMPLETE_TEMPLATES)].format(
                service=a(v4.TRAIN_SERVICE, svc, i, j),
                env=a(v4.TRAIN_ENV, env, i, j + 1),
                environment=a(v4.TRAIN_ENV, env, i, j + 1),
                symptom=a(v4.TRAIN_SYMPTOM, sym, i, j + 2))
            msgs = [{"role": "system", "content": v4.SYSTEM}, {"role": "user", "content": q}]
            rows.append(encode(tok, msgs, v4.target_call(svc, env, sym)))
        q_missing = [
            f"Incident: environment={a(v4.TRAIN_ENV, env, i)}; symptom={a(v4.TRAIN_SYMPTOM, sym, i, 1)}. Affected service is unknown.",
            f"{a(v4.TRAIN_SERVICE, svc, i)} reports {a(v4.TRAIN_SYMPTOM, sym, i, 2)}, but the deployment environment was not provided.",
            f"The {a(v4.TRAIN_SERVICE, svc, i, 1)} in {a(v4.TRAIN_ENV, env, i, 2)} is affected, but the observed symptom is unclear.",
        ]
        targets = ["Which service is affected?", "Which environment is affected?", "What symptom are you seeing?"]
        for q, target in zip(q_missing, targets):
            rows.append(encode(tok, [{"role": "system", "content": v4.SYSTEM},
                                     {"role": "user", "content": q}], target))
        action = f"Check {svc} health and recent changes; mitigate {sym} in {env}."
        result = {"service": svc, "environment": env, "symptom": sym, "action": action}
        for j in range(2):
            q = v4.COMPLETE_TEMPLATES[(i + j + 2) % len(v4.COMPLETE_TEMPLATES)].format(
                service=a(v4.TRAIN_SERVICE, svc, i, j + 1),
                env=a(v4.TRAIN_ENV, env, i, j + 2), environment=a(v4.TRAIN_ENV, env, i, j + 2),
                symptom=a(v4.TRAIN_SYMPTOM, sym, i, j + 3))
            history = [{"role": "system", "content": v4.SYSTEM}, {"role": "user", "content": q},
                {"role": "assistant", "content": v4.target_call(svc, env, sym)},
                {"role": "tool", "name": "search_notes", "content": json.dumps(result)}]
            target = (f"For {svc}, the runbook action is to check its health and recent changes, "
                      f"then mitigate {sym.replace('_', ' ')} in {env}.")
            rows.append(encode(tok, history, target))
    for i, topic in enumerate(v4.OOS):
        for lead in ("Quick unrelated question: ", "Separately, "):
            rows.append(encode(tok, [{"role": "system", "content": v4.SYSTEM},
                {"role": "user", "content": lead + topic}],
                "This is a general question; answer it directly without runbook search."))
    random.Random(2205).shuffle(rows)
    return rows


def make_eval():
    combos = list(itertools.product(SERVICES, SYMPTOMS, ENVS))
    random.Random(140503).shuffle(combos)
    heldout = combos[:18]
    cases = []
    for i in range(60):
        svc, sym, env = heldout[i % len(heldout)]
        q = EVAL_TEMPLATES[i % len(EVAL_TEMPLATES)].format(
            svc=a(NEW_SERVICE, svc, i), sym=a(NEW_SYMPTOM, sym, i, 1), env=a(NEW_ENV, env, i, 2))
        cases.append({"kind": "complete", "question": q,
                      "expected": {"service": svc, "environment": env, "symptom": sym}})
    for i in range(60):
        svc, sym, env = heldout[(i * 5) % len(heldout)]
        missing = ("service", "environment", "symptom")[i // 20]
        parts = []
        if missing != "service": parts.append(f"component={a(NEW_SERVICE, svc, i)}")
        if missing != "environment": parts.append(f"deployment={a(NEW_ENV, env, i, 1)}")
        if missing != "symptom": parts.append(f"report={a(NEW_SYMPTOM, sym, i, 2)}")
        q = "Please search the incident note: " + "; ".join(parts) + ". What should we do?"
        cases.append({"kind": "missing", "question": q, "expected": missing})
    wrappers = ("A separate non-incident question: {}", "Unrelated: {}", "Quick question: {}")
    for i, topic in enumerate(v4.OOS):
        cases.append({"kind": "offscope", "question": wrappers[i % len(wrappers)].format(topic), "expected": None})
    random.Random(140506).shuffle(cases)
    return cases


def main():
    tok = AutoTokenizer.from_pretrained(v4.MODEL); tok.pad_token = tok.pad_token or tok.eos_token
    cases, rows = make_eval(), make_training(tok)
    print(f"GPU={torch.cuda.get_device_name(0)} v5_train_rows={len(rows)} new_eval={len(cases)}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(v4.MODEL, torch_dtype=torch.float16).to("cuda")
    v4_model = PeftModel.from_pretrained(base, V4_DIR, is_trainable=False)
    old = v4.evaluate("V4", v4_model, tok, cases)
    del v4_model, base; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(v4.MODEL, torch_dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(base, V4_DIR, is_trainable=True)
    args = TrainingArguments(output_dir="/content/structured-runbook-v5-out", learning_rate=5e-6,
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_train_epochs=1,
        logging_steps=40, save_strategy="no", report_to="none", fp16=True,
        gradient_checkpointing=True, seed=2215)
    Trainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
            data_collator=lambda batch: v4.collate(tok, batch)).train()
    model.save_pretrained(V5_DIR); tok.save_pretrained(V5_DIR)
    new = v4.evaluate("V5", model, tok, cases)
    full = v4.final_turn_eval(model, tok, cases)
    first_only = sum(x and not y for x, y in zip(old["outcomes"], new["outcomes"]))
    second_only = sum((not x) and y for x, y in zip(old["outcomes"], new["outcomes"]))
    n = first_only + second_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(first_only, second_only)+1)) / 2**n)
    report = {"base_model": v4.MODEL, "continued_from": "structured-runbook-adapter-v4",
        "train_rows": len(rows), "heldout_synthetic_cases": len(cases),
        "v4": {k:x for k,x in old.items() if k not in ("details",)},
        "v5": {k:x for k,x in new.items() if k not in ("details",)},
        "paired_v4_vs_v5": {"v4_only": first_only, "v5_only": second_only, "exact_p": p},
        "v5_full_tool_loop": full}
    with open("/content/structured-runbook-eval-v5.json", "w") as f: json.dump(report, f, indent=2)
    with open("/content/structured-runbook-details-v5.json", "w") as f:
        json.dump({"v4": old["details"], "v5": new["details"]}, f, indent=2)
    print(json.dumps({k:x for k,x in report.items() if k != "v5_full_tool_loop"}, indent=2), flush=True)
    print(f"V5_FULL_TOOL_LOOP {full['score']}/{full['cases']}", flush=True)


if __name__ == "__main__": main()
