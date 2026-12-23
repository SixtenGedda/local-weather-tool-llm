"""Train and evaluate a synthetic-only one-tool search specialist for Qwen3-0.6B."""
import json
import random
import re

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
SYSTEM = "For questions about project notes or documentation, call search_notes exactly once with a concise query that preserves the key subject. After a tool response, answer only from its results."
TOOL = [{
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search local project notes and documentation for relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concise search query preserving the user's key subject."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
        },
    },
}]

TRAIN_TEMPLATES = [
    "Search the project docs for {subject}.",
    "What do our notes say about {subject}? Look it up.",
    "Can you find the documentation for {subject}?",
    "I need the project guidance on {subject}; please search for it.",
    "Look through the local notes and tell me about {subject}.",
    "Find the relevant instructions concerning {subject} in the docs.",
    "Please check the project documentation: {subject}.",
    "Where is {subject} documented? Search the notes.",
]
TRAIN_SUBJECTS = [
    "project setup", "runtime troubleshooting", "deployment process", "backup procedure",
    "package installation", "code style", "database migration", "build errors",
    "service monitoring", "release checklist", "logging configuration", "test environment",
]
EVAL = [
    ("Could you look in the docs for project setup?", "setup"),
    ("Find notes about the deployment process.", "deployment"),
    ("Where are backup instructions documented?", "backup"),
    ("Search our documentation for package installation.", "package"),
    ("What do the project notes say about code style?", "style"),
    ("Please look up the database migration procedure.", "database"),
    ("Can you search the docs for build errors?", "build"),
    ("Find the guidance on service monitoring.", "monitoring"),
    ("I need the release checklist from our project documentation.", "release"),
    ("Search local notes about logging configuration.", "logging"),
    ("How should I prepare a test environment? Check the project docs.", "test"),
    ("Look up runtime troubleshooting in the notes.", "troubleshooting"),
    ("What does the documentation say about deployment?", "deployment"),
    ("Find the package setup instructions in the project notes.", "package"),
    ("Search for the database migration guidance.", "database"),
    ("Can you find our backup procedure in the docs?", "backup"),
]


def render(tok, messages, generation=False):
    return tok.apply_chat_template(messages, tools=TOOL, tokenize=False,
                                   add_generation_prompt=generation, enable_thinking=False)


def make_example(tok, question, query):
    prefix = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    target = {"role": "assistant", "content": "<tool_call>\n" + json.dumps(
        {"name": "search_notes", "arguments": {"query": query, "top_k": 3}}, ensure_ascii=False
    ) + "\n</tool_call>"}
    p = tok(render(tok, prefix, True), add_special_tokens=False)["input_ids"]
    full = tok(render(tok, prefix + [target]), add_special_tokens=False)["input_ids"]
    return {"input_ids": full, "labels": [-100] * len(p) + full[len(p):]}


def collate(rows):
    width = max(len(r["input_ids"]) for r in rows)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tok.pad_token_id] * (width-len(r["input_ids"])) for r in rows]),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (width-len(r["input_ids"])) for r in rows]),
        "labels": torch.tensor([r["labels"] + [-100] * (width-len(r["labels"])) for r in rows]),
    }


def parse_call(text):
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
        if call.get("name") != "search_notes":
            return None
        args = call.get("arguments", {})
        if not isinstance(args.get("query"), str) or not args["query"].strip():
            return None
        return args
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")


def generate(question):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prompt = render(tok, messages, True)
    batch = tok(prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = base.generate(**batch, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)


def evaluate(label):
    good = 0
    for question, expected in EVAL:
        call = parse_call(generate(question))
        ok = call is not None and expected in call["query"].casefold()
        good += ok
        print(f"{label} {'PASS' if ok else 'FAIL'} expected={expected} call={call}", flush=True)
    print(f"{label}_SCORE: {good}/{len(EVAL)}", flush=True)
    return good


print(f"GPU={torch.cuda.get_device_name(0)}; synthetic train examples={len(TRAIN_TEMPLATES)*len(TRAIN_SUBJECTS)}; heldout={len(EVAL)}", flush=True)
before = evaluate("BASELINE")
random.seed(19)
examples = [make_example(tok, template.format(subject=subject), subject)
            for subject in TRAIN_SUBJECTS for template in TRAIN_TEMPLATES]
random.shuffle(examples)
base = get_peft_model(base, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
print(f"Trainable parameters={sum(p.numel() for p in base.parameters() if p.requires_grad)}", flush=True)
args = TrainingArguments(
    output_dir="/content/search-notes-sft-out", learning_rate=8e-5,
    per_device_train_batch_size=4, gradient_accumulation_steps=1, num_train_epochs=3,
    logging_steps=20, save_strategy="no", report_to="none", fp16=True,
    gradient_checkpointing=True, seed=19,
)
trainer = Trainer(model=base, args=args, train_dataset=Dataset.from_list(examples), data_collator=collate)
trainer.train()
base.save_pretrained("/content/search-notes-sft-adapter")
tok.save_pretrained("/content/search-notes-sft-adapter")
after = evaluate("POST")
print(f"IMPROVEMENT: {before}/{len(EVAL)} -> {after}/{len(EVAL)}", flush=True)
