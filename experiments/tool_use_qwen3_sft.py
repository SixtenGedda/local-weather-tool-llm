"""Short full-precision-style supervised specialization for Qwen3's fib tool."""
import json
import random
import re

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL = "Qwen/Qwen3-0.6B"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fib",
            "description": "Return Fibonacci number F(n), with F(0)=0 and F(1)=1.",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer", "description": "Index n, from 0 to 20."}},
                "required": ["n"],
            },
        },
    }
]
SYSTEM = "Use the fib tool exactly once for Fibonacci questions, then answer from the tool result."
ASKS = [
    "What is F({n})?",
    "Use fib to calculate F({n}).",
    "Please compute the {n}th Fibonacci number with the available tool.",
    "Find Fibonacci({n}) using the fib function.",
    "Call the tool for index {n}, then tell me the result.",
    "I need the value at position {n} in the Fibonacci sequence.",
    "Could you look up F({n}) with fib?",
    "Run fib(n={n}) and give me its output.",
]


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


tok = AutoTokenizer.from_pretrained(MODEL)
# Keep trainable weights/gradients in FP32; Trainer uses FP16 autocast on T4.
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to("cuda")


def encode_example(n, ask):
    user = ask.format(n=n)
    prefix_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    call_text = "<tool_call>\n" + json.dumps(
        {"name": "fib", "arguments": {"n": n}}, separators=(",", ":")
    ) + "\n</tool_call>"
    call_message = {"role": "assistant", "content": call_text}
    tool_message = {
        "role": "tool",
        "name": "fib",
        "content": json.dumps({"n": n, "result": fib(n)}),
    }
    final_message = {"role": "assistant", "content": f"The result is {fib(n)}."}

    def render(messages, generation_prompt):
        return tok.apply_chat_template(
            messages,
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=generation_prompt,
            enable_thinking=False,
        )

    prefix_ids = tok(render(prefix_messages, True), add_special_tokens=False)["input_ids"]
    call_end_ids = tok(render(prefix_messages + [call_message], False), add_special_tokens=False)["input_ids"]
    tool_end_ids = tok(render(prefix_messages + [call_message, tool_message], True), add_special_tokens=False)["input_ids"]
    full_ids = tok(
        render(prefix_messages + [call_message, tool_message, final_message], False),
        add_special_tokens=False,
    )["input_ids"]

    labels = [-100] * len(full_ids)
    labels[len(prefix_ids):len(call_end_ids)] = full_ids[len(prefix_ids):len(call_end_ids)]
    labels[len(tool_end_ids):] = full_ids[len(tool_end_ids):]
    return {"input_ids": full_ids, "labels": labels}


random.seed(42)
examples = [encode_example(n, ask) for n in range(2, 19) for ask in ASKS]
random.shuffle(examples)
dataset = Dataset.from_list(examples)


def collate(batch):
    width = max(len(row["input_ids"]) for row in batch)
    input_ids, attention_mask, labels = [], [], []
    for row in batch:
        pad = width - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [tok.pad_token_id] * pad)
        attention_mask.append([1] * len(row["input_ids"]) + [0] * pad)
        labels.append(row["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


args = TrainingArguments(
    output_dir="/content/tool-use-qwen3-sft-out",
    learning_rate=1e-5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_train_epochs=1,
    logging_steps=8,
    save_strategy="no",
    report_to="none",
    fp16=True,
    gradient_checkpointing=False,
    seed=42,
)
print(f"SFT examples={len(dataset)} on {torch.cuda.get_device_name(0)}", flush=True)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
trainer.train()
trainer.save_model("/content/tool-use-qwen3-sft-final")
tok.save_pretrained("/content/tool-use-qwen3-sft-final")


def generate(messages, tools=None, max_new_tokens=96):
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


results = []
for n in range(5, 13):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"What is F({n})?"},
    ]
    call_text = generate(messages, tools=TOOLS)
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", call_text, re.S)
    ok = False
    if match:
        try:
            call = json.loads(match.group(1))
            arg = int(call["arguments"]["n"])
            if call.get("name") == "fib":
                result = fib(arg)
                messages.extend(
                    [
                        {"role": "assistant", "content": call_text},
                        {"role": "tool", "name": "fib", "content": json.dumps({"n": arg, "result": result})},
                    ]
                )
                final = generate(messages, max_new_tokens=64)
                ok = arg == n and re.search(rf"(?<!\d){fib(n)}(?!\d)", final) is not None
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass
    results.append(ok)
    print(f"POST_SFT F{n}: {'OK' if ok else 'FAIL'}", flush=True)
print(f"POST_SFT: {sum(results)}/{len(results)}", flush=True)
