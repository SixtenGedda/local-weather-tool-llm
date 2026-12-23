"""Baseline evaluation of Qwen3-0.6B on a single fib tool."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def generate(model, tok, messages, tools=None, max_new_tokens=96):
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


def evaluate_one(model, tok, n):
    messages = [
        {"role": "system", "content": "Use the fib tool exactly once, then answer with its result."},
        {"role": "user", "content": f"What is F({n})?"},
    ]
    call_text = generate(model, tok, messages, tools=TOOLS, max_new_tokens=96)
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", call_text, re.S)
    if not match:
        print(f"F{n}: NO_TOOL_CALL | {call_text!r}", flush=True)
        return False
    try:
        call = json.loads(match.group(1))
        if call.get("name") != "fib":
            print(f"F{n}: WRONG_TOOL | {call_text!r}", flush=True)
            return False
        arg = int(call["arguments"]["n"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        print(f"F{n}: BAD_TOOL_JSON | {call_text!r}", flush=True)
        return False
    result = fib(arg)
    messages.extend(
        [
            {"role": "assistant", "content": call_text},
            {"role": "tool", "name": "fib", "content": json.dumps({"n": arg, "result": result})},
        ]
    )
    final_text = generate(model, tok, messages, max_new_tokens=64)
    ok = arg == n and re.search(rf"(?<!\d){fib(n)}(?!\d)", final_text) is not None
    print(f"F{n}: {'OK' if ok else 'FAIL'} | call={call_text.strip()!r} | final={final_text.strip()!r}", flush=True)
    return ok


print("Loading", MODEL, "on", torch.cuda.get_device_name(0), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
results = [evaluate_one(model, tok, n) for n in range(5, 13)]
print(f"BASELINE: {sum(results)}/{len(results)}", flush=True)
