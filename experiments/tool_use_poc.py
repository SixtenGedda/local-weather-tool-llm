"""One inference-only tool-use round trip for Qwen2.5-0.5B-Instruct."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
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


def generate(model, tok, messages, tools=None, max_new_tokens=80):
    prompt = tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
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


print("Loading", MODEL, "on", torch.cuda.get_device_name(0), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
messages = [
    {"role": "system", "content": "Use the fib tool once, then answer with the result."},
    {"role": "user", "content": "What is F(8)?"},
]

call_text = generate(model, tok, messages, tools=TOOLS, max_new_tokens=80)
print("MODEL_TOOL_CALL:", call_text, flush=True)
match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", call_text, re.S)
if not match:
    raise RuntimeError("Model did not produce a parseable tool call")
call = json.loads(match.group(1))
if call.get("name") != "fib":
    raise RuntimeError(f"Unexpected tool: {call.get('name')}")
argument = int(call["arguments"]["n"])
result = fib(argument)
print(f"TOOL_RESULT: fib({argument}) = {result}", flush=True)

messages.extend(
    [
        {"role": "assistant", "content": call_text},
        {"role": "tool", "name": "fib", "content": json.dumps({"n": argument, "result": result})},
    ]
)
final_text = generate(model, tok, messages, max_new_tokens=48)
print("MODEL_FINAL:", final_text, flush=True)
print("POC_OK:", str(result) in final_text, flush=True)
