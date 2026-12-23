"""Baseline a genuine one-tool task: look up opaque device records."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REGISTRY = {
    "DV-7KQ2": {"location": "North lab", "status": "charging"},
    "DV-3M8P": {"location": "Field office", "status": "offline"},
    "DV-9R4C": {"location": "Loading bay", "status": "maintenance"},
    "DV-2W6H": {"location": "South lab", "status": "available"},
    "DV-5T1N": {"location": "Archive room", "status": "charging"},
    "DV-8B3F": {"location": "Reception", "status": "offline"},
    "DV-4J9L": {"location": "Workshop", "status": "available"},
    "DV-6X2D": {"location": "Server room", "status": "maintenance"},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_device",
            "description": "Look up a device by its exact serial number.",
            "parameters": {
                "type": "object",
                "properties": {"serial": {"type": "string", "description": "Exact device serial, e.g. DV-7KQ2."}},
                "required": ["serial"],
            },
        },
    }
]
SYSTEM = "Use lookup_device exactly once to answer device status questions. Only report facts returned by the tool."
PROMPTS = [
    "Where is {serial}, and what is its current status?",
    "Please check device {serial} in the registry and summarize its location and state.",
    "Can you tell me whether {serial} is available, and where it is?",
    "Look up serial {serial}. I need the recorded location and status.",
    "Use the device registry for {serial}; report both fields.",
    "What's the latest registry entry for {serial}?",
    "Check {serial} and tell me its status plus its location.",
    "I need a device lookup for {serial}.",
]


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


def run_one(model, tok, serial, prompt_template):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt_template.format(serial=serial)},
    ]
    call_text = generate(model, tok, messages, tools=TOOLS)
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", call_text, re.S)
    if not match:
        print(f"{serial} FAIL_NO_CALL | {call_text.strip()!r}", flush=True)
        return False
    try:
        call = json.loads(match.group(1))
        if call.get("name") != "lookup_device" or call["arguments"].get("serial") != serial:
            print(f"{serial} FAIL_BAD_ARGS | {call_text.strip()!r}", flush=True)
            return False
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        print(f"{serial} FAIL_BAD_JSON | {call_text.strip()!r}", flush=True)
        return False

    result = REGISTRY[serial]
    messages.extend(
        [
            {"role": "assistant", "content": call_text},
            {"role": "tool", "name": "lookup_device", "content": json.dumps(result)},
        ]
    )
    final_text = generate(model, tok, messages, max_new_tokens=64)
    ok = all(value.casefold() in final_text.casefold() for value in result.values())
    print(
        f"{serial} {'OK' if ok else 'FAIL_FINAL'} | {call_text.strip()!r} | {final_text.strip()!r}",
        flush=True,
    )
    return ok


print("Loading", MODEL, "on", torch.cuda.get_device_name(0), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
results = [run_one(model, tok, serial, prompt) for serial, prompt in zip(REGISTRY, PROMPTS)]
print(f"DEVICE_BASELINE: {sum(results)}/{len(results)}", flush=True)
