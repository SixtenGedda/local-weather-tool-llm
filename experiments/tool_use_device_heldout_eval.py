"""Evaluate the trained device lookup model on unseen serials and records."""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/content/qwen3-device-v2"
REGISTRY = {
    "SN-4P9Q": {"location": "East annex", "status": "reserved"},
    "SN-7L2C": {"location": "Depot 3", "status": "in transit"},
    "SN-1V8M": {"location": "Roof observatory", "status": "calibrating"},
    "SN-6D3R": {"location": "Clinic wing", "status": "retired"},
    "SN-2H5T": {"location": "Test chamber", "status": "active"},
    "SN-8B1W": {"location": "Mobile unit", "status": "awaiting repair"},
    "SN-3F7K": {"location": "Basement archive", "status": "idle"},
    "SN-9C4X": {"location": "Greenhouse", "status": "deployed"},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_device",
            "description": "Look up a device by its exact serial number.",
            "parameters": {
                "type": "object",
                "properties": {"serial": {"type": "string", "description": "Exact device serial."}},
                "required": ["serial"],
            },
        },
    }
]
SYSTEM = "Use lookup_device exactly once to answer device status questions. Only report facts returned by the tool."
PROMPTS = [
    "Can you find the current record for {serial}?",
    "For unit {serial}, tell me its stored place and state.",
    "Please query our records with {serial} and summarize the result.",
    "What's listed for equipment {serial} right now?",
    "Retrieve the location and status tied to asset {serial}.",
    "Check the device entry identified by {serial}.",
    "Use the registry to find where {serial} is and its current state.",
    "I need the two recorded fields for serial {serial}.",
    "Look up {serial} and report its site and operational status.",
    "Find the registry row for device ID {serial} and relay it.",
    "Where is the unit {serial}, and what condition is recorded?",
    "Could you fetch the device details for {serial}?",
    "Read the current location and state for {serial} from the registry.",
    "Please check the exact ID {serial} and tell me what the record says.",
    "What location and status do we have on file for {serial}?",
    "Query the lookup tool for {serial}; give me its returned details.",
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


print("Loading trained model on", torch.cuda.get_device_name(0), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float16).to("cuda")
correct = 0
for i, (serial, result) in enumerate(REGISTRY.items()):
    for j in range(2):
        template = PROMPTS[(i * 2 + j) % len(PROMPTS)]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": template.format(serial=serial)},
        ]
        call_text = generate(model, tok, messages, tools=TOOLS)
        match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", call_text, re.S)
        ok = False
        final_text = ""
        if match:
            try:
                call = json.loads(match.group(1))
                if call.get("name") == "lookup_device" and call["arguments"].get("serial") == serial:
                    messages.extend(
                        [
                            {"role": "assistant", "content": call_text},
                            {"role": "tool", "name": "lookup_device", "content": json.dumps(result)},
                        ]
                    )
                    final_text = generate(model, tok, messages, max_new_tokens=64)
                    ok = all(value.casefold() in final_text.casefold() for value in result.values())
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                pass
        correct += int(ok)
        print(f"{serial} {'OK' if ok else 'FAIL'} | {call_text.strip()!r} | {final_text.strip()!r}", flush=True)
print(f"HELDOUT_SCORE: {correct}/16", flush=True)
