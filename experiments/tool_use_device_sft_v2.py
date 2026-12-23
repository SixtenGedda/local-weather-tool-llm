"""Train and compare Qwen3-0.6B on one opaque device-registry tool."""
import json
import re

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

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
                "properties": {"serial": {"type": "string", "description": "Exact device serial."}},
                "required": ["serial"],
            },
        },
    }
]
SYSTEM = "Use lookup_device exactly once to answer device status questions. Only report facts returned by the tool."
TRAIN_PROMPTS = [
    "Where is {serial}, and what is its current status?",
    "Please check device {serial} in the registry and summarize its location and state.",
    "Can you tell me whether {serial} is available, and where it is?",
    "Look up serial {serial}. I need the recorded location and status.",
    "Use the device registry for {serial}; report both fields.",
    "What's the latest registry entry for {serial}?",
    "Check {serial} and tell me its status plus its location.",
    "I need a device lookup for {serial}.",
    "Could you query the device table for serial {serial}?",
    "Use {serial} as the lookup key, then give me the status and location.",
    "I have serial {serial}. Please fetch its device record.",
    "What are the two registry fields for {serial}: place and state?",
    "Check the record keyed by {serial} and report its current values.",
    "Retrieve the location and status for this unit: {serial}.",
    "Please use the lookup function on {serial} and summarize what comes back.",
    "For device {serial}, report its registry location and current state.",
]
EVAL_PROMPTS = [
    "Give me the current registry facts for device {serial}.",
    "Find the recorded state and place for unit {serial}.",
    "Would you query our inventory for {serial} and report what it says?",
    "Tell me the location and operational status associated with {serial}.",
    "Please retrieve the device record identified by {serial}.",
    "I need a live record check on {serial}, including location and status.",
    "Search for {serial} in the device registry and summarize the result.",
    "What does the registry report about {serial}? Include where it is and its status.",
    "Look up the unit whose identifier is {serial}; what does the record show?",
    "Can you fetch the registry entry for {serial} and tell me the two values?",
    "Please find out where {serial} is and whether it is operational.",
    "Use the serial {serial} to retrieve its current device information.",
    "Which location and state are listed for equipment {serial}?",
    "I need the registry result for {serial}, with its place and condition.",
    "Check the exact identifier {serial} against the device records.",
    "For asset {serial}, retrieve the stored location and status.",
]


def render(tok, messages, generation_prompt):
    return tok.apply_chat_template(
        messages,
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=False,
    )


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


def evaluate(model, tok, prompts, label):
    correct = 0
    cases = [
        (serial, prompts[(i * 2 + j) % len(prompts)])
        for i, serial in enumerate(REGISTRY)
        for j in range(2)
    ]
    for serial, template in cases:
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
                    result = REGISTRY[serial]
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
        print(f"{label} {serial}: {'OK' if ok else 'FAIL'} | {call_text.strip()!r} | {final_text.strip()!r}", flush=True)
    print(f"{label}_SCORE: {correct}/{len(cases)}", flush=True)
    return correct


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to("cuda")
print("Clean base model on", torch.cuda.get_device_name(0), flush=True)
evaluate(model, tok, EVAL_PROMPTS, "PRE_SFT")

examples = []
for serial, result in REGISTRY.items():
    for template in TRAIN_PROMPTS:
        prefix_messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": template.format(serial=serial)},
        ]
        call_message = {
            "role": "assistant",
            "content": "<tool_call>\n" + json.dumps(
                {"name": "lookup_device", "arguments": {"serial": serial}}
            ) + "\n</tool_call>",
        }
        tool_message = {"role": "tool", "name": "lookup_device", "content": json.dumps(result)}
        final_message = {
            "role": "assistant",
            "content": f"The device is at {result['location']} and its status is {result['status']}.",
        }
        full_text = render(
            tok, prefix_messages + [call_message, tool_message, final_message], False
        )
        call_start = full_text.index("<tool_call>")
        call_end = full_text.index("<|im_end|>", call_start) + len("<|im_end|>")
        final_start = full_text.rfind(final_message["content"])
        final_end = final_start + len(final_message["content"])
        encoded = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        full_ids = encoded["input_ids"]
        labels = []
        for token_id, (start, end) in zip(full_ids, encoded["offset_mapping"]):
            in_call = end > start and start < call_end and end > call_start
            in_final = end > start and start < final_end and end > final_start
            labels.append(token_id if (in_call or in_final) else -100)
        assert any(label != -100 for label in labels)
        examples.append({"input_ids": full_ids, "labels": labels})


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


train_ds = Dataset.from_list(examples)
args = TrainingArguments(
    output_dir="/content/tool-use-device-sft-v2-out",
    learning_rate=2e-6,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_train_epochs=3,
    logging_steps=16,
    save_strategy="no",
    report_to="none",
    fp16=True,
    gradient_checkpointing=False,
    seed=42,
)
print(f"Training on {len(train_ds)} examples", flush=True)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collate)
trainer.train()
trainer.save_model("/content/tool-use-device-sft-v2-final")
tok.save_pretrained("/content/tool-use-device-sft-v2-final")
evaluate(model, tok, EVAL_PROMPTS, "POST_SFT")
