"""Tiny GRPO experiment: learn one explicit Fibonacci tool call."""
import json
import random
import re
import inspect

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = (
    'You can use one tool: fib(n), which returns the nth Fibonacci number '
    'with F0=0 and F1=1. Reply with exactly one <tool_call> JSON object, '
    'then <done> with the tool result. Example: '
    '<tool_call>{"name":"fib","arguments":{"n":8}}</tool_call>'
    '<done>21</done>'
)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16
).to("cuda")


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def prompt_for(n):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Use the tool to calculate F{n}."},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


random.seed(42)
rows = [{"prompt": prompt_for(n), "n": n} for n in [random.randint(5, 15) for _ in range(32)]]
dataset = Dataset.from_list(rows)


def tool_reward(completions, n, **kwargs):
    rewards = []
    for completion, target_n in zip(completions, n):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        call = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
        done = re.search(r"<done>\s*(-?\d+)\s*</done>", text)
        reward = 0.0
        if call:
            try:
                payload = json.loads(call.group(1))
                args = payload["arguments"]
                if payload.get("name") == "fib" and args == {"n": int(target_n)}:
                    reward += 0.5
                    if done and int(done.group(1)) == fib(int(target_n)):
                        reward += 0.5
            except (ValueError, TypeError, KeyError):
                pass
        rewards.append(reward)
    return rewards


base = dict(
    output_dir="/content/tool-use-minimal-out",
    learning_rate=5e-6,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_generations=2,
    max_prompt_length=192,
    max_completion_length=128,
    max_steps=5,
    temperature=1.0,
    beta=0.0,
    logging_steps=1,
    save_steps=5,
    save_total_limit=1,
    report_to="none",
    use_vllm=False,
    gradient_checkpointing=False,
    fp16=True,
    bf16=False,
    seed=42,
)
fields = GRPOConfig.__dataclass_fields__
cfg = GRPOConfig(**{key: value for key, value in base.items() if key in fields})
trainer_kwargs = dict(model=model, reward_funcs=[tool_reward], args=cfg, train_dataset=dataset)
trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
trainer_kwargs["processing_class" if "processing_class" in trainer_params else "tokenizer"] = tok

print("Starting 5-step, single-tool GRPO run on", torch.cuda.get_device_name(0), flush=True)
trainer = GRPOTrainer(**trainer_kwargs)
trainer.train()
trainer.save_model("/content/tool-use-minimal-out/final")
print("Saved /content/tool-use-minimal-out/final", flush=True)
