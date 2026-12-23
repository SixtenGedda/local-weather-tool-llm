"""GRPO i miniatyr: träna Qwen2.5-0.5B att leverera <code>...</code> + <done>...</done>
och faktiskt räkna rätt, i stället för att fastna i 'assistant / Done.'-loopen.

L4-anpassad: 16 generationer, 512 tokens, 100 steg, checkpoint var 10:e steg.
"""
import io, re, contextlib, inspect, random
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda")

SYSTEM = """Du är en agent som löser uppgifter med Python.
Svara alltid exakt så här:
<code>
din pythonkod
</code>
<done>ditt slutliga svar</done>
Använd print() för att se resultat."""


def run_python(code, limit=1000):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {"__builtins__": __builtins__})
    except Exception as e:
        return f"FEL: {type(e).__name__}: {e}"
    return buf.getvalue()[:limit]


def make_prompt(n):
    task = (f"Beräkna F{n} där F0=0, F1=1 och F(n)=F(n-1)+F(n-2). "
            "Kör koden och svara med talet inom <done>...</done>.")
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}],
        tokenize=False, add_generation_prompt=True)


random.seed(42)
ns = [random.randint(8, 25) for _ in range(192)]


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


rows = [{"prompt": make_prompt(n), "answer": str(fib(n))} for n in ns]
ds = Dataset.from_list(rows)
print("Exempelprompt:\n", ds[0]["prompt"][-220:], "\nSvar:", ds[0]["answer"])


def code_of(text):
    m = re.search(r"<code>(.*?)</code>", text, re.S) or re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else None


def fmt_reward(completions, **kw):
    out = []
    for c in completions:
        r = 0.0
        if code_of(c):
            r += 0.5
        d = re.search(r"<done>\s*(-?\d+)\s*</done>", c)
        if d:
            r += 0.5
        if "assistant" in c.lower():
            r -= 0.5
        if c.count("<code>") > 1:
            r -= 0.5
        out.append(r)
    return out


def code_reward(completions, **kw):
    out = []
    for c in completions:
        code = code_of(c)
        out.append(1.0 if code and re.search(r"-?\d+", run_python(code)) else 0.0)
    return out


def answer_reward(completions, answer, **kw):
    out = []
    for c, a in zip(completions, answer):
        d = re.search(r"<done>\s*(-?\d+)\s*</done>", c)
        out.append(1.0 if d and d.group(1) == a else 0.0)
    return out


base = dict(output_dir="/content/grpo-out", learning_rate=1e-6,
            per_device_train_batch_size=16, gradient_accumulation_steps=1,
            num_generations=16, max_prompt_length=256, max_completion_length=512,
            max_steps=100, temperature=1.0, beta=0.04, logging_steps=2,
            save_steps=10, save_total_limit=2, report_to="none", use_vllm=False,
            gradient_checkpointing=True, fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(), seed=42)
fields = GRPOConfig.__dataclass_fields__
cfg = GRPOConfig(**{k: v for k, v in base.items() if k in fields})

tkw = dict(model=model, reward_funcs=[fmt_reward, code_reward, answer_reward],
           args=cfg, train_dataset=ds)
params = inspect.signature(GRPOTrainer.__init__).parameters
tkw["processing_class" if "processing_class" in params else "tokenizer"] = tok

print("Startar GRPO ...")
trainer = GRPOTrainer(**tkw)
trainer.train()
trainer.save_model("/content/grpo-out/final")
print("Sparat till /content/grpo-out/final")
