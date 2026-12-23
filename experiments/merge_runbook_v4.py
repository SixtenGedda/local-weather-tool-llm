import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base_name = 'Qwen/Qwen3-0.6B'
base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float16, device_map='cpu')
model = PeftModel.from_pretrained(base, '/content/structured-runbook-adapter-v4')
merged = model.merge_and_unload()
merged.save_pretrained('/content/runbook-search-v4-merged', safe_serialization=True, max_shard_size='2GB')
AutoTokenizer.from_pretrained(base_name).save_pretrained('/content/runbook-search-v4-merged')
print('merged v4 checkpoint saved', flush=True)
