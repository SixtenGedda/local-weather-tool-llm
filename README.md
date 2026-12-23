# local-weather-tool-llm

A small local weather assistant built around a fine-tuned **Qwen3-0.6B** model for **weather tool routing**.

The focus of this project is the specialized small model: it decides whether a user question needs the weather tool, extracts the location, and avoids tool calls for missing-location or off-topic questions. Real weather data is fetched by Python from [Open-Meteo](https://open-meteo.com/) (no API key), and the final answer is rendered from verified tool results.

## What this demonstrates

- Fine-tuning a small LLM (LoRA SFT on `Qwen/Qwen3-0.6B`) for a narrow tool-use task
- Tool-calling behavior: `get_weather({"location": "..."})`
- Grounded execution: forecast numbers come from Open-Meteo, not model generation
- Evaluation against the base model (held-out + robustness checks)
- Practical local integration with Ollama + a Python tool loop

## How it works

1. User asks a question.
2. The fine-tuned 0.6B model decides:
   - call `get_weather(location=...)` when a weather question includes a place
   - ask for a city when a weather question has no location
   - answer normally / no tool for unrelated questions
3. Python geocodes the location and fetches current/hourly/daily forecast data from Open-Meteo.
4. The CLI renders a compact, deterministic answer from the fetched data.

This keeps the small model focused on the decision/routing task where it performs well.

## Results

Synthetic held-out routing eval (130 cases, base vs adapter):

| Model | Total | Complete (tool + location) | Missing location (no tool + asks city) | Off-topic (no tool) |
|---|---:|---:|---:|---:|
| Base `Qwen/Qwen3-0.6B` | 111/130 | 46/60 | 35/40 | 30/30 |
| Fine-tuned adapter | **130/130** | **60/60** | **40/40** | **30/30** |

McNemar (base vs adapter): `base_only=0`, `adapter_only=19`, exact `p=3.81e-06`.

Additional robustness checks:

| Eval | Base | Fine-tuned |
|---|---:|---:|
| Manual adversarial (30) | 23/30 | **30/30** |
| Programmatic multilingual/trap eval (88) | 58/88 | **88/88** |

Notes:
- Evals measure **routing/argument selection**, not meteorological forecast accuracy.
- The held-out set is synthetic but separate from training examples.

## Run locally

Requirements:
- Python 3
- [Ollama](https://ollama.com/) running locally
- A local model created as `weather-tool-v1` (from the included Modelfile)

The GGUF model file is intentionally not committed to this repo because of size. To use the included Modelfile, place your merged GGUF at `models/weather-search-sft-v1/weather-tool-v1-f16.gguf` (or update the path in the Modelfile), then create the model:

```bash
ollama create weather-tool-v1 -f models/weather-search-sft-v1/Modelfile
```

Run the interactive CLI:

```bash
python experiments/local_weather_tool.py --model weather-tool-v1 --interactive --style deterministic
```

Ask one question:

```bash
python experiments/local_weather_tool.py --model weather-tool-v1 --question "What's the weather in Gothenburg?"
```

Useful debug flags:

```bash
# show whether the model made a tool call
python experiments/local_weather_tool.py --model weather-tool-v1 --question "väder i busan idag" --show-tool-call

# include source in the answer
python experiments/local_weather_tool.py --model weather-tool-v1 --question "weather in Tokyo tomorrow" --show-source
```

Smoke test the real Open-Meteo API (no model needed):

```bash
python experiments/local_weather_tool.py --smoke
```

## Project structure

```text
experiments/
  weather_tool_sft.py            # synthetic data generation, LoRA SFT, held-out eval
  weather_tool_robust_eval.py    # manual adversarial robustness eval
  weather_tool_robust_eval_v2.py # larger programmatic robustness eval
  local_weather_tool.py          # local CLI: model routing + Open-Meteo tool + answer formatting

models/weather-search-sft-v1/
  adapter_model.safetensors      # LoRA adapter
  Modelfile                      # Ollama model definition
  weather-tool-eval.json         # held-out eval results
  robust-eval.json               # robustness eval (30)
  robust-eval-v2.json            # robustness eval (88)
  ...
```

## Limitations

- This is a **POC**, not a production weather assistant.
- The model is specialized for a single tool and simple weather-intent routing.
- Date/time handling is partly rule-based in the CLI (e.g. "tonight", "tomorrow evening", specific dates) and supports Open-Meteo's forecast window (not long-range forecasts).
- Ambiguous locations, multi-turn clarification, and rich conversational behavior are limited.
- The local CLI includes small pragmatic fallbacks (raw prompt fallback / heuristic location extraction) to handle observed runtime edge cases.

## Training / evaluation

The training script builds synthetic weather-intent conversations and evaluates a LoRA adapter against the base model:

```bash
python experiments/weather_tool_sft.py --mode both --base-model Qwen/Qwen3-0.6B
```

(Training was run on a Colab T4; local execution depends on your Python/PyTorch setup.)
