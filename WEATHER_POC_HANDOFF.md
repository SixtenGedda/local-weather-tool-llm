# Weather tool-use POC — handoff checkpoint

Updated: 2026-12-22 (Asia/Seoul)
Workspace: `/home/Sixten/projects/colab`

## Goal

Make a more engaging single-tool specialist POC using Qwen3-0.6B. Keep the
runbook v4 work intact as a comparison; do not adapt v4 for weather. Train a
separate LoRA weather specialist, compare it with the untouched Qwen3-0.6B base,
and provide a local interactive tool demo.

## User instruction

The user asked that work be saved regularly so another model can continue it.
Update this file after each major milestone: before/after training, after each
evaluation, and after local integration. Keep notes concise but include commands,
file paths, results, and any live sessions/processes.

## Project instructions and environment

- Read `AGENTS.md` before Colab work. It says use Colab CLI over the existing
  direct network connection; do not start, stop, or switch VPN. Prefer L4 and
  fall back to T4. Stop Colab when finished.
- Current workspace has no active Colab session; last checked balance was 79.03
  compute units.
- `colab` is the correct 0.8.1 CLI in `$PATH`.
- Existing local Ollama server is running in the current conversation's command
  session. It was started with `ollama serve`; session ID was 67820 at handoff.
  Two Kitty windows from the previous task are open and running the runbook
  comparison harness: v4 and `qwen3:0.6b`. Leave them alone unless needed.
- Installed Ollama models include `runbook-search-v4`, `runbook-search-v3`,
  `runbook-search-v2`, and `qwen3:0.6b`.

## Completed in weather work

- Checked official Open-Meteo docs. Public forecast API uses latitude/longitude;
  public non-commercial access requires no API key. Sources:
  - https://open-meteo.com/en/docs
  - https://github.com/open-meteo/open-meteo
- Verified direct internet access from this machine to the geocoding endpoint:
  `https://geocoding-api.open-meteo.com/v1/search?name=Gothenburg&count=1&language=en&format=json`
  returned Gothenburg coordinates and timezone `Europe/Stockholm`.
- Verified forecast endpoint with current and daily fields:
  `https://api.open-meteo.com/v1/forecast?latitude=57.70716&longitude=11.96679&current=temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum&timezone=auto&forecast_days=3`
  It returned current and 3-day data.
- Created `experiments/weather_tool_sft.py` (synthetic SFT + heldout eval for
  single `get_weather(location)` tool). It trains a LoRA adapter from
  `Qwen/Qwen3-0.6B`, evaluates base vs adapter on heldout routing cases
  (complete/missing-location/off-topic), and writes
  `weather-tool-eval.json`, `weather-tool-cases.json`, `weather-tool-details.json`.
- Created `experiments/local_weather_tool.py` (real Open-Meteo backend + local
  Ollama tool-call demo). Supports `--smoke`, `--question`, `--interactive`.
- Static checks passed: `python -m py_compile experiments/weather_tool_sft.py experiments/local_weather_tool.py`.
- Real Open-Meteo smoke test passed from this machine (`Gothenburg`, `Stockholm`,
  `London` returned current temperatures).
- Colab session allocated via direct connection (no VPN changes): `t4-direct`
  (T4, `gpu-t4-s-ft-usw4a2-2812v77ry1pkb`, IDLE at allocation). L4 allocation
  timed out first (25s timeout), then T4 succeeded.
- Installed deps on VM (`transformers 5.24.1`, `datasets 5.0.1`, `peft 0.22.0`,
  `accelerate 1.16.0`, torch 2.14.1+cu130, Tesla T4 visible).
- Uploaded patched `weather_tool_sft.py` to `/content/weather_tool_sft.py` and
  ran training/eval with `colab exec -s t4-direct --timeout 0 -f experiments/weather_tool_sft.py`.
- Training/eval completed on T4 (3 epochs, 284 train rows, 130 heldout cases).
  Result: base 111/130 (complete 46/60, missing_location 35/40, offtopic 30/30);
  adapter 130/130 (60/60, 40/40, 30/30). McNemar base_only=0 adapter_only=19 p=3.81e-06.
  Reports: `weather-tool-eval.json`, `weather-tool-cases.json`, `weather-tool-details.json`.
- Downloaded adapter+reports to `models/weather-search-sft-v1/`.
- Merged adapter into base and converted GGUF on Colab (`/content/weather-tool-v1-f16.gguf`, ~1.12 GB),
  downloaded to `models/weather-search-sft-v1/weather-tool-v1-f16.gguf`.
- Created local Ollama model `weather-tool-v1` from `models/weather-search-sft-v1/Modelfile`.
- Robustness check (manual 30-case adversarial-style set, raw prompt with empty-think prefix to avoid
  Ollama chat tool-call parsing issue): `qwen3:0.6b` 23/30 (complete 9/14, missing 6/8, offtopic 8/8);
  `weather-tool-v1` 30/30 (14/14, 8/8, 8/8). Failures for base included hallucinated weather, wrong-language
  non-tool responses, and missing-location misses.
- End-to-end local tool demo works (`experiments/local_weather_tool.py --model weather-tool-v1 --question ...`):
  complete question -> real Open-Meteo call + grounded answer; missing-location -> asks for city; off-topic -> no tool.
- Important integration note: Ollama chat API tool-calling path returned empty content for `weather-tool-v1`
  in this environment, while raw prompt generation returned correct `<tool_call>`/text. `local_weather_tool.py`
  now falls back to raw generation when chat output is empty.
- Robustness eval scripts added: `experiments/weather_tool_robust_eval.py` (30-case hand-written adversarial set)
  and `experiments/weather_tool_robust_eval_v2.py` (88-case programmatic unseen-cities/multilingual/trap set).
  v1: base 23/30, adapter 30/30 (`models/weather-search-sft-v1/robust-eval.json`).
  v2: base 58/88 (complete 16/40, missing 18/24, offtopic 24/24), adapter 88/88
  (40/40, 24/24, 24/24) (`models/weather-search-sft-v1/robust-eval-v2.json`).
  Base failures were mostly non-English/indirect complete-weather prompts not triggering tool calls and some
  missing-location prompts not asking for a city; adapter passed all cases in this set.
- Colab session `t4-direct` stopped after downloads.

## Recommended narrow task

Use one model tool:

```json
get_weather({"location": "Gothenburg"})
```

The model should:

1. Call `get_weather` once for a weather/forecast question when it can identify
   a location.
2. Ask which city when a weather question has no location.
3. Avoid the tool for unrelated questions.

The host tool should geocode the location with Open-Meteo, fetch current
conditions plus a 3-day forecast, and format a grounded answer. Include Open-Meteo
attribution in user-visible output. Keep this separate from runbook v4. For the
first POC, test tool selection and location extraction; do not make the model
invent the forecast.

Suggested training/eval data: roughly 200–300 synthetic SFT examples over
several cities and phrasings; an independently generated 100–150-case holdout
with complete weather questions, missing-location questions, and unrelated
questions. Evaluate the untouched Qwen3-0.6B base and the weather adapter on the
same holdout, with strict call-argument correctness and paired result stats.
Train the adapter on a Colab T4/L4 following AGENTS.md and save it under a new
`models/weather-search-sft-v1/` folder. Do not overwrite runbook artifacts.

## Relevant prior runbook results

V4 remains the best runbook candidate. Existing artifacts:

- `models/runbook-search-sft-v4/README.md`
- `models/runbook-search-sft-v4/eval.json`
- `models/runbook-search-sft-v4/local-tool-loop-eval.json`
- `experiments/local_runbook_tool_poc_v4.py`
- `experiments/local_runbook_interactive.py`

V4 got 112/140 on its first held-out synthetic benchmark, versus v3 90/140 and
base 20/140. A continuation called v5 regressed. The local runbook model-only
score was 8/11; a narrow hand-written alias guard got 11/11 on that same tiny
synthetic sample. Do not describe that guard score as generalization.

## Next actions

1. Allocate L4/T4 using the direct Colab path (no VPN changes). Suggested:
   `bash scripts/colab-l4-cli.sh` or manual `colab new` with
   `COLAB_CLI_REQUEST_TIMEOUT=15 COLAB_CLI_ASSIGN_RETRIES=0 timeout 25s ...`.
2. On the Colab VM, install deps (`pip install -q transformers datasets peft accelerate`),
   upload `experiments/weather_tool_sft.py`, and run training/eval, e.g.:
   `python weather_tool_sft.py --output-dir /content/weather-tool-adapter-v1 --report-dir /content`.
3. Download adapter + reports locally to a new folder
   `models/weather-search-sft-v1/` (keep runbook artifacts untouched). Include
   `weather-tool-eval.json`, `weather-tool-cases.json`, `weather-tool-details.json`,
   and adapter/tokenizer files.
4. If adapter beats base on held-out routing, merge+convert to GGUF, create a
   distinct Ollama model (e.g. `weather-tool-v1`), and test locally with
   `python experiments/local_weather_tool.py --model weather-tool-v1 --interactive`
   plus a few scripted checks.
5. Update this handoff file after each milestone (allocation, training, eval,
   download, local import/test). Stop the Colab session when files are downloaded.
