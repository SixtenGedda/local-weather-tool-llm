"""Local end-to-end tool-call smoke test for the merged v3 model.

Uses synthetic records only; no project documents are read or indexed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

MODEL = "runbook-search-v3"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with normalized values. "
    "If a field is missing, do not call the tool; ask only for that field. For unrelated questions "
    "do not call the tool. Never guess incident details."
)
TOOL = {"type": "function", "function": {
    "name": "search_notes",
    "description": "Search synthetic runbook notes by normalized incident fields.",
    "parameters": {"type": "object", "properties": {
        "service": {"type": "string", "enum": ["checkout", "billing", "identity", "search", "inventory", "notifications"]},
        "environment": {"type": "string", "enum": ["production", "staging", "development"]},
        "symptom": {"type": "string", "enum": ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]},
    }, "required": ["service", "environment", "symptom"]},
}}


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 200}}
    if tools:
        body["tools"] = tools
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            return json.load(response)["message"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode(errors="replace")) from error


def search_notes(service: str, environment: str, symptom: str) -> list[dict]:
    digest = hashlib.sha256(f"{service}|{environment}|{symptom}".encode()).hexdigest()
    return [{"source": f"synthetic-runbook-{digest[:6]}.md",
             "runbook_id": f"RB-{digest[6:12].upper()}", "service": service,
             "environment": environment, "symptom": symptom,
             "action": f"Check {service} health and recent changes; mitigate {symptom} in {environment}."}]


def run_case(question: str, expected: tuple[str, str, str] | str) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    first = chat(messages, [TOOL])
    calls = first.get("tool_calls", [])
    if isinstance(expected, tuple):
        wanted = dict(zip(("service", "environment", "symptom"), expected))
        if len(calls) != 1:
            return {"question": question, "pass": False, "reason": f"tool calls={len(calls)}", "message": first}
        call = calls[0].get("function", {})
        args = call.get("arguments", {})
        if call.get("name") != "search_notes" or args != wanted:
            return {"question": question, "pass": False, "reason": "wrong tool or arguments", "message": first}
        result = search_notes(**args)
        messages.extend([first, {"role": "tool", "tool_name": "search_notes", "content": json.dumps(result)}])
        final = chat(messages)
        answer = final.get("content", "")
        answer_ok = (service_word := args["service"]) in answer.casefold() and args["symptom"] in answer.casefold()
        return {"question": question, "pass": answer_ok,
                "tool_arguments": args, "tool_result": result, "answer": final.get("content", "")}

    text = first.get("content", "")
    no_tool = not calls and "<tool_call>" not in text
    if expected:
        ok = no_tool and expected.casefold() in text.casefold()
    else:
        ok = no_tool and bool(text.strip())
    return {"question": question, "pass": ok, "answer": text, "tool_calls": calls}


def main() -> None:
    cases = [
        ("In production, the checkout API is returning HTTP 503s. What does the runbook say?",
         ("checkout", "production", "server_errors")),
        ("In staging, the billing backend is affected. What is the documented response?", "symptom"),
        ("What is 17 multiplied by 23?", ""),
    ]
    results = [run_case(question, expected) for question, expected in cases]
    report = {"model": MODEL, "synthetic_records_only": True, "results": results,
              "score": f"{sum(r['pass'] for r in results)}/{len(results)}"}
    report_path = Path("models/runbook-search-sft-v3/local-smoke-eval.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not all(result["pass"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
