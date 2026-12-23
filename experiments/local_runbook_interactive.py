"""Interactive local comparison harness; searches synthetic records only."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:11434/api/chat"
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with normalized values. "
    "If one field is missing, do not call the tool; ask only for that field. For unrelated questions "
    "do not call the tool. Never guess incident details. After a tool result, summarize its action "
    "for the user and include the affected service and symptom."
)
TOOL = {"type": "function", "function": {
    "name": "search_notes", "description": "Search synthetic runbook notes by normalized incident fields.",
    "parameters": {"type": "object", "properties": {
        "service": {"type": "string", "enum": ["checkout", "billing", "identity", "search", "inventory", "notifications"]},
        "environment": {"type": "string", "enum": ["production", "staging", "development"]},
        "symptom": {"type": "string", "enum": ["latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"]},
    }, "required": ["service", "environment", "symptom"]},
}}


def api(model: str, messages: list[dict], tools: list[dict] | None = None, keep_alive=-1) -> dict:
    payload = {"model": model, "messages": messages, "stream": False, "think": False,
               "keep_alive": keep_alive, "options": {"temperature": 0, "num_predict": 160}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            return json.load(response)["message"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode(errors="replace")) from error


def search_notes(args: dict) -> dict:
    allowed = {"service": {"checkout", "billing", "identity", "search", "inventory", "notifications"},
               "environment": {"production", "staging", "development"},
               "symptom": {"latency", "server_errors", "auth_failures", "queue_backlog", "stale_data"}}
    if set(args) != set(allowed) or any(args[key] not in allowed[key] for key in allowed):
        return {"error": "Tool call rejected: arguments must use the allowed normalized values."}
    digest = hashlib.sha256("|".join(args[k] for k in ("service", "environment", "symptom")).encode()).hexdigest()
    return {"source": f"synthetic-runbook-{digest[:6]}.md", "runbook_id": f"RB-{digest[6:12].upper()}",
            **args, "action": f"Check {args['service']} health and recent changes; mitigate {args['symptom']} in {args['environment']}."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    options = parser.parse_args()
    model = options.model
    # Load and retain the model before showing the prompt, so the terminal is ready.
    api(model, [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Initialize the local runbook assistant."}], [TOOL])
    print(f"Ready: {model} (synthetic runbooks only). Type /quit to exit.", flush=True)
    while True:
        try:
            question = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.casefold() in {"/quit", "/exit", "quit", "exit"}:
            return
        if not question:
            continue
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        answer = api(model, messages, [TOOL])
        calls = answer.get("tool_calls", [])
        if not calls:
            print(f"{model}> {answer.get('content', '')}")
            continue
        if len(calls) != 1 or calls[0].get("function", {}).get("name") != "search_notes":
            print(f"Tool call rejected (expected one search_notes call): {calls}")
            continue
        function = calls[0]["function"]
        args = function.get("arguments", {})
        print(f"Tool call: search_notes({json.dumps(args, ensure_ascii=False)})")
        result = search_notes(args)
        print(f"Tool result: {json.dumps(result, ensure_ascii=False)}")
        messages.extend([answer, {"role": "tool", "tool_name": "search_notes",
                                 "content": json.dumps(result, ensure_ascii=False)}])
        final = api(model, messages)
        print(f"{model}> {final.get('content', '')}")


if __name__ == "__main__":
    main()
