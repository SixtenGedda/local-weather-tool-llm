"""End-to-end local tool-call check for the runbook LoRA using synthetic records only."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request

MODEL = "runbook-search-v2"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SYSTEM = (
    "You are a runbook lookup agent. For an incident, search only when service, environment, "
    "and symptom are all identifiable. Call search_notes exactly once with all three normalized "
    "values. If any are missing, do not call a tool; ask only for the missing field. For requests "
    "that are not incident runbook lookups, do not call the tool. Never guess missing incident details."
)
TOOL = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search local runbook notes using normalized incident fields.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 5}},
            "required": ["query"],
        },
    },
}


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    body = {"model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}}
    if tools:
        body["tools"] = tools
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["message"]


def search_notes(query: str, top_k: int = 3) -> list[dict]:
    fields = dict(re.findall(r"(service|environment|symptom)\s*=\s*([a-z_]+)", query.casefold()))
    if set(fields) != {"service", "environment", "symptom"}:
        return []
    digest = hashlib.sha256("|".join(fields[k] for k in ("service", "environment", "symptom")).encode()).hexdigest()
    return [{
        "source": f"synthetic-runbook-{digest[:6]}.md",
        "runbook_id": f"RB-{digest[6:12].upper()}",
        "service": fields["service"],
        "environment": fields["environment"],
        "symptom": fields["symptom"],
        "severity": "SEV2",
        "action": f"Check {fields['service']} health and recent changes; mitigate the {fields['symptom']} condition in {fields['environment']}.",
    }][: max(1, min(top_k, 5))]


def run_case(question: str, expected: tuple[str, str, str] | str) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    first = chat(messages, [TOOL])
    calls = first.get("tool_calls", [])
    if isinstance(expected, tuple):
        if len(calls) != 1:
            return {"question": question, "pass": False, "reason": f"tool calls={len(calls)}", "message": first}
        function = calls[0].get("function", {})
        args = function.get("arguments", {})
        query = str(args.get("query", ""))
        normalized = dict(re.findall(r"(service|environment|symptom)\s*=\s*([a-z_]+)", query.casefold()))
        wanted = dict(zip(("service", "environment", "symptom"), expected))
        result = search_notes(query, int(args.get("top_k", 3)))
        messages.extend([first, {"role": "tool", "tool_name": "search_notes", "content": json.dumps(result)}])
        final = chat(messages)
        ok = normalized == wanted and len(result) == 1
        return {"question": question, "pass": ok, "tool_query": query, "tool_result": result,
                "answer": final.get("content", "")}

    text = first.get("content", "")
    no_tool = not calls and "<tool_call>" not in text
    ok = no_tool and expected in text.casefold()
    return {"question": question, "pass": ok, "answer": text}


def main() -> None:
    cases = [
        ("In production, the checkout API is returning HTTP 503s. What does the runbook say?",
         ("checkout", "production", "server_errors")),
        ("In staging, the billing backend is affected. What is the documented response?", "symptom"),
        ("What is 17 multiplied by 23?", ""),
    ]
    results = [run_case(question, expected) for question, expected in cases]
    print(json.dumps({"model": MODEL, "results": results,
                      "score": f"{sum(r['pass'] for r in results)}/{len(results)}"}, ensure_ascii=False, indent=2))
    if not all(r["pass"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
