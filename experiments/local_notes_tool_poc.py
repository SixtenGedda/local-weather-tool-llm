"""Run one local Qwen3 tool call against the local project-doc index via Ollama."""
from __future__ import annotations

import argparse
import json
import re
import urllib.request

from local_notes_search import LocalNotesIndex, TOOL_SCHEMA, make_search_tool


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def chat(model: str, messages: list[dict], tools: list[dict] | None = None) -> dict:
    body = {"model": model, "messages": messages, "stream": False}
    if tools:
        body["tools"] = tools
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["message"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--root", default=".")
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument("--guided", action="store_true", help="add a concrete tool-call example to the system prompt")
    args = parser.parse_args()

    index = LocalNotesIndex(args.root)
    search_notes = make_search_tool(index)
    system = (
        "You are a project-documentation assistant. For every question asking about project-specific "
        "facts, instructions, or settings, you MUST call search_notes exactly once before answering. "
        "Do not guess and do not answer from memory. Use the returned evidence only. "
        "Cite claims in the exact form [filename:start-end]. If no evidence is found, say that."
    )
    if args.guided:
        system += (
            " Example: for 'Where are deployment instructions?', call search_notes with "
            "{\"query\":\"deployment instructions\",\"top_k\":3}. Then answer from the tool result."
        )
    messages = [
        {
            "role": "system",
            "content": system,
        },
        {"role": "user", "content": args.question},
    ]

    first = chat(args.model, messages, [TOOL_SCHEMA])
    calls = first.get("tool_calls", [])
    if len(calls) != 1:
        print(json.dumps({"tool_call_count": len(calls), "assistant": first.get("content", "")}, ensure_ascii=False, indent=2))
        raise SystemExit("Expected exactly one search_notes tool call")

    call = calls[0]["function"]
    if call.get("name") != "search_notes":
        raise SystemExit(f"Unexpected tool: {call.get('name')}")
    arguments = call.get("arguments", {})
    hits = search_notes(str(arguments.get("query", "")), int(arguments.get("top_k", 3)))
    messages.extend(
        [
            first,
            {"role": "tool", "tool_name": "search_notes", "content": json.dumps(hits, ensure_ascii=False)},
        ]
    )
    final = chat(args.model, messages)
    answer = final.get("content", "")
    citations = re.findall(r"\[([^\]:]+):(\d+)-(\d+)\]", answer)
    supported = any(
        source == hit["source"] and start == hit["lines"].split("-")[0]
        and end == hit["lines"].split("-")[-1]
        for source, start, end in citations for hit in hits
    )
    if not supported:
        answer = "Relevant passages (directly from local search):\n" + "\n".join(
            f"[{hit['source']}:{hit['lines']}] {hit['text']}" for hit in hits
        )
    print(json.dumps({"tool_call": call, "tool_results": hits, "answer": answer,
                      "model_answer_accepted": supported}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
