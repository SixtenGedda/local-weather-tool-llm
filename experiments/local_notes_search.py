"""Dependency-free local search over project notes, docs, and small source files."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
DOC_SUFFIXES = {".md", ".txt", ".rst"}
CODE_SUFFIXES = {".py", ".sh"}
SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "models", "__pycache__"}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "i", "in", "is", "it", "me", "of", "on", "or", "the", "to", "was", "what",
    "when", "where", "which", "who", "with", "you", "your", "är", "att", "av", "den",
    "det", "en", "ett", "för", "hur", "i", "med", "om", "och", "på", "som", "till", "vad",
    "var", "vilken", "vilket",
}


@dataclass(frozen=True)
class Chunk:
    source: str
    start_line: int
    end_line: int
    text: str
    terms: tuple[str, ...]


def terms(text: str) -> list[str]:
    return [word.casefold() for word in TOKEN_RE.findall(text) if word.casefold() not in STOP_WORDS]


class LocalNotesIndex:
    """Small BM25 index that reads files from one local directory."""

    def __init__(self, root: str | Path, max_chars: int = 1200, include_code: bool = False):
        self.root = Path(root).expanduser().resolve()
        self.max_chars = max_chars
        self.suffixes = DOC_SUFFIXES | (CODE_SUFFIXES if include_code else set())
        self.chunks = self._load_chunks()
        self.avg_length = (
            sum(len(chunk.terms) for chunk in self.chunks) / len(self.chunks)
            if self.chunks else 0.0
        )
        self.doc_freq: dict[str, int] = {}
        for chunk in self.chunks:
            for term in set(chunk.terms):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

    def _load_chunks(self) -> list[Chunk]:
        chunks = []
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.casefold() not in self.suffixes:
                continue
            relative = path.relative_to(self.root)
            if any(part in SKIP_PARTS or part.startswith(".") for part in relative.parts):
                continue
            try:
                if path.stat().st_size > 2_000_000:
                    continue
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue

            start = 1
            buffer: list[str] = []
            size = 0

            def flush(end_line: int) -> None:
                nonlocal buffer, size, start
                text = "\n".join(buffer).strip()
                token_list = terms(text)
                if text and token_list:
                    chunks.append(Chunk(str(relative), start, end_line, text, tuple(token_list)))
                buffer = []
                size = 0

            for line_number, line in enumerate(lines, 1):
                if buffer and (not line.strip() or size + len(line) + 1 > self.max_chars):
                    flush(line_number - 1)
                    start = line_number
                if line.strip():
                    buffer.append(line)
                    size += len(line) + 1
                elif not buffer:
                    start = line_number + 1
            if buffer:
                flush(len(lines))
        return chunks

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_terms = terms(query)
        if not query_terms or not self.chunks:
            return []
        count = len(self.chunks)
        k1, b = 1.5, 0.75
        ranked = []
        for chunk in self.chunks:
            length = len(chunk.terms)
            frequencies: dict[str, int] = {}
            for term in chunk.terms:
                frequencies[term] = frequencies.get(term, 0) + 1
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self.doc_freq.get(term, 0)
                idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * length / max(self.avg_length, 1e-9))
                score += idf * frequency * (k1 + 1) / denominator
            if score > 0:
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: (-item[0], item[1].source, item[1].start_line))
        return [
            {
                "source": chunk.source,
                "lines": f"{chunk.start_line}-{chunk.end_line}",
                "score": round(score, 4),
                "text": chunk.text[: self.max_chars],
            }
            for score, chunk in ranked[: max(1, min(int(top_k), 8))]
        ]


def make_search_tool(index: LocalNotesIndex):
    """Return a simple function matching the model's search_notes tool schema."""

    def search_notes(query: str, top_k: int = 3) -> list[dict]:
        return index.search(query, top_k)

    return search_notes


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search local notes and project docs for relevant passages. Returns text with source paths and line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A concise search query for the user's question."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
        },
    },
}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--root", default=".")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--include-code", action="store_true", help="also index Python and shell files")
    args = parser.parse_args()
    index = LocalNotesIndex(args.root, include_code=args.include_code)
    print(json.dumps(index.search(args.query, args.top_k), ensure_ascii=False, indent=2))
