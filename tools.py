"""Tools the agents can call: search_notes (Fact-Checker) and save_study_pack (Editor).

The plain functions are usable and testable without any LLM. `make_*_tool` wraps them as
Microsoft Agent Framework tools and records each call in the run trace.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any

from agent_framework import FunctionTool, tool
from pydantic import Field
from rapidfuzz import fuzz

from config import OUTPUT_DIR, trace

MAX_TOP_K = 5


# --- search_notes ------------------------------------------------------------------------------

def split_sentences(notes: str) -> list[str]:
    """Split notes into sentences. Line breaks also end a unit, so headings and bullets stand alone."""
    sentences: list[str] = []
    for line in notes.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()  # drop bullet / list markers
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", line)
        sentences.extend(p.strip() for p in parts if len(p.strip()) > 1)
    return sentences


class NotesIndex:
    """Searchable passages of one set of notes: every sentence plus every 2-sentence window."""

    def __init__(self, notes: str) -> None:
        sentences = split_sentences(notes)
        windows = [f"{a} {b}" for a, b in zip(sentences, sentences[1:])]
        self.passages: list[str] = list(dict.fromkeys(sentences + windows))
        self._normalized_notes = _normalize(" ".join(sentences))

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query or not self.passages:
            return []
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        scored = sorted(
            ((round(fuzz.token_set_ratio(query, p, processor=_normalize), 1), p) for p in self.passages),
            key=lambda sp: (-sp[0], len(sp[1])),  # best score first; shorter (more specific) passage wins ties
        )
        results: list[dict[str, Any]] = []
        for score, passage in scored:
            # Skip passages that are already contained in a better-ranked result.
            if any(passage in r["passage"] or r["passage"] in passage for r in results):
                continue
            results.append({"passage": passage, "score": score})
            if len(results) == top_k:
                break
        return results

    def appears_verbatim(self, query: str) -> bool:
        """True if the query (ignoring case, punctuation and spacing) occurs word-for-word in the notes."""
        normalized = _normalize(query)
        return bool(normalized) and normalized in self._normalized_notes


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def make_search_notes_tool(index: NotesIndex, role: str = "Fact-Checker") -> FunctionTool:
    """Build the `search_notes` tool bound to one set of notes."""

    def search_notes(
        query: Annotated[str, Field(description="Text to look for, e.g. the supporting quote or the correct answer.")],
        top_k: Annotated[int, Field(description="How many passages to return (1-5).")] = 3,
    ) -> dict[str, Any]:
        """Search the original lecture notes. Returns the best-matching passages with a similarity
        score from 0 to 100, and whether the query appears word-for-word in the notes. A high score
        means the words overlap; it does not prove the passage supports a claim."""
        results = index.search(query, top_k)
        verbatim = index.appears_verbatim(query)
        best = f"best={results[0]['score']}" if results else "no results"
        trace(role, f'search_notes("{_shorten(query)}", top_k={top_k}) -> {best}, verbatim={verbatim}')
        return {"query": query, "appears_verbatim": verbatim, "results": results}

    return tool(search_notes)


# --- save_study_pack ---------------------------------------------------------------------------

def sanitize_filename(filename: str) -> str:
    """Reduce `filename` to a safe 'name.md' with no directory parts. Raises ValueError if unusable."""
    if not filename or ".." in filename:
        raise ValueError("invalid filename: it must not be empty or contain '..'")
    name = Path(filename.replace("\\", "/")).name  # strip any directories
    stem = name[:-3] if name.lower().endswith(".md") else Path(name).stem or name
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_.-")[:80]
    if not stem:
        raise ValueError("invalid filename: no usable characters left after sanitizing")
    return f"{stem}.md"


def save_study_pack(filename: str, markdown: str, output_dir: Path = OUTPUT_DIR) -> str:
    """Write `markdown` to output_dir/<sanitized filename>.md and return the saved path."""
    if not markdown or not markdown.strip():
        raise ValueError("the study pack is empty; nothing was saved")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = (output_dir / sanitize_filename(filename)).resolve()
    if path.parent != output_dir:  # defence in depth: never write outside output/
        raise ValueError("refusing to write outside the output directory")
    path.write_text(markdown.strip() + "\n", encoding="utf-8")
    return str(path)


def make_save_study_pack_tool(
    saved: list[str], output_dir: Path = OUTPUT_DIR, role: str = "Editor"
) -> FunctionTool:
    """Build the `save_study_pack` tool. Every saved path is appended to `saved`."""

    def save_study_pack_tool(
        filename: Annotated[str, Field(description="File name for the study pack, e.g. 'rag_study_pack.md'.")],
        markdown: Annotated[str, Field(description="The complete study pack in Markdown.")],
    ) -> str:
        """Save the finished study pack as a Markdown file in the output folder. Returns the saved path."""
        try:
            path = save_study_pack(filename, markdown, output_dir)
        except ValueError as err:
            trace(role, f'save_study_pack("{filename}") -> error: {err}')
            return f"ERROR: {err}"
        saved.append(path)
        trace(role, f'save_study_pack("{filename}", {len(markdown)} chars) -> {_relative(path)}')
        return f"Saved to {path}"

    return tool(save_study_pack_tool, name="save_study_pack")


def _shorten(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _relative(path: str) -> str:
    try:
        return str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        return path
