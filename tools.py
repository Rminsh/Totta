"""Tools the agents can call: search_notes (Fact-Checker) and save_study_pack (Editor).

The plain functions are usable and testable without any LLM. `make_*_tool` wraps them as
Microsoft Agent Framework tools and records each call in the run trace.
"""

from __future__ import annotations

import re
from pathlib import Path
from collections.abc import Callable, Sequence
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


def make_search_notes_tool(
    index: NotesIndex, role: str = "Fact-Checker", calls: list[dict[str, Any]] | None = None
) -> FunctionTool:
    """Build the `search_notes` tool bound to one set of notes. Each call (query and result) is
    appended to `calls`."""

    def search_notes(
        query: Annotated[str, Field(description="Text to look for, e.g. the supporting quote or the correct answer.")],
        top_k: Annotated[int, Field(description="How many passages to return (1-5).")] = 3,
    ) -> dict[str, Any]:
        """Search the original lecture notes. Returns the best-matching passages with a similarity
        score from 0 to 100, and whether the query appears word-for-word in the notes. A high score
        means the words overlap; it does not prove the passage supports a claim."""
        results = index.search(query, top_k)
        verbatim = index.appears_verbatim(query)
        if calls is not None:
            calls.append({"query": query, "appears_verbatim": verbatim, "results": results})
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


def save_transcript(study_pack_path: str, transcript: str) -> str:
    """Save the raw transcript next to its study pack: output/<name>_transcript.txt. Returns the path."""
    pack = Path(study_pack_path).resolve()
    stem = pack.name.removesuffix(".md").removesuffix("_study_pack")
    path = pack.with_name(f"{stem}_transcript.txt")
    if path.parent != pack.parent:  # same folder as the study pack (inside output/)
        raise ValueError("refusing to write outside the output directory")
    path.write_text(transcript.strip() + "\n", encoding="utf-8")
    return str(path)


def study_pack_problems(markdown: str, questions: Sequence[Any]) -> list[str]:
    """Check that a study pack reproduces the approved questions faithfully.

    Returns a list of problems (empty if the pack is faithful): every question, option, answer
    letter and supporting quote must appear, in order, and the answer key must match its question.
    """
    problems: list[str] = []
    quiz_part, _, key_part = markdown.partition("## Answer key")
    if not key_part:
        return ["the '## Answer key' section is missing"]
    quiz_norm = _normalize(quiz_part)

    position = 0
    for number, q in enumerate(questions, start=1):
        found = quiz_norm.find(_normalize(q.question), position)
        if found < 0:
            problems.append(f"question {number} text is missing or changed in the Quiz section")
            continue
        position = found
        for letter, option in zip("ABCD", q.options):
            if _normalize(option) not in quiz_norm:
                problems.append(f"question {number}, option {letter} is missing or changed")

    headings = len(re.findall(r"(?m)^###\s", quiz_part))
    if headings != len(questions):
        problems.append(f"the Quiz section has {headings} questions; expected exactly {len(questions)}")

    entries = re.split(r"(?m)^\s*(\d+)\.\s", key_part)[1:]  # [num, body, num, body, ...]
    key = {int(n): body for n, body in zip(entries[::2], entries[1::2])}
    for number, q in enumerate(questions, start=1):
        body = key.get(number)
        if body is None:
            problems.append(f"answer key entry {number} is missing")
            continue
        if not re.search(rf"\b{q.answer}\b", body.split("\n")[0]):
            problems.append(f"answer key entry {number} must give letter {q.answer}")
        if _normalize(q.supporting_quote) not in _normalize(body):
            problems.append(f"answer key entry {number} must quote its own supporting quote: \"{_shorten(q.supporting_quote, 60)}\"")
    return problems


def make_save_study_pack_tool(
    saved: list[str],
    output_dir: Path = OUTPUT_DIR,
    role: str = "Editor",
    validate: Callable[[str], list[str]] | None = None,
) -> FunctionTool:
    """Build the `save_study_pack` tool. Every saved path is appended to `saved`.

    If `validate` returns problems, nothing is saved and the problems are returned to the agent,
    which can fix the Markdown and call the tool again.
    """

    def save_study_pack_tool(
        filename: Annotated[str, Field(description="File name for the study pack, e.g. 'rag_study_pack.md'.")],
        markdown: Annotated[str, Field(description="The complete study pack in Markdown.")],
    ) -> str:
        """Save the finished study pack as a Markdown file in the output folder. Returns the saved path,
        or ERROR with a list of problems to fix before calling again."""
        problems = validate(markdown) if validate else []
        if problems:
            trace(role, f'save_study_pack("{filename}") -> rejected, {len(problems)} problem(s): {_shorten(problems[0], 80)}')
            return "ERROR: not saved. Fix these problems and call save_study_pack again:\n- " + "\n- ".join(problems)
        try:
            path = save_study_pack(filename, markdown, output_dir)
        except ValueError as err:
            trace(role, f'save_study_pack("{filename}") -> error: {err}')
            return f"ERROR: {err}"
        saved.append(path)
        trace(role, f'save_study_pack("{filename}", {len(markdown)} chars) -> {_relative(path)}')
        return f"Saved to {path}"

    return tool(save_study_pack_tool, name="save_study_pack")


def format_search_log(calls: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Readable record of search_notes calls (used when the Fact-Checker must answer without tools)."""
    blocks = []
    for call in calls:
        lines = [f'Search: "{call["query"]}" (appears word for word in the notes: {call["appears_verbatim"]})']
        lines += [f'  - score {r["score"]}: {r["passage"]}' for r in call["results"]]
        blocks.append("\n".join(lines))
    text = "\n".join(dict.fromkeys(blocks))  # drop identical repeated searches
    return text[:max_chars]


def _shorten(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _relative(path: str) -> str:
    try:
        return str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        return path
