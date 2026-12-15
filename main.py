"""Totta: turn lecture notes into a verified study pack (summary, key points, quiz).

Examples:
    python main.py --notes samples/rag.txt
    python main.py --notes samples/rag.txt --auto-approve
    python main.py --notes samples/photosynthesis.txt --model jwwqblcgkizlhxjjbkcp
    python main.py --list-models
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from pathlib import Path

import openai

from agents import AgentFactory, AgentRunError
from config import API_STYLES, KNOWN_MODELS, MAX_NOTES_WORDS, VPN_HINT, ConfigError, Settings, load_settings, trace
from schemas import LETTERS, QuizItem, Verdict
from workflow import build_study_pack


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="totta",
        description="Turn lecture notes into a summary and a quiz whose questions are verified against the notes.",
    )
    parser.add_argument("--notes", help="path to a plain-text (.txt or .md) file with lecture notes")
    parser.add_argument("--auto-approve", action="store_true", help="skip the human review and keep all verified questions")
    parser.add_argument("--model", help="model id to use (default: TOTTA_MODEL or Qwen3.8-27B)")
    parser.add_argument("--api-style", choices=API_STYLES, help="'responses' (default) or 'chat' (Chat Completions)")
    parser.add_argument("--list-models", action="store_true", help="list the models the API currently offers and exit")
    args = parser.parse_args(argv)
    if not args.notes and not args.list_models:
        parser.error("--notes is required (or use --list-models)")
    return args


def read_notes(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_file():
        raise ConfigError(f"Notes file not found: {path_str}")
    try:
        notes = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise ConfigError(f"{path_str} is not a UTF-8 text file. Save your notes as plain text (.txt).") from err
    if not notes.strip():
        raise ConfigError(f"{path_str} is empty.")
    words = list(re.finditer(r"\S+", notes))
    if len(words) > MAX_NOTES_WORDS:
        print(f"Warning: the notes have {len(words)} words; only the first {MAX_NOTES_WORDS} are used.")
        notes = notes[: words[MAX_NOTES_WORDS - 1].end()]
    return notes


# --- Human in the loop -------------------------------------------------------------------------

def show_question(number: int, q: QuizItem) -> None:
    print(f"\n {number:2}. {q.question}")
    for letter, option in zip(LETTERS, q.options):
        mark = "*" if letter == q.answer else " "
        print(f"      {mark} {letter}) {option}")


def console_review(verified: list[QuizItem], rejected: list[tuple[QuizItem, Verdict]]) -> list[QuizItem] | None:
    """Show the checked questions and let the user remove some or cancel. Returns None to cancel."""
    print("\n" + "=" * 72)
    print(f"HUMAN REVIEW: {len(verified)} verified question(s)  (* = correct answer)")
    print("=" * 72)
    for number, q in enumerate(verified, start=1):
        show_question(number, q)
    if rejected:
        print(f"\nRejected by the Fact-Checker ({len(rejected)}), not included:")
        for q, verdict in rejected:
            print(f"  - {q.question}\n      reason: {verdict.reason}")
    print()

    while True:
        try:
            answer = input("Press Enter to accept all, type numbers to remove (e.g. 3,7), or 'n' to cancel: ").strip()
        except EOFError:  # no interactive input available (e.g. piped)
            print("\nNo input available; accepting all verified questions. Use --auto-approve to skip review.")
            return list(verified)
        if not answer:
            return list(verified)
        if answer.lower() in {"n", "no", "q", "cancel"}:
            return None
        numbers = [part.strip() for part in re.split(r"[,\s]+", answer) if part.strip()]
        if all(n.isdigit() and 1 <= int(n) <= len(verified) for n in numbers):
            remove = {int(n) for n in numbers}
            kept = [q for i, q in enumerate(verified, start=1) if i not in remove]
            print(f"Removed {len(remove)} question(s); {len(kept)} remain.")
            return kept
        print(f"Please enter numbers between 1 and {len(verified)}, separated by commas, or 'n'.")


# --- Commands ----------------------------------------------------------------------------------

async def list_models(settings: Settings) -> None:
    client = openai.AsyncOpenAI(api_key=settings.api_key, base_url=settings.base_url, max_retries=0, timeout=30)
    try:
        models = await client.models.list()
    except openai.APIConnectionError as err:
        raise AgentRunError(VPN_HINT) from err
    except openai.APIStatusError as err:
        raise AgentRunError(f"Could not list models (HTTP {err.status_code}).") from err
    available = sorted(m.id for m in models.data)
    print(f"Models offered by {settings.base_url}:")
    for model_id in available:
        name = KNOWN_MODELS.get(model_id, "")
        default = "  <- default" if model_id == settings.model else ""
        print(f"  {model_id:<28} {name}{default}")
    for model_id, name in KNOWN_MODELS.items():
        if model_id not in available:
            print(f"  {model_id:<28} {name}  (not available now)")


async def run(args: argparse.Namespace) -> int:
    settings = load_settings(model=args.model, api_style=args.api_style)
    if args.list_models:
        await list_models(settings)
        return 0

    notes = read_notes(args.notes)
    source = Path(args.notes).name
    factory = AgentFactory(settings)
    trace("Totta", f"notes: {args.notes} ({len(notes.split())} words), model: {settings.model_label()}, API: {settings.api_style}")

    result = await build_study_pack(factory, notes, source, reviewer=None if args.auto_approve else console_review)
    if result.cancelled:
        print("\nCancelled. No study pack was saved.")
        return 1

    t = result.timings
    print("\n" + "=" * 72)
    print(f"Study pack saved: {result.saved_path}")
    print(
        f"Questions: {len(result.questions)} generated, {len(result.verified)} verified, "
        f"{len(result.rejected)} rejected, {len(result.approved)} in the study pack"
    )
    print(
        f"Time: generate {t['generate']:.1f}s | fact-check {t['fact_check']:.1f}s | "
        f"edit {t['edit']:.1f}s | total {t['total']:.1f}s"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    # MAF logs a harmless warning about server-side conversations, which Totta does not use (store=False).
    logging.getLogger("agent_framework").setLevel(logging.ERROR)
    args = parse_args(argv)
    try:
        return asyncio.run(run(args))
    except (ConfigError, AgentRunError) as err:
        print(f"\nError: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. No study pack was saved.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
