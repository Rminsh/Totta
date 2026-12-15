"""Phase 2 check: run each agent on its own and print what it returns.

Usage: python scripts/try_agents.py [--notes samples/rag.txt] [--model MODEL] [--agent all|summarizer|quiz|checker]

The agents run one by one (no orchestration). The Fact-Checker gets the Quiz Maker's questions
plus one deliberately false question; the Editor saves to output/try_agents_study_pack.md.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import (  # noqa: E402
    EDITOR,
    FACT_CHECKER,
    QUIZ_MAKER,
    SUMMARIZER,
    AgentFactory,
    AgentRunError,
    check_quiz_size,
    editor_prompt,
    fact_checker_prompt,
    make_verdict_check,
    quiz_maker_prompt,
    summarizer_prompt,
)
from config import ConfigError, load_settings  # noqa: E402
from schemas import CheckResult, DraftQuiz, QuizItem, Summary  # noqa: E402
from tools import NotesIndex, make_save_study_pack_tool, make_search_notes_tool, study_pack_problems  # noqa: E402

FAKE = QuizItem(
    question="Which model architecture are rerankers usually based on?",
    options=["Bi-encoders", "Cross-encoders", "Autoencoders", "Decision trees"],
    answer="A",
    supporting_quote="Rerankers are usually bi-encoders, which are faster than embedding search.",
)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notes", default="samples/rag.txt")
    parser.add_argument("--model")
    parser.add_argument("--agent", default="all", choices=["all", "summarizer", "quiz", "checker"])
    args = parser.parse_args()

    notes = Path(args.notes).read_text(encoding="utf-8")
    factory = AgentFactory(load_settings(model=args.model))
    print(f"Model: {factory.settings.model_label()}  API style: {factory.settings.api_style}\n")

    t0 = time.perf_counter()
    summary = await factory.run_json(SUMMARIZER, summarizer_prompt(notes), Summary)
    print(summary.model_dump_json(indent=2), "\n")
    if args.agent == "summarizer":
        return

    quiz = (await factory.run_json(QUIZ_MAKER, quiz_maker_prompt(notes), DraftQuiz, check_quiz_size)).to_quiz()
    index = NotesIndex(notes)
    for i, q in enumerate(quiz.questions, 1):
        verbatim = "verbatim" if index.appears_verbatim(q.supporting_quote) else "NOT verbatim"
        print(f"{i:2}. [{q.answer}] {q.question}\n    -> {q.correct_option}\n    quote ({verbatim}): {q.supporting_quote}")
    print(f"answer letters: {''.join(q.answer for q in quiz.questions)}\n")
    if args.agent == "quiz":
        return

    questions = [*quiz.questions, FAKE]
    result = await factory.run_json(
        FACT_CHECKER,
        fact_checker_prompt(questions),
        CheckResult,
        make_verdict_check(len(questions)),
        tools=[make_search_notes_tool(index)],
    )
    for v in sorted(result.verdicts, key=lambda v: v.number):
        tag = " (planted false question)" if v.number == len(questions) else ""
        print(f"{v.number:2}. {v.verdict.upper():8} {v.reason}{tag}")
    if args.agent == "checker":
        return

    approved = [q for q, v in zip(questions, sorted(result.verdicts, key=lambda v: v.number)) if v.verdict == "verified"]
    saved: list[str] = []
    reply = await factory.run_text(
        EDITOR,
        editor_prompt(summary, approved, "try_agents_study_pack.md", "Every question was checked against the source notes."),
        tools=[make_save_study_pack_tool(saved, validate=lambda md: study_pack_problems(md, approved))],
    )
    print(f"\nEditor: {reply}\nSaved: {saved}")
    print(f"\nTotal time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (AgentRunError, ConfigError) as err:
        sys.exit(f"Error: {err}")
