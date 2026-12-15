"""Orchestration: Concurrent (fan-out / fan-in) generation, then a Sequential verify -> review -> edit chain.

    notes ──┬──> Summarizer ──┐
            │                 ├──> Fact-Checker ──> Human review ──> Editor ──> output/<name>_study_pack.md
            └──> Quiz Maker ──┘      (search_notes)                 (save_study_pack)

Stage 1 uses Microsoft Agent Framework's ConcurrentBuilder: the notes are broadcast to both agents,
which run in parallel, and a fan-in aggregator collects their replies. The later stages depend on
each other's output, so they run one after another. Python only passes data between the agents;
every decision about content (summary, questions, verdicts, layout) is made by an agent.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_framework.orchestrations import ConcurrentBuilder

from agents import (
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
    notes_prompt,
)
from config import trace
from schemas import CheckResult, DraftQuiz, QuizItem, Summary, Verdict
from tools import (
    NotesIndex,
    format_search_log,
    make_save_study_pack_tool,
    make_search_notes_tool,
    study_pack_problems,
)

Reviewer = Callable[[list[QuizItem], list[tuple[QuizItem, Verdict]]], "list[QuizItem] | None"]


@dataclass
class StudyPackResult:
    summary: Summary | None = None
    questions: list[QuizItem] = field(default_factory=list)  # as generated (before checking)
    verified: list[QuizItem] = field(default_factory=list)
    rejected: list[tuple[QuizItem, Verdict]] = field(default_factory=list)
    approved: list[QuizItem] = field(default_factory=list)  # after human review
    saved_path: str | None = None
    cancelled: bool = False
    timings: dict[str, float] = field(default_factory=dict)


# --- Stage 1: Concurrent -----------------------------------------------------------------------

async def generate(factory: AgentFactory, notes: str) -> tuple[Summary, list[QuizItem]]:
    """Run the Summarizer and the Quiz Maker in parallel (MAF ConcurrentBuilder, fan-out / fan-in)."""
    prompt = notes_prompt(notes)

    async def run_workflow(model: str) -> dict[str, str]:
        workflow = (
            ConcurrentBuilder(participants=[factory.build(SUMMARIZER, model=model), factory.build(QUIZ_MAKER, model=model)])
            .with_aggregator(_collect_replies)  # fan-in: {agent name: reply text}
            .build()
        )
        trace("Workflow", f"Concurrent stage: Summarizer and Quiz Maker started in parallel ({factory.settings.model_label(model)})")
        started: dict[str, float] = {}
        replies: dict[str, str] = {}
        async for event in workflow.run(prompt, stream=True):
            name = event.executor_id
            if event.type == "executor_invoked" and name in (SUMMARIZER.name, QUIZ_MAKER.name):
                started[name] = time.perf_counter()
            elif event.type == "executor_completed" and name in started:
                trace(name, f"finished in {time.perf_counter() - started.pop(name):.1f}s")
            elif event.type == "output":
                replies = event.data
        return replies

    replies = await factory.call(run_workflow)
    # Validate each reply; an invalid one is retried once for that agent only.
    summary = await factory.run_json(SUMMARIZER, prompt, Summary, first_reply=replies.get(SUMMARIZER.name, ""))
    draft = await factory.run_json(
        QUIZ_MAKER, prompt, DraftQuiz, check_quiz_size, first_reply=replies.get(QUIZ_MAKER.name, "")
    )
    return summary, draft.to_quiz().questions


def _collect_replies(results: list[Any]) -> dict[str, str]:
    return {r.executor_id: r.agent_response.text or "" for r in results}


# --- Stage 2: Sequential -----------------------------------------------------------------------

async def fact_check(
    factory: AgentFactory, questions: list[QuizItem], index: NotesIndex
) -> tuple[list[QuizItem], list[tuple[QuizItem, Verdict]]]:
    """The Fact-Checker verifies every question with search_notes; returns (verified, rejected)."""
    calls: list[dict[str, Any]] = []
    verdict_check = make_verdict_check(len(questions))

    def check(result: CheckResult) -> None:
        verdict_check(result)
        if len(calls) < len(questions):  # the verdicts must be based on searches, not guesses
            raise ValueError(
                f"you called search_notes {len(calls)} times for {len(questions)} questions; "
                "search the notes for every question before giving its verdict"
            )

    trace("Workflow", f"Sequential stage: Fact-Checker verifies {len(questions)} questions")
    tool = make_search_notes_tool(index, calls=calls)
    result = await factory.run_json_with_tools(
        FACT_CHECKER, fact_checker_prompt(questions), CheckResult, [tool], check,
        max_tool_calls=3 * len(questions),  # enough for a second search per question; stops endless loops
        evidence=lambda: format_search_log(calls),
    )

    verified: list[QuizItem] = []
    rejected: list[tuple[QuizItem, Verdict]] = []
    for verdict in sorted(result.verdicts, key=lambda v: v.number):
        question = questions[verdict.number - 1]
        trace(FACT_CHECKER.name, f"Q{verdict.number}: {verdict.verdict.upper()} - {_short(verdict.reason)}")
        if verdict.verdict == "verified":
            verified.append(question)
        else:
            rejected.append((question, verdict))
    trace(FACT_CHECKER.name, f"{len(verified)} verified, {len(rejected)} rejected ({len(calls)} searches)")
    return verified, rejected


async def edit(
    factory: AgentFactory, summary: Summary, questions: list[QuizItem], filename: str, footer: str
) -> str:
    """The Editor assembles the Markdown and saves it with save_study_pack; returns the saved path."""
    saved: list[str] = []
    save_tool = make_save_study_pack_tool(saved, validate=lambda md: study_pack_problems(md, questions))
    prompt = editor_prompt(summary, questions, filename, footer)
    trace("Workflow", f"Sequential stage: Editor assembles {len(questions)} approved questions")
    for attempt in (1, 2):
        await factory.run_text(EDITOR, prompt, [save_tool])
        if saved:
            return saved[-1]
        trace(EDITOR.name, "did not save the study pack" + ("; retrying once" if attempt == 1 else ""))
        prompt += "\n\nYou have not saved the study pack yet. You must call save_study_pack with the full Markdown."
    raise AgentRunError("The Editor did not save the study pack after one retry. Try again, or use another model.")


# --- Full pipeline -----------------------------------------------------------------------------

async def build_study_pack(
    factory: AgentFactory,
    notes: str,
    source_name: str,
    reviewer: Reviewer | None = None,
) -> StudyPackResult:
    """Run the whole pipeline. `reviewer` is the human-in-the-loop step (None = approve all)."""
    result = StudyPackResult()
    index = NotesIndex(notes)
    t0 = time.perf_counter()

    result.summary, result.questions = await generate(factory, notes)
    result.timings["generate"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    result.verified, result.rejected = await fact_check(factory, result.questions, index)
    result.timings["fact_check"] = time.perf_counter() - t1

    approved = reviewer(result.verified, result.rejected) if reviewer else list(result.verified)
    if approved is None:
        result.cancelled = True
        trace("Workflow", "cancelled at human review; nothing was saved")
        return result
    result.approved = approved

    footer = (
        f"Generated by Totta from {source_name}. Every quiz question was checked against the source notes: "
        f"{len(result.verified)} of {len(result.questions)} verified"
        + (f", {len(result.verified) - len(approved)} removed in review" if len(approved) < len(result.verified) else "")
        + ". The summary is not fact-checked."
    )
    t2 = time.perf_counter()
    filename = f"{Path(source_name).stem}_study_pack.md"
    result.saved_path = await edit(factory, result.summary, approved, filename, footer)
    result.timings["edit"] = time.perf_counter() - t2
    result.timings["total"] = time.perf_counter() - t0
    return result


def _short(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
