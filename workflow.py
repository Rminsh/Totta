"""Orchestration: Concurrent (fan-out / fan-in) generation, then a Sequential verify -> review -> edit chain.

    (audio ──> Transcriber ──>)   only for a recording: Sequential stage 0, its cleaned transcript becomes the notes
                (transcribe_audio)
    notes ──┬──> Summarizer ──┐
            │                 ├──> Fact-Checker ──> Human review ──> Editor ──> output/<name>_study_pack.md
            └──> Quiz Maker ──┘      (search_notes)                 (save_study_pack)

Stage 1 uses Microsoft Agent Framework's ConcurrentBuilder: the notes are broadcast to both agents,
which run in parallel, and a fan-in aggregator collects their replies. The later stages depend on
each other's output, so they run one after another. Python only passes data between the agents;
every decision about content (summary, questions, verdicts, layout) is made by an agent.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_framework.orchestrations import ConcurrentBuilder

from agents import (
    EDITOR,
    TRANSCRIBER,
    FACT_CHECKER,
    QUIZ_MAKER,
    SUMMARIZER,
    AgentFactory,
    AgentRunError,
    check_quiz_size,
    editor_prompt,
    fact_checker_prompt,
    make_transcript_check,
    make_verdict_check,
    notes_prompt,
    transcriber_prompt,
)
from audio import make_transcribe_audio_tool
from config import MAX_NOTES_WORDS, ConfigError, trace
from schemas import CheckResult, CleanTranscript, DraftQuiz, QuizItem, Summary, Verdict
from tools import (
    NotesIndex,
    format_search_log,
    make_save_study_pack_tool,
    make_search_notes_tool,
    save_transcript,
    study_pack_problems,
)

Reviewer = Callable[[list[QuizItem], list[tuple[QuizItem, Verdict]]], "list[QuizItem] | None"]


@dataclass
class Transcript:
    raw: str  # as returned by Whisper (saved with the study pack so the user can check it)
    clean: str  # after the Transcriber's cleaning: used as the notes
    method: str  # "API Whisper" or "local faster-whisper"
    seconds: float = 0.0


@dataclass
class StudyPackResult:
    summary: Summary | None = None
    questions: list[QuizItem] = field(default_factory=list)  # as generated (before checking)
    verified: list[QuizItem] = field(default_factory=list)
    rejected: list[tuple[QuizItem, Verdict]] = field(default_factory=list)
    approved: list[QuizItem] = field(default_factory=list)  # after human review
    saved_path: str | None = None
    transcript: Transcript | None = None  # only when the input was a recording
    transcript_path: str | None = None
    cancelled: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter, repr=False)


def prepare_notes(text: str, source: str) -> tuple[str, str | None]:
    """Validate notes and truncate very long ones. Returns (notes, warning or None).

    Raises ConfigError for empty notes. Used by both the CLI and the web UI.
    """
    if not text.strip():
        raise ConfigError(f"{source} is empty.")
    words = list(re.finditer(r"\S+", text))
    if len(words) > MAX_NOTES_WORDS:
        warning = f"the notes have {len(words)} words; only the first {MAX_NOTES_WORDS} are used."
        return text[: words[MAX_NOTES_WORDS - 1].end()], warning
    return text, None


# --- Stage 0 (audio only): Sequential ----------------------------------------------------------

async def transcribe_recording(factory: AgentFactory, audio_path: Path) -> Transcript:
    """The Transcriber transcribes the recording with its tool and cleans the text (fillers, typos).

    Raises AgentRunError with a clear message if transcription fails or the recording is not study content.
    """
    started = time.perf_counter()
    record: dict[str, Any] = {}
    trace("Workflow", f"Sequential stage: Transcriber transcribes {audio_path.name}")
    tool = make_transcribe_audio_tool(audio_path, factory.settings, record)

    def check(result: CleanTranscript) -> None:
        if record.get("error") and not record.get("raw"):
            raise AgentRunError(f"Could not transcribe {audio_path.name}: {record['error']}")
        make_transcript_check(record)(result)

    try:
        result = await factory.run_json_with_tools(
            TRANSCRIBER, transcriber_prompt(audio_path.name), CleanTranscript, [tool], check,
            max_tool_calls=2,
            evidence=lambda: record.get("raw", ""),
            needs_tools=lambda: not record.get("raw") and not record.get("error"),
        )
    except AgentRunError:
        if record.get("error") and not record.get("raw"):
            raise AgentRunError(f"Could not transcribe {audio_path.name}: {record['error']}") from None
        raise
    if not result.looks_like_study_content:
        raise AgentRunError(f"{audio_path.name} does not look like study content: {result.reason}")
    transcript = Transcript(record["raw"], result.text, record["method"], time.perf_counter() - started)
    trace(TRANSCRIBER.name, f"clean transcript: {len(transcript.clean.split())} words "
                            f"(raw {len(transcript.raw.split())}), via {transcript.method}")
    return transcript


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
        needs_tools=lambda: len(calls) < len(questions),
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

async def generate_and_check(factory: AgentFactory, notes: str) -> StudyPackResult:
    """Stages 1-2: Summarizer + Quiz Maker in parallel, then the Fact-Checker.

    Returns a result with the summary, all questions, and the verified / rejected questions,
    ready for human review.
    """
    result = StudyPackResult()
    result.summary, result.questions = await generate(factory, notes)
    result.timings["generate"] = time.perf_counter() - result.started

    t1 = time.perf_counter()
    result.verified, result.rejected = await fact_check(factory, result.questions, NotesIndex(notes))
    result.timings["fact_check"] = time.perf_counter() - t1
    return result


def study_pack_filename(source_name: str) -> str:
    """'Chapter 1..2.txt' -> 'Chapter_1_2_study_pack.md' (any notes file name gives a name the save tool accepts)."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source_name).stem).strip("_-") or "notes"
    return f"{stem}_study_pack.md"


async def transcribe_and_check(factory: AgentFactory, audio_path: Path) -> StudyPackResult:
    """Stages 0-2 for a recording: the Transcriber, then generate_and_check on the cleaned transcript."""
    transcript = await transcribe_recording(factory, audio_path)
    notes, warning = prepare_notes(transcript.clean, audio_path.name)
    if warning:
        trace("Workflow", f"warning: {warning}")
    result = await generate_and_check(factory, notes)
    result.transcript = transcript
    return result


async def edit_and_save(
    factory: AgentFactory, result: StudyPackResult, approved: list[QuizItem], source_name: str
) -> StudyPackResult:
    """Stage 4 (after human review): the Editor assembles the approved questions and saves the pack."""
    assert result.summary is not None, "run generate_and_check first"
    result.approved = approved
    footer = (
        f"Generated by Totta from {source_name}. Every quiz question was checked against the source notes: "
        f"{len(result.verified)} of {len(result.questions)} verified"
        + (f", {len(result.verified) - len(approved)} removed in review" if len(approved) < len(result.verified) else "")
        + ". The summary is not fact-checked."
    )
    t2 = time.perf_counter()
    filename = study_pack_filename(source_name)
    result.saved_path = await edit(factory, result.summary, approved, filename, footer)
    if result.transcript is not None:
        result.transcript_path = save_transcript(result.saved_path, result.transcript.raw)
    result.timings["edit"] = time.perf_counter() - t2
    result.timings["total"] = time.perf_counter() - result.started
    return result


async def build_study_pack(
    factory: AgentFactory,
    notes: str,
    source_name: str,
    reviewer: Reviewer | None = None,
    transcript: Transcript | None = None,
) -> StudyPackResult:
    """Run the whole pipeline. `reviewer` is the human-in-the-loop step (None = approve all).

    For a recording, pass the Transcriber's `transcript` (its clean text is `notes`); the raw transcript
    is then saved next to the study pack.
    """
    result = await generate_and_check(factory, notes)
    result.transcript = transcript
    approved = reviewer(result.verified, result.rejected) if reviewer else list(result.verified)
    if approved is None:
        result.cancelled = True
        trace("Workflow", "cancelled at human review; nothing was saved")
        return result
    return await edit_and_save(factory, result, approved, source_name)


def _short(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
