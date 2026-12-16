"""Totta web UI (Streamlit): the same agents and workflow as the CLI, in the browser.

Run:  streamlit run app.py
      streamlit run app.py -- --replay    (replays docs/demo_run.json; no API or VPN needed)
The CLI (`python main.py`) remains the primary interface; this page is meant for demos.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import streamlit as st

from agents import AgentFactory, AgentRunError
from config import (
    KNOWN_MODELS,
    PROJECT_ROOT,
    ConfigError,
    add_trace_listener,
    load_settings,
    remove_trace_listener,
)
from schemas import LETTERS, QuizItem, Summary, Verdict
from workflow import StudyPackResult, edit_and_save, generate_and_check, prepare_notes

SAMPLES_DIR = PROJECT_ROOT / "samples"
DEMO_FILE = PROJECT_ROOT / "docs" / "demo_run.json"
REPLAY = "--replay" in sys.argv[1:]
REPLAY_SPEED = float(os.getenv("TOTTA_REPLAY_SPEED", "8"))  # how much faster than the recorded run
logger = logging.getLogger("totta.app")
logging.getLogger("agent_framework").setLevel(logging.ERROR)

st.set_page_config(page_title="Totta: verified study packs", page_icon="✔", layout="centered")


# --- Helpers -----------------------------------------------------------------------------------

def sample_files() -> list[Path]:
    """Sample notes shipped with the project (top level only, so samples/private/ is never listed)."""
    return sorted(p for p in SAMPLES_DIR.glob("*") if p.is_file() and p.suffix in {".txt", ".md"})


def run_stage(
    label: str, factory: AgentFactory, make_coro: Callable[[], Coroutine[Any, Any, Any]], trace_key: str
) -> Any | None:
    """Run one async workflow stage inside a status box that shows the agent trace live.

    The trace listener only collects lines (tools may run in another thread); a small task on the
    event loop redraws the box. Expected failures become a clear message, never a stack trace.
    """
    lines: list[str] = []
    started = time.perf_counter()
    stage = {"label": label}

    def listener(role: str, message: str) -> None:
        lines.append(f"{time.perf_counter() - started:6.1f}s  {role:<12} | {message}")
        if role == "Workflow":
            stage["label"] = message

    error: str | None = None
    result: Any = None
    with st.status(label, expanded=True) as status:
        box = st.empty()

        async def refresh_until_done(task: asyncio.Task[Any]) -> None:
            shown, label_shown = 0, label
            while not task.done():
                if len(lines) != shown:
                    shown = len(lines)
                    box.code("\n".join(lines), language=None, wrap_lines=True)
                if stage["label"] != label_shown:
                    label_shown = stage["label"]
                    status.update(label=label_shown, expanded=True)
                await asyncio.sleep(0.3)

        async def main() -> Any:
            task = asyncio.create_task(make_coro())
            try:
                await refresh_until_done(task)
                return await task
            finally:
                await factory.aclose()  # close HTTP connections before asyncio.run() closes the loop

        add_trace_listener(listener)
        try:
            result = asyncio.run(main())
        except (ConfigError, AgentRunError) as err:
            error = str(err)
        except Exception:  # noqa: BLE001 - details go to the terminal, not the page
            logger.error("Unexpected error in the web UI:\n%s", traceback.format_exc())
            error = "An unexpected error occurred. Details were written to the terminal running Streamlit."
        finally:
            remove_trace_listener(listener)

        box.code("\n".join(lines) or "(no trace)", language=None, wrap_lines=True)
        seconds = time.perf_counter() - started
        if error:
            status.update(label=f"{label}: failed after {seconds:.0f} s", state="error", expanded=True)
        else:
            status.update(label=f"{label}: done in {seconds:.0f} s", state="complete", expanded=False)

    st.session_state[trace_key] = lines
    if error:
        st.error(error)
        return None
    return result


@st.cache_data
def load_demo() -> dict[str, Any]:
    return json.loads(DEMO_FILE.read_text(encoding="utf-8"))


def demo_result(demo: dict[str, Any]) -> StudyPackResult:
    """Rebuild the recorded generate-and-check result."""
    questions = [QuizItem.model_validate(q) for q in demo["questions"]]
    return StudyPackResult(
        summary=Summary.model_validate(demo["summary"]),
        questions=questions,
        verified=[questions[i] for i in demo["verified"]],
        rejected=[(questions[r["index"]], Verdict.model_validate(r["verdict"])) for r in demo["rejected"]],
    )


def replay_stage(label: str, events: list[list[Any]], trace_key: str) -> None:
    """Show a recorded trace in a status box, faster than real time (REPLAY_SPEED, default 8x)."""
    lines: list[str] = []
    with st.status(f"{label} (replay)", expanded=True) as status:
        box = st.empty()
        previous = 0.0
        for seconds, role, message in events:
            time.sleep(min(seconds - previous, 4.0) / REPLAY_SPEED)
            previous = seconds
            lines.append(f"{seconds:6.1f}s  {role:<12} | {message}")
            box.code("\n".join(lines), language=None, wrap_lines=True)
            if role == "Workflow":
                status.update(label=f"{message} (replay)", expanded=True)
        took = events[-1][0] if events else 0
        status.update(label=f"{label}: done in {took:.0f} s (recorded run)", state="complete", expanded=False)
    st.session_state[trace_key] = lines


def show_saved_trace(title: str, key: str) -> None:
    if st.session_state.get(key):
        with st.expander(title):
            st.code("\n".join(st.session_state[key]), language=None, wrap_lines=True)


STYLE = """
<style>
:root {
  --totta-ink: #1C2740; --totta-blue: #2F62B0; --totta-muted: #5B6680; --totta-sky: #F1F5FB;
  --totta-line: #DCE3EE; --totta-mark: #FFE173; --totta-green: #1F7446; --totta-red: #D64541;
}
.totta-hero {
  display: flex; align-items: center; gap: 1.5rem; margin: 0.25rem 0 1.5rem;
  padding: 1.5rem 1.75rem; border-radius: 20px;
  background: linear-gradient(135deg, #EAF1FC 0%, #FFF6D6 100%);
}
.totta-hero img { width: 150px; height: 150px; flex: none; transform: rotate(-6deg); }
.totta-hero .word {
  font-family: "Bricolage Grotesque", sans-serif; font-weight: 800; font-size: 4rem;
  line-height: 0.95; letter-spacing: -0.035em; color: var(--totta-ink); margin: 0;
}
.totta-hero .word .tick { color: var(--totta-green); }
.totta-hero .entry { color: var(--totta-muted); font-size: 1.05rem; margin: 0.3rem 0 0.75rem; }
.totta-hero .lede { font-size: 1.1rem; line-height: 1.55; max-width: 34rem; margin: 0; }

.totta-step { display: flex; align-items: center; gap: 0.9rem; margin: 2rem 0 0.25rem; }
.totta-step .icon { position: relative; width: 56px; height: 56px; flex: none; }
.totta-step .icon img { width: 56px; height: 56px; }
.totta-step .n {
  position: absolute; right: -4px; bottom: -2px; width: 1.4rem; height: 1.4rem; border-radius: 50%;
  display: grid; place-items: center; font-family: "Bricolage Grotesque", sans-serif; font-weight: 700;
  font-size: 0.8rem; background: #fff; color: var(--totta-blue); border: 2px solid var(--totta-blue);
  box-sizing: border-box;
}
.totta-step.done .n { background: var(--totta-green); border-color: var(--totta-green); color: #fff; }
.totta-step h3 {
  font-family: "Bricolage Grotesque", sans-serif; font-weight: 700; font-size: 1.6rem;
  letter-spacing: -0.015em; margin: 0; padding: 0; color: var(--totta-ink);
}
.totta-hint { color: var(--totta-muted); margin: 0.1rem 0 0.6rem calc(56px + 0.9rem); max-width: 36rem; }

.totta-tally { display: flex; gap: 6px; margin: 0.25rem 0 0.4rem; }
.totta-tally span { flex: 1; height: 0.6rem; border-radius: 999px; background: var(--totta-green); }
.totta-tally span.no { background: repeating-linear-gradient(135deg, var(--totta-red) 0 3px, #F9D9D8 3px 6px); }
.totta-tally-caption { color: var(--totta-muted); font-size: 0.95rem; margin: 0; }

.totta-summary { font-size: 1.1rem; line-height: 1.6; max-width: 40rem; margin: 0 0 0.5rem; }
.totta-points { margin: 0; padding-left: 1.2rem; }
.totta-points li { margin: 0.3rem 0; line-height: 1.5; }
.totta-points li::marker { color: var(--totta-blue); }

/* The only checkboxes on the page are the review questions: give the question more weight than its options. */
[class*="st-key-keep_"] label p { font-size: 1.05rem; line-height: 1.45; }
.totta-options { list-style: none; margin: 0 0 0.9rem; padding: 0 0 0 1.75rem; }
.totta-options li { display: flex; gap: 0.6rem; padding: 0.2rem 0; line-height: 1.45; color: var(--totta-muted); }
.totta-options .l { font-weight: 700; width: 1.1rem; flex: none; }
.totta-options li.right { color: var(--totta-ink); font-weight: 700; }
.totta-options li.right .l { color: var(--totta-green); }
.totta-options li.right .ok {
  margin-left: auto; padding: 0.05rem 0.55rem; border-radius: 999px; align-self: flex-start; white-space: nowrap;
  font-size: 0.8rem; font-weight: 700; color: var(--totta-green); background: #E3F4EA;
}

.totta-evidence { margin: 0 0 0 1.75rem; padding: 0.75rem 0.95rem; background: var(--totta-sky); border-radius: 10px; }
.totta-evidence .from { display: block; color: var(--totta-muted); font-size: 0.85rem; margin-bottom: 0.25rem; }
.totta-evidence mark {
  color: inherit; padding: 0.1em 0.15em; line-height: 1.75;
  -webkit-box-decoration-break: clone; box-decoration-break: clone;
  background: linear-gradient(176deg, transparent 8%, var(--totta-mark) 10%, var(--totta-mark) 88%, transparent 92%);
}

.totta-rejected { margin: 0.25rem 0 1.1rem; padding-left: 0.9rem; border-left: 3px solid var(--totta-red); }
.totta-rejected p { margin: 0 0 0.2rem; }
.totta-rejected .why { color: #B3302C; }
.totta-rejected .marked { color: var(--totta-muted); font-size: 0.95rem; }

@media (max-width: 640px) {
  .totta-hero { flex-direction: column; align-items: flex-start; padding: 1.25rem; }
  .totta-hero img { width: 96px; height: 96px; }
  .totta-hero .word { font-size: 3rem; }
  .totta-hint, .totta-options, .totta-evidence { margin-left: 0; padding-left: 0; }
  .totta-evidence { padding-left: 0.95rem; }
}
@media (prefers-reduced-motion: no-preference) {
  .totta-hero img { transition: transform 0.3s ease; }
  .totta-hero:hover img { transform: rotate(0deg) scale(1.03); }
}
</style>
"""


def esc(text: object) -> str:
    """Escape model output and notes before they go into HTML."""
    return html.escape(str(text), quote=True)


IMG = "app/static/img"  # 3D icons from Thiings (thiings.co), used under license
STEP_ICONS = {1: "notebook", 2: "magnifier", 3: "highlighter", 4: "gradcap"}


def step(number: int, title: str, hint: str = "", done: bool = False) -> None:
    """A numbered step heading with its icon: the page is a sequence (notes, check, review, study pack)."""
    st.html(
        f'<div class="totta-step{" done" if done else ""}"><span class="icon">'
        f'<img src="{IMG}/{STEP_ICONS[number]}.png" alt=""><span class="n">{number}</span></span>'
        f"<h3>{esc(title)}</h3></div>" + (f'<p class="totta-hint">{esc(hint)}</p>' if hint else "")
    )


def show_tally(result: StudyPackResult) -> None:
    """One mark per generated question: solid when verified, hatched when rejected."""
    rejected = {id(q) for q, _ in result.rejected}
    marks = "".join(
        f'<span class="no" title="Rejected: {esc(q.question)}"></span>' if id(q) in rejected
        else f'<span title="Verified: {esc(q.question)}"></span>'
        for q in result.questions
    )
    caption = f"The Fact-Checker found {len(result.verified)} of {len(result.questions)} questions in your notes" + (
        f" and rejected {len(result.rejected)}." if result.rejected else "."
    )
    st.html(f'<div class="totta-tally" aria-hidden="true">{marks}</div><p class="totta-tally-caption">{caption}</p>')


def show_question(q: QuizItem) -> None:
    options = "".join(
        f'<li class="right"><span class="l">{letter}</span><span>{esc(option)}</span><span class="ok">correct</span></li>'
        if letter == q.answer
        else f'<li><span class="l">{letter}</span><span>{esc(option)}</span></li>'
        for letter, option in zip(LETTERS, q.options)
    )
    st.html(
        f'<ul class="totta-options">{options}</ul>'
        f'<blockquote class="totta-evidence"><span class="from">From your notes</span>'
        f"<mark>{esc(q.supporting_quote)}</mark></blockquote>"
    )


def show_rejected(q: QuizItem, verdict: Verdict) -> None:
    st.html(
        f'<div class="totta-rejected"><p><strong>{esc(q.question)}</strong></p>'
        f'<p class="marked">Marked answer: {esc(q.answer)}) {esc(q.correct_option)}</p>'
        f'<p class="why">{esc(verdict.reason)}</p></div>'
    )


# --- Page: input -------------------------------------------------------------------------------

st.html(STYLE)
st.html(
    '<header class="totta-hero">'
    f'<img src="{IMG}/testbooklet.png" alt="">'
    "<div>"
    '<p class="word">totta<span class="tick">.</span></p>'
    '<p class="entry"><i>Finnish:</i> true</p>'
    '<p class="lede">Turn lecture notes into a summary and a 10-question quiz. A Fact-Checker agent looks up '
    "every question in your notes, and only the ones it can back up reach you.</p>"
    "</div></header>"
)

if REPLAY:
    if not DEMO_FILE.is_file():
        st.error("Replay mode needs docs/demo_run.json. Record it with: python scripts/record_demo.py")
        st.stop()
    demo = load_demo()
    with st.sidebar:
        st.header("Replay mode")
        st.markdown(
            f"Showing a recorded run ({demo['model']}, {demo['recorded']}). No API calls are made, "
            "so no VPN or API key is needed."
        )
        st.caption("Run `streamlit run app.py` without `--replay` for live runs.")
    step(1, "Choose your notes", f"Replay of a real run on samples/{demo['source_name']}.")
    with st.expander("Show notes"):
        st.text(demo["notes"])
    source_kind = "Replay"
    notes_text, source_name = demo["notes"], demo["source_name"]
    model = ""
else:
    try:
        settings = load_settings()
    except ConfigError as err:
        st.error(str(err))
        st.stop()

def live_input(settings: Any) -> tuple[str, str, str, str]:
    """Sidebar settings and the notes input for live runs. Returns (kind, notes, source name, model)."""
    with st.sidebar:
        st.header("Settings")
        models = list(KNOWN_MODELS)
        if settings.model not in models:
            models.insert(0, settings.model)
        model = st.selectbox(
            "Model", models, index=models.index(settings.model), format_func=settings.model_label, key="model"
        )
        st.caption(
            f"API: `{settings.base_url}` ({settings.api_style}). The API key is read from `.env`. "
            "If the model is unavailable, Totta switches to the fallback model automatically."
        )
        st.caption("Lehmus AI only works from the University network or VPN.")

    step(1, "Choose your notes", "A sample, your own .txt or .md file, or pasted text. Only the study pack is saved.")
    source_kind = st.segmented_control(
        "Notes", ["Sample notes", "Upload a file", "Paste text"], default="Sample notes", required=True,
        key="source_kind", label_visibility="collapsed",
    )
    notes_text, source_name = "", ""
    if source_kind == "Sample notes":
        files = sample_files()
        default = next((i for i, f in enumerate(files) if f.name == "rag.txt"), 0)
        chosen = st.selectbox("Sample", files, index=default, format_func=lambda p: p.name, key="sample")
        if chosen:
            notes_text, source_name = chosen.read_text(encoding="utf-8"), chosen.name
            with st.expander("Show notes"):
                st.text(notes_text)
    elif source_kind == "Upload a file":
        upload = st.file_uploader("Lecture notes (.txt or .md)", type=["txt", "md"], key="upload")
        if upload is not None:
            try:
                notes_text, source_name = upload.getvalue().decode("utf-8"), upload.name
            except UnicodeDecodeError:
                st.error(f"{upload.name} is not a UTF-8 text file. Save your notes as plain text (.txt).")
    else:
        notes_text = st.text_area("Paste your lecture notes", height=220, key="pasted")
        source_name = "pasted_notes.txt"
    return source_kind, notes_text, source_name, model


if not REPLAY:
    source_kind, notes_text, source_name, model = live_input(settings)

step(
    2, "Generate and check",
    "The Summarizer and Quiz Maker work in parallel, then the Fact-Checker searches your notes for every "
    "question. This usually takes one to two minutes.",
    done=st.session_state.get("result") is not None,
)
if st.button("Generate study pack", type="primary", icon=":material/auto_awesome:", key="generate"):
    for key in ("result", "pack_markdown", "pack_name", "pack_saved", "trace_edit"):
        st.session_state.pop(key, None)
    if REPLAY:
        replay_stage("Generating and fact-checking", demo["trace_generate"], "trace_generate")
        st.session_state.update(
            result=demo_result(demo), source_name=demo["source_name"], run_id=st.session_state.get("run_id", 0) + 1
        )
        st.rerun()
    try:
        label = "The pasted text" if source_kind == "Paste text" else (source_name or "The notes")
        notes, warning = prepare_notes(notes_text, label)
    except ConfigError as err:
        st.error(f"{err} Choose a sample, upload a file, or paste your notes first.")
        st.stop()
    if warning:
        st.warning(f"Warning: {warning}")
    factory = AgentFactory(load_settings(model=model))
    result = run_stage(
        "Generating and fact-checking", factory, lambda: generate_and_check(factory, notes), "trace_generate"
    )
    if result is not None:
        st.session_state.update(
            result=result, factory=factory, source_name=source_name, run_id=st.session_state.get("run_id", 0) + 1
        )
        st.rerun()
else:
    show_saved_trace("Agent trace: generation and fact-checking", "trace_generate")


# --- Page: results and human review ------------------------------------------------------------

result: StudyPackResult | None = st.session_state.get("result")
if result is not None and result.summary is not None:
    step(3, "Review", "Read the summary, then untick any question you do not want in your study pack.",
         done=bool(st.session_state.get("pack_markdown")))
    with st.container(border=True):
        st.subheader("Summary")
        points = "".join(f"<li>{esc(point)}</li>" for point in result.summary.key_points)
        st.html(f'<p class="totta-summary">{esc(result.summary.summary)}</p><ul class="totta-points">{points}</ul>')

    st.subheader("Review the quiz")
    show_tally(result)
    run_id = st.session_state.get("run_id", 0)
    for number, q in enumerate(result.verified, start=1):
        with st.container(border=True):
            st.checkbox(f"**{number}. {q.question}**", value=True, key=f"keep_{run_id}_{number}")
            show_question(q)

    if result.rejected:
        with st.expander(f"Rejected by the Fact-Checker ({len(result.rejected)}), with reasons"):
            for q, verdict in result.rejected:
                show_rejected(q, verdict)

    approved = [q for n, q in enumerate(result.verified, start=1) if st.session_state.get(f"keep_{run_id}_{n}", True)]
    st.write(f"**{len(approved)}** of {len(result.verified)} questions will go into your study pack.")
    if st.button("Create study pack", type="primary", icon=":material/task_alt:", key="create", disabled=not approved):
        if REPLAY:
            replay_stage("Editor: writing the study pack", demo["trace_edit"], "trace_edit")
            st.session_state.update(pack_markdown=demo["pack_markdown"], pack_name=demo["pack_name"], pack_saved=False)
            st.rerun()
        factory: AgentFactory = st.session_state["factory"]
        name = st.session_state["source_name"]
        checked: StudyPackResult = result  # narrowed above; the lambda needs a non-optional name
        done = run_stage(
            "Editor: writing the study pack", factory, lambda: edit_and_save(factory, checked, approved, name), "trace_edit"
        )
        if done is not None and done.saved_path:
            st.session_state.update(
                pack_markdown=Path(done.saved_path).read_text(encoding="utf-8"),
                pack_name=Path(done.saved_path).name,
                pack_saved=True,
            )
            st.rerun()
    else:
        show_saved_trace("Agent trace: Editor", "trace_edit")


# --- Page: output ------------------------------------------------------------------------------

if st.session_state.get("pack_markdown"):
    name = st.session_state["pack_name"]
    step(4, "Your study pack", done=True)
    if st.session_state.get("pack_saved"):
        st.success(f"Study pack saved to `output/{name}`")
    else:
        st.info(
            "Replay: this is the study pack from the recorded run, with all recorded questions, and it is not "
            "saved. In a live run the Editor includes only the questions you keep."
        )
    st.download_button(
        "Download study pack (.md)", st.session_state["pack_markdown"], file_name=name, icon=":material/download:",
        mime="text/markdown", key="download",
    )
    with st.container(border=True):
        st.markdown(st.session_state["pack_markdown"])
