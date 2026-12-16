"""Totta web UI (Streamlit): the same agents and workflow as the CLI, in the browser.

Run:  streamlit run app.py
The CLI (`python main.py`) remains the primary interface; this page is meant for demos.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Awaitable, Callable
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
from schemas import LETTERS, QuizItem
from workflow import StudyPackResult, edit_and_save, generate_and_check, prepare_notes

SAMPLES_DIR = PROJECT_ROOT / "samples"
logger = logging.getLogger("totta.app")
logging.getLogger("agent_framework").setLevel(logging.ERROR)

st.set_page_config(page_title="Totta: verified study packs", page_icon="✅", layout="centered")


# --- Helpers -----------------------------------------------------------------------------------

def sample_files() -> list[Path]:
    """Sample notes shipped with the project (top level only, so samples/private/ is never listed)."""
    return sorted(p for p in SAMPLES_DIR.glob("*") if p.is_file() and p.suffix in {".txt", ".md"})


def run_stage(
    label: str, factory: AgentFactory, make_coro: Callable[[], Awaitable[Any]], trace_key: str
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
                    box.code("\n".join(lines), language=None)
                if stage["label"] != label_shown:
                    label_shown = stage["label"]
                    status.update(label=label_shown)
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

        box.code("\n".join(lines) or "(no trace)", language=None)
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


def show_saved_trace(title: str, key: str) -> None:
    if st.session_state.get(key):
        with st.expander(title):
            st.code("\n".join(st.session_state[key]), language=None)


def show_question(q: QuizItem) -> None:
    for letter, option in zip(LETTERS, q.options):
        if letter == q.answer:
            st.markdown(f"✅ **{letter}) {option}**")
        else:
            st.markdown(f"◻️ {letter}) {option}")
    st.caption(f'Source in your notes: "{q.supporting_quote}"')


# --- Page: input -------------------------------------------------------------------------------

st.title("Totta")
st.markdown(
    "Turn lecture notes into a **summary** and a **10-question quiz**. Every question is "
    "**verified against your notes** by a Fact-Checker agent before you see it. "
    "*Totta* is Finnish for *true*."
)

try:
    settings = load_settings()
except ConfigError as err:
    st.error(str(err))
    st.stop()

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

source_kind = st.radio("Notes", ["Sample notes", "Upload a file", "Paste text"], horizontal=True, key="source_kind")
notes_text, source_name = "", ""
if source_kind == "Sample notes":
    files = sample_files()
    chosen = st.selectbox("Sample", files, format_func=lambda p: p.name, key="sample")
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

if st.button("Generate study pack", type="primary", key="generate"):
    try:
        label = "The pasted text" if source_kind == "Paste text" else (source_name or "The notes")
        notes, warning = prepare_notes(notes_text, label)
    except ConfigError as err:
        st.error(f"{err} Choose a sample, upload a file, or paste your notes first.")
        st.stop()
    if warning:
        st.warning(f"Warning: {warning}")
    for key in ("result", "pack_markdown", "pack_path", "trace_edit"):
        st.session_state.pop(key, None)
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
    st.divider()
    st.header("Summary")
    st.write(result.summary.summary)
    st.subheader("Key points")
    st.markdown("\n".join(f"- {point}" for point in result.summary.key_points))

    st.header("Review the quiz")
    st.markdown(
        f"The Fact-Checker verified **{len(result.verified)} of {len(result.questions)}** questions. "
        "Untick any question you do not want in the study pack."
    )
    run_id = st.session_state.get("run_id", 0)
    for number, q in enumerate(result.verified, start=1):
        with st.container(border=True):
            st.checkbox(f"**{number}. {q.question}**", value=True, key=f"keep_{run_id}_{number}")
            show_question(q)

    if result.rejected:
        with st.expander(f"Rejected by the Fact-Checker ({len(result.rejected)})"):
            for q, verdict in result.rejected:
                st.markdown(f"**{q.question}**  \nMarked answer: {q.answer}) {q.correct_option}")
                st.caption(f"Reason: {verdict.reason}")

    approved = [q for n, q in enumerate(result.verified, start=1) if st.session_state.get(f"keep_{run_id}_{n}", True)]
    st.write(f"**{len(approved)}** question(s) selected.")
    if st.button("Create study pack", type="primary", key="create", disabled=not approved):
        factory: AgentFactory = st.session_state["factory"]
        name = st.session_state["source_name"]
        done = run_stage(
            "Editor: writing the study pack", factory, lambda: edit_and_save(factory, result, approved, name), "trace_edit"
        )
        if done is not None and done.saved_path:
            st.session_state["pack_path"] = done.saved_path
            st.session_state["pack_markdown"] = Path(done.saved_path).read_text(encoding="utf-8")
            st.rerun()
    else:
        show_saved_trace("Agent trace: Editor", "trace_edit")


# --- Page: output ------------------------------------------------------------------------------

if st.session_state.get("pack_markdown"):
    path = Path(st.session_state["pack_path"])
    st.divider()
    st.success(f"Study pack saved to `output/{path.name}`")
    st.download_button(
        "Download study pack (.md)", st.session_state["pack_markdown"], file_name=path.name,
        mime="text/markdown", key="download",
    )
    with st.container(border=True):
        st.markdown(st.session_state["pack_markdown"])
