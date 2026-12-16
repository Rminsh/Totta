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
import re
import sys
import tempfile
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
from audio import AUDIO_EXTENSIONS, check_audio_file
from schemas import LETTERS, QuizItem, Summary, Verdict
from workflow import StudyPackResult, edit_and_save, generate_and_check, prepare_notes, transcribe_and_check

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


class ProgressView:
    """Live progress for one workflow stage: a progress bar, a step timeline and a collapsed agent log.

    It reads the same trace events the CLI prints, so the workflow needs no UI code. Model output never
    goes into the timeline (only counts and verdicts); the raw log is shown as plain code.
    """

    def __init__(self, live: bool = True) -> None:
        self.bar = st.progress(0.02, text="Starting the agents...") if live else None
        self.timeline = st.container()  # only step statuses go in here, so they share one connector line
        self.log = st.expander("Agent log", icon=":material/terminal:").empty()
        self.lines: list[str] = []
        self.steps: dict[str, Any] = {}
        self.open_step: str | None = None
        self.writers_done: set[str] = set()
        self.questions = 0
        self.searches = 0
        self.value = 0.0
        self.fed = 0

    def _progress(self, value: float, text: str) -> None:
        self.value = max(self.value, min(value, 1.0))
        if self.bar is not None:
            self.bar.progress(self.value, text=text)

    def _start(self, key: str, label: str) -> None:
        if key not in self.steps:
            self.steps[key] = self.timeline.status(label, type="step", state="running")
        self.open_step = key

    def _complete(self, key: str, label: str) -> None:
        if key in self.steps:
            self.steps[key].update(label=label, state="complete")
        if self.open_step == key:
            self.open_step = None

    def _note(self, text: str) -> None:
        if self.open_step:
            self.steps[self.open_step].markdown(text)

    def feed(self, seconds: float, role: str, message: str) -> None:
        self.lines.append(f"{seconds:6.1f}s  {role:<12} | {message}")
        verdict = re.match(r"Q(\d+): (VERIFIED|REJECTED)", message)
        if role == "Workflow" and message.startswith("Sequential stage: Transcriber"):
            self._start("transcribe", "Transcriber is transcribing the recording")
            self._progress(0.03, "Transcribing the recording...")
        elif role == "Transcriber" and message.startswith("transcribe_audio(") and "-> error" not in message:
            if "same transcript" not in message:
                self._note(f":material/hearing: Transcribed via {message.split('-> ')[-1]}")
            self._progress(0.06, "Transcriber is cleaning the transcript...")
        elif role == "Transcriber" and message.startswith("API transcription failed"):
            self._note(":orange[:material/swap_horiz:] The API could not transcribe it, trying local Whisper")
        elif role == "Transcriber" and message.startswith("clean transcript"):
            words = message.split(": ")[1].split(" words")[0]
            self._complete("transcribe", f"Transcript ready: {words} words")
        elif role == "Workflow" and message.startswith("Concurrent stage"):
            self._start("write", "Summarizer and Quiz Maker are writing, in parallel")
            self._progress(0.05, "Writing the summary and the quiz...")
        elif role in ("Summarizer", "Quiz Maker") and message.startswith("finished"):
            self.writers_done.add(role)
            self._note(f":material/check: {role} {message}")
            self._progress(0.05 + 0.2 * len(self.writers_done), "Writing the summary and the quiz...")
        elif role == "Workflow" and message.startswith("Sequential stage: Fact-Checker"):
            found = re.search(r"(\d+) questions", message)
            self.questions = int(found.group(1)) if found else 0
            self._complete("write", "Summary and quiz written")
            self._start("check", f"Fact-Checker is looking up {self.questions} questions in your notes")
            self._progress(0.45, "Fact-Checker is searching your notes...")
        elif role == "Fact-Checker" and message.startswith("search_notes("):
            self.searches += 1
            total = max(self.questions, 1)
            done = min(self.searches, total)
            self._progress(0.45 + 0.5 * done / total, f"Fact-Checker is searching your notes ({done} of {total})")
        elif role == "Fact-Checker" and verdict:
            icon = ":green[:material/check_circle:]" if verdict[2] == "VERIFIED" else ":red[:material/cancel:]"
            self._note(f"{icon} Question {verdict[1]} {verdict[2].lower()}")
        elif role == "Fact-Checker" and re.match(r"\d+ verified, \d+ rejected", message):
            self._complete("check", f"Fact-Checker: {message.split(' (')[0]}")
            self._progress(1.0, "Checked. Review the results below.")
        elif role == "Workflow" and message.startswith("Sequential stage: Editor"):
            self._start("edit", "Editor is writing the study pack")
            self._progress(0.1, "Editor is writing the study pack...")
        elif role == "Editor" and message.startswith("save_study_pack("):
            if "-> rejected" in message:
                self._note(":orange[:material/replay:] The save check found a mismatch, so the Editor tries again")
                self._progress(0.5, "Editor is correcting the study pack...")
            elif "-> error" in message:
                self._note(":red[:material/error:] Saving failed")
            else:
                self._note(":material/save: Saved to `output/`")
                self._progress(0.9, "Study pack saved")
                self._complete("edit", "Study pack written and saved")
        elif "retrying once" in message or "asking again" in message:
            self._note(f":orange[:material/replay:] {role} gave unusable output and was asked again")
        elif role == "Totta" and "switching" in message:
            self._note(":orange[:material/swap_horiz:] Model unavailable, switched to the fallback model")

    def sync(self, events: list[tuple[float, str, str]]) -> None:
        """Feed events that arrived since the last call, then redraw the log once."""
        new = events[self.fed:]
        self.fed += len(new)
        for event in new:
            self.feed(*event)
        if new:
            self.log.code("\n".join(self.lines), language=None, wrap_lines=True)

    def finish(self, seconds: float, error: bool = False) -> None:
        if self.open_step:
            self.steps[self.open_step].update(state="error" if error else "complete")
        if self.bar is not None:
            self.bar.progress(self.value if error else 1.0, text=f"Stopped after {seconds:.0f} s" if error else f"Done in {seconds:.0f} s")
        self.log.code("\n".join(self.lines) or "(no trace)", language=None, wrap_lines=True)


def run_stage(
    factory: AgentFactory, make_coro: Callable[[], Coroutine[Any, Any, Any]], trace_key: str
) -> Any | None:
    """Run one async workflow stage while a ProgressView shows the agents' progress live.

    The trace listener only collects events (tools may run in another thread); a small task on the
    event loop feeds them to the view. Expected failures become a clear message, never a stack trace.
    """
    events: list[tuple[float, str, str]] = []
    started = time.perf_counter()

    def listener(role: str, message: str) -> None:
        events.append((time.perf_counter() - started, role, message))

    view = ProgressView()

    async def refresh_until_done(task: asyncio.Task[Any]) -> None:
        while not task.done():
            view.sync(events)
            await asyncio.sleep(0.3)

    async def main() -> Any:
        task = asyncio.create_task(make_coro())
        try:
            await refresh_until_done(task)
            return await task
        finally:
            await factory.aclose()  # close HTTP connections before asyncio.run() closes the loop

    error: str | None = None
    result: Any = None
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

    seconds = time.perf_counter() - started
    view.sync(events)
    view.finish(seconds, error=bool(error))
    st.session_state[trace_key] = {"events": list(events), "seconds": seconds, "error": bool(error)}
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


def replay_stage(events: list[list[Any]], trace_key: str) -> None:
    """Show a recorded trace in a ProgressView, faster than real time (REPLAY_SPEED, default 8x)."""
    view = ProgressView()
    shown: list[tuple[float, str, str]] = []
    previous = 0.0
    for seconds, role, message in events:
        time.sleep(min(seconds - previous, 4.0) / REPLAY_SPEED)
        previous = seconds
        shown.append((seconds, role, message))
        view.sync(shown)
    took = events[-1][0] if events else 0.0
    view.finish(took)
    st.session_state[trace_key] = {"events": shown, "seconds": took, "error": False, "replay": True}


def show_saved_run(title: str, key: str) -> None:
    """After the rerun, fold the finished stage into one line that still opens the steps and the log."""
    run = st.session_state.get(key)
    if not run:
        return
    label = f"{title} in {run['seconds']:.0f} s" + (" (recorded run)" if run.get("replay") else "")
    with st.status(label, type="compact", state="error" if run["error"] else "complete"):
        view = ProgressView(live=False)
        view.sync([tuple(event) for event in run["events"]])
        view.finish(run["seconds"], error=run["error"])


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

    step(
        1, "Choose your notes",
        "A sample, your own .txt or .md file, pasted text, or a recording of a lecture. Only the study pack "
        "(and, for a recording, its transcript) is saved.",
    )
    source_kind = st.segmented_control(
        "Notes", ["Sample notes", "Upload a file", "Paste text", "Audio"], default="Sample notes", required=True,
        key="source_kind", label_visibility="collapsed",
    )
    notes_text, source_name = "", ""
    st.session_state["audio"] = None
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
    elif source_kind == "Paste text":
        notes_text = st.text_area("Paste your lecture notes", height=220, key="pasted")
        source_name = "pasted_notes.txt"
    else:
        source_name = audio_input()
    return source_kind, notes_text, source_name, model


def audio_input() -> str:
    """The audio choices. Stores (file name, bytes or sample path) in session_state["audio"]; returns the name."""
    how = st.radio(
        "Recording", ["Sample recording", "Upload a recording", "Record now"], horizontal=True,
        key="audio_kind", label_visibility="collapsed",
    )
    if how == "Sample recording":
        recordings = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)
        if not recordings:
            st.info("No sample recording in samples/.")
            return ""
        chosen = st.selectbox("Sample recording", recordings, format_func=lambda p: p.name, key="sample_audio")
        if chosen:
            st.audio(str(chosen))
            st.caption("Synthetic speech (macOS text-to-speech reading samples/rag.txt), not a real person.")
            st.session_state["audio"] = (chosen.name, chosen)
            return chosen.name
        return ""
    if how == "Upload a recording":
        upload = st.file_uploader(
            f"Lecture recording ({', '.join(AUDIO_EXTENSIONS)}; up to 25 MB, about 20 minutes)",
            type=[e.lstrip(".") for e in AUDIO_EXTENSIONS], key="upload_audio",
        )
    else:
        upload = st.audio_input("Record a short explanation of a topic", key="record_audio")
    st.caption("The recording is transcribed, then deleted; only its transcript is saved, next to the study pack.")
    if upload is None:
        return ""
    name = upload.name if how == "Upload a recording" else f"recording_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    st.session_state["audio"] = (name, upload.getvalue())
    return name


async def check_recording(factory: AgentFactory, name: str, audio: Path | bytes) -> StudyPackResult:
    """Transcribe and check a recording. Uploaded bytes go to a temporary folder that is deleted afterwards."""
    if isinstance(audio, Path):
        check_audio_file(audio)
        return await transcribe_and_check(factory, audio)
    with tempfile.TemporaryDirectory(prefix="totta-upload-") as tmp:
        path = Path(tmp) / Path(name).name
        path.write_bytes(audio)
        check_audio_file(path)
        return await transcribe_and_check(factory, path)


if not REPLAY:
    source_kind, notes_text, source_name, model = live_input(settings)

step(
    2, "Generate and check",
    "The Summarizer and Quiz Maker work in parallel, then the Fact-Checker searches your notes for every "
    "question. This usually takes one to two minutes; a recording is transcribed first, which adds about a minute.",
    done=st.session_state.get("result") is not None,
)
if st.button("Generate study pack", type="primary", icon=":material/auto_awesome:", key="generate"):
    for key in ("result", "pack_markdown", "pack_name", "pack_saved", "trace_edit", "transcript_path"):
        st.session_state.pop(key, None)
    if REPLAY:
        replay_stage(demo["trace_generate"], "trace_generate")
        st.session_state.update(
            result=demo_result(demo), source_name=demo["source_name"], run_id=st.session_state.get("run_id", 0) + 1
        )
        st.rerun()
    factory = AgentFactory(load_settings(model=model))
    if source_kind == "Audio":
        audio = st.session_state.get("audio")
        if not audio:
            st.error("Choose the sample recording, upload a recording, or record one first.")
            st.stop()
        audio_name, audio_data = audio  # narrowed above; the lambda needs non-optional names
        result = run_stage(factory, lambda: check_recording(factory, audio_name, audio_data), "trace_generate")
    else:
        try:
            label = "The pasted text" if source_kind == "Paste text" else (source_name or "The notes")
            notes, warning = prepare_notes(notes_text, label)
        except ConfigError as err:
            st.error(f"{err} Choose a sample, upload a file, or paste your notes first.")
            st.stop()
        if warning:
            st.warning(f"Warning: {warning}")
        result = run_stage(factory, lambda: generate_and_check(factory, notes), "trace_generate")
    if result is not None:
        st.session_state.update(
            result=result, factory=factory, source_name=source_name, run_id=st.session_state.get("run_id", 0) + 1
        )
        st.rerun()
else:
    show_saved_run("Generated and checked", "trace_generate")


# --- Page: results and human review ------------------------------------------------------------

result: StudyPackResult | None = st.session_state.get("result")
if result is not None and result.summary is not None:
    step(3, "Review", "Read the summary, then untick any question you do not want in your study pack.",
         done=bool(st.session_state.get("pack_markdown")))
    if result.transcript is not None:
        with st.expander(f"Transcript ({len(result.transcript.clean.split())} words, via {result.transcript.method})",
                         icon=":material/description:"):
            st.caption("Cleaned by the Transcriber; this is what the agents used as your notes. The raw "
                       "transcript is saved next to the study pack.")
            st.text(result.transcript.clean)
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
            replay_stage(demo["trace_edit"], "trace_edit")
            st.session_state.update(pack_markdown=demo["pack_markdown"], pack_name=demo["pack_name"], pack_saved=False)
            st.rerun()
        factory: AgentFactory = st.session_state["factory"]
        name = st.session_state["source_name"]
        checked: StudyPackResult = result  # narrowed above; the lambda needs a non-optional name
        done = run_stage(factory, lambda: edit_and_save(factory, checked, approved, name), "trace_edit")
        if done is not None and done.saved_path:
            st.session_state.update(
                pack_markdown=Path(done.saved_path).read_text(encoding="utf-8"),
                pack_name=Path(done.saved_path).name,
                pack_saved=True,
                transcript_path=done.transcript_path,
            )
            st.rerun()
    else:
        show_saved_run("Study pack written", "trace_edit")


# --- Page: output ------------------------------------------------------------------------------

if st.session_state.get("pack_markdown"):
    name = st.session_state["pack_name"]
    step(4, "Your study pack", done=True)
    if st.session_state.get("pack_saved"):
        transcript_note = ""
        if st.session_state.get("transcript_path"):
            transcript_note = f", raw transcript to `output/{Path(st.session_state['transcript_path']).name}`"
        st.success(f"Study pack saved to `output/{name}`{transcript_note}")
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
