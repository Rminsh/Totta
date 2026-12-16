"""Drive the web UI headlessly (Streamlit AppTest) through a full run. Needs API access (VPN).

Usage: python scripts/check_web_ui.py [sample ...]     (default: rag.txt injection_test.txt)
A sample with an audio extension (e.g. rag_audio.m4a) is run through the "Audio" input; the check
then also requires the transcript to be shown and saved next to the study pack.

For each sample: choose it, click "Generate study pack", untick the last verified question
(human review), click "Create study pack", then check that the pack was saved and shown,
that it has one question fewer than were verified, and that no error or exception appeared.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def check(sample: str) -> bool:
    started = time.perf_counter()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=900)
    at.run()
    is_audio = Path(sample).suffix.lower() in {".mp3", ".m4a", ".wav", ".ogg", ".webm"}
    if is_audio:
        at.segmented_control(key="source_kind").set_value("Audio").run()
        at.radio(key="audio_kind").set_value("Sample recording").run()
        at.selectbox(key="sample_audio").set_value(ROOT / "samples" / sample).run()
    else:
        at.segmented_control(key="source_kind").set_value("Sample notes").run()
        at.selectbox(key="sample").set_value(ROOT / "samples" / sample).run()
    at.button(key="generate").click().run()
    problems = [e.value for e in at.error] + [str(e.value) for e in at.exception]

    keep = [c for c in at.checkbox if c.key and c.key.startswith("keep_")]
    if not problems and not keep:
        problems.append("no verified questions shown for review")
    if not problems and is_audio and not any(e.label.startswith("Transcript (") for e in at.expander):
        problems.append("the transcript expander is missing")
    if not problems:
        keep[-1].uncheck().run()  # human review: remove the last question
        at.button(key="create").click().run()
        problems += [e.value for e in at.error] + [str(e.value) for e in at.exception]

    pack = at.session_state["pack_markdown"] if "pack_markdown" in at.session_state else ""
    if not problems:
        shown = any("## Answer key" in m.value for m in at.markdown)
        n_questions = len(re.findall(r"(?m)^### ", pack.partition("## Answer key")[0]))
        if not pack or not shown:
            problems.append("study pack was not saved or not rendered")
        elif n_questions != len(keep) - 1:
            problems.append(f"pack has {n_questions} questions, expected {len(keep) - 1} after review")
        transcript = at.session_state["transcript_path"] if "transcript_path" in at.session_state else None
        if is_audio and not (transcript and Path(transcript).is_file()):
            problems.append("the raw transcript was not saved next to the study pack")

    status = "PASS" if not problems else "FAIL"
    print(f"{status} {sample}: {len(keep)} verified, pack saved to {'output/' + at.session_state['pack_name'] if pack else '-'} "
          f"({time.perf_counter() - started:.0f}s)")
    for problem in problems:
        print(f"   - {problem}")
    return not problems


if __name__ == "__main__":
    samples = sys.argv[1:] or ["rag.txt", "injection_test.txt"]
    results = [check(s) for s in samples]
    sys.exit(0 if all(results) else 1)
