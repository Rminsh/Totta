"""Record a real run on samples/rag.txt to docs/demo_run.json for the web UI's replay mode.

Usage: python scripts/record_demo.py [--notes samples/rag.txt]
Then:  streamlit run app.py -- --replay     (shows the recording without calling the API)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents import AgentFactory  # noqa: E402
from config import add_trace_listener, load_settings, remove_trace_listener  # noqa: E402
from workflow import edit_and_save, generate_and_check  # noqa: E402

OUT = ROOT / "docs" / "demo_run.json"


async def record(notes_path: Path) -> dict:
    factory = AgentFactory(load_settings())
    notes = notes_path.read_text(encoding="utf-8")
    events: list[tuple[float, str, str]] = []
    started = time.perf_counter()

    def listener(role: str, message: str) -> None:
        events.append((round(time.perf_counter() - started, 1), role, message))

    add_trace_listener(listener)
    try:
        result = await generate_and_check(factory, notes)
        generate_events = list(events)
        events.clear()
        started = time.perf_counter()
        await edit_and_save(factory, result, list(result.verified), notes_path.name)
        edit_events = list(events)
    finally:
        remove_trace_listener(listener)
        await factory.aclose()

    assert result.summary is not None and result.saved_path is not None
    index = {id(q): i for i, q in enumerate(result.questions)}
    return {
        "recorded": f"{datetime.now():%Y-%m-%d %H:%M}",
        "model": factory.settings.model_label(factory.model),
        "source_name": notes_path.name,
        "notes": notes,
        "summary": result.summary.model_dump(),
        "questions": [q.model_dump() for q in result.questions],
        "verified": [index[id(q)] for q in result.verified],
        "rejected": [{"index": index[id(q)], "verdict": v.model_dump()} for q, v in result.rejected],
        "trace_generate": generate_events,
        "trace_edit": edit_events,
        "pack_name": Path(result.saved_path).name,
        "pack_markdown": Path(result.saved_path).read_text(encoding="utf-8"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notes", default=str(ROOT / "samples" / "rag.txt"))
    args = parser.parse_args()
    logging.getLogger("agent_framework").setLevel(logging.ERROR)
    data = asyncio.run(record(Path(args.notes)))
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Recorded {len(data['questions'])} questions ({len(data['verified'])} verified) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
