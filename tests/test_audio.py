"""Offline tests for audio input: file checks, the transcribe_audio tool, the Transcriber checks and the
transcript file. No API calls: transcription is replaced by a stub.

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio  # noqa: E402
import workflow  # noqa: E402
from agents import AgentFactory, AgentRunError, transcript_problems  # noqa: E402
from config import ConfigError, Settings, set_trace  # noqa: E402
from schemas import CleanTranscript, parse_model  # noqa: E402
from tools import save_transcript  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = Settings(api_key="x", base_url="http://localhost", model="m", fallback_model=None, api_style="responses")
RAW = ("Um, retrieval augmented generation, uh, retrieves passages from the notes before the the model answers. "
       "The retriever ranks the passages by similarity.")
CLEAN = ("Retrieval augmented generation retrieves passages from the notes before the model answers. "
         "The retriever ranks the passages by similarity.")


class AudioFileChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_sample_recording_is_accepted(self) -> None:
        seconds = audio.check_audio_file(ROOT / "samples" / "rag_audio.m4a")
        self.assertIsNotNone(seconds)
        self.assertLess(seconds, 6 * 60)

    def test_wrong_type_missing_empty_and_too_big_files_are_refused(self) -> None:
        text = self.tmp / "notes.txt"
        text.write_text("hello")
        with self.assertRaisesRegex(ConfigError, "unsupported audio type"):
            audio.check_audio_file(text)
        with self.assertRaisesRegex(ConfigError, "not found"):
            audio.check_audio_file(self.tmp / "missing.mp3")
        empty = self.tmp / "empty.wav"
        empty.touch()
        with self.assertRaisesRegex(ConfigError, "empty"):
            audio.check_audio_file(empty)
        big = self.tmp / "big.mp3"
        with big.open("wb") as f:
            f.truncate((audio.MAX_AUDIO_MB + 1) * 1_000_000)
        with self.assertRaisesRegex(ConfigError, "limit"):
            audio.check_audio_file(big)

    def test_too_long_recordings_are_refused(self) -> None:
        clip = self.tmp / "long.wav"
        clip.write_bytes(b"RIFF")
        with mock.patch.object(audio, "audio_duration", return_value=audio.MAX_AUDIO_MINUTES * 60 + 5):
            with self.assertRaisesRegex(ConfigError, "minutes long"):
                audio.check_audio_file(clip)


class TranscribeToolTests(unittest.TestCase):
    def setUp(self) -> None:
        set_trace(lambda *a: None)
        self.addCleanup(set_trace, None)

    def call_tool(self, tool: Any, name: str) -> str:
        return asyncio.run(tool.func(name))

    def test_tool_records_the_raw_transcript_and_method(self) -> None:
        record: dict[str, Any] = {}
        tool = audio.make_transcribe_audio_tool(Path("/x/lecture.m4a"), SETTINGS, record)
        with mock.patch.object(audio, "transcribe", return_value=(RAW, "API Whisper")):
            self.assertEqual(self.call_tool(tool, "lecture.m4a"), RAW)
        self.assertEqual(record["raw"], RAW)
        self.assertEqual(record["method"], "API Whisper")

    def test_tool_only_transcribes_the_given_recording(self) -> None:
        record: dict[str, Any] = {}
        tool = audio.make_transcribe_audio_tool(Path("/x/lecture.m4a"), SETTINGS, record)
        with mock.patch.object(audio, "transcribe") as transcribe:
            reply = self.call_tool(tool, "/etc/passwd")
        transcribe.assert_not_called()
        self.assertTrue(reply.startswith("ERROR"))
        self.assertNotIn("raw", record)

    def test_api_failure_falls_back_to_local_whisper(self) -> None:
        import openai

        async def failing_api(*args: Any) -> str:
            raise openai.OpenAIError("connection error")

        with mock.patch.object(audio, "transcribe_with_api", failing_api), \
             mock.patch.object(audio, "transcribe_locally", return_value="local text"):
            text, method = asyncio.run(audio.transcribe(Path("a.wav"), SETTINGS))
        self.assertEqual((text, method), ("local text", "local faster-whisper"))

    def test_both_methods_failing_gives_a_clear_error(self) -> None:
        async def empty_api(*args: Any) -> str:
            return ""

        with mock.patch.object(audio, "transcribe_with_api", empty_api), \
             mock.patch.object(audio, "transcribe_locally", side_effect=RuntimeError("faster-whisper missing")):
            with self.assertRaisesRegex(RuntimeError, "API: .*empty.*Local: faster-whisper missing"):
                asyncio.run(audio.transcribe(Path("a.wav"), SETTINGS))


class TranscriptChecks(unittest.TestCase):
    def test_cleaning_fillers_is_accepted(self) -> None:
        self.assertEqual(transcript_problems(RAW, CLEAN), [])

    def test_summarising_is_refused(self) -> None:
        self.assertTrue(any("summarise" in p for p in transcript_problems(RAW * 3, "RAG retrieves passages.")))

    def test_added_information_is_refused(self) -> None:
        added = CLEAN + " It was invented in 2020 by researchers at a large company to reduce hallucination."
        self.assertTrue(any("not in the raw transcript" in p for p in transcript_problems(RAW, added)))

    def test_clean_transcript_schema(self) -> None:
        reply = json.dumps({"looks_like_study_content": True, "reason": "a lecture on RAG",
                            "paragraphs": ["First part.", " ", "Second part."]})
        result = parse_model(reply, CleanTranscript)
        self.assertEqual(result.text, "First part.\n\nSecond part.")


class TranscriberStageTests(unittest.TestCase):
    """transcribe_recording with a fake agent that 'calls' the tool by filling the record."""

    def setUp(self) -> None:
        set_trace(lambda *a: None)
        self.addCleanup(set_trace, None)

    def run_stage(self, reply: dict[str, Any], raw: str | None = RAW, error: str | None = None) -> Any:
        factory = AgentFactory(SETTINGS)

        async def fake_run(spec: Any, prompt: str, schema: Any, tools: Any, check: Any, **kw: Any) -> Any:
            record = tools[0]._totta_record
            if raw is not None:
                record.update(raw=raw, method="API Whisper")
            if error is not None:
                record["error"] = error
            result = schema.model_validate(reply)
            check(result)
            return result

        real_make = audio.make_transcribe_audio_tool

        def make_tool(path: Path, settings: Settings, record: dict[str, Any]) -> Any:
            tool = real_make(path, settings, record)
            tool._totta_record = record
            return tool

        with mock.patch.object(factory, "run_json_with_tools", fake_run), \
             mock.patch.object(workflow, "make_transcribe_audio_tool", make_tool):
            return asyncio.run(workflow.transcribe_recording(factory, Path("lecture.m4a")))

    def test_study_content_becomes_the_notes(self) -> None:
        t = self.run_stage({"looks_like_study_content": True, "reason": "lecture", "paragraphs": [CLEAN]})
        self.assertEqual((t.raw, t.clean, t.method), (RAW, CLEAN, "API Whisper"))

    def test_non_study_content_stops_the_run(self) -> None:
        with self.assertRaisesRegex(AgentRunError, "does not look like study content: music only"):
            self.run_stage({"looks_like_study_content": False, "reason": "music only", "paragraphs": []})

    def test_transcription_failure_is_reported(self) -> None:
        with self.assertRaisesRegex(AgentRunError, "Could not transcribe lecture.m4a: no network"):
            self.run_stage({"looks_like_study_content": True, "reason": "x x", "paragraphs": ["x"]},
                           raw=None, error="no network")


class TranscriptFileTests(unittest.TestCase):
    def test_transcript_is_saved_next_to_the_study_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp).resolve() / "rag_audio_study_pack.md"
            pack.write_text("# pack")
            path = Path(save_transcript(str(pack), RAW))
            self.assertEqual(path, pack.with_name("rag_audio_transcript.txt"))
            self.assertEqual(path.read_text(encoding="utf-8").strip(), RAW)


class CliTests(unittest.TestCase):
    def test_notes_and_audio_are_mutually_exclusive(self) -> None:
        result = subprocess.run(
            [sys.executable, "main.py", "--notes", "a.txt", "--audio", "b.m4a"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not allowed with", result.stderr)


if __name__ == "__main__":
    unittest.main()
