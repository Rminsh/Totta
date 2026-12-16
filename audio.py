"""Audio input: check a recording, transcribe it, and the `transcribe_audio` tool for the Transcriber agent.

Transcription fallback chain:
  1. the API's Whisper endpoint (POST {TOTTA_BASE_URL}/audio/transcriptions, model TOTTA_WHISPER_MODEL).
     Lehmus accepts WAV, MP3 and FLAC only (M4A, OGG and WebM give HTTP 415), so other formats are first
     converted to a small mono MP3 with ffmpeg, in a temporary folder that is deleted afterwards.
  2. local faster-whisper (optional: `pip install faster-whisper`; model size TOTTA_WHISPER_LOCAL_MODEL)
The recording is only read; nothing is stored except the transcript that is saved with the study pack.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated, Any

import openai
from agent_framework import FunctionTool, tool
from pydantic import Field

from config import REQUEST_TIMEOUT_SECONDS, ConfigError, Settings, trace

AUDIO_EXTENSIONS = (".mp3", ".m4a", ".wav", ".ogg", ".webm")
MAX_AUDIO_MB = 25  # the usual limit of Whisper APIs
MAX_AUDIO_MINUTES = 20
DEFAULT_WHISPER_MODEL = "whisper-large-v3"
DEFAULT_LOCAL_WHISPER_MODEL = "small"
API_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac")  # what the Lehmus Whisper endpoint accepts


def check_audio_file(path: Path) -> float | None:
    """Check type, size and length of a recording. Returns its length in seconds (None if unknown).

    Raises ConfigError with a clear message if the file cannot be used.
    """
    if not path.is_file():
        raise ConfigError(f"Audio file not found: {path}")
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ConfigError(f"{path.name}: unsupported audio type. Use one of: {', '.join(AUDIO_EXTENSIONS)}.")
    size_mb = path.stat().st_size / 1_000_000
    if size_mb > MAX_AUDIO_MB:
        raise ConfigError(f"{path.name} is {size_mb:.0f} MB; the limit is {MAX_AUDIO_MB} MB.")
    if path.stat().st_size == 0:
        raise ConfigError(f"{path.name} is empty.")
    seconds = audio_duration(path)
    if seconds is not None and seconds > MAX_AUDIO_MINUTES * 60:
        raise ConfigError(f"{path.name} is {seconds / 60:.0f} minutes long; the limit is about {MAX_AUDIO_MINUTES} minutes.")
    return seconds


def audio_duration(path: Path) -> float | None:
    """Length in seconds, read from the file header (mutagen), or with ffprobe if installed; else None."""
    try:
        import mutagen

        info = mutagen.File(path)
        if info is not None and getattr(info.info, "length", 0):
            return float(info.info.length)
    except Exception:  # noqa: BLE001 - unreadable header: try ffprobe
        pass
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, timeout=30, check=True,
            ).stdout.strip()
            return float(out) if out and out != "N/A" else None
        except (subprocess.SubprocessError, ValueError):
            return None
    return None


def convert_to_mp3(path: Path, folder: Path) -> Path:
    """Convert a recording to a mono 16 kHz MP3 (speech quality, small upload) with ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"the API does not accept {path.suffix} files and ffmpeg is not installed to convert it")
    target = folder / f"{path.stem}.mp3"
    try:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(target)],
            check=True, capture_output=True, timeout=300,
        )
    except subprocess.CalledProcessError as err:
        raise RuntimeError(f"ffmpeg could not read {path.name}: {err.stderr.decode(errors='replace')[-200:].strip()}") from err
    except subprocess.TimeoutExpired as err:
        raise RuntimeError(f"converting {path.name} took too long") from err
    return target


async def transcribe_with_api(path: Path, settings: Settings) -> str:
    model = os.getenv("TOTTA_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL
    client = openai.AsyncOpenAI(
        api_key=settings.api_key, base_url=settings.base_url, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1
    )
    try:
        with tempfile.TemporaryDirectory(prefix="totta-audio-") as tmp:
            if path.suffix.lower() not in API_AUDIO_EXTENSIONS:
                path = await asyncio.to_thread(convert_to_mp3, path, Path(tmp))
            with path.open("rb") as audio:
                result = await client.audio.transcriptions.create(model=model, file=audio)
    finally:
        await client.close()
    return (result.text or "").strip()


def transcribe_locally(path: Path) -> str:
    """Transcribe on this computer with faster-whisper (optional dependency)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore  # optional dependency
    except ImportError as err:
        raise RuntimeError("local transcription needs faster-whisper (pip install faster-whisper)") from err
    size = os.getenv("TOTTA_WHISPER_LOCAL_MODEL") or DEFAULT_LOCAL_WHISPER_MODEL
    model = WhisperModel(size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(path))
    return " ".join(segment.text.strip() for segment in segments).strip()


async def transcribe(path: Path, settings: Settings, role: str = "Transcriber") -> tuple[str, str]:
    """Transcribe `path`; returns (text, method). Tries the API's Whisper first, then local faster-whisper."""
    try:
        text = await transcribe_with_api(path, settings)
        if text:
            return text, "API Whisper"
        api_problem = "the API returned an empty transcript"
    except (openai.OpenAIError, RuntimeError) as err:
        api_problem = f"{type(err).__name__}: {str(err)[:120]}"
    trace(role, f"API transcription failed ({api_problem}); trying local faster-whisper")
    try:
        text = await asyncio.to_thread(transcribe_locally, path)
    except Exception as err:  # noqa: BLE001 - reported to the agent and the user
        raise RuntimeError(f"transcription failed. API: {api_problem}. Local: {err}") from err
    if not text:
        raise RuntimeError("the recording produced an empty transcript (is there speech in it?)")
    return text, "local faster-whisper"


def make_transcribe_audio_tool(audio_path: Path, settings: Settings, record: dict[str, Any]) -> FunctionTool:
    """Build the `transcribe_audio` tool for one recording.

    The tool can only transcribe the recording it was built for, whatever name the agent passes.
    `record` receives the raw transcript ("raw"), the method used ("method") or the error ("error").
    """

    async def transcribe_audio(
        path: Annotated[str, Field(description="File name of the recording, as given in the task.")],
    ) -> str:
        """Transcribe the lecture recording to text. Returns the raw transcript, or ERROR with the reason."""
        if Path(path).name != audio_path.name:
            trace("Transcriber", f'transcribe_audio("{path}") -> refused (not the given recording)')
            return f"ERROR: only the given recording '{audio_path.name}' can be transcribed."
        if record.get("raw"):  # already transcribed: do not upload the recording again
            trace("Transcriber", f'transcribe_audio("{audio_path.name}") -> same transcript as before (not re-uploaded)')
            return record["raw"]
        try:
            text, method = await transcribe(audio_path, settings)
        except RuntimeError as err:
            record["error"] = str(err)
            trace("Transcriber", f'transcribe_audio("{audio_path.name}") -> error: {err}')
            return f"ERROR: {err}"
        record.update(raw=text, method=method, error=None)
        trace("Transcriber", f'transcribe_audio("{audio_path.name}") -> {method}, {len(text.split())} words')
        return text

    return tool(transcribe_audio, name="transcribe_audio")
