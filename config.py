"""Configuration: settings from .env, default models, and shared constants."""

from __future__ import annotations

import os
import time
from contextvars import ContextVar
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_BASE_URL = "https://api.lehmus-ai.oulu.fi/v1"

# Lehmus AI model ids. GPT OSS 120B was removed from Lehmus on 11 Dec 2026; it stays listed
# so it can be selected again (--model or TOTTA_MODEL) if it ever returns.
KNOWN_MODELS: dict[str, str] = {
    "Qwen3.8-27B": "Qwen3.8 27B",
    "jwwqblcgkizlhxjjbkcp": "Gemma4 31B",
    "Qwen3.8-Flash-Next-NVFP4": "Qwen3.8 Flash Next",
    "ctraxdkjuwfrlivzrhgt": "Qwen3.6 35B A3B",
    "azsydsttjnlbfjbgqnwd": "GPT OSS 120B (removed from Lehmus Dec 2026)",
}
DEFAULT_MODEL = "Qwen3.8-27B"
DEFAULT_FALLBACK_MODEL = "jwwqblcgkizlhxjjbkcp"  # Gemma4 31B

API_STYLES = ("responses", "chat")

# Study pack shape and limits
QUIZ_SIZE = 10
MIN_KEY_POINTS = 5
MAX_KEY_POINTS = 8
MAX_NOTES_WORDS = 6000

# Sampling temperatures
TEMPERATURE_CHECKER = 0.2
TEMPERATURE_DEFAULT = 0.5

VPN_HINT = "Cannot reach the API. If you use Lehmus AI, connect to the University VPN."
# One HTTP request to the model. Without a limit, a stuck server would make a run wait for up to
# 30 minutes (the OpenAI library's default is 10 minutes, retried twice).
REQUEST_TIMEOUT_SECONDS = 240



class ConfigError(Exception):
    """Raised for missing or invalid configuration (shown to the user without a stack trace)."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)  # never shown in repr or logs
    base_url: str
    model: str
    fallback_model: str | None
    api_style: str

    def model_label(self, model_id: str | None = None) -> str:
        model_id = model_id or self.model
        name = KNOWN_MODELS.get(model_id)
        return f"{name} ({model_id})" if name else model_id


def load_settings(model: str | None = None, api_style: str | None = None) -> Settings:
    """Read settings from the environment / .env. CLI arguments override .env values."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("TOTTA_API_KEY", "").strip()
    if not api_key:
        raise ConfigError("TOTTA_API_KEY is not set. Copy .env.example to .env and add your API key.")

    style = (api_style or os.getenv("TOTTA_API_STYLE") or "responses").strip().lower()
    if style not in API_STYLES:
        raise ConfigError(f"TOTTA_API_STYLE must be one of {API_STYLES}, got {style!r}.")

    main_model = (model or os.getenv("TOTTA_MODEL") or DEFAULT_MODEL).strip()
    fallback = (os.getenv("TOTTA_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL).strip()
    return Settings(
        api_key=api_key,
        base_url=(os.getenv("TOTTA_BASE_URL") or DEFAULT_BASE_URL).strip(),
        model=main_model,
        fallback_model=fallback if fallback and fallback != main_model else None,
        api_style=style,
    )


_START = time.perf_counter()
_TRACE_ENABLED = True
# Listeners live in a context variable, so concurrent runs (e.g. two web UI sessions) only see their own
# trace. asyncio tasks and asyncio.to_thread (used for tool calls) copy the context of the caller.
_TRACE_LISTENERS: ContextVar[tuple[Callable[[str, str], None], ...]] = ContextVar("totta_trace_listeners", default=())


def set_trace(enabled: bool) -> None:
    """Turn the run trace on or off (the evaluation runs several pipelines at once)."""
    global _TRACE_ENABLED
    _TRACE_ENABLED = enabled


def add_trace_listener(listener: Callable[[str, str], None]) -> None:
    """Also send trace lines (role, message) from this context to `listener`, e.g. for the web UI.

    Add it before starting the run (e.g. before asyncio.run), so the run's tasks inherit it.
    """
    _TRACE_LISTENERS.set((*_TRACE_LISTENERS.get(), listener))


def remove_trace_listener(listener: Callable[[str, str], None]) -> None:
    _TRACE_LISTENERS.set(tuple(item for item in _TRACE_LISTENERS.get() if item is not listener))


def trace(role: str, message: str) -> None:
    """Print one line of the run trace, e.g. '[  3.2s] Fact-Checker | search_notes(...)'."""
    for listener in _TRACE_LISTENERS.get():
        listener(role, message)
    if not _TRACE_ENABLED:
        return
    print(f"[{time.perf_counter() - _START:6.1f}s] {role:<12} | {message}", flush=True)
