"""Phase 0 API spike: check what the configured OpenAI-compatible endpoint supports.

Usage: python scripts/check_api.py [model ...]

Tests, per model:
  1. plain Responses call
  2. Responses call with a function tool (does it return a function_call?)
  3. plain Chat Completions call
  4. Chat Completions call with a function tool
  5. MAF Agent via OpenAIChatClient (Responses) with a tool
  6. MAF Agent via OpenAIChatCompletionClient with a tool
and once: the audio transcription endpoint (POST /audio/transcriptions, Whisper), with a few seconds of
synthetic speech made by the OS text-to-speech (macOS `say`). `--audio-only` runs just that check.
The API key is read from .env and never printed.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
API_KEY = os.getenv("TOTTA_API_KEY", "")
BASE_URL = os.getenv("TOTTA_BASE_URL") or "https://api.lehmus-ai.oulu.fi/v1"

DEFAULT_MODELS = [
    "Qwen3.8-27B",
    "jwwqblcgkizlhxjjbkcp",  # Gemma4 31B
    "ctraxdkjuwfrlivzrhgt",  # Qwen3.6-35B-A3B
    "Qwen3.8-Flash-Next-NVFP4",
    "azsydsttjnlbfjbgqnwd",  # GPT OSS 120B (removed 11 Dec 2026; kept to detect if it returns)
]

WEATHER_TOOL_RESP = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
WEATHER_TOOL_CHAT = {
    "type": "function",
    "function": {k: v for k, v in WEATHER_TOOL_RESP.items() if k != "type"},
}
TOOL_PROMPT = "What is the weather in Oulu? Use the get_weather tool."


def short(err: BaseException) -> str:
    text = f"{type(err).__name__}: {err}"
    return text.replace(API_KEY, "***") [:140] if API_KEY else text[:140]


async def timed(coro):
    t0 = time.perf_counter()
    try:
        result = await coro
        return f"OK ({time.perf_counter() - t0:.1f}s) {result}"
    except Exception as err:  # noqa: BLE001 - spike script reports every failure
        return f"FAIL {short(err)}"


async def responses_plain(client: AsyncOpenAI, model: str) -> str:
    r = await client.responses.create(model=model, input=[{"role": "user", "content": "Say only: pong"}])
    return repr((r.output_text or "")[:40])


async def responses_tool(client: AsyncOpenAI, model: str) -> str:
    r = await client.responses.create(
        model=model, input=[{"role": "user", "content": TOOL_PROMPT}], tools=[WEATHER_TOOL_RESP]
    )
    calls = [o for o in r.output if o.type == "function_call"]
    return f"function_call={calls[0].name}({calls[0].arguments})" if calls else "NO function_call"


async def chat_plain(client: AsyncOpenAI, model: str) -> str:
    r = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Say only: pong"}]
    )
    return repr((r.choices[0].message.content or "")[:40])


async def chat_tool(client: AsyncOpenAI, model: str) -> str:
    r = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": TOOL_PROMPT}], tools=[WEATHER_TOOL_CHAT]
    )
    calls = r.choices[0].message.tool_calls or []
    return f"tool_call={calls[0].function.name}({calls[0].function.arguments})" if calls else "NO tool_call"


def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is -12 C and snowing in {city}."


async def maf_agent(client_cls_name: str, model: str) -> str:
    from agent_framework import Agent
    from agent_framework.openai import OpenAIChatClient, OpenAIChatCompletionClient

    cls = {"responses": OpenAIChatClient, "chat": OpenAIChatCompletionClient}[client_cls_name]
    client = cls(model=model, api_key=API_KEY, base_url=BASE_URL)
    agent = Agent(client=client, instructions="You answer weather questions using tools.", tools=[get_weather])
    resp = await agent.run(TOOL_PROMPT)
    text = resp.text or ""
    return f"tool_used={'-12' in text} {text[:50]!r}"


TRANSCRIPTION_MODELS = ["whisper-large-v3"]
SPOKEN = "Retrieval augmented generation retrieves passages from the notes before the model answers."


def synthetic_speech(folder: Path) -> Path | None:
    """A short WAV of synthetic speech (macOS `say`); None where no text-to-speech is available."""
    if not shutil.which("say"):
        return None
    aiff, wav = folder / "speech.aiff", folder / "speech.wav"
    subprocess.run(["say", "-o", str(aiff), SPOKEN], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], check=True)
    return wav


async def check_transcription(client: AsyncOpenAI) -> None:
    print("=== Audio transcription (POST /audio/transcriptions)")
    try:
        listed = [m.id for m in (await client.models.list()).data]
        audio_models = [m for m in listed if any(k in m.lower() for k in ("whisper", "audio", "transcri", "speech"))]
        print(f"  models listed: {len(listed)}; audio-like: {audio_models or 'none'}")
    except Exception as err:  # noqa: BLE001
        audio_models = []
        print(f"  models list    FAIL {short(err)}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = synthetic_speech(Path(tmp))
        if wav is None:
            print("  skipped: no text-to-speech available to make a test clip")
            return
        for model in dict.fromkeys(TRANSCRIPTION_MODELS + audio_models):
            async def call(model: str = model) -> str:
                with wav.open("rb") as audio:
                    result = await client.audio.transcriptions.create(model=model, file=audio)
                return repr(result.text[:100])
            print(f"  {model:<22} {await timed(call())}")
    print(f"  expected text: {SPOKEN!r}")


async def check_model(client: AsyncOpenAI, model: str) -> dict[str, str]:
    tests = {
        "resp_plain": responses_plain(client, model),
        "resp_tool": responses_tool(client, model),
        "chat_plain": chat_plain(client, model),
        "chat_tool": chat_tool(client, model),
        "maf_responses": maf_agent("responses", model),
        "maf_chat": maf_agent("chat", model),
    }
    results = await asyncio.gather(*(timed(c) for c in tests.values()))
    return dict(zip(tests, results))


async def main() -> None:
    if not API_KEY:
        sys.exit("TOTTA_API_KEY is not set. Copy .env.example to .env and fill it in.")
    args = [a for a in sys.argv[1:] if a != "--audio-only"]
    models = args or DEFAULT_MODELS
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=120, max_retries=0)
    print(f"Endpoint: {BASE_URL}\n")
    await check_transcription(client)
    if "--audio-only" in sys.argv:
        return
    print()
    all_results = await asyncio.gather(*(check_model(client, m) for m in models))
    for model, results in zip(models, all_results):
        print(f"=== {model}")
        for name, res in results.items():
            print(f"  {name:<14} {res}")
    if all("Connection" in r for res in all_results for r in res.values()):
        print("\nCannot reach the API. If you use Lehmus AI, connect to the University VPN.")


if __name__ == "__main__":
    asyncio.run(main())
