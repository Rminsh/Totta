"""Offline tests for AgentFactory's retry and recovery logic, using fake agents (no API calls).

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import FACT_CHECKER, SUMMARIZER, AgentFactory, AgentRunError  # noqa: E402
from config import Settings, set_trace  # noqa: E402
from schemas import CheckResult, Summary  # noqa: E402

VALID_CHECK = json.dumps({"verdicts": [{"number": 1, "verdict": "verified", "reason": "found in notes"}]})
VALID_SUMMARY = json.dumps({"summary": "The notes explain retrieval-augmented generation.",
                            "key_points": ["one", "two", "three", "four", "five"]})


class FakeAgent:
    """Returns the scripted replies in order and records each run's options."""

    def __init__(self, replies: list[str], log: list[dict[str, Any]]) -> None:
        self.replies, self.log = replies, log

    def create_session(self) -> object:
        return object()

    async def run(self, prompt: str, session: object | None = None, options: dict | None = None) -> Any:
        self.log.append({"prompt": prompt, "session": session, "options": options})
        return SimpleNamespace(text=self.replies.pop(0))


class FakeFactory(AgentFactory):
    def __init__(self, replies: list[str]) -> None:
        super().__init__(Settings(api_key="x", base_url="http://localhost", model="m", fallback_model=None, api_style="responses"))
        self.replies, self.log = replies, []

    def build(self, *args: Any, **kwargs: Any) -> Any:  # noqa: D102
        return FakeAgent(self.replies, self.log)


def must_search(calls: list[str]) -> None:
    if not calls:
        raise ValueError("you called search_notes 0 times")


class SearchingFactory(FakeFactory):
    """Its agent 'searches' (records a call) only when told to use its tools after a failed reply."""

    def __init__(self, replies: list[str], calls: list[str]) -> None:
        super().__init__(replies)
        self.calls = calls

    def build(self, *args: Any, **kwargs: Any) -> Any:  # noqa: D102
        factory = self

        class Agent(FakeAgent):
            async def run(self, prompt: str, session: object | None = None, options: dict | None = None) -> Any:
                if "Use your tools" in prompt:
                    factory.calls.append("search")
                return await super().run(prompt, session, options)

        return Agent(self.replies, self.log)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        set_trace(False)

    def test_tool_agent_valid_first_reply(self) -> None:
        factory = FakeFactory([VALID_CHECK])
        result = asyncio.run(factory.run_json_with_tools(FACT_CHECKER, "check", CheckResult, tools=[]))
        self.assertEqual(result.verdicts[0].verdict, "verified")
        self.assertEqual(len(factory.log), 1)

    def test_tool_agent_recovers_without_tools_using_evidence(self) -> None:
        factory = FakeFactory(["All questions verified.\nAll questions verified.\nAll questions verified.", VALID_CHECK])
        result = asyncio.run(factory.run_json_with_tools(
            FACT_CHECKER, "check", CheckResult, tools=[], evidence=lambda: "Search: \"quote\"\n  - score 100: passage"))
        self.assertEqual(len(result.verdicts), 1)
        self.assertEqual(factory.stats["tool_recoveries"], 1)
        recovery = factory.log[1]["prompt"]
        self.assertIn("<search_results>", recovery)
        self.assertIn("score 100: passage", recovery)
        self.assertEqual(recovery.count("All questions verified."), 1)  # repeated lines removed
        self.assertIn("no valid JSON", recovery)

    def test_tool_agent_fails_clearly_after_recovery_fails(self) -> None:
        factory = FakeFactory(["no json", "still no json"])
        with self.assertRaises(AgentRunError) as ctx:
            asyncio.run(factory.run_json_with_tools(FACT_CHECKER, "check", CheckResult, tools=[]))
        self.assertIn("Fact-Checker did not return valid output", str(ctx.exception))

    def test_tool_agent_that_searched_too_little_is_asked_again_with_tools(self) -> None:
        calls: list[str] = []
        factory = SearchingFactory([VALID_CHECK, VALID_CHECK], calls)
        result = asyncio.run(factory.run_json_with_tools(
            FACT_CHECKER, "check", CheckResult, tools=[], check=lambda r: must_search(calls),
            needs_tools=lambda: not calls))
        self.assertEqual(len(result.verdicts), 1)
        self.assertEqual(len(factory.log), 2)
        self.assertIn("could not be used", factory.log[1]["prompt"])
        self.assertEqual(factory.stats["tool_recoveries"], 0)  # not the tool-free recovery

    def test_tool_agent_that_never_searches_fails_clearly(self) -> None:
        calls: list[str] = []
        factory = FakeFactory([VALID_CHECK, VALID_CHECK])
        with self.assertRaises(AgentRunError):
            asyncio.run(factory.run_json_with_tools(
                FACT_CHECKER, "check", CheckResult, tools=[], check=lambda r: must_search(calls),
                needs_tools=lambda: not calls))
        self.assertEqual(len(factory.log), 2)

    def test_run_json_retries_once_with_the_error(self) -> None:
        factory = FakeFactory(['{"summary": "too short"}', VALID_SUMMARY])
        result = asyncio.run(factory.run_json(SUMMARIZER, "notes", Summary))
        self.assertEqual(len(result.key_points), 5)
        self.assertIn("could not be used", factory.log[1]["prompt"])

    def test_run_json_parses_first_reply_without_calling_the_model(self) -> None:
        factory = FakeFactory([])
        result = asyncio.run(factory.run_json(SUMMARIZER, "notes", Summary, first_reply=VALID_SUMMARY))
        self.assertEqual(len(result.key_points), 5)
        self.assertEqual(factory.log, [])


if __name__ == "__main__":
    unittest.main()
