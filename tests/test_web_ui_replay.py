"""Offline test of the web UI in replay mode (no API calls): python -m unittest discover -s tests"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


class ReplayModeTests(unittest.TestCase):
    def test_full_replay_run_with_review(self) -> None:
        # A dead API address proves that replay mode makes no API calls.
        env = {"TOTTA_REPLAY_SPEED": "1000", "TOTTA_BASE_URL": "http://127.0.0.1:9/v1"}
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, "argv", ["app.py", "--replay"]):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
            at.run()
            self.assertFalse(at.exception)
            at.button(key="generate").click().run()
            keep = [c for c in at.checkbox if c.key and c.key.startswith("keep_")]
            self.assertGreater(len(keep), 0)
            self.assertTrue(any(h.value == "Review the quiz" for h in at.subheader))

            keep[0].uncheck().run()
            selected = f"**{len(keep) - 1}** of {len(keep)} questions will go into your study pack."
            self.assertIn(selected, [m.value for m in at.markdown])
            at.button(key="create").click().run()

            self.assertFalse(at.error)
            self.assertFalse(at.exception)
            self.assertIn("## Answer key", at.session_state["pack_markdown"])
            self.assertFalse(at.session_state["pack_saved"])  # replay never writes files
            self.assertTrue(any("Replay:" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
