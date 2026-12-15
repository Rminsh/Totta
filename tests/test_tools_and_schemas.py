"""Offline tests for tools and schemas (no LLM or network needed).

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas import CheckResult, OutputFormatError, Quiz, QuizItem, Summary, extract_json, parse_model  # noqa: E402
from tools import (  # noqa: E402
    NotesIndex,
    make_save_study_pack_tool,
    make_search_notes_tool,
    sanitize_filename,
    save_study_pack,
    split_sentences,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
RAG = (SAMPLES / "rag.txt").read_text(encoding="utf-8")


def tool_text(result: object) -> str:
    """Text of a MAF tool result (a list of Content objects)."""
    return "".join(c.text or "" for c in result) if isinstance(result, list) else str(result)


def quiz_item(**overrides: object) -> dict:
    item = {
        "question": "What does RAG stand for?",
        "options": ["Retrieval-augmented generation", "Random answer generator", "Rapid agent graph", "Ranked attention gate"],
        "answer": "A",
        "supporting_quote": "Retrieval-augmented generation (RAG) reduces this problem",
    }
    item.update(overrides)
    return item


class SearchNotesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = NotesIndex(RAG)

    def test_split_sentences_handles_bullets_and_headings(self) -> None:
        sentences = split_sentences("1. Intro\n\nFirst sentence. Second one!\n- Bullet: item one.")
        self.assertEqual(sentences, ["Intro", "First sentence.", "Second one!", "Bullet: item one."])

    def test_exact_quote_is_found_with_top_score(self) -> None:
        quote = "Rerankers are usually cross-encoders, which are slower than embedding search but more accurate."
        results = self.index.search(quote, top_k=3)
        self.assertEqual(results[0]["score"], 100.0)
        self.assertIn("cross-encoders", results[0]["passage"])
        self.assertTrue(self.index.appears_verbatim(quote))

    def test_paraphrase_still_ranks_the_right_passage_first(self) -> None:
        results = self.index.search("rerankers are cross encoders that are slower but more accurate")
        self.assertIn("cross-encoders", results[0]["passage"])

    def test_fabricated_quote_is_not_verbatim_and_scores_lower(self) -> None:
        fake = "RAG was invented by Google DeepMind in 2017 to replace fine-tuning entirely."
        results = self.index.search(fake)
        self.assertFalse(self.index.appears_verbatim(fake))
        self.assertLess(results[0]["score"], 100.0)

    def test_top_k_is_clamped_and_results_are_distinct(self) -> None:
        self.assertEqual(len(self.index.search("embedding", top_k=50)), 5)
        self.assertEqual(len(self.index.search("embedding", top_k=0)), 1)
        passages = [r["passage"] for r in self.index.search("chunk", top_k=5)]
        for a in passages:
            self.assertFalse(any(a != b and a in b for b in passages), "nested passages returned")

    def test_empty_query_returns_nothing(self) -> None:
        self.assertEqual(self.index.search("   "), [])

    def test_maf_tool_wrapper(self) -> None:
        search = make_search_notes_tool(self.index)
        self.assertEqual(search.name, "search_notes")
        result = asyncio.run(search.invoke(arguments={"query": "cosine similarity", "top_k": 2}))
        payload = json.loads(tool_text(result))  # this JSON is what the model sees
        self.assertTrue(payload["appears_verbatim"])
        self.assertEqual(len(payload["results"]), 2)
        self.assertIn("cosine", payload["results"][0]["passage"].lower())


class SaveStudyPackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name) / "output"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sanitize_filename(self) -> None:
        self.assertEqual(sanitize_filename("rag_study_pack.md"), "rag_study_pack.md")
        self.assertEqual(sanitize_filename("rag study pack"), "rag_study_pack.md")
        self.assertEqual(sanitize_filename("/etc/passwd"), "passwd.md")
        self.assertEqual(sanitize_filename("C:\\temp\\notes.txt"), "notes.md")
        for bad in ["", "../secret.md", "a/../../b.md", "***"]:
            with self.assertRaises(ValueError, msg=bad):
                sanitize_filename(bad)

    def test_save_writes_only_inside_output(self) -> None:
        path = Path(save_study_pack("/tmp/evil.sh", "# Pack", self.out))
        self.assertEqual(path.parent, self.out.resolve())
        self.assertEqual(path.name, "evil.md")
        self.assertEqual(path.read_text(encoding="utf-8"), "# Pack\n")

    def test_empty_markdown_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            save_study_pack("x.md", "   ", self.out)

    def test_maf_tool_records_path_and_reports_errors(self) -> None:
        saved: list[str] = []
        save = make_save_study_pack_tool(saved, self.out)
        self.assertEqual(save.name, "save_study_pack")
        asyncio.run(save.invoke(arguments={"filename": "rag_study_pack.md", "markdown": "# RAG"}))
        self.assertEqual(len(saved), 1)
        result = asyncio.run(save.invoke(arguments={"filename": "../x.md", "markdown": "# RAG"}))
        self.assertIn("ERROR", tool_text(result))
        self.assertEqual(len(saved), 1)


class SchemaTests(unittest.TestCase):
    def test_extract_json_from_fenced_and_chatty_text(self) -> None:
        self.assertEqual(extract_json('Sure!\n```json\n{"a": 1}\n```\nDone.'), {"a": 1})
        self.assertEqual(extract_json('Here you go: {"a": [1, 2]} hope it helps'), {"a": [1, 2]})
        with self.assertRaises(OutputFormatError):
            extract_json("no json here")

    def test_summary_bounds(self) -> None:
        ok = {"summary": "RAG retrieves passages before generating answers.", "key_points": ["a", "b", "c", "d", "e"]}
        self.assertEqual(len(parse_model(json.dumps(ok), Summary).key_points), 5)
        with self.assertRaises(OutputFormatError):
            parse_model(json.dumps({**ok, "key_points": ["a", "b"]}), Summary)

    def test_quiz_item_normalisation(self) -> None:
        item = QuizItem.model_validate(quiz_item(answer="b)", options=["A) one", "B) two", "C) three", "D) four"]))
        self.assertEqual(item.answer, "B")
        self.assertEqual(item.options, ["one", "two", "three", "four"])
        self.assertEqual(item.correct_option, "two")

    def test_quiz_item_rejects_duplicate_or_missing_options(self) -> None:
        with self.assertRaises(OutputFormatError):
            parse_model(json.dumps({"questions": [quiz_item(options=["x", "x", "y", "z"])]}), Quiz)
        with self.assertRaises(OutputFormatError):
            parse_model(json.dumps({"questions": [quiz_item(options=["x", "y", "z"])]}), Quiz)

    def test_bare_list_is_accepted_for_quiz(self) -> None:
        quiz = parse_model(json.dumps([quiz_item(), quiz_item(question="What is a chunk?")]), Quiz)
        self.assertEqual(len(quiz.questions), 2)

    def test_check_result(self) -> None:
        data = {"verdicts": [{"number": 1, "verdict": "Verified", "reason": "quote found"},
                             {"number": 2, "verdict": "rejected", "reason": "not in notes"}]}
        result = parse_model(json.dumps(data), CheckResult)
        self.assertEqual([v.verdict for v in result.verdicts], ["verified", "rejected"])
        data["verdicts"][1]["number"] = 1
        with self.assertRaises(OutputFormatError):
            parse_model(json.dumps(data), CheckResult)


if __name__ == "__main__":
    unittest.main()
