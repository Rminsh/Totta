"""Pydantic schemas for agent outputs, plus helpers to pull JSON out of free-form model text."""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from config import MAX_KEY_POINTS, MIN_KEY_POINTS

LETTERS = ("A", "B", "C", "D")


class Summary(BaseModel):
    summary: str = Field(min_length=20, description="A short summary of the notes (one paragraph).")
    key_points: list[str] = Field(min_length=MIN_KEY_POINTS, max_length=MAX_KEY_POINTS)

    @field_validator("key_points")
    @classmethod
    def _non_empty_points(cls, points: list[str]) -> list[str]:
        points = [p.strip() for p in points]
        if any(not p for p in points):
            raise ValueError("key points must not be empty")
        return points


class QuizItem(BaseModel):
    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4, description="Exactly four answer options, A-D.")
    answer: Literal["A", "B", "C", "D"] = Field(description="Letter of the single correct option.")
    supporting_quote: str = Field(min_length=5, description="Verbatim sentence from the notes supporting the answer.")

    @field_validator("answer", mode="before")
    @classmethod
    def _normalize_letter(cls, value: object) -> object:
        # Models sometimes answer "b", "B)", or "Option B".
        if isinstance(value, str):
            match = re.search(r"\b([A-Da-d])\b", value.strip())
            if match:
                return match.group(1).upper()
        return value

    @field_validator("options")
    @classmethod
    def _distinct_options(cls, options: list[str]) -> list[str]:
        # Options are placed by DraftQuiz.to_quiz from the Quiz Maker's answers, so they are kept as
        # written: stripping "A) "-style prefixes here would also change real answers like "C. elegans".
        cleaned = [o.strip() for o in options]
        if any(not o for o in cleaned):
            raise ValueError("options must not be empty")
        if len({o.lower() for o in cleaned}) != 4:
            raise ValueError("the four options must be different")
        return cleaned

    @property
    def correct_option(self) -> str:
        return self.options[LETTERS.index(self.answer)]


class Quiz(BaseModel):
    questions: list[QuizItem] = Field(min_length=1)


class DraftQuestion(BaseModel):
    """A question as written by the Quiz Maker: the correct answer and three wrong ones, unordered."""

    question: str = Field(min_length=5)
    correct_answer: str = Field(min_length=1)
    distractors: list[str] = Field(min_length=3, max_length=3, description="Three plausible but wrong options.")
    supporting_quote: str = Field(min_length=5)

    @model_validator(mode="after")
    def _all_options_distinct(self) -> "DraftQuestion":
        options = [self.correct_answer.strip(), *(d.strip() for d in self.distractors)]
        if any(not o for o in options):
            raise ValueError("answers must not be empty")
        if len({o.lower() for o in options}) != 4:
            raise ValueError("the correct answer and the three distractors must all be different")
        return self


class DraftQuiz(BaseModel):
    questions: list[DraftQuestion] = Field(min_length=1)

    def to_quiz(self) -> Quiz:
        """Place each correct answer at a balanced position (A-D used about equally).

        Option order is presentation only; the Quiz Maker decides all content. LLMs strongly favour
        some answer positions, which would let students guess, so positions are assigned here.
        The order is deterministic for the same questions, so runs are reproducible.
        """
        seed = hashlib.sha256("".join(q.question for q in self.questions).encode()).hexdigest()
        rng = random.Random(seed)
        positions = [i % 4 for i in range(len(self.questions))]
        rng.shuffle(positions)
        items = []
        for draft, pos in zip(self.questions, positions):
            wrong = [d.strip() for d in draft.distractors]
            rng.shuffle(wrong)
            options = wrong[:pos] + [draft.correct_answer.strip()] + wrong[pos:]
            items.append(QuizItem(question=draft.question.strip(), options=options,
                                  answer=LETTERS[pos], supporting_quote=draft.supporting_quote.strip()))
        return Quiz(questions=items)


class CleanTranscript(BaseModel):
    """The Transcriber's result: whether the recording is study content, and the cleaned transcript."""

    looks_like_study_content: bool
    reason: str = Field(min_length=3, description="Why the recording is (or is not) study content.")
    paragraphs: list[str] = Field(default_factory=list, description="The cleaned transcript, in paragraphs.")

    @property
    def text(self) -> str:
        return "\n\n".join(p.strip() for p in self.paragraphs if p.strip())


class Verdict(BaseModel):
    number: int = Field(ge=1, description="1-based question number as given to the Fact-Checker.")
    verdict: Literal["verified", "rejected"]
    reason: str = Field(min_length=3)

    @field_validator("verdict", mode="before")
    @classmethod
    def _lower(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value


class CheckResult(BaseModel):
    verdicts: list[Verdict] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_numbers(self) -> "CheckResult":
        numbers = [v.number for v in self.verdicts]
        if len(numbers) != len(set(numbers)):
            raise ValueError("each question number must have exactly one verdict")
        return self


# --- JSON extraction ---------------------------------------------------------------------------

ModelT = TypeVar("ModelT", bound=BaseModel)


class OutputFormatError(ValueError):
    """The model's text could not be turned into the expected schema."""


def json_values(text: str) -> list[object]:
    """Return every top-level JSON object or array in `text`, in order.

    Handles ```json fences, leading prose ("Here is the quiz: {...}") and trailing comments. Nested
    values are part of their parent, so they are not returned separately.
    """
    if not text or not text.strip():
        raise OutputFormatError("the response was empty")
    decoder = json.JSONDecoder()
    values: list[object] = []
    position = 0
    while position < len(text):
        if text[position] in "{[":
            try:
                value, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                position += 1
                continue
            values.append(value)
            position = end
        else:
            position += 1
    if not values:
        raise OutputFormatError("no valid JSON object was found in the response")
    return values


def extract_json(text: str) -> object:
    """Return the first JSON object or array found in `text`."""
    return json_values(text)[0]


def parse_model(text: str, model: type[ModelT]) -> ModelT:
    """Extract JSON from `text` and validate it against `model`.

    If the text holds several JSON values (a tool-using agent may write a draft answer and then a
    corrected one), the LAST one that matches `model` is used.
    A bare list is accepted for single-list models (e.g. `[...]` for Quiz.questions).
    Raises OutputFormatError with a message suitable to send back to the model for a retry.
    """
    list_fields = [name for name, f in model.model_fields.items() if getattr(f.annotation, "__origin__", None) is list]
    last_error: ValidationError | None = None
    for data in reversed(json_values(text)):
        if isinstance(data, list) and len(list_fields) == 1:
            data = {list_fields[0]: data}
        try:
            return model.model_validate(data)
        except ValidationError as err:
            last_error = last_error or err  # report the problems of the final answer
    assert last_error is not None
    problems = "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in last_error.errors()[:8]
    )
    raise OutputFormatError(f"the JSON did not match the required schema: {problems}") from last_error
