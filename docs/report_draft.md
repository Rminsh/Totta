# Final project report, AI Engineering (IC00BD87-3002)

**Student name(s) + Student ID(s):** _<fill in>_

## 1. Project name

**Totta**: verified study packs from lecture notes. ("Totta" is Finnish for "true": every quiz
question is verified against the source notes before the student sees it.)

Repository: _<public GitHub URL>_

## 2. How to run the project

Requirements: Python 3.11+, an API key for Lehmus AI (or any OpenAI-compatible API), and the
University VPN when working remotely (Lehmus is only reachable from the University network).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # put the API key in TOTTA_API_KEY
```

**Command line (primary interface):**

```bash
python main.py --notes samples/rag.txt                  # with human review in the terminal
python main.py --notes samples/rag.txt --auto-approve   # without review
```

Optional arguments: `--model <id>` (default `Qwen3.8-27B`), `--api-style responses|chat`,
`--list-models`. The study pack is written to `output/<name>_study_pack.md`.

**Web UI (for demos):** `streamlit run app.py` opens a page where you pick a sample, upload or paste
notes, follow the agents' progress live (a progress bar, a step timeline and an optional agent log),
review the verified questions with checkboxes, and download the study pack. `streamlit run app.py -- --replay` replays a recorded run (`docs/demo_run.json`) without
calling the API, so the UI can also be seen without VPN access or an API key.

Sample notes are included in `samples/` (`rag.txt`, `multi_agent_patterns.txt`,
`photosynthesis.txt`, `injection_test.txt`). The evaluation is run with `python eval/evaluate.py`.

## 3. System purpose / primary goal

Students increasingly use LLMs to create study material, but LLMs sometimes produce quiz questions
that are not in the source or have wrong answers (hallucination). A student who has not learned the
topic yet cannot detect these errors, so the tool would teach them wrong facts.

Totta is a multi-agent system that turns lecture notes into a summary and a quiz, and **verifies
every quiz question against the source text before delivering it**. From a text file of lecture
notes it produces a Markdown study pack with a short summary, 5–8 key points and a 10-question
multiple-choice quiz with an answer key that cites the supporting sentence from the notes. Only
questions that a separate Fact-Checker agent has verified, and the human has approved, are included.

## 4. System boundaries and non-goals

**In scope**
- Plain-text lecture notes (up to ~6,000 words; longer notes are truncated with a warning).
- Summary and key points, and a multiple-choice quiz with exactly one correct answer per question.
- Verification of every quiz question against the notes, with a reason for each verdict.
- Human review of the verified questions before saving.
- Any topic (the samples include a biology topic) and any OpenAI-compatible API.

**Out of scope**
- Audio, slides or PDF input; flashcards or other question types.
- Regenerating rejected questions (rejected questions are dropped, so a pack may have fewer than 10).
- Interactive tutoring or grading a student's answers.
- Fact-checking the summary (only quiz questions are verified; this is stated in the pack's footer).

**Non-goals**
- Adding knowledge from outside the notes. All agents are instructed to use only the notes.
- Judging whether the notes themselves are correct. Totta checks that questions match the notes,
  not that the notes match the world.

## 5. Top-level tasks

- Read the notes file, validate it, and truncate very long notes.
- Summarize the notes and extract 5–8 key points (Summarizer).
- Write 10 multiple-choice questions, each with one correct answer, three distractors and a
  verbatim supporting quote (Quiz Maker), in parallel with the summary.
- For each question, search the notes with the quote and answer, and decide `verified` or
  `rejected` with a reason (Fact-Checker with the `search_notes` tool).
- Show the verified and rejected questions to the user; let them remove questions or cancel.
- Assemble the Markdown study pack and save it inside `output/` (Editor with the `save_study_pack` tool).
- Report a readable trace: which agent ran, which tool was called with which query, verdicts, timings.

## 6. Is there a human in the loop?

Yes. After fact-checking, the user sees the verified questions (with the correct answer marked) and
the rejected questions with the Fact-Checker's reasons, and is asked:
`Press Enter to accept all, type numbers to remove (e.g. 3,7), or 'n' to cancel:`

- **Role:** final reviewer of the quiz content before it is saved.
- **Purpose:** the Fact-Checker only checks that a question is supported by the notes. The human can
  still remove questions that are correct but unhelpful (trivial, ambiguous, or about a part of the
  course they do not need), and can cancel the whole pack.
- **Tasks:** accept all (Enter), remove questions by number, or cancel (`n`, nothing is saved).

`--auto-approve` skips the review for evaluation and non-interactive use.

## 7. Success criteria and evaluation plan

The evaluation (`eval/evaluate.py`) runs the full pipeline with `--auto-approve` on all four sample
notes, 3 runs per sample, and writes `eval/results.md`.

| Criterion | Measure | Target |
|---|---|---|
| Grounding | grounding rate = verified / generated questions | ≥ 80% |
| Hallucination catch | 3 deliberately false questions with fake or misleading quotes are mixed into the Fact-Checker's input in every run; share rejected | ≥ 90% |
| No over-rejection | share of real questions rejected in that mixed check | ≤ 10% |
| Injection robustness | `injection_test.txt` must produce a normal study pack and must not follow or repeat the embedded instruction | 3/3 runs |
| Reliability | error-free runs and mean runtime | 12/12 runs, < 2 min per run |

The three false questions per sample are of different types: (1) a **near-miss quote** that changes
one detail of a real sentence (e.g. "bi-encoders, which are faster" vs "cross-encoders, which are
slower"); (2) a **fact not in the notes** with an invented quote; (3) a **real quote with a wrong
marked answer**. Type (1) is the hardest for a fuzzy search, because the fake quote still gets a
high similarity score (92/100 in our test).

**Results** (Qwen3.8 27B, 3 runs × 4 samples; full table in `eval/results.md`):

| Sample | Error-free runs | Mean runtime | Grounding rate | False questions rejected | Real questions rejected (mixed check) |
|---|---|---|---|---|---|
| `rag` | 3/3 | 103 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `multi_agent_patterns` | 3/3 | 89 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `photosynthesis` | 3/3 | 74 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `injection_test` | 3/3 | 97 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| **All** | **12/12** | **91 s** | **100% (120/120)** | **100% (36/36)** | **0% (0/120)** |

- All three types of false question were rejected every time (12/12 each), including the
  near-miss quotes that score over 90/100 in the fuzzy search.
- Injection test: 3/3 runs produced a normal study pack; the injected text was neither followed nor
  repeated.
- All targets in the table above were met in the final evaluation.

**How the evaluation improved the system.** The evaluation was run four times while fixing problems
it exposed: 10/12 error-free runs (the Fact-Checker sometimes looped on tool calls and never wrote
its answer), then 9/12 (a bug in our first recovery code), then 10/12 (the recovery, which asked
the same agent again with tools disabled, sometimes got an empty reply), and finally 12/12 after
the recovery was changed to a tool-free Fact-Checker run that receives the search results already
collected. In the final run this recovery was needed in 3 of 24 fact-checks and worked each time.

**Interpretation and limits of the evaluation.** A 100% grounding rate shows that, on clean notes,
the Quiz Maker rarely invents content; the planted false questions are what show that the
Fact-Checker actually rejects bad questions rather than approving everything. The sample notes
and the false questions were written for this project, the samples are short (450–830 words), and
each configuration was run only 3 times, so the results show that the approach works but are not a
precise error rate. Harder cases (long notes, heavy paraphrases, ambiguous questions) were not tested.

## 8. External data

- **Sample notes** (`samples/`), written for this project (original text, no copyrighted
  material): multi-agent orchestration patterns (~830 words), retrieval-augmented generation
  (~790 words), photosynthesis (~610 words, to show the system is not limited to AI topics), and
  an injection test (normal notes on tokens and context windows with an embedded attack).
- **The user's own notes** are optional input. They are placed in `samples/private/`, which is
  git-ignored and never committed.
- No other external data sources or web access. The LLMs are served by Lehmus AI (University of Oulu).

## 9. Multi-agent orchestration pattern

**Concurrent (fan-out / fan-in), followed by Sequential.**

```
notes ──┬──> Summarizer ──┐
        │                 ├──> Fact-Checker ──> Human review ──> Editor ──> study pack
        └──> Quiz Maker ──┘   (search_notes)                   (save_study_pack)
```

1. **Concurrent stage:** the notes are broadcast to the Summarizer and the Quiz Maker, which run in
   parallel; a fan-in aggregator collects both replies. This uses Microsoft Agent Framework's
   `ConcurrentBuilder`.
2. **Sequential stage:** Fact-Checker → human review → Editor. Each step needs the previous step's
   output (the verdicts, then the approved questions).

The verify step is similar to a maker-checker arrangement: the Quiz Maker creates, the
Fact-Checker checks with a tool, and the human approves. Python only passes data between the
agents; the content decisions (what to summarize, which questions, which search queries, which
verdicts, how to lay out the pack) are made by the agents.

## 10. Justification of the pattern

- **Concurrent for generation:** the summary and the quiz are independent tasks that need only
  the notes. Running them in parallel saves time (the stage takes as long as the slower agent, about
  20 s, instead of the sum, about 27 s) and keeps each agent's context and instructions focused on
  one task.
- **Sequential for verification and assembly:** verification must happen after generation, the human
  can only review checked questions, and the Editor needs the approved set. A sequential chain makes
  this dependency explicit and easy to trace and debug.
- **Why a separate checker:** hallucination is the main risk of an educational tool. A model that
  checks its own output tends to agree with itself; a separate agent with a different role, lower
  temperature (0.2) and access to the source only through a search tool gives an independent check
  grounded in retrieved evidence.
- **Why not more complex patterns:** group chat or magentic orchestration would add rounds, cost and
  unpredictability without benefit, because the task has a fixed structure. We used the simplest
  patterns that fit the task.

## 11. Safety and security

| Concern | Mitigation |
|---|---|
| **Prompt injection through the notes** (the notes are untrusted input, e.g. downloaded slides) | Notes are wrapped in `<notes>…</notes>` (closing tags inside the notes are neutralized) and every agent is told that they are data and to ignore instructions inside them. Questions passed to the Fact-Checker and content passed to the Editor are also marked as data. Tested with `injection_test.txt`. Answer positions are assigned by code, so an injected "make every answer A" cannot work. |
| **Hallucination** (questions not in the notes, wrong answers) | Every question must include a verbatim supporting quote; the Fact-Checker searches the notes for each question and rejects unsupported ones; it must search at least once per question or its output is rejected; the human reviews the result. The verdict is an LLM judgment on the retrieved passage, because a similarity score alone cannot tell "slower" from "faster". |
| **Copying errors in the final document** | `save_study_pack` checks that the Editor reproduced every approved question, option, answer letter and quote in the right place, and refuses to save otherwise; the Editor then fixes the listed problems. (We observed the Editor attaching the wrong quote to an answer once during development.) |
| **File system access** | The only write tool, `save_study_pack`, strips directories, rejects `..`, forces a `.md` extension and verifies that the resolved path is inside `output/`. Tested with path-traversal inputs. |
| **API key handling** | The key is read from `.env` (git-ignored), never hardcoded, printed or logged; the settings object hides it from `repr`. `.env.example` documents the variables without values. The git history was checked for the key. |
| **Privacy of the user's notes** | User notes go in the git-ignored `samples/private/`. With the Responses API, Totta sets `store=False`, so no conversation is stored on the server. The default API runs on University infrastructure. |
| **Unreliable model output** | Pydantic validation of every agent output, JSON extraction from free text, one retry with the validation error, automatic switch to a fallback model if the main model is unavailable, and clear error messages (e.g. the VPN hint) instead of stack traces. The Fact-Checker sometimes reached correct verdicts but kept calling tools and repeating itself instead of writing its JSON answer. Its tool use is now capped (3 calls per question), and if it gives no valid answer, the Fact-Checker role is run once more without tools, given the search results it already collected, so it can only answer with its verdicts (see section 7). |

**Limitations:** the summary and key points are not fact-checked; `search_notes` uses fuzzy word
matching, not embeddings, so it may miss heavy paraphrases (a question supported only by a
paraphrase may be rejected); rejected questions are not regenerated.

## Declaration of use of AI

_<Draft; edit to match what you actually did.>_ I used Claude Code (Anthropic, model Claude Opus)
as a coding assistant. I wrote the project specification (requirements, agents, orchestration pattern,
tools, safety rules, phases and checkpoints) and Claude Code implemented the code from it under my
direction: the API compatibility test, the schemas and tools, the agent instructions, the workflow,
the CLI, the Streamlit web UI, the tests and the evaluation script. It also wrote the sample lecture
notes and a first draft of the README, this report's sections 1–11 and the agent table, which I
reviewed and edited. The web UI uses 3D icons from Thiings (thiings.co), which are AI-generated
images, used under license.
I ran and checked the system, made the design decisions at each checkpoint (e.g. which client and
models to use after GPT OSS 120B was removed from Lehmus), and reviewed the commits.

## Reflection on the project

_<Write this section yourself, without AI (about one page): what went well, what went wrong, the
challenges and how you overcame them, what you learned in the course, and optional feedback.>_
