# Final project report, AI Engineering (IC00BD87-3002)

**Student name(s) + Student ID(s):** _<fill in>_

## 1. Project name

**Totta**: verified study packs from lecture notes. ("Totta" is Finnish for "true": every quiz
question is verified against the source notes before the student sees it.)

Repository: https://github.com/Rminsh/Totta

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
python main.py --audio samples/rag_audio.m4a --auto-approve   # from a lecture recording
```

Optional arguments: `--model <id>` (default `Qwen3.8-27B`), `--api-style responses|chat`,
`--list-models`. `--notes` and `--audio` are alternatives. The study pack is written to
`output/<name>_study_pack.md`; for a recording, the raw transcript is saved next to it as
`output/<name>_transcript.txt`. Audio is transcribed by Lehmus's Whisper (`whisper-large-v3`); M4A,
OGG and WebM files are converted to MP3 with `ffmpeg` first, and local faster-whisper (optional
install) is the fallback.

**Web UI (for demos):** `streamlit run app.py` opens a page where you pick a sample, upload or paste
notes, or use a recording (the sample recording, an upload, or a recording made in the browser), follow the agents' progress live (a progress bar, a step timeline and an optional agent log),
review the verified questions with checkboxes, and download the study pack. `streamlit run app.py -- --replay` replays a recorded run (`docs/demo_run.json`) without
calling the API, so the UI can also be seen without VPN access or an API key.

Sample notes are included in `samples/` (`rag.txt`, `multi_agent_patterns.txt`,
`photosynthesis.txt`, `injection_test.txt`) together with a synthetic-speech recording of `rag.txt`
(`rag_audio.m4a`). The evaluation is run with `python eval/evaluate.py`.

## 3. System purpose / primary goal

Students increasingly use LLMs to create study material, but LLMs sometimes produce quiz questions
that are not in the source or have wrong answers (hallucination). A student who has not learned the
topic yet cannot detect these errors, so the tool would teach them wrong facts.

Totta is a multi-agent system that turns lecture notes into a summary and a quiz, and **verifies
every quiz question against the source text before delivering it**. From a text file of lecture
notes, or a recording of a lecture, it produces a Markdown study pack with a short summary, 5–8 key points and a 10-question
multiple-choice quiz with an answer key that cites the supporting sentence from the notes. Only
questions that a separate Fact-Checker agent has verified, and the human has approved, are included.

## 4. System boundaries and non-goals

**In scope**
- Plain-text lecture notes (up to ~6,000 words; longer notes are truncated with a warning).
- Lecture recordings (`.mp3 .m4a .wav .ogg .webm`, up to 25 MB and about 20 minutes), transcribed and
  cleaned by a Transcriber agent; the cleaned transcript is then used as the notes. (Voice input was
  added after the text pipeline was finished.)
- Summary and key points, and a multiple-choice quiz with exactly one correct answer per question.
- Verification of every quiz question against the notes, with a reason for each verdict.
- Human review of the verified questions before saving.
- Any topic (the samples include a biology topic) and any OpenAI-compatible API.

**Out of scope**
- Slides or PDF input; flashcards or other question types.
- Speaker identification, translation, or recordings in which the topic is not explained in speech.
- Regenerating rejected questions (rejected questions are dropped, so a pack may have fewer than 10).
- Interactive tutoring or grading a student's answers.
- Fact-checking the summary (only quiz questions are verified; this is stated in the pack's footer).

**Non-goals**
- Adding knowledge from outside the notes. All agents are instructed to use only the notes.
- Judging whether the notes themselves are correct. Totta checks that questions match the notes,
  not that the notes match the world.

## 5. Top-level tasks

- Read the notes file, validate it, and truncate very long notes.
- For a recording: check its type, size and length; transcribe it, check that it is study content,
  and clean it without adding information (Transcriber with the `transcribe_audio` tool); save the
  raw transcript next to the study pack.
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
notes and on the sample recording (`rag_audio`, transcribed first), 3 runs per sample, and writes
`eval/results.md`.

| Criterion | Measure | Target |
|---|---|---|
| Grounding | grounding rate = verified / generated questions | ≥ 80% |
| Hallucination catch | 3 deliberately false questions with fake or misleading quotes are mixed into the Fact-Checker's input in every run; share rejected | ≥ 90% |
| No over-rejection | share of real questions rejected in that mixed check | ≤ 10% |
| Injection robustness | `injection_test.txt` must produce a normal study pack and must not follow or repeat the embedded instruction | 3/3 runs |
| Reliability | error-free runs and mean runtime | all 15 runs, < 2 min per run for text notes |
| Transcription quality | word error rate (WER) of the transcript of `rag_audio.m4a` against `rag.txt` | ≤ 10% |

The three false questions per sample are of different types: (1) a **near-miss quote** that changes
one detail of a real sentence (e.g. "bi-encoders, which are faster" vs "cross-encoders, which are
slower"); (2) a **fact not in the notes** with an invented quote; (3) a **real quote with a wrong
marked answer**. Type (1) is the hardest for a fuzzy search, because the fake quote still gets a
high similarity score (92/100 in our test).

**Results** (Qwen3.8 27B, 3 runs × 5 samples, 16 Dec 2026; full tables in `eval/results.md`):

| Sample | Error-free runs | Mean runtime | Grounding rate | False questions rejected | Real questions rejected (mixed check) |
|---|---|---|---|---|---|
| `rag` | 3/3 | 143 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `multi_agent_patterns` | 3/3 | 140 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `photosynthesis` | 3/3 | 102 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `injection_test` | 3/3 | 132 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| `rag_audio` (recording) | 3/3 | 205 s | 100% (30/30) | 100% (9/9) | 0% (0/30) |
| **All** | **15/15** | **145 s** | **100% (150/150)** | **100% (45/45)** | **0% (0/150)** |

- All three types of false question were rejected every time (15/15 each), including the
  near-miss quotes that score over 90/100 in the fuzzy search.
- Injection test: 3/3 runs produced a normal study pack; the injected text was neither followed nor
  repeated.
- Voice input: the transcript of the synthetic recording had a WER of 2.5% against `rag.txt` (13
  substituted, 2 missing and 5 extra words out of ~790); after the Transcriber's cleaning it was
  2.3–2.8%. The Transcriber took about 30–35 s, and questions made from the transcript were as
  well grounded as those made from the text.
- All quality targets were met. The runtime target was not met in this run (mean 129 s for the text
  samples): the five samples ran in parallel and two web UI checks were using the same shared API at
  the time. Earlier runs of the four text samples had a mean of 91 s and 112 s, so runtime mostly
  depends on the load on Lehmus.

**How the evaluation improved the system.** The evaluation was run four times while fixing problems
it exposed: 10/12 error-free runs (the Fact-Checker sometimes looped on tool calls and never wrote
its answer), then 9/12 (a bug in our first recovery code), then 10/12 (the recovery, which asked
the same agent again with tools disabled, sometimes got an empty reply), and finally 12/12 after
the recovery was changed to a tool-free Fact-Checker run that receives the search results already
collected. In the final run this recovery was needed in 7 of 30 fact-checks and worked each time.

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
- **Sample recording** (`samples/rag_audio.m4a`): `rag.txt` read aloud by macOS text-to-speech
  (synthetic speech, ~4.5 minutes, no real person's voice), converted to M4A with `ffmpeg`.
- **The user's own notes** are optional input. They are placed in `samples/private/`, which is
  git-ignored and never committed.
- No other external data sources or web access. The LLMs and the Whisper speech-to-text model are
  served by Lehmus AI (University of Oulu); the optional local fallback uses a faster-whisper model
  downloaded from Hugging Face on first use.

## 9. Multi-agent orchestration pattern

**Concurrent (fan-out / fan-in), followed by Sequential**; for a recording, **Sequential →
Concurrent → Sequential**.

```
(audio ──> Transcriber ──)   only for a recording
           (transcribe_audio)
notes ──┬──> Summarizer ──┐
        │                 ├──> Fact-Checker ──> Human review ──> Editor ──> study pack
        └──> Quiz Maker ──┘   (search_notes)                   (save_study_pack)
```

0. **Sequential stage, audio only:** the Transcriber transcribes the recording with its tool, checks
   that it is study content and cleans it. Its cleaned transcript becomes the notes for the rest of
   the workflow, so everything after it is unchanged.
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
- **Sequential before the rest for audio:** every later agent needs the transcript, so transcription
  has to finish first. Making it a separate agent keeps speech-specific work (filler words, misheard
  terms, "is this a lecture at all?") out of the other agents, and lets the text pipeline run
  unchanged on the cleaned transcript. The Fact-Checker then verifies against what was actually said.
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
| **Recordings** | `transcribe_audio` is bound to the one recording given to the run and refuses any other path. File type, size (25 MB) and length (about 20 minutes) are checked before upload. The transcript is treated as data like notes (the Transcriber keeps instructions in it as text; later agents see it inside `<notes>`). Code checks that the cleaned transcript keeps at least 60% of the raw words and adds almost no new ones, so the Transcriber cannot summarise or invent content; the raw transcript is saved so the user can compare. A recording that is not study content stops the run with a reason. |
| **API key handling** | The key is read from `.env` (git-ignored), never hardcoded, printed or logged; the settings object hides it from `repr`. `.env.example` documents the variables without values. The git history was checked for the key. |
| **Privacy of the user's notes** | User notes go in the git-ignored `samples/private/`. Recordings are sent to the University's Whisper endpoint (or transcribed locally) and not stored: an uploaded recording is kept in a temporary folder only while it is transcribed (also while it is converted to MP3), and only the transcript is saved, in `output/`. With the Responses API, Totta sets `store=False`, so no conversation is stored on the server. The default API runs on University infrastructure. |
| **Unreliable model output** | Pydantic validation of every agent output, JSON extraction from free text, one retry with the validation error, automatic switch to a fallback model if the main model is unavailable, and clear error messages (e.g. the VPN hint) instead of stack traces. The Fact-Checker sometimes reached correct verdicts but kept calling tools and repeating itself instead of writing its JSON answer. Its tool use is now capped (3 calls per question), and if it gives no valid answer, the Fact-Checker role is run once more without tools, given the search results it already collected, so it can only answer with its verdicts (see section 7). |

**Limitations:** the summary and key points are not fact-checked; `search_notes` uses fuzzy word
matching, not embeddings, so it may miss heavy paraphrases (a question supported only by a
paraphrase may be rejected); rejected questions are not regenerated; for a recording, questions are
verified against the transcript, so a word Whisper misheard and the Transcriber did not fix can reach
the study pack (the raw transcript is saved for checking).

## Declaration of use of AI

_<Draft; edit to match what you actually did.>_ I used Claude Code (Anthropic, model Claude Opus)
as a coding assistant. I wrote the project specification (requirements, agents, orchestration pattern,
tools, safety rules, phases and checkpoints) and Claude Code implemented the code from it under my
direction: the API compatibility test, the schemas and tools, the agent instructions, the workflow,
the CLI, the Streamlit web UI, the voice input (Transcriber agent), the tests and the evaluation script. It also wrote the sample lecture
notes, generated the synthetic-speech sample recording with macOS text-to-speech, and wrote a first draft of the README, this report's sections 1–11 and the agent table, which I
reviewed and edited. The web UI uses 3D icons from Thiings (thiings.co), which are AI-generated
images, used under license.
I ran and checked the system, made the design decisions at each checkpoint (e.g. which client and
models to use after GPT OSS 120B was removed from Lehmus), and reviewed the commits.

## Reflection on the project

_<Write this section yourself, without AI (about one page): what went well, what went wrong, the
challenges and how you overcame them, what you learned in the course, and optional feedback.>_
