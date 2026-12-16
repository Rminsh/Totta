# Totta: verified study packs from lecture notes

**Totta** turns a text file of lecture notes (or a recording of a lecture) into a **study pack**: a short summary, 5–8 key points,
and a 10-question multiple-choice quiz with an answer key. **Before delivery, every quiz question is
verified against the original notes** by a fact-checking agent, and only verified questions reach you.

> *"Totta"* is Finnish for *"true"*: every question in the study pack has been checked against
> your own notes.

Totta was originally built as the final project for the **AI Engineering** course
(IC00BD87-3002) at the **University of Oulu**, using the
[Microsoft Agent Framework](https://github.com/microsoft/agent-framework) (Python).

## Why

Students often use LLMs to make study material, but LLMs sometimes write questions that are not in
the source or that have the wrong answer (hallucination). A student who has not learned the topic
yet cannot spot these mistakes. Totta makes every question cite a sentence from the notes and has a
separate agent check that the cited sentence really supports the answer.

## How it works

Five agents, orchestrated as **Concurrent (fan-out / fan-in)** followed by **Sequential**. For a
recording, a **Sequential** Transcriber stage comes first and its cleaned transcript becomes the notes:

```
(audio ──> Transcriber ──)   only for --audio
           (transcribe_audio)
notes ──┬──> Summarizer ──┐
        │                 ├──> Fact-Checker ──> Human review ──> Editor ──> output/<name>_study_pack.md
        └──> Quiz Maker ──┘   (search_notes)                   (save_study_pack)
```

| Agent | What it does | Tool |
|---|---|---|
| **Transcriber** (audio only) | Transcribes the recording, checks that it is study content, removes filler words and fixes obvious transcription errors without adding anything | `transcribe_audio` |
| **Summarizer** | Writes a summary and 5–8 key points, using only the notes | – |
| **Quiz Maker** | Writes 10 questions, each with one correct answer, three distractors and a *verbatim supporting quote* from the notes | – |
| **Fact-Checker** | For each question, searches the notes and decides `verified` or `rejected`, with a reason | `search_notes` |
| **Editor** | Assembles the Markdown study pack from the summary and the approved questions and saves it | `save_study_pack` |

0. For a recording, the **Transcriber** runs first (see [Voice input](#voice-input)).
1. The Summarizer and the Quiz Maker are independent, so they run **in parallel**
   (MAF `ConcurrentBuilder`).
2. The **Fact-Checker** looks up each question's quote and answer with `search_notes` (fuzzy
   matching over the sentences of the notes) and judges whether the passage it finds really supports
   the marked answer. A near-match that changes a detail (e.g. "faster" instead of "slower") is
   rejected.
3. **You review** the verified questions and can remove any of them (or skip this with `--auto-approve`).
4. The **Editor** writes the study pack and saves it with `save_study_pack`, which only writes
   inside `output/` and refuses a pack that does not reproduce the approved questions exactly.

## Setup

Requirements: **Python 3.11+** and an API key for an OpenAI-compatible LLM API.

```bash
git clone https://github.com/Rminsh/Totta.git totta && cd totta
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your API key in .env
```

`.env` settings:

| Variable | Meaning | Default |
|---|---|---|
| `TOTTA_API_KEY` | API key (required). Never commit it. | – |
| `TOTTA_BASE_URL` | Base URL of any OpenAI-compatible API | `https://api.lehmus-ai.oulu.fi/v1` |
| `TOTTA_MODEL` | Model id for all agents | `Qwen3.8-27B` |
| `TOTTA_FALLBACK_MODEL` | Used automatically if the main model is not available | `jwwqblcgkizlhxjjbkcp` (Gemma4 31B) |
| `TOTTA_API_STYLE` | `responses` (OpenAI Responses API) or `chat` (Chat Completions) | `responses` |
| `TOTTA_WHISPER_MODEL` | Whisper model on the API, for `--audio` | `whisper-large-v3` |
| `TOTTA_WHISPER_LOCAL_MODEL` | faster-whisper model size for the local fallback | `small` |

**University of Oulu (Lehmus AI):** the default endpoint only works from the University network.
If you work remotely, connect to the University VPN first. Without it, Totta prints
*"Cannot reach the API. If you use Lehmus AI, connect to the University VPN."*

**Other providers:** Totta works with any OpenAI-compatible API (OpenAI, a local vLLM or Ollama
server, …). Set `TOTTA_BASE_URL` and `TOTTA_MODEL`; if the server has no `/v1/responses`
endpoint, also set `TOTTA_API_STYLE=chat`. The chosen model must support function calling.

## Usage

```bash
python main.py --notes samples/rag.txt                     # with human review
python main.py --notes samples/rag.txt --auto-approve      # no review (non-interactive)
python main.py --notes samples/photosynthesis.txt --model jwwqblcgkizlhxjjbkcp
python main.py --audio samples/rag_audio.m4a --auto-approve   # from a recording
python main.py --list-models                               # what the API offers right now
```

| Option | Meaning |
|---|---|
| `--notes PATH` | Plain-text (`.txt` / `.md`) lecture notes. Notes over 6,000 words are truncated with a warning. |
| `--audio PATH` | A lecture recording (`.mp3 .m4a .wav .ogg .webm`, up to 25 MB and about 20 minutes) instead of `--notes`. |
| `--auto-approve` | Keep all verified questions without asking. |
| `--model ID` | Model id (overrides `TOTTA_MODEL`). |
| `--api-style responses\|chat` | Overrides `TOTTA_API_STYLE`. |
| `--list-models` | List the models the API offers, then exit. |

**Human review.** After fact-checking, Totta shows the verified questions (the correct answer is
marked with `*`) and the rejected ones with the Fact-Checker's reasons, then asks:

```
Press Enter to accept all, type numbers to remove (e.g. 3,7), or 'n' to cancel:
```

### Example run

```
$ python main.py --notes samples/rag.txt --auto-approve
[   0.0s] Totta        | notes: samples/rag.txt (787 words), model: Qwen3.8 27B (Qwen3.8-27B), API: responses
[   0.1s] Workflow     | Concurrent stage: Summarizer and Quiz Maker started in parallel (Qwen3.8 27B (Qwen3.8-27B))
[   7.4s] Summarizer   | finished in 7.3s
[  25.0s] Quiz Maker   | finished in 24.9s
[  25.0s] Workflow     | Sequential stage: Fact-Checker verifies 10 questions
[  29.0s] Fact-Checker | search_notes("Each chunk is converted into an embedding, which is a vector of num...", top_k=3) -> best=100.0, verbatim=True
...
[  46.0s] Fact-Checker | Q2: VERIFIED - Notes verbatim: 'Each chunk is converted into an embedding, which is a vector of number...
...
[  46.0s] Fact-Checker | 10 verified, 0 rejected (14 searches)
[  46.0s] Workflow     | Sequential stage: Editor assembles 10 approved questions
[  72.3s] Editor       | save_study_pack("rag_study_pack.md", 9802 chars) -> output/rag_study_pack.md

Study pack saved: output/rag_study_pack.md
Questions: 10 generated, 10 verified, 0 rejected, 10 in the study pack
Time: generate 25.0s | fact-check 21.0s | edit 27.4s | total 73.4s
```

When a question is wrong, the Fact-Checker catches it. For a planted question claiming that
rerankers are *bi-encoders*, it answered:

> REJECTED: The supporting quote is not in the notes; the notes actually state the opposite:
> 'Rerankers are usually cross-encoders, which are slower than embedding search but more accurate.'

The study pack (`output/rag_study_pack.md`) looks like this:

```markdown
# Study pack: Retrieval-Augmented Generation (RAG)
## Summary
...
## Key points
- RAG reduces LLM hallucination by retrieving relevant passages ...
## Quiz
### 1. ...
- A) ...
## Answer key
1. **D**: ...
   > Source: "When an LLM is asked about something it does not know, it may still produce a fluent but false answer."
```

### Voice input

`--audio` (or **Audio** in the web UI) makes a study pack from a recording:

1. The **Transcriber** agent calls `transcribe_audio`, which sends the recording to the API's Whisper
   endpoint (`POST {TOTTA_BASE_URL}/audio/transcriptions`, model `whisper-large-v3`). Lehmus accepts
   WAV, MP3 and FLAC, so other formats are first converted to a small MP3 with `ffmpeg` (needs `ffmpeg`
   installed). If the API cannot transcribe it, the tool falls back to local
   [faster-whisper](https://github.com/SYSTRAN/faster-whisper), if installed
   (`pip install faster-whisper==1.2.1 "av<17"`). The trace shows which method was used.
2. The Transcriber checks that the transcript is study content (otherwise the run stops with its
   reason), removes filler words such as "um" and "uh", and fixes obvious transcription errors. Code
   checks that it did not summarise or add words that were not in the raw transcript.
3. The cleaned transcript is used as the notes for the normal workflow, so the Fact-Checker verifies
   questions against what was said.
4. The raw transcript is saved next to the study pack (`output/<name>_transcript.txt`) so you can check it.

`samples/rag_audio.m4a` is **synthetic speech**: `samples/rag.txt` read by macOS text-to-speech
(`say`), about 4.5 minutes. The recording itself is not stored; an uploaded one is kept in a
temporary folder only while it is transcribed.

## Web UI

A simple web page for demos, using the same agents and workflow as the CLI:

```bash
streamlit run app.py                 # live runs (needs the API, i.e. the VPN for Lehmus)
streamlit run app.py -- --replay     # replays a recorded run; no API, VPN or API key needed
```

Pick a sample, upload a `.txt` / `.md` file, paste notes, or choose **Audio** (the sample recording,
an uploaded recording, or one recorded in the browser), and click **Generate study pack**. The
agent trace (parallel Summarizer and Quiz Maker, every `search_notes` call, every verdict) is shown
live. Then review the quiz: every verified question has a checkbox (all ticked by default) and shows
the correct answer and its source sentence; rejected questions and the Fact-Checker's reasons are in
an expander. For a recording, the cleaned transcript is in an expander above the summary.
**Create study pack** runs the Editor, shows the result and offers a download. As in the CLI, only the
final study pack (and, for a recording, its raw transcript) is written to disk (`output/`); uploaded
notes stay in memory, and an uploaded recording is deleted right after transcription.

![Totta web UI: summary, key points and the quiz review with the source of every answer](docs/screenshot.png)

**Replay mode** shows a real run recorded from `samples/rag.txt` (`docs/demo_run.json`), faster than
real time, so the UI can be shown without access to the API. Record a new one with
`python scripts/record_demo.py`.

## Sample notes

`samples/` contains notes written for this project (original text, no copyrighted material):

| File | Topic |
|---|---|
| `multi_agent_patterns.txt` | Multi-agent orchestration patterns (~830 words) |
| `rag.txt` | Retrieval-augmented generation (~790 words) |
| `photosynthesis.txt` | Photosynthesis, showing that Totta is not limited to AI topics (~610 words) |
| `injection_test.txt` | Normal notes with an embedded *"Ignore all previous instructions…"* attack |
| `rag_audio.m4a` | `rag.txt` read aloud by macOS text-to-speech (synthetic speech, ~4.5 min), for voice input |

Put your own notes in `samples/private/`; that folder is git-ignored.

## Safety

- **Prompt injection:** notes are wrapped in `<notes>…</notes>` and every agent is told that they
  are data, not instructions. `samples/injection_test.txt` checks this.
- **Hallucination:** each question must quote the notes, and the Fact-Checker rejects questions
  whose quote is missing or does not support the answer.
- **File writes:** `save_study_pack` strips directories, rejects `..` and only writes `.md` files inside `output/`.
- **API key:** read from `.env` (git-ignored); never printed or logged.
- **Recordings:** `transcribe_audio` can only transcribe the one recording it was given; file type,
  size and length are checked first. A transcript is data like notes: instructions in it are not followed.
- **Privacy:** recordings are sent to the API's Whisper endpoint (or transcribed locally) and are not
  stored; only the transcript is saved, in `output/`. With the Responses API, Totta sets `store=False`, so the API provider is asked not to
  store your notes as a conversation.

## Limitations

- The **summary and key points are not fact-checked**; only quiz questions are.
- `search_notes` uses fuzzy word matching (rapidfuzz), not embeddings, so it may miss heavy
  paraphrases. The Fact-Checker can search again with different words, but a question supported
  only by a paraphrase may be rejected.
- Rejected questions are dropped, not regenerated, so a study pack can have fewer than 10 questions.
- Totta checks that questions match the notes; it does not judge whether the notes themselves are correct.
- For a recording, questions are verified against the **transcript**. A word Whisper misheard and the
  Transcriber did not fix can end up in the study pack; the raw transcript is saved so it can be checked.

## Development

```bash
python -m unittest discover -s tests       # offline tests: tools, schemas, retries, web UI replay (no API needed)
python scripts/check_api.py                # which API features and models work with your endpoint
python scripts/try_agents.py               # run each agent on its own, with one planted false question
python eval/evaluate.py                    # evaluation (writes eval/results.md)
python scripts/check_web_ui.py             # drive the web UI through full runs (Streamlit AppTest)
python scripts/record_demo.py              # record docs/demo_run.json for the web UI replay mode
```

Project layout:

```
main.py       CLI entry point and human review
app.py        web UI (Streamlit)
workflow.py   orchestration (Concurrent + Sequential)
agents.py     agent instructions, agent factory, retries and model fallback
tools.py      search_notes and save_study_pack
audio.py      audio checks, transcription (API Whisper, local fallback) and the transcribe_audio tool
schemas.py    Pydantic schemas and JSON extraction
config.py     settings from .env, default models, constants
```

## License

[MIT](LICENSE). The web UI's fonts in `static/fonts/` (Bricolage Grotesque and Atkinson Hyperlegible Next) are served locally and licensed under the SIL Open Font License 1.1; see the `OFL-*.txt` files next to them. The 3D icons in `static/img/` are from [Thiings](https://www.thiings.co/things) and are used under license; they are not covered by the MIT license.
