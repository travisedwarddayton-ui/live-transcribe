# live-transcribe

Transcribe a call while you are in it, then summarise it with Claude Code and
file it in the lakehouse. Native GTK4 app, everything local except the summary.

**Capturing never disturbs the call.** The recorder only adds read streams to
PipeWire; it never creates a null sink, moves a stream, or changes a default.
See [DESIGN.md](DESIGN.md).

## Use it

Launch **Live Transcribe** from the GNOME app grid, or:

```bash
/mnt/projects/dev/live-transcribe/bin/live-transcribe
```

- **Language** forces what the transcriber expects to hear: English (default),
  Spanish, French, Auto-detect, or Fast. Each option picks the model that
  handles it best; see [DESIGN.md](DESIGN.md) for the measured cost of each.
- **Record** starts capturing the far end (the chosen sink's monitor) and your
  microphone. The transcript appears live as it is spoken.
- **Stop** closes the session.
- Pick any past session to read it.
- **Summarise + file** runs Claude Code over the transcript and upserts the
  result into `Bartholdi.conversations` with `channel='meeting'`. Sessions
  already filed carry a green tick.

Sessions live in `~/live-transcribe/sessions/<id>/` (so the Proton home sync
backs them up):

```
transcript.txt     what you read
utterances.jsonl   one JSON object per utterance
session.json       metadata, summary, lakehouse status
```

## Without the GUI

```bash
# what PipeWire currently has, and which are default
/mnt/projects/dev/whisper-env/bin/python recorder/live_transcribe.py --list-devices

# record (auto-picks the default sink monitor + default source)
/mnt/projects/dev/whisper-env/bin/python recorder/live_transcribe.py

# a Spanish or French call
/mnt/projects/dev/whisper-env/bin/python recorder/live_transcribe.py \
    --model large-v3 --language es        # or fr, de, it, pt, ...

# let it work the language out, voting per speaker
/mnt/projects/dev/whisper-env/bin/python recorder/live_transcribe.py \
    --model large-v3 --language ""

# summarise and file a session
/mnt/projects/Deathstar-Lakehouse/.venv/bin/python graph/summarize_graph.py \
    ~/live-transcribe/sessions/20260729-123655            # --dry-run to write nothing
```

## What it costs

Measured on this box (Ryzen 9800X3D, 4090 busy with the resident Qwen):

| step | where | time |
|---|---|---|
| transcription | CPU, faster-whisper int8 | RTF 0.21 (`distil-large-v3`), 0.08 (`small`) |
| summary | Claude Code headless, `sonnet` | ~1 min for a 9 minute call |
| embedding | CPU, Qwen3-Embedding-8B 4096-d | a few minutes, ~16 GB RAM |
| write | LanceDB `merge_insert` | instant |

The GPU is never touched. Nothing about the transcript leaves the box except
the text sent to Claude Code for the summary.

## Layout

```
recorder/live_transcribe.py   capture + faster-whisper      (whisper-env)
graph/summarize_graph.py      LangGraph: load>summarize>embed>upsert>verify
graph/embed_cpu.py            Qwen3-Embedding-8B on CPU     (hivemind venv)
gui/app.py                    GTK4 + libadwaita             (system python3)
tools/import_flatfile.py      import the pre-GUI flat transcript
```

## Known limits

- **One tenant.** Everything files into `Bartholdi`, chosen because
  `conversations` already holds email, whatsapp and voice memos for that
  engagement. A call for another client needs `--db <Tenant>`, which is a flag,
  not a constant, but the GUI does not yet expose it.
- **Two speakers, not diarised.** `you` is your microphone; `them` is every
  other voice mixed together. Telling apart three people on the far end would
  need diarisation, which is not here.
- **One language per session.** The Language control forces a single language
  for the whole recording. A call that genuinely switches between Spanish and
  English mid-sentence needs Auto-detect, which pins per speaker and so handles
  "they speak French, you speak English" but not one person alternating.
- **The embedder is heavy.** Qwen3-Embedding-8B on CPU takes minutes and ~16 GB.
  It is that model because the rest of the Bartholdi table uses it, and mixing
  embedders inside one table silently breaks semantic search.
