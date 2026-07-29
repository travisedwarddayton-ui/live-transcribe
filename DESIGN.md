# live-transcribe — design

Transcribe a call while it is happening, then summarise it with Claude Code and
file it in the lakehouse. Built 2026-07-29, first run against a live Bartholdi
call.

## The one hard constraint

**Capturing must not disturb the call.** PipeWire capture is shared, not
exclusive, so *adding* read streams is free. What breaks a call is re-routing:
creating a null sink, moving an existing stream, or changing the default
sink/source. This codebase never does any of those, and there is no code path
that can. The recorder only ever opens new read streams on nodes that are
already there.

Verified on the first live call: Chrome held the Scarlett and the analog sink
throughout, two extra readers ran on the same nodes, and all 16 graph links
stayed `[active]`.

## Shape

Three processes, deliberately separate, because they have three different
dependency sets and three different failure modes.

```
gui/app.py            GTK4 + libadwaita, system python3 (needs gi, nothing else)
  │  spawn/signal
  ├─> recorder/live_transcribe.py     whisper-env python (faster-whisper)
  │     writes  sessions/<id>.txt  .jsonl  .json
  │
  └─> graph/summarize_graph.py        lakehouse .venv python (langgraph, lancedb)
        └─> graph/embed_cpu.py        hivemind .venv python (sentence-transformers)
```

The GUI holds no model and no database driver. If whisper or the lakehouse
breaks, the GUI still opens and still lists what you already have.

## Recorder

`ffmpeg -f pulse` on two nodes: the default sink's `.monitor` (far end) and the
default source (you). `pactl` is not installed on this box but `pipewire-pulse`
is running, so the pulse indev works; node names and current defaults come from
`pw-dump`.

**Channel selection is measured, not assumed.** The Scarlett Solo in
surround-4.0 hands over two channels of which only c1 carries the mic (measured
idle: c0 rms 0.3, c1 rms 15.9), so a plain `-ac 1` average throws away 6 dB of
the only live channel. Instead the recorder probes the native channel count,
tracks a per-channel RMS, and averages only the channels within 12 dB of the
loudest. Real stereo keeps both channels; a dead channel is dropped. Nothing
about any specific device is hard-coded.

**Endpointing** is an energy gate over 20 ms frames with an adaptive noise floor,
500 ms of pre-roll so the first syllable survives, a 700 ms hangover to end an
utterance, and a 20 s hard flush so a monologue still lands in the file while it
is being spoken.

**Model**: faster-whisper `distil-large-v3`, int8, **CPU**. Same reason the CAO
whisper sidecar documents: the 4090 is full with Qwen resident, and evicting the
chat model to hear a meeting is self-defeating. Measured on this box:
RTF 0.08 (small) / 0.21 (distil-large-v3), so CPU keeps up with both streams.

**Language is forced, not detected.** On the first live run, auto-detect turned
English speech into fluent French and German nonsense — Whisper's detector is
unreliable on two-second utterances. So the GUI's Language control forces a
language, and each choice carries the model that transcribes it best. Measured
on this box, CPU int8, on synthesised Spanish and French plus real English:

| choice | model | RTF | note |
|---|---|---|---|
| English | `distil-large-v3` | 0.21 | English only, the default |
| Spanish | `large-v3` | 0.32 | verified end to end through the live tap |
| French | `large-v3` | 0.34 | verified end to end through the live tap |
| Auto-detect | `large-v3` | ~0.32 | detection is a vote, see below |
| Fast | `small` | 0.07 | garbled French: "Je voudrais faire le point" came back as "Je vous prefere le poids" |

Everything stays well ahead of real time on two simultaneous streams, so the
list is ordered by accuracy, not speed.

Auto-detect does not trust a single utterance. Each speaker's detected language
is a vote; once one wins three times at 70% or better it is pinned and every
later utterance from that speaker is decoded with it. That is what stops one
misdetected two-second reply from turning a paragraph into French.

## Session on disk

`~/live-transcribe/sessions/<id>/` where `id` is `YYYYmmdd-HHMMSS`:

| file | what |
|---|---|
| `transcript.txt` | what you read |
| `utterances.jsonl` | one JSON object per utterance: ts, speaker, text |
| `session.json` | metadata + lakehouse status |

Home, not `/mnt/projects`, so the Proton home sync backs it up.

## Summarise-and-file graph

LangGraph, five nodes, because each is a real step that can fail on its own and
be retried on its own:

```
load ──> summarize ──> embed ──> upsert ──> verify
```

- **load** reads the session, builds the transcript text, and derives
  `conversation_id = meeting:<sha256(transcript)[:16]>`.
- **summarize** pipes a prompt to `claude -p --output-format json` — Claude Code
  headless, not the API, matching how claude-face uses it. Returns title,
  summary, decisions, actions, participants.
- **embed** shells out to the hivemind venv for a 4096-d Qwen3-Embedding-8B
  vector on CPU, the same model, dtype and normalisation the rest of the
  Bartholdi table already uses. Mixing embedders inside one table would silently
  break semantic search, so this follows the as-built path exactly.
- **upsert** writes `lance/Bartholdi/conversations` with `channel='meeting'`,
  `merge_insert("conversation_id")`. Re-running updates in place: the id is a
  hash of the transcript, so the same call never becomes two rows.
- **verify** reads the row back and fails loudly if it is not there. A write
  that was never confirmed is not a write.

Nothing is destructive. It only ever adds or updates its own `meeting:` rows,
never touches the 63 existing email / whatsapp / voice_memo rows.

## Why Bartholdi

Chosen deliberately: `conversations` is already "one row per message, whatever
the channel", with email, whatsapp and voice_memo in it. A meeting is the same
shape, so it joins the engagement's existing semantic search for free. The cost
is that a non-Bartholdi call has no home yet — when that happens, add a tenant
and set `--db`, which is already a flag rather than a constant.
