#!/usr/bin/env python3
"""
Transcribe a live call without disturbing it.

READ-ONLY BY CONSTRUCTION
    PipeWire capture is shared, not exclusive, so this only ever *adds* read
    streams to the graph: the default sink's monitor (the far end) and the
    default source (you). It never creates a null sink, never moves an existing
    stream, and never changes a default. Re-routing is the thing that breaks a
    live call; there is no code path here that can do it.

Run with the whisper env:
    /mnt/projects/dev/whisper-env/bin/python recorder/live_transcribe.py

See DESIGN.md for why CPU, why the language is pinned, and why channels are
selected by measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from io import BytesIO
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/projects/cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402

RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1000

PREROLL_FRAMES = 25          # 500 ms kept before speech is detected
HANGOVER_MS = 700            # silence that ends an utterance
MIN_SPEECH_MS = 300          # shorter than this is a click, not a word
MAX_SEGMENT_S = 20           # flush long monologues while they are being spoken
MIN_GATE = 60.0              # absolute floor for the energy gate, s16 RMS
CHANNEL_WINDOW_DB = 12.0     # channels within this of the loudest are mixed in

stop = threading.Event()


def log(msg: str) -> None:
    print(f"[live-transcribe] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# device discovery
# --------------------------------------------------------------------------

def pw_nodes() -> list[dict]:
    """Audio sinks and sources currently in the PipeWire graph."""
    try:
        raw = subprocess.run(["pw-dump"], capture_output=True, text=True,
                             timeout=10).stdout
        objs = json.loads(raw)
    except Exception as exc:
        log(f"pw-dump failed: {exc!r}")
        return []
    out = []
    for o in objs:
        if o.get("type") != "PipeWire:Interface:Node":
            continue
        p = o.get("info", {}).get("props", {})
        cls = p.get("media.class", "")
        if cls not in ("Audio/Sink", "Audio/Source"):
            continue
        out.append({
            "id": o["id"],
            "kind": "sink" if cls == "Audio/Sink" else "source",
            "name": p.get("node.name", ""),
            "description": p.get("node.description") or p.get("node.nick") or "",
        })
    return out


def pw_defaults() -> dict:
    """The sink and source PipeWire is currently defaulting to."""
    defaults = {}
    try:
        objs = json.loads(subprocess.run(["pw-dump"], capture_output=True,
                                         text=True, timeout=10).stdout)
    except Exception:
        return defaults
    for o in objs:
        if o.get("type") != "PipeWire:Interface:Metadata":
            continue
        if o.get("props", {}).get("metadata.name") != "default":
            continue
        for entry in o.get("metadata", []):
            key, val = entry.get("key", ""), entry.get("value")
            if key in ("default.audio.sink", "default.audio.source"):
                if isinstance(val, dict):
                    val = val.get("name")
                if isinstance(val, str) and val:
                    defaults[key.split(".")[-1]] = val
    return defaults


def resolve_sources(far: str, near: str) -> tuple[str, str]:
    """Turn 'auto' into concrete pulse node names, without changing anything."""
    nodes = pw_nodes()
    d = pw_defaults()

    if far == "auto":
        sink = d.get("sink")
        if not sink or sink.startswith("auto_null"):
            # No usable default recorded: prefer a real sink over the dummy.
            sinks = [n for n in nodes if n["kind"] == "sink"
                     and not n["name"].startswith("auto_null")]
            sink = sinks[0]["name"] if sinks else None
        if not sink:
            raise SystemExit("no audio sink found to monitor")
        far = f"{sink}.monitor"

    if near == "auto":
        src = d.get("source")
        if not src:
            srcs = [n for n in nodes if n["kind"] == "source"
                    and not n["name"].endswith(".monitor")]
            src = srcs[0]["name"] if srcs else None
        if not src:
            raise SystemExit("no audio source found to capture")
        near = src

    return far, near


def probe_channels(source: str) -> int:
    """Native channel count, measured rather than assumed."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-f", "pulse", "-i", source, "-t", "0.3", "-f", "wav", "-"],
            capture_output=True, timeout=15).stdout
        with wave.open(BytesIO(out)) as w:
            return max(1, w.getnchannels())
    except Exception as exc:
        log(f"channel probe failed for {source}: {exc!r}, assuming 1")
        return 1


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------

class Capture(threading.Thread):
    """One PipeWire node -> speech segments, with no effect on the node."""

    def __init__(self, label: str, source: str, out_q: "queue.Queue"):
        super().__init__(daemon=True, name=f"cap-{label}")
        self.label = label
        self.source = source
        self.channels = 1
        self.out_q = out_q

    def _spawn(self) -> subprocess.Popen:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-f", "pulse", "-i", self.source,
               "-ac", str(self.channels), "-ar", str(RATE), "-f", "s16le", "-"]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def run(self) -> None:
        self.channels = probe_channels(self.source)
        log(f"{self.label}: {self.source} ({self.channels}ch)")
        while not stop.is_set():
            proc = None
            try:
                proc = self._spawn()
                self._pump(proc)
            except Exception as exc:
                log(f"{self.label}: capture error {exc!r}")
            finally:
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if stop.is_set():
                break
            log(f"{self.label}: capture ended, restarting in 2s")
            stop.wait(2)

    def _mono(self, frame: np.ndarray, ch_rms: np.ndarray) -> np.ndarray:
        """Average only the channels that actually carry signal.

        A dead channel (the Scarlett's c0) would otherwise halve the level of
        the one live channel, while genuine stereo must keep both.
        """
        if frame.shape[1] == 1:
            return frame[:, 0]
        peak = float(ch_rms.max())
        if peak <= 0:
            return frame.mean(axis=1)
        keep = ch_rms >= peak / (10 ** (CHANNEL_WINDOW_DB / 20.0))
        if not keep.any():
            return frame.mean(axis=1)
        return frame[:, keep].mean(axis=1)

    def _pump(self, proc: subprocess.Popen) -> None:
        nch = self.channels
        frame_bytes = FRAME_SAMPLES * 2 * nch

        preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        seg: list[np.ndarray] = []
        in_speech = False
        silence_ms = 0
        speech_ms = 0
        floor = 60.0                       # adaptive noise floor, s16 RMS
        ch_rms = np.full(nch, 1.0)         # per-channel EMA, drives channel pick

        while not stop.is_set():
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break

            block = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
            block = block.reshape(-1, nch)

            inst = np.sqrt(np.mean(block * block, axis=0))
            ch_rms = 0.95 * ch_rms + 0.05 * inst

            mono = self._mono(block, ch_rms)
            rms = float(np.sqrt(np.mean(mono * mono)) or 0.0)

            if not in_speech:
                # Track the room/line noise only while nobody is talking.
                floor = 0.98 * floor + 0.02 * rms
            gate = max(floor * 3.5, MIN_GATE)

            if rms > gate:
                if not in_speech:
                    in_speech = True
                    seg = list(preroll)
                    speech_ms = 0
                seg.append(mono)
                speech_ms += FRAME_MS
                silence_ms = 0
            else:
                preroll.append(mono)
                if in_speech:
                    seg.append(mono)
                    silence_ms += FRAME_MS

            seg_s = len(seg) * FRAME_MS / 1000.0
            if in_speech and (silence_ms >= HANGOVER_MS or seg_s >= MAX_SEGMENT_S):
                if speech_ms >= MIN_SPEECH_MS:
                    audio = np.concatenate(seg) / 32768.0
                    self.out_q.put((self.label, time.time(), audio.astype(np.float32)))
                in_speech = False
                silence_ms = 0
                seg = []


# --------------------------------------------------------------------------
# session on disk
# --------------------------------------------------------------------------

class Session:
    """A session is a directory, written incrementally so a crash keeps it."""

    def __init__(self, root: Path, title: str, meta: dict):
        self.dir = root
        self.dir.mkdir(parents=True, exist_ok=True)
        self.txt = open(self.dir / "transcript.txt", "a", buffering=1, encoding="utf-8")
        self.jsonl = open(self.dir / "utterances.jsonl", "a", buffering=1, encoding="utf-8")
        self.meta_path = self.dir / "session.json"
        self.meta = {
            "id": self.dir.name,
            "title": title,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "ended_at": None,
            "secs": 0.0,
            "lines": 0,
            "lines_them": 0,
            "lines_you": 0,
            "status": "recording",
            "lakehouse": None,
            **meta,
        }
        self._t0 = time.time()
        self._flush_meta()

    def _flush_meta(self) -> None:
        self.meta["secs"] = round(time.time() - self._t0, 1)
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=2))
        tmp.replace(self.meta_path)

    def add(self, label: str, ts: float, text: str, lang: str) -> str:
        stamp = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        line = f"[{stamp}] {label:<4}: {text}"
        self.txt.write(line + "\n")
        self.jsonl.write(json.dumps({
            "ts": round(ts, 2), "at": stamp, "speaker": label,
            "text": text, "lang": lang,
        }) + "\n")
        self.meta["lines"] += 1
        self.meta[f"lines_{label}"] = self.meta.get(f"lines_{label}", 0) + 1
        self._flush_meta()
        return line

    def close(self, status: str = "done") -> None:
        self.meta["ended_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        self.meta["status"] = status
        self._flush_meta()
        self.txt.close()
        self.jsonl.close()


# --------------------------------------------------------------------------

def transcriber(out_q: "queue.Queue", session: Session, model_name: str,
                threads: int, language: str | None) -> None:
    from faster_whisper import WhisperModel

    t0 = time.time()
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         cpu_threads=threads)
    log(f"model={model_name} device=cpu int8 threads={threads} "
        f"loaded in {time.time() - t0:.2f}s")
    print("[live-transcribe] ready", file=sys.stderr, flush=True)

    # Only used when no language was forced. Whisper's detector is unreliable
    # on two-second utterances -- on the first live run it rendered English
    # speech as fluent French -- so detection is treated as a vote rather than
    # an answer. Once one language clearly wins for a speaker it is pinned, and
    # every later utterance from them is decoded with it.
    votes: dict[str, dict[str, int]] = {}
    locked: dict[str, str] = {}

    while not (stop.is_set() and out_q.empty()):
        try:
            label, ts, audio = out_q.get(timeout=0.5)
        except queue.Empty:
            continue
        use_lang = language or locked.get(label)
        try:
            segments, info = model.transcribe(
                audio, language=use_lang, beam_size=1, vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        except Exception as exc:
            log(f"transcribe failed: {exc!r}")
            continue
        if not text:
            continue

        lang = use_lang or (getattr(info, "language", "") or "")
        if not use_lang and lang:
            v = votes.setdefault(label, {})
            v[lang] = v.get(lang, 0) + 1
            total = sum(v.values())
            top, count = max(v.items(), key=lambda kv: kv[1])
            if count >= 3 and count / total >= 0.7:
                locked[label] = top
                session.meta.setdefault("language_locked", {})[label] = top
                log(f"{label}: language locked to {top} ({count}/{total})")

        print(session.add(label, ts, text, lang), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=os.path.expanduser("~/live-transcribe/sessions"))
    ap.add_argument("--title", default="")
    ap.add_argument("--far", default="auto", help="pulse node for the far end")
    ap.add_argument("--near", default="auto", help="pulse node for your mic")
    ap.add_argument("--streams", default="them,you")
    ap.add_argument("--model", default="distil-large-v3")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--language", default="en",
                    help="pinned language; empty auto-detects (unreliable on "
                         "short utterances, see DESIGN.md)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        d = pw_defaults()
        for n in pw_nodes():
            star = ""
            if n["kind"] == "sink" and n["name"] == d.get("sink"):
                star = " *default"
            if n["kind"] == "source" and n["name"] == d.get("source"):
                star = " *default"
            print(json.dumps({**n, "default": bool(star)}))
        return 0

    far, near = resolve_sources(args.far, args.near)
    wanted = [s.strip() for s in args.streams.split(",") if s.strip()]

    sid = datetime.now().strftime("%Y%m%d-%H%M%S")
    session = Session(
        Path(args.sessions).expanduser() / sid,
        args.title or f"Call {datetime.now():%d %b %Y %H:%M}",
        {"model": args.model, "language": args.language or "auto",
         "far_source": far if "them" in wanted else None,
         "near_source": near if "you" in wanted else None},
    )
    print(f"[live-transcribe] session {session.dir}", file=sys.stderr, flush=True)

    def _sig(*_):
        stop.set()
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    out_q: queue.Queue = queue.Queue()
    for label, source in (("them", far), ("you", near)):
        if label in wanted:
            Capture(label, source, out_q).start()

    try:
        transcriber(out_q, session, args.model, args.threads, args.language or None)
        session.close("done")
    except Exception:
        session.close("failed")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
