#!/usr/bin/env python3
"""Import the flat transcript.txt written by the first (pre-GUI) recorder.

The very first run appended every session to one file and used auto language
detection for the first few minutes, which turned some English speech into
French and German. Nothing is dropped here — the whole record is imported — but
the boundary is marked inline so a reader and a summariser both know which part
is suspect.

    python3 tools/import_flatfile.py ~/live-transcribe/transcript.txt \\
        --date 2026-07-29 --title "Bartholdi call"
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

LINE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s+(them|you)\s*:\s*(.*)$")
MARK = re.compile(r"^=== session (started|ended) (.+) ===$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD the file was recorded")
    ap.add_argument("--title", default="Imported call")
    ap.add_argument("--sessions", default="~/live-transcribe/sessions")
    ap.add_argument("--good-from", default="",
                    help="HH:MM:SS from which the pinned-language model was used")
    args = ap.parse_args()

    day = datetime.strptime(args.date, "%Y-%m-%d")
    raw = Path(args.path).expanduser().read_text(encoding="utf-8")

    utts, first, last = [], None, None
    for line in raw.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        at, speaker, text = m.groups()
        if not text.strip():
            continue
        ts = datetime.combine(day.date(), datetime.strptime(at, "%H:%M:%S").time())
        first = first or ts
        last = ts
        utts.append({"ts": round(ts.timestamp(), 2), "at": at,
                     "speaker": speaker, "text": text.strip(),
                     "suspect": bool(args.good_from and at < args.good_from)})

    if not utts:
        raise SystemExit("no transcript lines found")

    sid = first.strftime("%Y%m%d-%H%M%S")
    out = Path(args.sessions).expanduser() / sid
    out.mkdir(parents=True, exist_ok=True)

    lines, warned = [], False
    for u in utts:
        if u["suspect"] and not warned:
            lines.append("### NOTE: from here until "
                         f"{args.good_from} the recorder ran faster-whisper "
                         "'small' with automatic language detection, which "
                         "mislabelled some English speech as French or German. "
                         "Treat non-English lines below as mistranscription, "
                         "not as what was said.")
            warned = True
        if warned and not u["suspect"]:
            lines.append("### NOTE: from here the recorder ran distil-large-v3 "
                         "with the language pinned to English. Lines below are "
                         "the reliable part of the record.")
            warned = False
        lines.append(f"[{u['at']}] {u['speaker']:<4}: {u['text']}")

    (out / "transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "utterances.jsonl", "w", encoding="utf-8") as fh:
        for u in utts:
            fh.write(json.dumps(u) + "\n")

    meta = {
        "id": sid,
        "title": args.title,
        "started_at": first.astimezone().isoformat(timespec="seconds"),
        "ended_at": last.astimezone().isoformat(timespec="seconds"),
        "secs": round((last - first).total_seconds(), 1),
        "lines": len(utts),
        "lines_them": sum(1 for u in utts if u["speaker"] == "them"),
        "lines_you": sum(1 for u in utts if u["speaker"] == "you"),
        "status": "done",
        "model": "small -> distil-large-v3",
        "language": "auto -> en",
        "far_source": "alsa_output.pci-0000_10_00.6.analog-stereo.monitor",
        "near_source": "alsa_input.usb-Focusrite_Scarlett_Solo_4th_Gen"
                       "_S1EV8RR360EF14-00.analog-surround-40",
        "imported_from": str(Path(args.path).expanduser()),
        "lakehouse": None,
    }
    (out / "session.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"session": str(out), **{k: meta[k] for k in
                                              ("lines", "secs", "started_at")}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
