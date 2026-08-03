#!/usr/bin/env python3
"""Summarise a recorded session with Claude Code and file it in the lakehouse.

    load ──> summarize ──> embed ──> upsert ──> verify

A LangGraph rather than a script because each step fails differently and is
worth retrying on its own: Claude Code can be logged out, the 8B embedder can be
starved of RAM, and a Lance write can lose a race. Keeping them as nodes means
the failing one is named in the output instead of a stack trace.

Idempotent. `conversation_id` is a hash of the transcript, so re-running updates
the same row rather than making a second one, and it only ever touches its own
`meeting:` rows — never the email / whatsapp / voice_memo rows beside them.

Run with the lakehouse venv (langgraph + lancedb):
    /mnt/projects/Deathstar-Lakehouse/.venv/bin/python graph/summarize_graph.py \
        ~/live-transcribe/sessions/20260729-124003
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import lancedb
import pyarrow as pa
from langgraph.graph import END, StateGraph

LAKEHOUSE = Path("/mnt/projects/Deathstar-Lakehouse")
EMBED_PY = Path("/mnt/projects/dev/hivemind/.venv/bin/python")
EMBED_SCRIPT = Path(__file__).resolve().parent / "embed_cpu.py"
DIM = 4096
TABLE = "conversations"

PROMPT = """You are summarising a meeting transcript that was captured live by \
a local speech-to-text tool. It is machine transcription, so expect garbled \
names, missing words and the occasional wrong homophone. Do not repair quotes \
you cannot support; if a name is uncertain, say so.

Two speakers are labelled: `you` is the person whose microphone was recorded \
(Travis Dayton), `them` is everyone else on the call, mixed together.

Return ONLY a JSON object, no prose around it, no code fence, with keys:
  "title"        short specific title, max 70 chars, no date
  "summary_md"   markdown summary of what was actually said, 150-400 words
  "decisions"    list of strings: decisions actually reached
  "actions"      list of {"who": str, "what": str} committed to on the call
  "participants" list of strings: who was on the call, "unknown" if unclear
  "topics"       list of short topic tags
  "confidence"   "high" | "medium" | "low", how legible the transcript was

TRANSCRIPT
----------
"""


class State(TypedDict, total=False):
    session_dir: str
    db: str
    claude_model: str
    dry_run: bool
    meta: dict
    transcript: str
    utterances: list
    conversation_id: str
    summary: dict
    vector: list
    rows_before: int
    result: dict
    error: str
    failed_node: str


def _fail(state: State, node: str, msg: str) -> State:
    return {**state, "error": msg, "failed_node": node}


# --------------------------------------------------------------------------

def load(state: State) -> State:
    d = Path(state["session_dir"]).expanduser()
    meta_p, txt_p, jl_p = d / "session.json", d / "transcript.txt", d / "utterances.jsonl"
    if not txt_p.exists():
        return _fail(state, "load", f"no transcript at {txt_p}")

    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"id": d.name}
    transcript = txt_p.read_text(encoding="utf-8").strip()
    if not transcript:
        return _fail(state, "load", "transcript is empty")

    utts = []
    if jl_p.exists():
        for line in jl_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    utts.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    digest = hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:24]
    return {**state, "meta": meta, "transcript": transcript, "utterances": utts,
            "conversation_id": f"meeting:{digest}"}


def summarize(state: State) -> State:
    """Claude Code headless. Not the API: this box drives the CLI, like claude-face."""
    prompt = PROMPT + state["transcript"]
    cmd = ["claude", "-p", "--output-format", "json",
           "--model", state.get("claude_model", "sonnet")]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              timeout=600, cwd=str(Path(__file__).resolve().parent))
    except subprocess.TimeoutExpired:
        return _fail(state, "summarize", "claude -p timed out after 600s")
    if proc.returncode != 0:
        return _fail(state, "summarize",
                     f"claude -p exited {proc.returncode}: {proc.stderr.strip()[:400]}")

    try:
        envelope = json.loads(proc.stdout)
        text = envelope.get("result", "") if isinstance(envelope, dict) else str(envelope)
    except json.JSONDecodeError:
        text = proc.stdout

    # The model was asked for bare JSON; be tolerant of a fence anyway.
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return _fail(state, "summarize", f"no JSON in claude output: {text[:300]}")
    try:
        summary = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        return _fail(state, "summarize", f"claude returned invalid JSON: {exc}")

    if not summary.get("summary_md"):
        return _fail(state, "summarize", "claude returned no summary_md")
    return {**state, "summary": summary}


def embed(state: State) -> State:
    s = state["summary"]
    # Embed what a search would look for: the title and the summary, then as
    # much transcript as the model's window usefully carries.
    text = "\n\n".join([
        s.get("title", ""), s.get("summary_md", ""), state["transcript"][:6000],
    ]).strip()
    try:
        proc = subprocess.run([str(EMBED_PY), str(EMBED_SCRIPT)],
                              input=json.dumps([text]), capture_output=True,
                              text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return _fail(state, "embed", "embedder timed out after 1800s")
    if proc.returncode != 0:
        return _fail(state, "embed", f"embedder exited {proc.returncode}: "
                                     f"{proc.stderr.strip()[-400:]}")
    try:
        vecs = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return _fail(state, "embed", f"embedder output not JSON: {proc.stdout[:200]}")
    if not vecs or len(vecs[0]) != DIM:
        return _fail(state, "embed", f"expected one {DIM}-d vector, got "
                                     f"{len(vecs)} x {len(vecs[0]) if vecs else 0}")
    return {**state, "vector": vecs[0]}


def _row(state: State) -> dict:
    meta, s = state["meta"], state["summary"]
    started = meta.get("started_at") or datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        ts = datetime.fromisoformat(started).timestamp()
    except ValueError:
        ts = time.time()

    actions = "\n".join(f"- {a.get('who', '?')}: {a.get('what', '')}"
                        for a in s.get("actions", []) if isinstance(a, dict))
    decisions = "\n".join(f"- {d}" for d in s.get("decisions", []))
    body_clean = s.get("summary_md", "")
    if decisions:
        body_clean += "\n\n## Decisions\n" + decisions
    if actions:
        body_clean += "\n\n## Actions\n" + actions

    notes = (
        f"Live meeting transcript captured by live-transcribe "
        f"(/mnt/projects/dev/live-transcribe) on {meta.get('started_at', '?')}. "
        f"faster-whisper {meta.get('model', '?')}, CPU int8, language "
        f"{meta.get('language', '?')}. Read-only PipeWire tap: far end from "
        f"{meta.get('far_source') or 'n/a'}, microphone from "
        f"{meta.get('near_source') or 'n/a'}; the call itself was never re-routed. "
        f"'you' is Travis, 'them' is every other voice mixed. Summary by Claude "
        f"Code headless ({state.get('claude_model', 'sonnet')}), transcript "
        f"confidence reported as {s.get('confidence', 'unknown')}. Session "
        f"{meta.get('id', '?')}."
    )

    return {
        "conversation_id": state["conversation_id"],
        "channel": "meeting",
        "source": "live-transcribe",
        "message_id": "",
        "occurred_at": started,
        "ts": float(ts),
        "subject": s.get("title", meta.get("title", "Meeting")),
        "thread_key": s.get("title", meta.get("title", "Meeting")),
        "from_addr": "",
        "from_name": ", ".join(s.get("participants", [])) or "unknown",
        "to_addrs": "",
        "cc_addrs": "",
        "in_reply_to": "",
        "folders": "",
        "attachments": "",
        "body": state["transcript"],
        "body_clean": body_clean,
        "media_filename": "",
        "media_sha256": "",
        "media_bytes": 0,
        "media": None,
        "duration_sec": float(meta.get("secs") or 0.0),
        "segments": json.dumps(state.get("utterances", [])),
        "notes": notes,
        "vector": state["vector"],
        # Bookkeeping columns added to `conversations` by the Bartholdi mail
        # poll (Deathstar-Lakehouse/etl/bartholdi_mail_graph.py). This row is
        # embedded inline above, so it is never pending. The sha is left empty:
        # nothing re-embeds meeting rows, and an empty value reads as "unknown"
        # rather than claiming a hash we did not compute.
        "embed_state": "embedded",
        "embed_text_sha": "",
        "embed_device": "cpu",
    }


def upsert(state: State) -> State:
    if state.get("dry_run"):
        return {**state, "rows_before": -1}
    try:
        db = lancedb.connect(LAKEHOUSE / "lance" / state["db"])
        tbl = db.open_table(TABLE)
    except Exception as exc:
        return _fail(state, "upsert", f"cannot open {state['db']}.{TABLE}: {exc}")

    before = tbl.count_rows()
    row = _row(state)
    try:
        arrow = pa.Table.from_pylist([row], schema=tbl.schema)
        (tbl.merge_insert("conversation_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(arrow))
    except Exception as exc:
        return _fail(state, "upsert", f"merge_insert failed: {exc}")
    return {**state, "rows_before": before}


def verify(state: State) -> State:
    """A write that was never read back is not a write."""
    if state.get("dry_run"):
        return {**state, "result": {"ok": True, "dry_run": True,
                                    "conversation_id": state["conversation_id"],
                                    "summary": state["summary"]}}
    db = lancedb.connect(LAKEHOUSE / "lance" / state["db"])
    tbl = db.open_table(TABLE)
    after = tbl.count_rows()
    if after < state["rows_before"]:
        return _fail(state, "verify",
                     f"row count went DOWN {state['rows_before']} -> {after}")

    cid = state["conversation_id"].replace("'", "''")
    got = (tbl.search().where(f"conversation_id = '{cid}'")
              .limit(1).select(["conversation_id", "subject"]).to_list())
    if not got:
        return _fail(state, "verify", f"{state['conversation_id']} not readable after write")

    return {**state, "result": {
        "ok": True,
        "conversation_id": state["conversation_id"],
        "db": state["db"],
        "table": TABLE,
        "subject": got[0].get("subject", ""),
        "rows_before": state["rows_before"],
        "rows_after": after,
        "inserted": after > state["rows_before"],
        "summary": state["summary"],
    }}


def _route(state: State) -> str:
    return "fail" if state.get("error") else "ok"


def build_graph():
    g = StateGraph(State)
    for name, fn in (("load", load), ("summarize", summarize), ("embed", embed),
                     ("upsert", upsert), ("verify", verify)):
        g.add_node(name, fn)
    g.set_entry_point("load")
    for src, nxt in (("load", "summarize"), ("summarize", "embed"),
                     ("embed", "upsert"), ("upsert", "verify")):
        g.add_conditional_edges(src, _route, {"ok": nxt, "fail": END})
    g.add_edge("verify", END)
    return g.compile()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--db", default="Bartholdi")
    ap.add_argument("--claude-model", default="sonnet")
    ap.add_argument("--dry-run", action="store_true",
                    help="summarise and embed but write nothing")
    args = ap.parse_args()

    final = build_graph().invoke({
        "session_dir": args.session_dir, "db": args.db,
        "claude_model": args.claude_model, "dry_run": args.dry_run,
    })

    if final.get("error"):
        out = {"ok": False, "failed_node": final.get("failed_node"),
               "error": final["error"]}
    else:
        out = final["result"]

    # Record the outcome next to the session so the GUI does not have to guess.
    sess = Path(args.session_dir).expanduser() / "session.json"
    if sess.exists() and not args.dry_run:
        try:
            meta = json.loads(sess.read_text())
            meta["lakehouse"] = {
                "ok": out.get("ok", False),
                "db": args.db, "table": TABLE,
                "conversation_id": out.get("conversation_id"),
                "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "error": out.get("error"),
            }
            if out.get("ok"):
                meta["summary"] = out.get("summary", {})
                meta["title"] = out.get("summary", {}).get("title") or meta.get("title")
            sess.write_text(json.dumps(meta, indent=2))
        except Exception as exc:
            out["session_json_error"] = repr(exc)

    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
