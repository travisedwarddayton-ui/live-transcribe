#!/usr/bin/env python3
"""Live Transcribe — GTK4/libadwaita front end.

Native GNOME app: start and stop the recorder, watch the transcript arrive
live, browse past sessions, and file one into the lakehouse with a Claude Code
summary.

Deliberately dependency-free beyond PyGObject. The models and the database
drivers live in the recorder and the graph, each in its own venv, so if whisper
or the lakehouse is broken this window still opens and still shows you
everything you have already recorded.

    python3 gui/app.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk, Pango  # noqa: E402

APP_ID = "ai.realtimedata.LiveTranscribe"
PROJECT = Path(__file__).resolve().parent.parent
RECORDER = PROJECT / "recorder" / "live_transcribe.py"
GRAPH = PROJECT / "graph" / "summarize_graph.py"
WHISPER_PY = "/mnt/projects/dev/whisper-env/bin/python"
LAKEHOUSE_PY = "/mnt/projects/Deathstar-Lakehouse/.venv/bin/python"
SESSIONS = Path(os.path.expanduser("~/live-transcribe/sessions"))

# Forcing the language is the default because Whisper's detector is unreliable
# on short utterances. Each choice carries the model that transcribes it best,
# with the real-time factor measured on this box (CPU, int8):
#
#   distil-large-v3  English only, RTF 0.21
#   large-v3         multilingual, RTF 0.30-0.34 on English, Spanish and French
#   small            multilingual, RTF 0.07, but it garbled French in testing
#                    ("Je voudrais faire le point" -> "Je vous prefere le poids")
#
# Every option stays comfortably ahead of real time on two live streams, so the
# list is ordered by accuracy rather than speed.
LANGUAGES = [
    ("English", "en", "distil-large-v3", "forced · fastest, English only"),
    ("Spanish", "es", "large-v3", "forced · large-v3"),
    ("French", "fr", "large-v3", "forced · large-v3"),
    ("Auto-detect", "", "large-v3", "votes per speaker, pins after 3 utterances"),
    ("Fast (any language)", "", "small", "small · least accurate, lowest load"),
]


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_sessions() -> list[dict]:
    """Every session on disk, newest first. Never raises on a half-written one."""
    out = []
    if not SESSIONS.exists():
        return out
    for d in sorted(SESSIONS.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        meta_p = d / "session.json"
        meta = {"id": d.name, "title": d.name, "status": "unknown"}
        if meta_p.exists():
            try:
                meta.update(json.loads(meta_p.read_text()))
            except Exception:
                pass
        meta["dir"] = str(d)
        meta["has_text"] = (d / "transcript.txt").exists()
        out.append(meta)
    return out


def human_secs(s: float | None) -> str:
    s = int(s or 0)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def human_when(meta: dict) -> str:
    raw = meta.get("started_at")
    if not raw:
        return meta.get("id", "")
    try:
        return datetime.fromisoformat(raw).strftime("%a %d %b %Y, %H:%M")
    except ValueError:
        return raw


def list_devices() -> tuple[list[dict], list[dict]]:
    """Ask the recorder what is in the PipeWire graph. Read-only."""
    try:
        proc = subprocess.run([WHISPER_PY, str(RECORDER), "--list-devices"],
                              capture_output=True, text=True, timeout=20)
        nodes = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
    except Exception:
        return [], []
    sinks = [n for n in nodes if n["kind"] == "sink"
             and not n["name"].startswith("auto_null")]
    sources = [n for n in nodes if n["kind"] == "source"
               and not n["name"].endswith(".monitor")]
    sinks.sort(key=lambda n: not n.get("default"))
    sources.sort(key=lambda n: not n.get("default"))
    return sinks, sources


# --------------------------------------------------------------------------
# recorder process
# --------------------------------------------------------------------------

class Recorder:
    """Owns the recorder subprocess. Knows nothing about widgets."""

    def __init__(self, on_session, on_ready, on_exit):
        self.proc: subprocess.Popen | None = None
        self.session_dir: Path | None = None
        self._on_session = on_session
        self._on_ready = on_ready
        self._on_exit = on_exit

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, far: str, near: str, model: str, language: str, title: str) -> None:
        if self.running:
            return
        self.session_dir = None
        cmd = [WHISPER_PY, str(RECORDER),
               "--sessions", str(SESSIONS),
               "--far", far, "--near", near,
               "--model", model, "--language", language]
        if title:
            cmd += ["--title", title]
        env = dict(os.environ, XDG_RUNTIME_DIR=os.environ.get(
            "XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True,
                                     env=env, start_new_session=True)
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        proc = self.proc
        assert proc and proc.stderr
        for line in proc.stderr:
            line = line.strip()
            if line.startswith("[live-transcribe] session "):
                self.session_dir = Path(line.split("session ", 1)[1])
                GLib.idle_add(self._on_session, self.session_dir)
            elif line.endswith("ready"):
                GLib.idle_add(self._on_ready)
        proc.wait()
        GLib.idle_add(self._on_exit, proc.returncode)

    def stop(self) -> None:
        """SIGTERM so the recorder closes the session file cleanly."""
        if not self.running:
            return
        try:
            self.proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------

class Window(Adw.ApplicationWindow):

    def __init__(self, app):
        super().__init__(application=app, title="Live Transcribe",
                         default_width=1180, default_height=780)

        self.sessions: list[dict] = []
        self.selected: dict | None = None
        self.busy: set[str] = set()
        self._tail_offset = 0
        self._live_dir: Path | None = None
        self._t0 = 0.0
        self._pulse = 0

        self.recorder = Recorder(self._on_session_started, self._on_ready,
                                 self._on_recorder_exit)

        self.toasts = Adw.ToastOverlay()
        split = Adw.NavigationSplitView(min_sidebar_width=320, max_sidebar_width=400)
        split.set_sidebar(Adw.NavigationPage(title="Sessions", child=self._build_sidebar()))
        split.set_content(Adw.NavigationPage(title="Transcript", child=self._build_content()))
        self.toasts.set_child(split)
        self.set_content(self.toasts)

        self.refresh_devices()
        self.refresh_sessions()
        GLib.timeout_add_seconds(1, self._tick)

    # -- sidebar ---------------------------------------------------------

    def _build_sidebar(self) -> Gtk.Widget:
        tv = Adw.ToolbarView()
        header = Adw.HeaderBar()

        self.record_btn = Gtk.Button()
        self.record_btn.set_child(Adw.ButtonContent(icon_name="media-record-symbolic",
                                                    label="Record"))
        self.record_btn.add_css_class("suggested-action")
        self.record_btn.connect("clicked", self._on_record_clicked)
        header.pack_start(self.record_btn)

        refresh = Gtk.Button(icon_name="view-refresh-symbolic",
                             tooltip_text="Rescan sessions")
        refresh.connect("clicked", lambda *_: self.refresh_sessions())
        header.pack_end(refresh)
        tv.add_top_bar(header)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        self.status_label = Gtk.Label(xalign=0, margin_start=12, margin_end=12,
                                      margin_top=8, margin_bottom=8, wrap=True)
        self.status_label.add_css_class("dim-label")
        box.append(self.status_label)

        devices = Adw.PreferencesGroup(margin_start=8, margin_end=8, margin_bottom=8)
        self.far_row = Adw.ComboRow(title="Far end", subtitle="monitored, never re-routed")
        self.near_row = Adw.ComboRow(title="Microphone")
        self.language_row = Adw.ComboRow(title="Language")
        self.language_row.set_model(Gtk.StringList.new([l[0] for l in LANGUAGES]))
        self.language_row.set_subtitle(LANGUAGES[0][3])
        self.language_row.connect("notify::selected", self._on_language_changed)
        for r in (self.far_row, self.near_row, self.language_row):
            devices.add(r)
        box.append(devices)

        self.session_list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.SINGLE)
        self.session_list.add_css_class("navigation-sidebar")
        self.session_list.connect("row-selected", self._on_row_selected)
        scroll = Gtk.ScrolledWindow(vexpand=True)
        scroll.set_child(self.session_list)
        box.append(scroll)

        tv.set_content(box)
        return tv

    # -- content ---------------------------------------------------------

    def _build_content(self) -> Gtk.Widget:
        tv = Adw.ToolbarView()
        header = Adw.HeaderBar()
        self.title_widget = Adw.WindowTitle(title="Live Transcribe",
                                            subtitle="read-only PipeWire tap")
        header.set_title_widget(self.title_widget)

        self.summarize_btn = Gtk.Button()
        self.summarize_btn.set_child(Adw.ButtonContent(
            icon_name="document-send-symbolic", label="Summarise + file"))
        self.summarize_btn.set_sensitive(False)
        self.summarize_btn.set_tooltip_text(
            "Claude Code summary, then upsert into Bartholdi.conversations")
        self.summarize_btn.connect("clicked", self._on_summarize_clicked)
        header.pack_end(self.summarize_btn)

        self.open_btn = Gtk.Button(icon_name="folder-symbolic",
                                   tooltip_text="Open session folder")
        self.open_btn.set_sensitive(False)
        self.open_btn.connect("clicked", self._on_open_folder)
        header.pack_end(self.open_btn)
        tv.add_top_bar(header)

        self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE)
        self.stack.add_named(Adw.StatusPage(
            icon_name="audio-input-microphone-symbolic",
            title="Nothing selected",
            description="Press Record to capture the call you are in, or pick a "
                        "past session. Recording only adds read streams; your "
                        "call is never re-routed."), "empty")

        detail = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.summary_group = Adw.PreferencesGroup(margin_start=14, margin_end=14,
                                                  margin_top=14)
        self.summary_row = Adw.ActionRow(title="Not filed yet",
                                         subtitle="No lakehouse row for this session")
        self.summary_group.add(self.summary_row)
        detail.append(self.summary_group)

        self.text = Gtk.TextView(editable=False, cursor_visible=False,
                                 wrap_mode=Gtk.WrapMode.WORD_CHAR,
                                 left_margin=14, right_margin=14,
                                 top_margin=10, bottom_margin=10)
        self.text.set_monospace(True)
        self.text_scroll = Gtk.ScrolledWindow(vexpand=True)
        self.text_scroll.set_child(self.text)
        detail.append(self.text_scroll)

        self.progress = Gtk.ProgressBar(visible=False)
        detail.append(self.progress)

        self.stack.add_named(detail, "detail")
        self.stack.set_visible_child_name("empty")
        tv.set_content(self.stack)
        return tv

    # -- devices / sessions ----------------------------------------------

    def refresh_devices(self) -> None:
        def work():
            sinks, sources = list_devices()
            GLib.idle_add(self._apply_devices, sinks, sources)
        threading.Thread(target=work, daemon=True).start()

    def _apply_devices(self, sinks: list[dict], sources: list[dict]) -> None:
        self._sinks, self._sources = sinks, sources
        self.far_row.set_model(Gtk.StringList.new(
            [s["description"] or s["name"] for s in sinks] or ["none found"]))
        self.near_row.set_model(Gtk.StringList.new(
            [s["description"] or s["name"] for s in sources] or ["none found"]))
        self._set_status()

    def refresh_sessions(self) -> None:
        self.sessions = load_sessions()
        child = self.session_list.get_first_child()
        while child:
            nxt = child.get_next_sibling()
            self.session_list.remove(child)
            child = nxt
        for meta in self.sessions:
            self.session_list.append(self._session_row(meta))
        self._set_status()

    def _session_row(self, meta: dict) -> Gtk.Widget:
        row = Adw.ActionRow(
            title=GLib.markup_escape_text(meta.get("title") or meta["id"]),
            subtitle=f"{human_when(meta)} · {human_secs(meta.get('secs'))} · "
                     f"{meta.get('lines', 0)} lines")
        row.set_activatable(True)
        if meta.get("status") == "recording":
            row.add_prefix(Gtk.Image(icon_name="media-record-symbolic"))
        lake = meta.get("lakehouse") or {}
        if lake.get("ok"):
            badge = Gtk.Image(icon_name="emblem-ok-symbolic",
                              tooltip_text=f"In {lake.get('db')}.{lake.get('table')}")
            badge.add_css_class("success")
            row.add_suffix(badge)
        row._meta = meta
        return row

    def _on_row_selected(self, _list, row) -> None:
        if row is None:
            return
        self.selected = getattr(row, "_meta", None)
        if not self.selected:
            return
        self._show_session(self.selected)

    def _show_session(self, meta: dict) -> None:
        self.stack.set_visible_child_name("detail")
        self.title_widget.set_title(meta.get("title") or meta["id"])
        self.title_widget.set_subtitle(
            f"{human_when(meta)} · {human_secs(meta.get('secs'))}")
        self.open_btn.set_sensitive(True)
        self.summarize_btn.set_sensitive(
            meta["id"] not in self.busy and bool(meta.get("has_text")))

        lake = meta.get("lakehouse") or {}
        summary = meta.get("summary") or {}
        if lake.get("ok"):
            self.summary_row.set_title("Filed in "
                                       f"{lake.get('db')}.{lake.get('table')}")
            self.summary_row.set_subtitle(
                GLib.markup_escape_text(lake.get("conversation_id") or ""))
        elif lake.get("error"):
            self.summary_row.set_title("Last filing failed")
            self.summary_row.set_subtitle(GLib.markup_escape_text(str(lake["error"])[:180]))
        else:
            self.summary_row.set_title("Not filed yet")
            self.summary_row.set_subtitle("No lakehouse row for this session")

        body = ""
        if summary.get("summary_md"):
            body = f"SUMMARY\n{'=' * 60}\n{summary['summary_md']}\n\n"
            if summary.get("actions"):
                body += "ACTIONS\n"
                for a in summary["actions"]:
                    body += f"  - {a.get('who', '?')}: {a.get('what', '')}\n"
                body += "\n"
            body += f"TRANSCRIPT\n{'=' * 60}\n"

        txt = Path(meta["dir"]) / "transcript.txt"
        body += txt.read_text(encoding="utf-8") if txt.exists() else "(no transcript)"
        self.text.get_buffer().set_text(body)
        self._tail_offset = len(body.encode("utf-8"))

    # -- recording -------------------------------------------------------

    def _selected_device(self, row, items) -> str:
        if not items:
            return "auto"
        idx = row.get_selected()
        if idx == Gtk.INVALID_LIST_POSITION or idx >= len(items):
            return "auto"
        return items[idx]["name"]

    def _language_choice(self) -> tuple:
        idx = self.language_row.get_selected()
        if idx == Gtk.INVALID_LIST_POSITION or idx >= len(LANGUAGES):
            idx = 0
        return LANGUAGES[idx]

    def _on_language_changed(self, *_a) -> None:
        self.language_row.set_subtitle(self._language_choice()[3])

    def _on_record_clicked(self, _btn) -> None:
        if self.recorder.running:
            self.record_btn.set_sensitive(False)
            self.status_label.set_text("Stopping, flushing the last utterance…")
            self.recorder.stop()
            return

        sink = self._selected_device(self.far_row, getattr(self, "_sinks", []))
        near = self._selected_device(self.near_row, getattr(self, "_sources", []))
        far = f"{sink}.monitor" if sink != "auto" else "auto"
        _, language, model, _ = self._language_choice()

        self._t0 = GLib.get_monotonic_time() / 1e6
        self.recorder.start(far, near, model, language, "")
        self.record_btn.set_child(Adw.ButtonContent(
            icon_name="media-playback-stop-symbolic", label="Stop"))
        self.record_btn.remove_css_class("suggested-action")
        self.record_btn.add_css_class("destructive-action")
        self.status_label.set_text(f"Loading {model} for {self._language_choice()[0]}…")

    def _on_session_started(self, session_dir: Path) -> None:
        self._live_dir = session_dir
        self._tail_offset = 0
        self.stack.set_visible_child_name("detail")
        self.title_widget.set_title("Recording")
        self.summary_row.set_title("Recording in progress")
        self.summary_row.set_subtitle(str(session_dir))
        self.text.get_buffer().set_text("")
        self.summarize_btn.set_sensitive(False)
        self.open_btn.set_sensitive(True)

    def _on_ready(self) -> None:
        self.status_label.set_text("Recording. Your call audio is untouched.")

    def _on_recorder_exit(self, rc: int) -> None:
        self.record_btn.set_sensitive(True)
        self.record_btn.set_child(Adw.ButtonContent(icon_name="media-record-symbolic",
                                                    label="Record"))
        self.record_btn.remove_css_class("destructive-action")
        self.record_btn.add_css_class("suggested-action")
        live = self._live_dir
        self._live_dir = None
        self.refresh_sessions()
        if rc not in (0, -15, 143):
            self.toast(f"Recorder exited with {rc}")
            if live:
                self._autofile(live)   # the transcript is still on disk, still file it
        elif live:
            self.toast("Session saved, filing")
            self._autofile(live)
        self._set_status()

    def _tick(self) -> bool:
        if self.recorder.running and self._live_dir:
            elapsed = GLib.get_monotonic_time() / 1e6 - self._t0
            txt = self._live_dir / "transcript.txt"
            if txt.exists():
                with open(txt, "rb") as fh:
                    fh.seek(self._tail_offset)
                    chunk = fh.read()
                    self._tail_offset = fh.tell()
                if chunk:
                    buf = self.text.get_buffer()
                    buf.insert(buf.get_end_iter(), chunk.decode("utf-8", "replace"))
                    adj = self.text_scroll.get_vadjustment()
                    adj.set_value(adj.get_upper() - adj.get_page_size())
            self.status_label.set_text(
                f"Recording {human_secs(elapsed)}. Your call audio is untouched.")
            self.title_widget.set_subtitle(f"live · {human_secs(elapsed)}")
        return True

    # -- filing ----------------------------------------------------------
    #
    # A recording is only half saved when the transcript hits the disk. The
    # other half is the lakehouse row, and leaving that behind a second click
    # means a session that looks complete in the UI is invisible to every
    # query. So stopping the recorder does both: files on disk, row in
    # Bartholdi.conversations. The button remains, for retries.

    def _start_filing(self, session_dir: str, sid: str, auto: bool = False) -> None:
        """Summarise a finished session and write its row. Safe to call twice."""
        if sid in self.busy:
            return
        self.busy.add(sid)
        self.summarize_btn.set_sensitive(False)
        self.progress.set_visible(True)
        self.progress.set_text("Filing to the lakehouse…" if auto
                               else "Claude Code is reading the transcript…")
        self.progress.set_show_text(True)
        if self._pulse:
            GLib.source_remove(self._pulse)
        self._pulse = GLib.timeout_add(120, lambda: (self.progress.pulse(), True)[1])

        def work():
            try:
                proc = subprocess.run([LAKEHOUSE_PY, str(GRAPH), session_dir],
                                      capture_output=True, text=True, timeout=3600,
                                      cwd=str(PROJECT))
                try:
                    out = json.loads(proc.stdout)
                except json.JSONDecodeError:
                    out = {"ok": False,
                           "error": (proc.stderr or proc.stdout).strip()[-300:]}
            except subprocess.TimeoutExpired:
                out = {"ok": False, "error": "summarise timed out after 1h"}
            GLib.idle_add(self._on_summarized, sid, out)
        threading.Thread(target=work, daemon=True).start()

    def _on_summarize_clicked(self, _btn) -> None:
        if self.selected:
            self._start_filing(self.selected["dir"], self.selected["id"])

    def _autofile(self, session_dir: Path) -> None:
        """Called when the recorder stops. Files the session without a click."""
        try:
            meta = json.loads((session_dir / "session.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            self.toast(f"On disk, but session.json is unreadable: {exc}")
            return
        if (meta.get("lakehouse") or {}).get("ok"):
            return                                   # already filed
        if not meta.get("lines"):
            self.toast("On disk. Nothing transcribed, so nothing to file")
            return
        self._start_filing(str(session_dir), meta["id"], auto=True)

    def _on_summarized(self, sid: str, out: dict) -> None:
        self.busy.discard(sid)
        if self._pulse:
            GLib.source_remove(self._pulse)
            self._pulse = 0
        self.progress.set_visible(False)
        self.refresh_sessions()
        if out.get("ok"):
            self.toast(f"Filed as {out.get('conversation_id')}")
        else:
            node = out.get("failed_node", "?")
            self.toast(f"Failed at {node}: {str(out.get('error'))[:120]}")
        for meta in self.sessions:
            if meta["id"] == sid:
                self.selected = meta
                self._show_session(meta)
                break

    # -- misc ------------------------------------------------------------

    def _on_open_folder(self, _btn) -> None:
        target = self._live_dir or (Path(self.selected["dir"]) if self.selected else SESSIONS)
        Gio.AppInfo.launch_default_for_uri(f"file://{target}", None)

    def _set_status(self) -> None:
        if self.recorder.running:
            return
        n = len(self.sessions)
        filed = sum(1 for s in self.sessions if (s.get("lakehouse") or {}).get("ok"))
        self.status_label.set_text(
            f"Idle · {n} session{'s' if n != 1 else ''}, {filed} filed in the lakehouse")

    def toast(self, msg: str) -> None:
        self.toasts.add_toast(Adw.Toast(title=msg, timeout=4))


class App(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID,
                         flags=Gio.ApplicationFlags.DEFAULT_FLAGS)

    def do_activate(self):
        win = self.props.active_window or Window(self)
        win.present()


if __name__ == "__main__":
    SESSIONS.mkdir(parents=True, exist_ok=True)
    # Without this the X11 WM_CLASS is "python3", so the shell cannot match the
    # running window to the .desktop file and the dock shows a generic icon
    # next to a second, unlabelled entry.
    GLib.set_prgname(APP_ID)
    Gtk.Window.set_default_icon_name(APP_ID)
    App().run(None)
