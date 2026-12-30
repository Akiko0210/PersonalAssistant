"""Local web dashboard for the voice agent.

A visual companion to the running (or resting) agent: browse notes and
folders, read transcripts, inspect the live conversation history, long-term
the knowledge base, Discord captures, and session logs — and
adjust the tunable config values (endpointing, settle window, barge-in,
models, ...) from a form instead of editing config.py.

Design constraints:
- Zero new dependencies: stdlib http.server only. Deliberately does NOT import
  notes.py / chromadb at module level — everything is read straight from the
  JSON/markdown files on disk, so the dashboard starts instantly and can run
  alongside the agent without loading a second embedding model. Semantic search
  stays a voice feature; the dashboard's search is a plain substring scan.
- Read-mostly: it writes data/settings/config_overrides.json (via atomic_io, same as
  every other state file), and accepts uploads into knowledge/. Config changes
  are picked up by config.py at the agent's next start — the dashboard does not
  reach into a live process, with the one exception below.
- Live controls (the mute button, typed messages) are that exception, because
  they're worthless if they only take effect at the next start. The agent
  serves this same dashboard from inside its own process (serve_embedded), so
  a button click on that page is a direct method call on the live Agent. Run
  standalone (this file's main()), there is no agent in-process; the control
  routes then answer honestly — "agent not running", or "the agent is running,
  use its dashboard" when the lock says one is alive elsewhere.
- Localhost only: binds 127.0.0.1; this is a private control panel, not a web
  service.

The one deliberate exception to "read-mostly" and "no chromadb": knowledge
ingestion. Uploading a course video is useless if you then have to open a
terminal, so /api/knowledge/ingest runs a real ingest in a background thread.
It imports KnowledgeStore *inside* that thread, so the constraints above still
hold for every session that doesn't ingest, and it holds the agent's
single-instance lock for the duration, because embedding writes the same Chroma
store the agent has open and two writers would corrupt it. That means an ingest
and a running agent are mutually exclusive by design, not by oversight.

Run:  python -m web.server [--port 8765] [--no-browser]   (or dashboard.bat)
"""

import argparse
import json
import logging
import re
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from brain import agents as agents_registry
from stores import categories
import config as cfg
from lib.atomic_io import read_json, write_json_atomic, write_text_atomic
from lib.frontmatter import parse_frontmatter
from lib.single_instance.main import AlreadyRunning, SingleInstance

log = logging.getLogger("dashboard")

STATIC_DIR = cfg.BASE_DIR / "web" / "static"

NOTE_ID_RE = re.compile(r"^note_[\w.-]+$")
LOG_NAME_RE = re.compile(r"^session_[\w.-]+\.log$")

# What may be dropped on the Knowledge page. Documents plus whatever config
# currently counts as media, so the two stay in step automatically.
DOC_EXTS = (".pdf", ".txt", ".md")
UPLOAD_EXTS = frozenset(DOC_EXTS + tuple(cfg.KB_MEDIA_EXTS))
UPLOAD_BLOCK = 1 << 20        # 1 MiB; uploads stream, never buffer whole
MAX_UPLOAD_BYTES = 4 << 30    # 4 GiB — a sanity bound, not a real-world limit
# A year of thinkorswim statement is well under 1 MiB; this one is read whole.
MAX_STATEMENT_BYTES = 20 << 20

# --- Tunables metadata --------------------------------------------------------
# The UI is generated from this table: one entry per adjustable config value,
# grouped the way config.py groups them. `type` drives both the control shown
# and server-side validation; min/max are hard bounds enforced on save.
WHISPER_CHOICES = ["tiny.en", "base.en", "small.en", "medium.en", "large-v3"]

# Friendly names for models offered in the summary-model dropdown. Starts from
# the conversation-model labels (so both pickers stay in sync) and adds any
# summary-only ids. The current SUMMARY_MODEL default is always included below,
# so a value config.py ships that isn't listed here still appears selectable.
SUMMARY_MODEL_LABELS = {**cfg.CONVO_MODEL_LABELS, "claude-sonnet-4-6": "Sonnet 4.6"}


def model_choices(labels, must_include):
    """Build a {value,label} choice list, guaranteeing `must_include` is present
    (appended with a best-effort label) so a dropdown always shows the current
    value selected rather than silently falling back to the first option."""
    ids = list(labels)
    if must_include and must_include not in ids:
        ids.append(must_include)
    return [dict(value=mid, label=labels.get(mid, mid)) for mid in ids]

TUNABLES = [
    # -- Turn taking ----------------------------------------------------------
    dict(key="CONVO_ENDPOINT_MS", group="Turn taking", label="Conversation endpoint",
         type="int", min=200, max=3000, step=50, unit="ms",
         help="Trailing silence that ends an utterance in conversation mode. Lower = snappier turn-taking, higher = tolerates longer pauses."),
    dict(key="NOTE_ENDPOINT_MS", group="Turn taking", label="Notetaking endpoint",
         type="int", min=200, max=5000, step=50, unit="ms",
         help="Trailing silence that ends an utterance while recording a note."),
    dict(key="CONTINUATION_SETTLE_MS", group="Turn taking", label="Continuation settle",
         type="int", min=0, max=3000, step=50, unit="ms",
         help="After an utterance ends, wait this long before calling the model in case you were only pausing mid-thought. Adds latency but prevents a billed call per pause."),
    dict(key="CONTINUATION_GRACE_MS", group="Turn taking", label="Continuation grace",
         type="int", min=0, max=2000, step=50, unit="ms",
         help="One-time extension when speech is just starting as the settle window expires."),
    dict(key="MAX_CONTINUATION_ROUNDS", group="Turn taking", label="Max continuation rounds",
         type="int", min=1, max=20, step=1, unit="",
         help="Hard cap on settle-window restarts per turn, so background speech can't hold the turn hostage."),
    # -- Voice detection ------------------------------------------------------
    dict(key="VAD_AGGRESSIVENESS", group="Voice detection", label="VAD aggressiveness",
         type="int", min=0, max=3, step=1, unit="",
         help="0 (lenient) to 3 (strictest about calling noise non-speech)."),
    dict(key="SPEECH_PAD_MS", group="Voice detection", label="Speech pre-roll",
         type="int", min=0, max=1000, step=50, unit="ms",
         help="Audio kept from before detected speech so opening syllables aren't clipped."),
    dict(key="TRIGGER_RATIO", group="Voice detection", label="Trigger ratio",
         type="float", min=0.1, max=1.0, step=0.05, unit="",
         help="Fraction of the padded window that must be voiced to start capture."),
    dict(key="MAX_UTTERANCE_S", group="Voice detection", label="Max utterance",
         type="int", min=5, max=120, step=5, unit="s",
         help="Safety cap on a single captured utterance."),
    # -- Barge-in -------------------------------------------------------------
    dict(key="BARGE_IN", group="Barge-in", label="Barge-in enabled",
         type="bool",
         help="Stop speaking when the user starts talking. Best with headphones — on open speakers the mic can hear the agent and self-interrupt."),
    dict(key="BARGE_IN_MS", group="Barge-in", label="Qualifying audio",
         type="int", min=50, max=2000, step=50, unit="ms",
         help="Voiced audio that must accumulate to count as an interruption."),
    dict(key="BARGE_IN_DECAY", group="Barge-in", label="Counter decay",
         type="float", min=0.0, max=1.0, step=0.05, unit="",
         help="How much a non-qualifying frame decays the counter (0 = hard reset, 1 = symmetric). Lower it if the agent over-triggers."),
    dict(key="BARGE_IN_ENERGY", group="Barge-in", label="Energy floor",
         type="int", min=0, max=5000, step=50, unit="RMS",
         help="Absolute loudness (int16 RMS) the user's voice must exceed to count."),
    dict(key="BARGE_IN_ENERGY_RATIO", group="Barge-in", label="Echo ratio",
         type="float", min=1.0, max=10.0, step=0.5, unit="×",
         help="…and must exceed this multiple of the measured echo baseline."),
    dict(key="BARGE_IN_CALIB_MS", group="Barge-in", label="Echo calibration",
         type="int", min=100, max=2000, step=50, unit="ms",
         help="Initial playback window used to measure the echo baseline."),
    # -- Backchannel ----------------------------------------------------------
    dict(key="BACKCHANNEL_WORDS", group="Backchannel", label="Filler words",
         type="words",
         help="If a barge-in transcribes to nothing but these words (\"yeah\", \"uh-huh\"), the reply resumes instead of stopping. Real commands like \"stop\" must stay absent."),
    dict(key="BACKCHANNEL_MAX_WORDS", group="Backchannel", label="Max filler length",
         type="int", min=1, max=10, step=1, unit="words",
         help="An utterance longer than this is a real turn, not a filler."),
    # -- Models & tokens ------------------------------------------------------
    dict(key="CONVO_MODEL", group="Models & tokens", label="Conversation model",
         type="choice", choices=[
             dict(value=mid, label=cfg.CONVO_MODEL_LABELS.get(mid, mid))
             for mid in cfg.CONVO_MODELS.values()],
         help="Default model for spoken back-and-forth. Voice switching (set_conversation_model) still works and resets to this on restart."),
    dict(key="SUMMARY_MODEL", group="Models & tokens", label="Summary model",
         type="choice", choices=model_choices(SUMMARY_MODEL_LABELS, cfg.SUMMARY_MODEL),
         help="Model used for note summaries (quality matters more than latency here)."),
    dict(key="QUERY_MODEL", group="Models & tokens", label="Query model",
         type="choice", choices=model_choices(cfg.CONVO_MODEL_LABELS, cfg.QUERY_MODEL),
         help="Reads your words before each reply (a self-contained query, a time window, the things it is about). On the turn's critical path, so a fast model."),
    dict(key="QUERY_TIMEOUT_S", group="Models & tokens", label="Query timeout",
         type="float", min=1.0, max=30.0, step=0.5, unit="s",
         help="Past this the turn retrieves on your raw words instead of waiting."),
    dict(key="FACTS_MODEL", group="Models & tokens", label="Facts model",
         type="choice", choices=model_choices(SUMMARY_MODEL_LABELS, cfg.FACTS_MODEL),
         help="Reads each finished exchange for what became true (lists, decisions, preferences). Runs after the reply is spoken, so quality over speed."),
    dict(key="CONVO_MAX_TOKENS", group="Models & tokens", label="Reply budget",
         type="int", min=256, max=16384, step=256, unit="tokens",
         help="Must cover tool calls too — a saved note travels inside the reply. Billed as used, so a roomy cap costs nothing on short replies."),
    dict(key="SUMMARY_MAX_TOKENS", group="Models & tokens", label="Summary budget",
         type="int", min=256, max=8192, step=256, unit="tokens",
         help="Token budget for one note summary."),
    dict(key="CONVO_MAX_TOOL_ROUNDS", group="Models & tokens", label="Max tool rounds",
         type="int", min=1, max=50, step=1, unit="",
         help="Safety cap on model→tool→model rounds in one turn."),
    # -- Speech engines -------------------------------------------------------
    dict(key="WHISPER_MODEL", group="Speech engines", label="Whisper model",
         type="choice", choices=[dict(value=m, label=m) for m in WHISPER_CHOICES],
         help="base.en is faster, medium.en more accurate; small.en is the balanced default."),
    dict(key="TTS_RATE", group="Speech engines", label="Speaking rate",
         type="int", min=80, max=400, step=5, unit="wpm",
         help="Text-to-speech words per minute."),
    dict(key="TTS_VOICE", group="Speech engines", label="TTS voice",
         type="text", nullable=True,
         help="SAPI voice id substring; leave empty for the system default."),
    # -- Memory & search ------------------------------------------------------
    dict(key="HISTORY_MAX_MESSAGES", group="Memory & search", label="Transcript kept",
         type="int", min=4, max=200, step=2, unit="msgs",
         help="Messages kept on disk per persona (what this dashboard shows). The model sees the recent exchanges below plus retrieved Background, not this window."),
    dict(key="CONTEXT_RECENT_EXCHANGES", group="Memory & search", label="Recent exchanges verbatim",
         type="int", min=0, max=10, step=1, unit="",
         help="Previous user/assistant exchanges sent to the model word for word each turn. Everything older reaches it by retrieval."),
    dict(key="CONTEXT_CONVO_CHARS", group="Memory & search", label="Past-conversation budget",
         type="int", min=0, max=12000, step=500, unit="chars",
         help="Characters of retrieved past exchanges per turn (~4 chars per token)."),
    dict(key="CONTEXT_KB_CHARS", group="Memory & search", label="Knowledge budget",
         type="int", min=0, max=12000, step=500, unit="chars",
         help="Characters of retrieved reference chunks per turn; also takes what the conversation budget leaves unused."),
    dict(key="CONTEXT_MIN_SIMILARITY", group="Memory & search", label="Relevance floor",
         type="float", min=0.0, max=0.9, step=0.05, unit="",
         help="Cosine similarity a retrieved item needs to enter the Background. Lower pulls more, riskier context; check the context log lines."),
    dict(key="SEARCH_RESULTS", group="Memory & search", label="Note search results",
         type="int", min=1, max=20, step=1, unit="",
         help="Results per search_notes call."),
    dict(key="KB_SEARCH_RESULTS", group="Memory & search", label="Knowledge results",
         type="int", min=1, max=20, step=1, unit="",
         help="Reference chunks per recall call."),
    dict(key="MEMORY_SEARCH_RESULTS", group="Memory & search", label="Memory results",
         type="int", min=1, max=10, step=1, unit="",
         help="Past exchanges per recall call."),
    # -- Headset button -------------------------------------------------------
    dict(key="MEDIA_KEEPALIVE", group="Headset button", label="Media keepalive",
         type="bool",
         help="Silent audio stream that keeps Bluetooth buttons routed here and the dongle awake. Costs some headset battery."),
    dict(key="MEDIA_CLICK_DEDUPE_S", group="Headset button", label="Click dedupe",
         type="float", min=0.05, max=1.0, step=0.05, unit="s",
         help="A press arriving on both listener channels within this window counts once."),
    # -- Microphone -----------------------------------------------------------
    dict(key="START_MUTED", group="Microphone", label="Start muted",
         type="bool",
         help="The agent starts deaf and waits for a click. Off means it listens the moment it starts — which, with no headset on, is how it ends up talking to the room."),
]

TUNABLES_BY_KEY = {t["key"]: t for t in TUNABLES}


def validate_override(meta, value):
    """Validate + coerce one override value against its TUNABLES entry.
    Returns (ok, coerced_or_error)."""
    t = meta["type"]
    try:
        if t == "bool":
            if not isinstance(value, bool):
                return False, "expected true/false"
            return True, value
        if t == "int":
            value = int(value)
        elif t == "float":
            value = float(value)
        elif t == "choice":
            value = str(value)
            if value not in [c["value"] for c in meta["choices"]]:
                return False, "not one of the allowed choices"
            return True, value
        elif t == "text":
            if value is None or value == "":
                if meta.get("nullable"):
                    return True, None
                return False, "may not be empty"
            return True, str(value).strip()
        elif t == "words":
            if not isinstance(value, list):
                return False, "expected a list of words"
            words = sorted({str(w).strip().lower() for w in value if str(w).strip()})
            if not words:
                return False, "word list may not be empty"
            return True, words
        else:
            return False, f"unknown type {t}"
    except (TypeError, ValueError):
        return False, f"expected a number"
    lo, hi = meta.get("min"), meta.get("max")
    if lo is not None and value < lo:
        return False, f"below minimum {lo}"
    if hi is not None and value > hi:
        return False, f"above maximum {hi}"
    return True, value


def validate_payload(payload):
    """Validate a {name: value_or_null} dict from the config form. Returns
    (overrides, errors): overrides is the cleaned dict ready to persist (null
    values dropped = reset to default), errors is {name: message}."""
    overrides, errors = {}, {}
    if not isinstance(payload, dict):
        return overrides, {"_": "expected an object of overrides"}
    for name, value in payload.items():
        meta = TUNABLES_BY_KEY.get(name)
        if meta is None:
            errors[name] = "not an adjustable setting"
            continue
        if value is None:
            continue  # reset to default — simply omit from the file
        ok, out = validate_override(meta, value)
        if ok:
            overrides[name] = out
        else:
            errors[name] = out
    return overrides, errors


# --- Data readers (all straight off disk, fresh per request) ------------------

# The lock probe below is cheap but not free: when no agent holds the lock, the
# probe takes it and releasing DELETES the lock file. The sidebar polls it from
# every open tab, so the answer is memoised
# for a moment. Staleness is bounded by the TTL and harmless: this drives
# display and the standalone controls' error message. The ingest job does NOT
# use this — it proves the agent is absent by taking the real lock
# (see _run_ingest).
_RUNNING_TTL_S = 1.0
_running_cache = (0.0, False)
_running_lock = threading.Lock()

# Set by serve_embedded: this process IS the agent. Probing our own lock
# happened to answer True by accident (acquire raises AlreadyRunning against
# our own held handle); say it on purpose instead.
_embedded_agent = None


def agent_running():
    """True if the voice agent currently holds the single-instance lock."""
    global _running_cache
    if _embedded_agent is not None:
        return True
    with _running_lock:
        checked, value = _running_cache
        now = time.monotonic()
        if now - checked < _RUNNING_TTL_S:
            return value
        try:
            with SingleInstance(cfg.LOCK_PATH):
                value = False
        except AlreadyRunning:
            value = True
        except OSError:
            value = False
        _running_cache = (now, value)
        return value


def folder_registry():
    categories.load_categories()  # pick up folders created by voice since we started
    return categories.NOTE_CATEGORIES


def note_index():
    return read_json(cfg.INDEX_PATH, {})


def api_overview():
    index = note_index()
    folders = folder_registry()
    counts = {}
    for info in index.values():
        slug = categories.slug_of(info)
        counts[slug] = counts.get(slug, 0) + 1
    # Histories are per-agent files; the overview stat is the sum of all
    # live windows.
    n_history = sum(len(read_json(cfg.history_path(k), []))
                    for k in agents_registry.AGENTS)
    manifest = read_json(cfg.KNOWLEDGE_MANIFEST, {})
    logs = sorted(cfg.LOG_DIR.glob("session_*.log")) if cfg.LOG_DIR.exists() else []

    # Notes per day over the last 30 days, for the activity chart.
    by_day = {}
    for info in index.values():
        day = (info.get("date") or "")[:10]
        if day:
            by_day[day] = by_day.get(day, 0) + 1
    days = sorted(by_day)[-30:]

    return {
        "agent_running": agent_running(),
        "talking_to": talking_to(),
        "total_notes": len(index),
        "folder_counts": [
            {"slug": slug, "display": meta["display"], "count": counts.get(slug, 0)}
            for slug, meta in folders.items()
        ],
        "unknown_folders": [
            {"slug": slug, "count": n} for slug, n in counts.items()
            if slug not in folders
        ],
        "history_messages": n_history,
        "knowledge_docs": len(manifest),
        "log_files": len(logs),
        "convo_model": cfg.convo_model_label(cfg.CONVO_MODEL),
        "summary_model": cfg.SUMMARY_MODEL,
        "whisper_model": cfg.WHISPER_MODEL,
        "overrides_active": len(read_json(cfg.OVERRIDES_PATH, {})),
        "activity": [{"day": d, "count": by_day[d]} for d in days],
        "recent_notes": [
            {"id": nid, **info}
            for nid, info in sorted(note_index().items(), reverse=True)[:8]
        ],
    }


def api_notes(folder=None):
    index = note_index()
    folders = folder_registry()
    items = sorted(index.items(), reverse=True)
    if folder:
        items = [(nid, info) for nid, info in items
                 if categories.slug_of(info) == folder]
    return {
        "folders": [
            {"slug": slug, "display": meta["display"],
             "description": meta.get("description", "")}
            for slug, meta in folders.items()
        ],
        "notes": [{"id": nid, **info} for nid, info in items],
    }


def api_note(note_id):
    index = note_index()
    info = index.get(note_id)
    if not info or not NOTE_ID_RE.match(note_id):
        return None
    folders = folder_registry()
    slug = categories.slug_of(info)
    folder = folders.get(slug, {}).get("folder", slug)
    base = cfg.NOTES_DIR / folder
    summary, transcript = "", ""
    spath = base / f"{note_id}.md"
    if spath.exists():
        _, summary = parse_frontmatter(spath.read_text(encoding="utf-8"))
    tpath = base / f"{note_id}.transcript.md"
    if tpath.exists():
        transcript = tpath.read_text(encoding="utf-8")
    else:
        ppath = cfg.PENDING_DIR / f"{note_id}.md"
        if ppath.exists():
            transcript = ppath.read_text(encoding="utf-8")
    return {"id": note_id, **info,
            "folder_display": folders.get(slug, {}).get("display", slug),
            "summary": summary, "transcript": transcript}


def api_search(query):
    """Plain substring search over titles and summary bodies. Not semantic —
    Chroma stays out of the dashboard by design (see module docstring)."""
    q = query.strip().lower()
    if not q:
        return {"results": []}
    index = note_index()
    folders = folder_registry()
    results = []
    for nid, info in sorted(index.items(), reverse=True):
        slug = categories.slug_of(info)
        folder = folders.get(slug, {}).get("folder", slug)
        title = info.get("title", "")
        snippet = ""
        hit = q in title.lower()
        path = cfg.NOTES_DIR / folder / f"{nid}.md"
        if path.exists():
            try:
                _, body = parse_frontmatter(path.read_text(encoding="utf-8"))
                pos = body.lower().find(q)
                if pos >= 0:
                    hit = True
                    start = max(0, pos - 60)
                    snippet = ("…" if start else "") + " ".join(
                        body[start:pos + 160].split())
            except OSError:
                pass
        if hit:
            results.append({"id": nid, **info, "snippet": snippet})
        if len(results) >= 30:
            break
    return {"results": results}


def talking_to():
    """Which persona is active, from the state file llm.switch_to writes.
    Meaningful only while the agent runs; the dashboard greys it out otherwise."""
    state = read_json(cfg.AGENT_STATE_PATH, {})
    return state if isinstance(state, dict) else {}


# --- Live controls ------------------------------------------------------------
# Embedded in the agent process, a control is a direct method call on the live
# Agent (self.server.agent, attached by build_server). To add one: write a
# handler here that validates its payload (raise ValueError for a bad one →
# 400), register it in CONTROL_ACTIONS, and give the front-end a button that
# POSTs /api/control/<name>. The dispatch below never changes — and it carries
# the ONE provenance log line, so no action ever grows a log-only wrapper.

MAX_MESSAGE_CHARS = 4000  # sanity bound; a "message" is a question, not a document


def _control_state(agent, **extra):
    # `asking`: who waits on the user's answer, and the question — shown by
    # the message box, so a typed reply's destination is never a guess (#76).
    return {"muted": agent.audio.muted.is_set(), "mode": agent.status,
            "asking": agent.asking, **extra}


def _ctl_mute(agent, payload):
    """{"muted": true|false} -> the resulting state. A state, not a toggle, so
    a stale page or double-tap can't land on the opposite of what was asked."""
    muted = payload.get("muted") if isinstance(payload, dict) else None
    if not isinstance(muted, bool):
        raise ValueError('expected {"muted": true|false}')
    agent.set_mute(muted)
    return _control_state(agent, ok=True)


def _ctl_send(agent, payload):
    """{"text": "...", "agent": "bob"?} -> queued ack. `agent` is the persona
    whose thread the page was showing (omitted = whoever is active) — without
    it a message typed into Bob's thread was answered by the active persona.
    The reply is spoken at the next gap in conversation — seconds later, so it
    can't ride back on this response; the Conversation page shows the
    exchange."""
    text = payload.get("text") if isinstance(payload, dict) else None
    text = text.strip() if isinstance(text, str) else ""
    if not text:
        raise ValueError("message text may not be empty")
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError(f"message is over {MAX_MESSAGE_CHARS} characters")
    target = payload.get("agent")
    if target is not None and target not in agents_registry.AGENTS:
        raise ValueError(f"unknown agent {target!r}")
    agent.queue_typed_message(text, target)
    return {"ok": True, "queued": True}


CONTROL_ACTIONS = {"mute": _ctl_mute, "send_message": _ctl_send}


def api_control(agent):
    """GET /api/control — the state behind the sidebar controls. Standalone
    (agent=None) reports `muted` as None: the page shows unknown and disables
    the buttons rather than guessing at a microphone it can't see."""
    if agent is not None:
        return {"agent_running": True, **_control_state(agent)}
    return {"agent_running": agent_running(), "muted": None, "mode": None,
            "asking": None}


def api_display(agent):
    """GET /api/display — the card the display window shows (display/main.py
    polls it). The card lives only in the agent's process, so a standalone
    server has none to give and says the agent isn't here."""
    if agent is None:
        return {"agent_running": False, "card": None}
    return {"agent_running": True, "card": agent.card}


def api_control_post(agent, name, payload):
    """POST /api/control/<name> -> (status, body). A request that can't be
    delivered is an error the user is told about — silently accepting it would
    look exactly like one that worked."""
    action = CONTROL_ACTIONS.get(name)
    if action is None:
        return 404, {"ok": False, "error": "no such action"}
    if agent is None:
        if agent_running():
            # An agent IS alive — in its own process, serving its own copy of
            # this dashboard. This standalone page can't reach into it.
            return 409, {"ok": False, "error":
                         "The agent is running — use its dashboard at "
                         f"http://127.0.0.1:{cfg.DASHBOARD_PORT}/"}
        return 409, {"ok": False, "error": "The voice agent isn't running."}
    log.info("control: %s", name)
    try:
        return 200, action(agent, payload)
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    except Exception as e:  # noqa: BLE001 - a bad request must not kill the server
        log.exception("control %s failed", name)
        return 500, {"ok": False, "error": str(e)}


def api_voices():
    """Installed system voices, for the per-agent voice dropdown. The per-OS
    enumeration lives with the TTS variants (speech/tts/); imported lazily so
    the standalone dashboard's instant start is untouched."""
    from speech.tts.main import list_voices
    return {"voices": list_voices()}


def api_agents():
    """The persona registry: coded defaults overlaid with data/settings/agents.json,
    plus who's active. Editable fields only — tool lists are shown read-only."""
    agents_registry.load_agents()  # pick up saved edits fresh, like folder_registry
    overlay = read_json(cfg.AGENTS_PATH, {})
    defaults = agents_registry.defaults()
    # What each persona is ACTUALLY answering with right now. The "model" field
    # below is the configured default; a mid-session "switch to DeepSeek" lives
    # only in the agent process, which publishes it here (llm._write_agent_state).
    # Without this the page confidently showed Haiku during a DeepSeek
    # conversation — same stale-by-construction problem as model identity.
    live_models = talking_to().get("models") or {}
    out = []
    for key, agent in agents_registry.AGENTS.items():
        live = live_models.get(key)
        out.append({
            "key": key,
            "name": agent["name"],
            "role": agent["role"],
            "persona": agent["persona"],
            "aliases": list(agent["aliases"]),
            "model": agent["model"],
            "live_model": live,
            "live_model_label": cfg.convo_model_label(live) if live else None,
            # Compared here, not in the page: "model" is a registry KEY
            # ("haiku") and the published live value is a model ID
            # ("claude-haiku-4-5").
            "live_differs": bool(
                live and live != cfg.CONVO_MODELS.get(agent["model"])),
            "tts_voice": agent["tts_voice"],
            "tts_rate": agent["tts_rate"],
            "tools": sorted(agent["tools"]),
            "default": {f: (list(v) if isinstance(v, tuple) else v)
                        for f, v in defaults[key].items() if f != "tools"},
            "modified": key in overlay if isinstance(overlay, dict) else False,
        })
    return {"agents": out,
            "default_agent": agents_registry.DEFAULT_AGENT,
            "models": [dict(value=k, label=cfg.CONVO_MODEL_LABELS.get(v, v))
                       for k, v in cfg.CONVO_MODELS.items()],
            "talking_to": talking_to(),
            "agent_running": agent_running(),
            "agents_path": str(cfg.AGENTS_PATH)}


def save_agents(payload):
    """Validate and persist persona edits to data/settings/agents.json. Payload:
    {agent_key: {field: value, ...} | null} — null resets that agent to its
    coded defaults. Unknown agents/fields are errors, not silently dropped."""
    if not isinstance(payload, dict):
        return {"ok": False, "errors": {"_": "expected an object"}}
    agents_registry.load_agents()
    overlay = read_json(cfg.AGENTS_PATH, {})
    if not isinstance(overlay, dict):
        overlay = {}
    errors = {}
    model_keys = set(cfg.CONVO_MODELS)
    for key, edits in payload.items():
        if key not in agents_registry.AGENTS:
            errors[key] = "unknown agent"
            continue
        if edits is None:
            overlay.pop(key, None)  # reset to coded defaults
            continue
        if not isinstance(edits, dict):
            errors[key] = "expected an object of fields"
            continue
        clean = {}
        for field, value in edits.items():
            if field == "model":
                if value not in model_keys:
                    errors[f"{key}.model"] = "not one of the known models"
                    continue
                clean[field] = value
            elif field in ("role", "persona"):
                if not isinstance(value, str) or not value.strip():
                    errors[f"{key}.{field}"] = "may not be empty"
                    continue
                clean[field] = value.strip()
            elif field == "aliases":
                if not isinstance(value, list):
                    errors[f"{key}.aliases"] = "expected a list of names"
                    continue
                words = [str(w).strip().lower() for w in value if str(w).strip()]
                if not words:
                    errors[f"{key}.aliases"] = "need at least one name"
                    continue
                clean[field] = sorted(set(words))
            elif field == "tts_voice":
                clean[field] = (str(value).strip() or None) if value else None
            elif field == "tts_rate":
                if value in (None, ""):
                    clean[field] = None
                else:
                    try:
                        rate = int(value)
                    except (TypeError, ValueError):
                        errors[f"{key}.tts_rate"] = "expected a number"
                        continue
                    if not 80 <= rate <= 400:
                        errors[f"{key}.tts_rate"] = "must be 80-400 wpm"
                        continue
                    clean[field] = rate
            else:
                errors[f"{key}.{field}"] = "not an editable field"
        if clean:
            overlay[key] = {**overlay.get(key, {}), **clean}
    # Aliases must stay globally unique or match_address becomes ambiguous.
    seen = {}
    for key, agent in agents_registry.AGENTS.items():
        aliases = (overlay.get(key, {}).get("aliases")
                   or list(agent["aliases"]))
        for a in aliases:
            if a in seen and seen[a] != key:
                errors[f"{key}.aliases"] = f"'{a}' already answers for {seen[a]}"
            seen[a] = key
    if errors:
        return {"ok": False, "errors": errors}
    write_json_atomic(cfg.AGENTS_PATH, overlay)
    agents_registry.load_agents()  # reflect immediately in this process
    return {"ok": True, "saved": sorted(overlay)}


def api_config():
    overrides = read_json(cfg.OVERRIDES_PATH, {})
    out = []
    for meta in TUNABLES:
        key = meta["key"]
        current = getattr(cfg, key)
        default = cfg.CONFIG_DEFAULTS.get(key, current)
        if isinstance(current, frozenset):
            current = sorted(current)
        if isinstance(default, frozenset):
            default = sorted(default)
        out.append({**meta, "default": default, "value": current,
                    "override": overrides.get(key)})
    return {"tunables": out, "overrides_path": str(cfg.OVERRIDES_PATH),
            "agent_running": agent_running()}


def save_config(payload):
    overrides, errors = validate_payload(payload)
    if errors:
        return {"ok": False, "errors": errors}
    write_json_atomic(cfg.OVERRIDES_PATH, overrides)
    # Apply to this process too so the dashboard's own displays (overview
    # model label etc.) reflect the change immediately.
    cfg.apply_overrides(overrides)
    for key, default in cfg.CONFIG_DEFAULTS.items():
        if key not in overrides:
            setattr(cfg, key, default)
    return {"ok": True, "saved": sorted(overrides)}


def api_history(limit=200, agent=None):
    """One persona's thread (histories are per-agent now). Default: whoever is
    active per agent_state.json, so the page opens on the live conversation."""
    if agent not in agents_registry.AGENTS:
        agent = (read_json(cfg.AGENT_STATE_PATH, {}).get("active")
                 or agents_registry.DEFAULT_AGENT)
        if agent not in agents_registry.AGENTS:
            agent = agents_registry.DEFAULT_AGENT
    messages = read_json(cfg.history_path(agent), [])
    return {"messages": messages[-limit:], "total": len(messages),
            "agent": agent,
            "agents": [{"key": k, "name": a["name"]}
                       for k, a in agents_registry.AGENTS.items()]}


OLDER_PAGE = 20  # exchanges per scroll back — a few screens of reading


def api_history_older(live, agent, before):
    """GET /api/history/older -> (status, body): the exchanges of `agent` from
    before the ISO stamp `before`, out of the exchange index. The saved thread
    is trimmed to HISTORY_MAX_MESSAGES, under an hour on a busy day; the index
    keeps everything. Read through the live Agent's own store, since this
    module may not import chromadb — so a standalone page has none to give."""
    if live is None:
        return 409, {"error": "Older messages need the running agent — open its "
                              f"dashboard at http://127.0.0.1:{cfg.DASHBOARD_PORT}/"}
    if agent not in agents_registry.AGENTS:
        return 400, {"error": f"unknown agent {agent!r}"}
    try:
        epoch = datetime.fromisoformat(before).timestamp()
    except ValueError:
        return 400, {"error": "`before` must be an ISO timestamp"}
    messages, more = live.llm.memory.page_before(agent, epoch, OLDER_PAGE)
    return 200, {"messages": messages, "more": more}


def api_knowledge():
    manifest = read_json(cfg.KNOWLEDGE_MANIFEST, {})
    docs = [{"hash": h[:12], **info} for h, info in manifest.items()]
    docs.sort(key=lambda d: d.get("ingested", ""), reverse=True)
    ingested = {d.get("source") for d in docs}
    # Files sitting in the folder that no manifest entry claims — uploaded but
    # not yet embedded. Matched by name, not hash: this is a directory listing,
    # not a correctness check, and re-hashing gigabytes on every page load would
    # make the view crawl.
    pending = []
    for path in sorted(cfg.KNOWLEDGE_DIR.glob("*")):
        if (path.is_file() and path.name not in ingested
                and path.suffix.lower() in UPLOAD_EXTS):
            pending.append({
                "name": path.name,
                "bytes": path.stat().st_size,
                "media": path.suffix.lower() in cfg.KB_MEDIA_EXTS,
            })
    # Ingest targets for the UI selector: common plus each agent's private
    # collection, by display name.
    targets = ([{"key": cfg.COMMON_COLLECTION, "name": "Common (all agents)"}]
               + [{"key": k, "name": f"{a['name']} only"}
                  for k, a in agents_registry.AGENTS.items()])
    return {"docs": docs, "dir": str(cfg.KNOWLEDGE_DIR), "pending": pending,
            "accept": sorted(UPLOAD_EXTS), "agent_running": agent_running(),
            "targets": targets, "job": job_status()}


# --- Knowledge ingestion job --------------------------------------------------
# The only heavy work the dashboard does. It runs on a background thread holding
# the agent's single-instance lock: embedding writes the same Chroma store the
# agent has open, and two writers corrupt it. KnowledgeStore (and with it
# chromadb, sentence-transformers, and Whisper) is imported inside the thread so
# a dashboard that never ingests still starts instantly.

_job_lock = threading.Lock()
_job = {"state": "idle", "message": "", "file": "", "started": None, "finished": None}


def job_status():
    with _job_lock:
        return dict(_job)


def _set_job(**fields):
    with _job_lock:
        _job.update(fields)


def _run_ingest(target=cfg.COMMON_COLLECTION):
    try:
        lock = SingleInstance(cfg.LOCK_PATH).acquire()
    except AlreadyRunning:
        # Re-checked here rather than trusted from the UI: the agent may have
        # started in the seconds between the page render and the click.
        return _set_job(
            state="error", file="",
            message=("The voice agent is running. Close it first — ingesting "
                     "writes the same search index the agent has open — then "
                     "run the ingest from a standalone dashboard "
                     "(dashboard.bat)."),
            finished=datetime.now().isoformat(timespec="seconds"))
    except OSError as e:
        return _set_job(state="error", file="", message=f"Could not take the lock: {e}",
                        finished=datetime.now().isoformat(timespec="seconds"))
    try:
        from stores.knowledge import KnowledgeStore  # heavy; only for a real job

        _set_job(message="Loading models…")
        store = KnowledgeStore()
        summary = store.ingest_folder(
            include_media=True,
            target=target,
            on_progress=lambda name, pct=None: _set_job(
                file=name,
                message=(f"Ingesting {name}…" if pct is None
                         else f"Transcribing {name} — {pct}%")),
        )
        _set_job(state="done", file="", message=summary)
    except Exception as e:  # a failed ingest must not take the server down
        _set_job(state="error", file="", message=str(e))
    finally:
        _set_job(finished=datetime.now().isoformat(timespec="seconds"))
        lock.release()


def start_ingest(target=cfg.COMMON_COLLECTION):
    """Kick off a background ingest unless one is already in flight. `target`
    routes new files: 'common' or an agent key (validated here, before the
    thread, so a bad value is a 400 and not a background failure)."""
    if target != cfg.COMMON_COLLECTION and target not in agents_registry.AGENTS:
        return {"ok": False, "error": f"unknown ingest target '{target}'"}
    with _job_lock:
        if _job["state"] == "running":
            return {"ok": False, "error": "An ingest is already running."}
        _job.update(state="running", message="Starting…", file="", finished=None,
                    started=datetime.now().isoformat(timespec="seconds"))
    # Daemon: Ctrl+C on the dashboard should still exit promptly rather than
    # block for the rest of a half-hour transcription. Interrupting is safe --
    # the manifest is written per file, and chunk ids derive from the file hash,
    # so a re-run overwrites rather than duplicates.
    threading.Thread(target=_run_ingest, args=(target,), daemon=True).start()
    return {"ok": True}


def _plain_name(name):
    """The stripped filename, or "" if it could reach outside its folder —
    every upload route writes or deletes by a client-supplied name."""
    name = (name or "").strip()
    bad = not name or "/" in name or "\\" in name or ".." in name
    return "" if bad else name


def save_upload(name, reader, length):
    """Stream an uploaded file into knowledge/. Returns (status, body).

    Written to a `.part` file and renamed only once every byte has arrived, so a
    cancelled upload can never be picked up by an ingest as a truncated video."""
    name = _plain_name(name)
    if not name:
        return 400, {"ok": False, "error": "bad filename"}
    suffix = Path(name).suffix.lower()
    if suffix not in UPLOAD_EXTS:
        return 400, {"ok": False, "error": f"{suffix or name} isn't a supported type"}
    if length <= 0:
        return 400, {"ok": False, "error": "empty upload"}
    if length > MAX_UPLOAD_BYTES:
        return 413, {"ok": False, "error": "file is larger than the 4 GiB limit"}

    dest = cfg.KNOWLEDGE_DIR / name
    if dest.exists():
        return 409, {"ok": False, "error": f"'{name}' is already in the folder"}

    part = dest.with_suffix(dest.suffix + ".part")
    remaining = length
    try:
        with part.open("wb") as f:
            while remaining > 0:
                block = reader.read(min(UPLOAD_BLOCK, remaining))
                if not block:
                    break
                f.write(block)
                remaining -= len(block)
        if remaining:
            part.unlink(missing_ok=True)
            return 400, {"ok": False, "error": "upload ended early"}
        part.replace(dest)
    except OSError as e:
        part.unlink(missing_ok=True)
        return 500, {"ok": False, "error": f"could not save: {e}"}
    return 200, {"ok": True, "name": name, "bytes": length,
                 "media": suffix in cfg.KB_MEDIA_EXTS}


def remove_pending(name):
    """Delete a not-yet-ingested file from knowledge/. Returns (status, body).

    Refuses anything the manifest already claims. An ingested source's chunks
    live in Chroma, so deleting just the file would leave the agent quoting a
    book that no longer exists — those come out via the store's `forget`, not
    here."""
    name = _plain_name(name)
    if not name:
        return 400, {"ok": False, "error": "bad filename"}
    if Path(name).suffix.lower() not in UPLOAD_EXTS:
        # Keeps manifest.json (and anything else living in the folder) safe.
        return 400, {"ok": False, "error": "not a knowledge file"}
    path = cfg.KNOWLEDGE_DIR / name
    if not path.is_file():
        return 404, {"ok": False, "error": f"'{name}' is no longer in the folder"}
    manifest = read_json(cfg.KNOWLEDGE_MANIFEST, {})
    if any(entry.get("source") == name for entry in manifest.values()):
        return 409, {"ok": False,
                     "error": f"'{name}' is already in the knowledge base — "
                              "ask the agent to forget it instead"}
    try:
        path.unlink()
    except OSError as e:
        return 500, {"ok": False, "error": f"could not delete: {e}"}
    return 200, {"ok": True, "name": name}


# --- Tom's statement drop -----------------------------------------------------

def import_statement_upload(name, reader, length):
    """Import a thinkorswim statement CSV dropped on the Trading page into
    Tom's trade log. Returns (status, body). Same import as the voice tool:
    it adds rows and corrects its own span, never clears the log. A copy is
    kept in STATEMENTS_DIR only once it imported, so voice's "import my
    latest statement" never lands on a refused file."""
    name = _plain_name(name)
    if not name or not name.lower().endswith(".csv"):
        return 400, {"ok": False, "error": "Drop the statement .csv from thinkorswim."}
    if not 0 < length <= MAX_STATEMENT_BYTES:
        return 400, {"ok": False, "error": "That file is empty or too large to be a statement."}
    raw = reader.read(length)
    if len(raw) < length:
        return 400, {"ok": False, "error": "upload ended early"}
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return 400, {"ok": False, "error": f"{name} isn't a text CSV."}
    # Lazy: the trade-log tools pull in the tool registry, and the standalone
    # dashboard's instant start can't afford it for a page that may never drop.
    from tools import trade_log_tools
    from trading import config as tcfg
    imported, message = trade_log_tools.import_statement_text(name, text)
    if imported:
        try:
            tcfg.STATEMENTS_DIR.mkdir(parents=True, exist_ok=True)
            # newline="": the upload's \r\n kept as is. Text mode made it
            # \r\r\n on Windows, and every copy since the drop zone shipped
            # failed Tom's own import on its header row (#38).
            write_text_atomic(tcfg.STATEMENTS_DIR / name, text, newline="")
        except OSError as e:  # the log already has it; a 500 would say it didn't
            message += f" (Couldn't keep a copy of the file: {e})"
    # Tom answers from the log and never saw the page's status line, so he
    # told the user a drop that had imported was missing (#38).
    if _embedded_agent is not None:
        _embedded_agent.report_statement_import(imported, message)
    if not imported:
        return 400, {"ok": False, "error": message}
    return 200, {"ok": True, "message": message}


def _tail_lines(path, n):
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return f.readlines()[-n:]
    except OSError:
        return []


def api_discord():
    trades = [ln.rstrip() for ln in _tail_lines(cfg.DISCORD_TRADES_PATH, 50) if ln.strip()]
    log = [ln.rstrip() for ln in _tail_lines(cfg.DISCORD_LOG_PATH, 120)]
    return {"available": cfg.DISCORD_DIR.exists(),
            "trades": trades, "log": log,
            "dir": str(cfg.DISCORD_DIR)}


def api_logs():
    files = []
    if cfg.LOG_DIR.exists():
        for p in sorted(cfg.LOG_DIR.glob("session_*.log"), reverse=True):
            st = p.stat()
            files.append({"name": p.name, "size": st.st_size,
                          "modified": datetime.fromtimestamp(st.st_mtime)
                          .isoformat(timespec="seconds")})
    return {"files": files}


def api_log(name, lines=300):
    if not LOG_NAME_RE.match(name):
        return None
    path = cfg.LOG_DIR / name
    if not path.exists():
        return None
    return {"name": name, "lines": [ln.rstrip("\n") for ln in _tail_lines(path, lines)]}


# --- HTTP plumbing ------------------------------------------------------------

MIME = {".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".svg": "image/svg+xml"}


class Handler(BaseHTTPRequestHandler):
    server_version = "VoiceAgentDashboard/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, status, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name):
        path = STATIC_DIR / name
        # STATIC_DIR files only — never serve arbitrary paths.
        if ".." in name or "/" in name or "\\" in name or not path.is_file():
            return self._send(404, {"error": "not found"})
        ctype = MIME.get(path.suffix, "application/octet-stream")
        self._send(200, path.read_bytes().decode("utf-8"), ctype)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)

        def arg(name, default=None):
            return q.get(name, [default])[0]

        try:
            route = url.path
            if route in ("/", "/index.html"):
                return self._static("index.html")
            if route in ("/style.css", "/app.js"):
                return self._static(route.lstrip("/"))
            if route == "/api/overview":
                return self._send(200, api_overview())
            if route == "/api/notes":
                return self._send(200, api_notes(arg("folder")))
            if route == "/api/note":
                note = api_note(arg("id", ""))
                return self._send(200, note) if note else self._send(404, {"error": "no such note"})
            if route == "/api/search":
                return self._send(200, api_search(arg("q", "")))
            if route == "/api/config":
                return self._send(200, api_config())
            if route == "/api/agents":
                return self._send(200, api_agents())
            if route == "/api/control":
                return self._send(200, api_control(self.server.agent))
            if route == "/api/display":
                return self._send(200, api_display(self.server.agent))
            if route == "/api/voices":
                return self._send(200, api_voices())
            if route == "/api/history":
                return self._send(200, api_history(int(arg("limit", "200")),
                                                   arg("agent", None)))
            if route == "/api/history/older":
                return self._send(*api_history_older(
                    self.server.agent, arg("agent"), arg("before", "")))
            if route == "/api/knowledge":
                return self._send(200, api_knowledge())
            if route == "/api/knowledge/job":
                return self._send(200, job_status())
            if route == "/api/discord":
                return self._send(200, api_discord())
            if route == "/api/logs":
                return self._send(200, api_logs())
            if route == "/api/log":
                log = api_log(arg("name", ""), int(arg("lines", "300")))
                return self._send(200, log) if log else self._send(404, {"error": "no such log"})
            if route.startswith("/api/trading/"):
                return self._trading(route, arg)
            return self._send(404, {"error": "not found"})
        except Exception as e:  # one bad request must not kill the server
            return self._send(500, {"error": str(e)})

    def _trading(self, route, arg, body=None):
        # Trading is imported lazily so the dashboard keeps its instant,
        # stdlib-only start; the requests/websocket deps load only when a
        # Trading page is actually used.
        from trading import web_api as tw
        # Every per-account route names its broker: the page works on the
        # one the user picked, and there is no default account to fall into.
        broker = arg("broker", "") if arg else (body or {}).get("broker", "")
        get_routes = {
            "/api/trading/brokers": lambda: tw.brokers(),
            "/api/trading/status": lambda: tw.status(broker),
            "/api/trading/schwab/auth": lambda: tw.schwab_auth_get(),
            "/api/trading/quote-token": lambda: tw.quote_token(broker),
            "/api/trading/quotes": lambda: tw.quotes(broker, arg("symbols", "")),
            "/api/trading/chain": lambda: tw.chain(broker, arg("symbol", "")),
            "/api/trading/ticket": lambda: tw.ticket_get(broker),
            "/api/trading/orders": lambda: tw.orders_list(broker, arg("start")),
            "/api/trading/positions": lambda: tw.positions(broker),
            "/api/trading/pnl": lambda: tw.pnl(broker, arg("start"), arg("end"),
                                               arg("underlying")),
        }
        post_routes = {
            "/api/trading/schwab/auth": lambda: tw.schwab_auth_post(body),
            "/api/trading/account": lambda: tw.account_post(body),
            "/api/trading/ticket": lambda: tw.ticket_post(body),
            "/api/trading/dry-run": lambda: tw.dry_run(body),
            "/api/trading/submit": lambda: tw.submit(body),
            "/api/trading/cancel": lambda: tw.cancel(body),
        }
        fn = (post_routes if body is not None else get_routes).get(route)
        if fn is None:
            return self._send(404, {"error": "not found"})
        result = fn()
        bad = isinstance(result, dict) and "error" in result
        return self._send(400 if bad else 200, result)

    def do_POST(self):
        url = urlparse(self.path)
        # Uploads carry raw file bytes, not JSON, and are streamed to disk —
        # so they're handled before the read-the-whole-body routes below.
        uploads = {"/api/knowledge/upload": save_upload,
                   "/api/trading/statement": import_statement_upload}
        if url.path in uploads:
            try:
                name = parse_qs(url.query).get("name", [""])[0]
                length = int(self.headers.get("Content-Length", "0"))
                status, body = uploads[url.path](name, self.rfile, length)
                return self._send(status, body)
            except ValueError as e:
                return self._send(400, {"ok": False, "error": f"bad request: {e}"})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if url.path == "/api/knowledge/ingest":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, TypeError) as e:
                return self._send(400, {"ok": False, "error": f"bad request: {e}"})
            result = start_ingest(payload.get("target", cfg.COMMON_COLLECTION))
            if result.get("error", "").startswith("unknown"):
                return self._send(400, result)
            return self._send(200 if result["ok"] else 409, result)
        if url.path == "/api/knowledge/remove":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                status, body = remove_pending(payload.get("name", ""))
                return self._send(status, body)
            except (ValueError, TypeError) as e:
                return self._send(400, {"ok": False, "error": f"bad request: {e}"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if url.path.startswith("/api/control/"):
                # Generic: /api/control/<action> dispatches through
                # CONTROL_ACTIONS, so a new control needs no route added here.
                status, body = api_control_post(
                    self.server.agent, url.path[len("/api/control/"):], payload)
                return self._send(status, body)
            if url.path.startswith("/api/trading/"):
                return self._trading(url.path, None, body=payload)
            savers = {"/api/config": save_config, "/api/agents": save_agents}
            saver = savers.get(url.path)
            if saver is None:
                return self._send(404, {"error": "not found"})
            result = saver(payload)
            return self._send(200 if result["ok"] else 400, result)
        except (ValueError, TypeError) as e:
            return self._send(400, {"error": f"bad request: {e}"})
        except Exception as e:
            return self._send(500, {"error": str(e)})


# --- Server construction ------------------------------------------------------

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # The stdlib default (True), restored deliberately — see _port_is_serving
    # for why the bind alone can't be trusted to detect a real conflict.
    allow_reuse_address = True


def _port_is_serving(port, timeout=0.2):
    """True when something is already LISTENING on `port`.

    The bind alone cannot answer this portably, and both ways of asking it
    are wrong on one OS. With allow_reuse_address=False a bind fails on
    macOS/Linux merely because the LAST dashboard's closed connections are
    still in TIME_WAIT — and the page polls constantly, so there always are
    some: restarting the agent within the minute came up with no web UI at
    all (session_2026-09-16.log 00:39 and 01:12). With it True, a second bind
    on Windows silently succeeds and a genuine conflict goes undetected.

    A connection attempt separates the two cases on every OS: only a live
    listener accepts one, while TIME_WAIT remnants refuse."""
    if not port:
        return False  # port 0 means "any free port"; there is nothing to probe
    with socket.socket() as probe:
        probe.settimeout(timeout)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def build_server(port, agent=None):
    """The dashboard server, not yet serving. `agent` is the live Agent when
    embedded in the agent process, None standalone; Handler reads it via
    self.server.agent. Raises OSError if the port is already served or can't
    be bound."""
    if _port_is_serving(port):
        raise OSError(f"port {port} is already serving")
    server = _Server(("127.0.0.1", port), Handler)
    server.agent = agent
    return server


class _Embedded:
    """Handle for a dashboard served inside the agent process. `server` is
    None when the bind failed — every method stays safe to call."""

    def __init__(self, server):
        self._server = server
        self._thread = None

    @property
    def port(self):
        return self._server.server_address[1] if self._server else None

    def start(self):
        if self._server is None:
            return self
        # Tight poll so stop() (which waits out one poll) returns promptly.
        self._thread = threading.Thread(
            target=lambda: self._server.serve_forever(poll_interval=0.1),
            daemon=True, name="dashboard")
        self._thread.start()
        log.info("dashboard on http://127.0.0.1:%s/", self.port)
        return self

    def stop(self):
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1.0)
        self._server = None


def serve_embedded(agent, port=None):
    """Host the dashboard inside the agent process, on a daemon thread, its
    controls wired straight to `agent` (set_mute / queue_typed_message — the
    same cross-thread calls the headset-button thread already makes; no extra
    locking). Fails SOFT on a taken port: log a warning and return a dead
    handle, because a web page must never stop the voice agent from starting.
    Never opens a browser."""
    global _embedded_agent
    try:
        server = build_server(cfg.DASHBOARD_PORT if port is None else port,
                              agent=agent)
    except OSError as e:
        log.warning("could not bind the dashboard port %s (%s) — the agent "
                    "runs without a web UI",
                    cfg.DASHBOARD_PORT if port is None else port, e)
        return _Embedded(None)
    _embedded_agent = agent
    return _Embedded(server).start()


def main():
    ap = argparse.ArgumentParser(description="Voice agent dashboard")
    ap.add_argument("--port", type=int, default=cfg.DASHBOARD_PORT)
    ap.add_argument("--no-browser", action="store_true",
                    help="don't open the dashboard in the default browser")
    args = ap.parse_args()

    try:  # opened before the agent's first start since #49 moved data/
        with SingleInstance(cfg.LOCK_PATH):
            cfg.migrate_layout()
    except (AlreadyRunning, OSError):
        pass  # the agent holds it, and moves data/ on its own start
    cfg.ensure_dirs()
    try:
        server = build_server(args.port)
    except OSError:
        print(f"Port {args.port} is taken — if the voice agent is running, "
              f"its dashboard is already at http://127.0.0.1:{args.port}/")
        raise SystemExit(1)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Voice agent dashboard: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
