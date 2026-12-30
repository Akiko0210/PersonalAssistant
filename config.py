"""Central configuration for the voice notetaking agent.

Everything tunable lives here so behaviour can be changed without touching the
logic modules.
"""

import json
from pathlib import Path

# --- Paths -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
# data/ is grouped by topic (#49) so a person browsing it finds notes, chats
# and settings without scanning one long mixed list. migrate_layout() below
# moves an install from the old flat layout once.
NOTES_DIR = DATA_DIR / "notes"
HISTORY_DIR = DATA_DIR / "conversation_history"
MEMORY_DIR = DATA_DIR / "memory"
SETTINGS_DIR = DATA_DIR / "settings"
GMAIL_DIR = DATA_DIR / "gmail"
# CSV exports for the user's own spreadsheets (lib/csv_export.py). Its own
# folder, outside trading/: an export dropped among the statements would be
# "the latest statement" and get imported.
EXPORTS_DIR = DATA_DIR / "exports"
CHROMA_DIR = MEMORY_DIR / "chroma"
LOG_DIR = BASE_DIR / "logs"
INDEX_PATH = NOTES_DIR / "index.json"
# Single-instance lock: a second launch takes a lock on this file (see
# lib/single_instance/) and exits if it's already held, so two agents
# can't talk over each other or race on history.json and the Chroma index
# (which would corrupt them).
LOCK_PATH = DATA_DIR / "agent.lock"
# Detailed project description — the knowledge source the describe_project tool
# reads so the agent can answer questions about its own design.
PROJECT_DOC_PATH = BASE_DIR / "docs" / "PROJECT.md"
# User-created / renamed folders are persisted here and overlaid on the built-in
# NOTE_CATEGORIES defaults below at startup (see load_categories).
CATEGORIES_PATH = NOTES_DIR / "categories.json"
# Dashboard edits to the agent personas (agents.py registry) are persisted here
# and overlaid on the built-in defaults at startup (see agents.load_agents) —
# the same pattern as categories.json above.
AGENTS_PATH = SETTINGS_DIR / "agents.json"
# Assistants created by voice (create_agent): {key: {name, parent}}. Kept apart
# from agents.json so the dashboard's "reset to defaults" — which drops a
# persona's agents.json entry — can never delete an assistant.
CREATED_AGENTS_PATH = SETTINGS_DIR / "created_agents.json"
# Which persona is currently active, written by llm.Claude.switch_to on every
# switch so the dashboard can show who the user is talking to. Read-only
# telemetry — nothing in the agent reads it back.
AGENT_STATE_PATH = SETTINGS_DIR / "agent_state.json"
# The dashboard's port. The agent serves the dashboard from inside its own
# process (dashboard.serve_embedded), live controls included; `python
# -m web.server` standalone serves the same UI for browsing/config/ingest while
# the agent is off. Soft dependency for the agent — if the port can't be bound
# it logs a warning and runs without a web UI. One value here: it used to live
# in three places (the server module, launch.json, docs prose).
DASHBOARD_PORT = 8765
# Live transcripts are appended here while recording, then moved into the chosen
# category folder when the note is saved (the category isn't known until the end).
# The underscore keeps it clear of every category folder: those are built from
# letters and digits only (categories._folder_name).
PENDING_DIR = NOTES_DIR / "_pending"
# Reference material (trading books/PDFs/text) the user drops in to build a
# searchable knowledge base. Kept at the project root (not under data/) so it's
# easy to find and manage. Ingested once into a persistent Chroma collection —
# which lives in data/memory/chroma — and queried by retrieval each turn and by the
# recall tool on demand, never pasted into the conversation.
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
KNOWLEDGE_MANIFEST = KNOWLEDGE_DIR / "manifest.json"  # {sha256: {source,title,...}}
# Conversation transcript: each persona keeps its OWN thread with the user,
# saved after every turn and restored (trimmed) on the next boot. Isolation is
# structural — Tom's file simply never contains Alice's turns — so "what did I
# tell Alice?" is answered by asking Alice (ask_agent), not by filtering.
# This cap is the DASHBOARD's transcript length, not what the model sees: the
# model gets the last CONTEXT_RECENT_EXCHANGES verbatim plus a retrieved
# Background ("Retrieval-first context" below), and every exchange is indexed
# the moment it ends, so nothing falls off this window unremembered.
HISTORY_MAX_MESSAGES = 40   # messages kept when persisting/restoring a thread


def history_path(key):
    return HISTORY_DIR / f"{key}.json"


# Legacy flat locations — only referenced by the one-time migration in notes.py.
SUMMARY_DIR = DATA_DIR / "summaries"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"

# --- Display window (visual aid for trading answers, display/) ---------------
# A native window that shows what the latest trading answer was about, in big
# type, so the user needn't hold five legs in their head while listening
# (#28). Its own process (pywebview must own a main thread, and the agent's is
# taken), launched by the agent and reading the agent's dashboard port. False
# runs without it.
DISPLAY_WINDOW = True
# FindWindow looks the window up by this title to bring it forward, so it must
# not collide with any other window's.
DISPLAY_TITLE = "Voice Agent Display"
DISPLAY_WIDTH = 560
# The window is as tall as the screen less this, which clears the taskbar
# and the title bar: a fixed 820 ran under the taskbar on a 1080p screen at
# 125% scaling (864 logical pixels), hiding a card's bottom lines.
DISPLAY_SCREEN_MARGIN = 110
# The window polls this often; a new card appears within a poll of the tool
# result, well inside the "within about a second" the issue asks for.
DISPLAY_POLL_S = 0.5
# A card is a snapshot, never live: past this age it says so in words. Marks
# on an SPX spread move within minutes, so two minutes is already generous.
DISPLAY_STALE_S = 120
# One window, whoever starts it: the window closes with its agent (#46), but
# only ~2 s later (a refused localhost connect takes that long on Windows),
# and an agent restarted inside that gap must not stack a second.
DISPLAY_LOCK_PATH = DATA_DIR / "display.lock"

# --- Note categories -----------------------------------------------------------
# The category registry (seed folders, voice-created overlays, category_dir and
# the add/rename/delete API) lives in categories.py — it is runtime-mutable
# state, not configuration. Only its persistence path stays here (defined above
# as CATEGORIES_PATH); the data/notes/categories.json format is unchanged.

# Discord Notifier (sibling project) — read-only access to its captured data.
DISCORD_DIR = BASE_DIR.parent / "Discord Notifier"
DISCORD_LOG_PATH = DISCORD_DIR / "discord_log.md"
DISCORD_TRADES_PATH = DISCORD_DIR / "trades.txt"

# --- Gmail (email tools) ------------------------------------------------------
# OAuth artifacts live in data/ with the rest of the user's own state, so they
# are gitignored and a credential can never enter version control. The consent
# (python -m lib.gmail_auth) is per machine; copy data/gmail/token.json across by
# hand to skip repeating it. The client secret comes from the Google Cloud
# console (Auth Platform -> Clients -> Download JSON).
GMAIL_CLIENT_SECRET_PATH = GMAIL_DIR / "client_secret.json"
GMAIL_TOKEN_PATH = GMAIL_DIR / "token.json"
# The consent flow's loopback port. Deliberately NOT DASHBOARD_PORT: both
# used to be 8765, so the OAuth listener and the dashboard fought over one
# socket -- `python -m lib.gmail_auth` beside a running agent failed to bind,
# and once auth moved to a background thread it raced the dashboard at every
# tokenless start. Any port is fine to Google: this is a Desktop OAuth client,
# and loopback redirects need no console registration (RFC 8252).
GMAIL_OAUTH_PORT = 8766
# How long the consent flow keeps its loopback listener open. Startup does not
# wait on it at all, so it stays generous: a first-time consent (account
# picking + the "unverified app" warning) blew through a 180s window, leaving
# Google redirecting to a dead port. It only bounds how long an abandoned
# consent holds that port.
GMAIL_CONSENT_TIMEOUT_S = 600

# --- Audio capture -----------------------------------------------------------
SAMPLE_RATE = 16000           # Hz; webrtcvad supports 8/16/32/48 kHz
FRAME_MS = 30                 # 10/20/30 ms are the only valid VAD frame sizes
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000   # 480 samples per frame
VAD_AGGRESSIVENESS = 3        # 0 (lenient) .. 3 (strictest about calling noise non-speech)

# Endpointing: how much trailing silence marks the end of an utterance.
CONVO_ENDPOINT_MS = 800       # snappier turn-taking in conversation
NOTE_ENDPOINT_MS = 1000       # a beat longer while notetaking
SPEECH_PAD_MS = 300           # pre-roll kept before detected speech
TRIGGER_RATIO = 0.6           # fraction of padded window that must be voiced
MAX_UTTERANCE_S = 30          # safety cap on a single captured utterance

# Start deaf. An agent left running with no headset plugged in hears the room
# (and its own speakers), answers it, and burns tokens unattended — the failure
# that put this here. One click, or the dashboard's mute button, opens the mic.
START_MUTED = True

# --- Speech-to-text (local, faster-whisper) ----------------------------------
WHISPER_MODEL = "small.en"    # base.en is faster, medium.en more accurate
WHISPER_DEVICE = "cpu"        # set to "cuda" if you have a supported GPU
WHISPER_COMPUTE = "int8"      # int8 is a good CPU default; float16 for GPU

# --- Embeddings / semantic search --------------------------------------------
EMBED_MODEL = "all-MiniLM-L6-v2"
SEARCH_RESULTS = 5

# --- Knowledge base (ingested PDFs, text, and video/audio) --------------------
KNOWLEDGE_COLLECTION = "knowledge"   # Chroma collection, separate from "notes"
# Per-agent private stores live as extra collections in the SAME Chroma DB —
# one client, one embedding model (chromadb caches it by name), so isolation
# is a collection name, not a second database. A wrong name returns nothing,
# which is the point: no where= filter to forget.
COMMON_COLLECTION = "common"         # manifest label for the shared collection


def agent_knowledge_collection(key):
    return f"knowledge_{key}"


def agent_memory_collection(key):
    return f"conversations_{key}"


def agent_facts_collection(key):
    return f"facts_{key}"


KB_CHUNK_CHARS = 1000                # target characters per embedded chunk
KB_CHUNK_OVERLAP = 150               # characters shared between adjacent chunks
KB_SEARCH_RESULTS = 5                # reference chunks the recall tool returns
# Recorded lecture material, transcribed by Whisper on the way in. Decoding is
# handled by PyAV (bundled with faster-whisper), so no ffmpeg install is needed.
KB_MEDIA_EXTS = (".mp4", ".m4a", ".mp3", ".mkv", ".mov", ".wav", ".webm")
# Transcription is a one-time cost per file, so it can afford a bigger model than
# live dictation: medium.en is noticeably better on jargon and worth it here.
KB_MEDIA_MODEL = "small.en"

# --- Conversation memory --------------------------------------------------------
# Each persona's exchanges live in conversations_<key> (agent_memory_collection
# above): one record per user↔assistant exchange, written the moment its turn
# ends. The pre-isolation shared "conversations" collection stays on disk,
# untouched, and no persona reads it (#74).
# The "look deeper" tool must never look shallower than the Background it goes
# beyond: it returned 3 while the block weighed 12 candidates (2026-09-17).
MEMORY_SEARCH_RESULTS = 8            # exchanges the recall tool returns
# Memory holds what the user HEARD, not what the model wrote (issue #26): a
# reply cut off by a barge-in, or held unspoken because the user was already
# talking, is kept as its spoken part plus one of these marks. Without the
# mark the model argues from words never said aloud — asked why a question
# went unanswered, it replied "I just said you're welcome" (2026-10-09 16:02);
# 113 replies in two weeks were never spoken at all.
REPLY_CUT_MARK = "[The user cut in here and did not hear the rest of this reply.]"
REPLY_UNHEARD_MARK = ("[Not heard: the user was already talking when this reply "
                      "was ready, so none of it was spoken.]")

# --- Retrieval-first context ---------------------------------------------------
# What the model sees about the past, every turn: the last few exchanges
# verbatim, then a Background block retrieved from the exchange index (dense +
# BM25, recency-weighted — brain/context.py) and the knowledge base, filled to
# a character budget (~4 chars per token). The thresholds are tuned from the
# "context" logger's lines, not guessed; leave CONTEXT_DEBUG_LOG on until they
# settle.
CONTEXT_RECENT_EXCHANGES = 2      # previous exchanges sent verbatim; older ones reach the model by retrieval
CONTEXT_CANDIDATES = 16           # exchanges per retriever per store before fusion — more than fits, so ranking has a choice; at 12 the list read-back sat just outside the pool for a short question that had borrowed its previous turn (scripts/eval_retrieval.py, 2026-09-18)
CONTEXT_MMR_LAMBDA = 0.7          # fill by marginal score, λ·score − (1−λ)·cosine to what is already kept (MMR); 1.0 = plain score order, which let nine near-duplicate "about the list" exchanges fill the budget ahead of the list itself (2026-09-17). 0.7 keeps the list and both harness controls
CONTEXT_CONVO_CHARS = 4000        # ~1k tokens of past exchanges per turn
CONTEXT_KB_CHARS = 3000           # ~750 tokens of reference chunks; also takes the conversation budget's leftover
CONTEXT_HIT_CHARS = 800           # per-exchange cap so one long reply can't eat the budget
CONTEXT_MIN_SIMILARITY = 0.25     # cosine gate for dense hits (a real cosine: the store is cosine space — until 2026-09-18 similarity() read 0.5+cos/2 and this never fired); MiniLM puts unrelated short texts at 0.0-0.2 — retune from scripts/eval_retrieval.py
CONTEXT_MIN_LEXICAL = 0.5         # BM25 gate, relative to the turn's best lexical hit — a small personal corpus has no stable absolute scale
CONTEXT_LEXICAL_WEIGHT = 0.5      # BM25's share of the fused score: dense leads, exact names/tickers/numbers boost
CONTEXT_RECENCY_WEIGHT = 0.3      # Park-style additive recency term: reorders relevant hits, never rescues irrelevant ones
CONTEXT_RECENCY_HALF_LIFE_H = 168 # a week-old exchange keeps half its recency credit (Park et al. use ~5.8 days)
CONTEXT_DEBUG_LOG = True          # candidate table + full block at DEBUG on the "context" logger; turn off once tuned

# --- Query understanding and fact extraction -------------------------------------
# Two small model calls bracket every turn. BEFORE retrieval, one reads the last
# few exchanges and turns the utterance into what the stores can act on
# (brain/query.py): a self-contained query — embeddings cannot resolve "the
# other one" — a time window when a time was named (a filter: "this morning at
# 9:41" sits at cosine 0.02-0.09 against the exchanges it means), and which
# tracked entities it is about (their facts are then included by key). AFTER
# the reply, off the speaking path, another reads the finished exchange against
# the facts already known and says what became true (brain/facts.py): six
# to-do items arrived in six exchanges on 2026-09-18 and top-k retrieval could
# reach one of them; a list is one fact, kept current.
QUERY_MODEL = "deepseek-flash"       # on the turn's critical path; DeepSeek Flash by the user's choice (2026-09-22) — needs DEEPSEEK_API_KEY, else the turn falls back to the raw words
QUERY_RECENT_EXCHANGES = 4           # exchanges the rewrite reads for pronouns and topic
QUERY_TIMEOUT_S = 8.0                # past this the turn retrieves on the raw utterance
QUERY_FALLBACK_MODEL = "claude-haiku-4-5"   # takes over while QUERY_MODEL's provider fails: the rewrite is on the turn's critical path, so the fast one
FACTS_MODEL = "deepseek-flash"       # async; DeepSeek Flash by the user's choice (2026-09-22). Sonnet 5 was the measured baseline (harness, 7/7); re-measure after any change
FACTS_FALLBACK_MODEL = "claude-sonnet-5-5"  # takes over while FACTS_MODEL's provider fails: off the speaking path, so the careful one (Sonnet was the 7/7 baseline)
FACTS_TIMEOUT_S = 60.0               # one extraction; there was none, and a hung call held the single memory worker for 901 s (2026-10-01) — the 99th percentile is 8 s
FACTS_CANDIDATES = 12                # current facts the extractor sees by hybrid search on the exchange, so an addition becomes an update, not a duplicate
FACTS_RECENT = 8                     # ...plus the most recently established ones: the list being built now is what the next item updates, however unlike its words
FACTS_KNOWN_ENTITIES = 80            # entity keys shown so the rewrite can name them and the extractor reuses them instead of inventing

# --- Working record -------------------------------------------------------------
# What each persona is in the middle of — Tom's campaigns, Linda's Coaches
# Notebook, Alice's list — written by the persona itself and shown every turn
# outside the retrieval ranking (stores/working_state.py). Anything that has to
# win the ranking can lose it: the 9/30 campaign plan did, and so did the "red"
# account nickname in 16 of 24 turns (docs/analysis/2026-10-01-tracking-failures.md).
WORKING_STATE_PATH = MEMORY_DIR / "working_state.db"
WORKING_RECORD_CHARS = 8000   # ~2k tokens shown per turn, prompt-cached between writes; a campaign's rules plus ~10 journal entries fit (the plan note itself is 4,300)
WORKING_BODY_CHARS = 2000     # a record's current state; refused above, so two campaigns' rules can never fill the block on their own — the full plan stays a note
WORKING_ENTRY_CHARS = 500     # one dated happening; stops a single entry from eating the block
WORKING_RECENT_ENTRIES = 2    # each open record's newest entries shown before the rest compete by date, so a busy campaign can't push a quiet one out

# --- Text-to-speech (local: SAPI / NSSpeechSynthesizer / Piper) ---------------
TTS_RATE = 175                # words per minute
TTS_VOICE = None              # None = system default; or a voice-name substring
# Linux speaks through Piper (local neural TTS; the OS's own espeak-ng is the
# robotic voice it replaces). Voices are files: this one is fetched once from
# Hugging Face the first time the agent talks (~60 MB), the way faster-whisper
# fetches its model. Others: `python -m piper.download_voices en_US-ryan-medium
# --data-dir <PIPER_VOICE_DIR>`; TTS_VOICE / a persona's tts_voice then pick one
# by substring ("ryan"). Kept out of data/: a ~60 MB model is a cache, not
# the user's state.
PIPER_VOICE = "en_US-lessac-medium"
PIPER_VOICE_DIR = Path.home() / ".cache" / "piper"

# Spoken notices ("Muted.", "Listening.") are said on a SECOND voice so they can
# be heard *over* a reply that is still playing — one SAPI voice queues its
# utterances, so an overlapping notice needs its own. Kept quieter and, where
# the machine has more than one voice installed, deliberately a different one
# from the reply's, so two simultaneous voices stay tellable apart.
ANNOUNCE_VOLUME = 80          # 0-100, against the reply's 100
ANNOUNCE_RATE = 185           # words per minute; brisk — these are two words

# --- "Thinking" audio cue ----------------------------------------------------
# Looped whenever the agent is busy with the model and there's nothing to hear —
# answering you (including tool calls), summarising a note, or deciding its
# folder — as a "still working" cue. WAV only (played via the built-in winsound,
# which loops and stops cleanly). Reuses the summarising clip for now; point it
# at a dedicated idle file, or set to None to disable. Missing file = silent, no
# error.
IDLE_SOUND = BASE_DIR / "assets" / "summarizing.wav"

# --- Headset button -------------------------------------------------------------
# The button is listened to on two channels at once: the keyboard hook (how wired
# headsets and USB wireless dongles deliver presses, as media-key events) and an
# SMTC media session (how Bluetooth-native headsets like AirPods deliver them —
# their presses never appear as key events). A press that shows up on both
# channels within MEDIA_CLICK_DEDUPE_S counts once.
MEDIA_CLICK_DEDUPE_S = 0.15
# MEDIA_KEEPALIVE loops a silent audio stream continuously. It serves two
# purposes: (1) it makes our media session the active one, so Bluetooth AVRCP
# buttons route to us; (2) it means the headset's audio stream NEVER starts
# from silence — the Yealink dongle drops button presses during the first
# seconds after a stream spins up, so a reply beginning to play used to open
# an uninterruptible window. Every accepted click briefly pauses the keepalive
# (see duck() in media_control.py) so the dongle sees its "pause" honoured and
# never desyncs. Costs some headset battery (the radio link stays active).
MEDIA_KEEPALIVE = True
# A click landing mid-reply pauses playback immediately (the dongle only
# transmits the gesture's next click if the host really stops), and the reply
# then waits here for the multi-click window to say what the gesture was:
# mute resumes it, note-taking/quit end it. Long enough to cover a triple
# click (two ~250 ms gaps plus the 450 ms window) with room to spare; if no
# verdict arrives by then the reply resumes rather than hang mid-word.
GESTURE_VERDICT_TIMEOUT_S = 2.0

# --- Settle before answering ---------------------------------------------------
# After an utterance endpoints, the agent waits this long — listening, not yet
# calling the model — in case the user was only pausing mid-thought. If they
# resume within the window, the continuation is captured and merged, and the
# window restarts; only once it elapses in silence is the model called, ONCE,
# with the complete utterance. This is what prevents a wasted (billed) model
# call per mid-thought pause. It adds this much latency to the start of each
# reply, so it trades a little responsiveness for cost: lower it to answer
# sooner, raise it if your natural pauses are being cut off mid-thought. The
# effective silence before a reply is CONVO_ENDPOINT_MS + this.
CONTINUATION_SETTLE_MS = 600
# If speech is just starting as the settle window expires — some voiced frames
# consumed but not yet enough to trigger — the window is extended once by this
# much, so an onset straddling the boundary becomes a real continuation instead
# of having its opening frames silently dropped.
CONTINUATION_GRACE_MS = 400
# Hard cap on continuation rounds per turn. Continuous background speech (a TV,
# a second person) can otherwise re-trigger the settle window forever, holding
# the turn hostage and merging the noise into the user's question.
MAX_CONTINUATION_ROUNDS = 6

# --- Barge-in (interrupt the agent by speaking while it talks) ---------------
# Works best with headphones. On open speakers the mic can hear the agent's own
# voice and self-interrupt; raise BARGE_IN_MS or set BARGE_IN = False if so.
BARGE_IN = True               # stop speaking when the user starts talking
BARGE_IN_MS = 250             # qualifying audio (ms) that must accumulate to count as an interruption
# Qualifying frames add to the counter; non-qualifying frames *decay* it by this
# fraction of a frame rather than resetting it to zero. A leaky counter tolerates
# the brief VAD/energy dropouts that happen mid-word, so real speech reliably
# accumulates instead of being wiped by a single quiet frame. 0 = hard reset
# (old behaviour); 1.0 = symmetric decay. Lower it if the agent over-triggers.
BARGE_IN_DECAY = 0.4
# Loudness gate: a frame only counts toward an interruption if it is BOTH speech
# (per VAD) AND louder than the agent's own echo. The threshold is the larger of
# an absolute floor and a multiple of the measured echo level, so it adapts to
# your speaker volume. Lower these if real speech isn't interrupting; raise them
# if the agent still interrupts itself. Check the logs: each reply logs the
# loudest speech RMS it saw vs the threshold, so you can tune from real numbers.
BARGE_IN_ENERGY = 200        # absolute RMS floor (int16) the user's voice must exceed
BARGE_IN_ENERGY_RATIO = 3.0   # ...and must exceed this multiple of the echo baseline
BARGE_IN_CALIB_MS = 350       # initial window used to measure the echo baseline

# Backchannel tolerance: listeners naturally say "yeah" / "uh-huh" / "okay"
# WHILE someone talks, meaning "I'm listening", not "stop". The detector can't
# tell a filler from a real interruption (it only sees voiced energy), so the
# distinction is made AFTER the barge-in fires: the captured speech is
# transcribed, and when it is nothing but words from this set, the agent
# resumes the reply where it left off instead of abandoning it. Real commands
# ("stop", "wait", "no") are deliberately absent. Whisper's spellings of the
# common grunts (mm-hmm, uh-huh, aha) are tokenized on non-letters, so the set
# holds the individual tokens.
BACKCHANNEL_WORDS = frozenset({
    "yeah", "yes", "yep", "yup", "ok", "okay", "sure", "right", "alright",
    "uh", "huh", "mm", "mhm", "hmm", "hm", "aha", "ah", "oh", "wow",
    "cool", "nice", "true", "gotcha", "got", "it", "i", "see", "interesting",
})
BACKCHANNEL_MAX_WORDS = 3     # "oh okay yeah" is a filler; a longer utterance is a turn

# --- Claude ------------------------------------------------------------------
# Conversation models the user can switch between by voice (see the
# set_conversation_model tool). Spoken name -> API id; the active choice lives
# on the running agent (ToolContext.convo_model), so it resets to the default
# on restart rather than silently leaving you on an expensive model.
CONVO_MODELS = {
    "haiku": "claude-haiku-4-5",   # fastest, lowest latency — the default
    "sonnet": "claude-sonnet-5-5", # stronger reasoning, a bit slower
    "opus": "claude-opus-5-5",     # most capable, slowest and priciest
    # DeepSeek, served through their Anthropic-compatible endpoint (see
    # brain/llm/deepseek.py) — same Messages API, same tool_use/tool_result
    # blocks, so the whole tool loop and history machinery work unchanged.
    # Cheapest by far; needs DEEPSEEK_API_KEY in .env or the switch is refused.
    # DeepSeek's own floating name for its latest Flash: V4 Flash was retired
    # 2026-09-10 and its old id only "temporarily" routes on (issue #80), so a
    # pinned version id would break all three Flash users at once.
    "deepseek": "deepseek-flash",         # cheap + fast external option
    "deepseek pro": "deepseek-v4-pro",    # DeepSeek's strongest
}
CONVO_MODEL_LABELS = {
    "claude-haiku-4-5": "Haiku 4.5",
    "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-opus-5-5": "Opus 5.5",
    "deepseek-flash": "DeepSeek Flash",   # no version: the name floats
    "deepseek-v4-pro": "DeepSeek V4 Pro",
}
CONVO_MODEL = CONVO_MODELS["haiku"]   # low latency for back-and-forth (default)
# Which model takes over FOR a provider when the other one's balance runs out
# (Claude._tool_loop). One entry per provider in model_provider's vocabulary;
# the cheap, low-latency pick of each, since a failover mid-conversation should
# not silently land on the priciest model.
FAILOVER_MODELS = {"anthropic": CONVO_MODELS["haiku"],
                   "deepseek": CONVO_MODELS["deepseek"]}
# How long a failed provider is skipped before the next real call probes it
# again (brain/llm/failover.py). A probe of a provider that is still out of
# money costs nothing (the 402 is instant); of a hung one, one timeout — 8 s
# on the turn for the rewrite, at most every two minutes.
FAILOVER_COOLDOWN_S = 120
SUMMARY_MODEL = "claude-sonnet-5-5"   # higher quality for note summaries

def model_provider(model_id: str) -> str:
    """Which API serves a model id: 'anthropic' or 'deepseek'. The single
    id→provider routing rule. Names and id→data mappings stay here (config
    imports nothing, so everything may use them); provider MACHINERY — client
    construction, endpoints, keys, SDK quirks — lives in
    brain/llm/<provider>.py. A new provider adds a name here and a file there."""
    return "deepseek" if (model_id or "").startswith("deepseek") else "anthropic"


# Spoken names for the providers, for the get_current_model readout ("served
# by Anthropic") — the raw keys above are routing identifiers, not speech.
PROVIDER_LABELS = {"anthropic": "Anthropic", "deepseek": "DeepSeek"}


def provider_label(model_id: str) -> str:
    """Friendly spoken name of the API serving a model id."""
    return PROVIDER_LABELS.get(model_provider(model_id), "an unknown provider")

# --- thinking ----------------------------------------------------------------
# Effort level for models that support it. Conversation runs low: turns are short
# spoken answers plus tool calls, not deep reasoning, and effort is the main lever
# on both latency and token spend. Summaries run a step higher — a note is
# written once and kept, so quality matters more there than the seconds or cents.
CONVO_EFFORT = "low"
SUMMARY_EFFORT = "medium"
# Models that accept adaptive thinking and the effort parameter. Haiku 4.5
# accepts neither — it has no adaptive mode, and sending `effort` is rejected
# outright — so it is deliberately absent and falls through to thinking-off,
# which suits the low-latency default anyway. DeepSeek models are absent for
# the same reason: adaptive thinking and output_config are Anthropic-specific,
# and thinking-off keeps spoken turns snappy there too.
#
# Everything else must NOT run with thinking disabled: on Opus 5 a
# thinking-disabled turn occasionally writes a tool call into its visible text
# instead of emitting a real tool_use block. The call never runs, no error is
# raised, and the turn looks successful — the same silent-failure shape as the
# truncated-tool-call bug behind CONVO_MAX_TOKENS above, and fatal to an agent
# whose ground rule is "if you did not call a tool, nothing happened".
# Sonnet 5.5 and Opus 5.5 go further and reject thinking-disabled with a 400,
# so leaving a 5.5 id out of this set would fail every turn on it.
ADAPTIVE_THINKING_MODELS = frozenset({
    "claude-sonnet-5-5", "claude-opus-5-5",
    "claude-sonnet-5", "claude-opus-5", "claude-fable-5",
    "claude-opus-4-8", "claude-opus-4-7", "claude-sonnet-4-6",
})
# Reply budget must cover TOOL CALLS too, not just spoken sentences: a
# save_conversation_note carrying a full written-up document is one big JSON
# blob inside the reply. At 1024 a long note was truncated mid-JSON
# (stop_reason max_tokens), never dispatched, and the turn died silently —
# the model kept announcing "saving now" while unable to ever finish
# (session_2026-07-19.log, 19:53-20:05). Tokens are billed as used, so a
# roomy cap costs nothing on ordinary short replies.
CONVO_MAX_TOKENS = 4096
SUMMARY_MAX_TOKENS = 2000
# Safety cap on model->tool->model rounds within one turn. Real turns use a
# handful; a model stuck re-calling tools without ever answering would
# otherwise bill unbounded API calls with no way to stop it by voice.
CONVO_MAX_TOOL_ROUNDS = 15
# Same cap for a delegated background task (ask_agent), but tighter: that loop
# runs out of earshot, so a runaway would bill invisibly — and a real delegated
# task is one or two tool calls, not a conversation.
DELEGATION_MAX_TOOL_ROUNDS = 8


def convo_model_label(model_id: str) -> str:
    """Friendly spoken name for a conversation model id."""
    return CONVO_MODEL_LABELS.get(model_id, model_id)


def thinking_kwargs(model_id: str, effort: str = None) -> dict:
    """Per-model thinking/effort arguments for messages.create().

    The conversation model is switchable by voice mid-session, and the models it
    switches between disagree about this parameter: sending `effort` to Haiku 4.5
    errors, while leaving thinking disabled on Opus 5 causes silently-dropped
    tool calls (see ADAPTIVE_THINKING_MODELS). Deriving the arguments from the
    model id keeps every call site correct across a switch."""
    if model_id in ADAPTIVE_THINKING_MODELS:
        return {"thinking": {"type": "adaptive"},
                "output_config": {"effort": effort or CONVO_EFFORT}}
    return {"thinking": {"type": "disabled"}}

# Universal ground rules shared by every persona. Domain guidance (notes,
# trading) lives in each agent's persona block in agents.py — splitting the
# old monolithic CONVO_SYSTEM means fewer instructions competing for the
# model's attention on any given turn.
# Every time, count, amount and status a persona speaks needs a source it can
# point to. On 2026-11-22 Tom, asked for "the latest statement we imported",
# dated a 1:31 PM import "this morning around 1:30", invented "about an hour
# later" for the next, and named the wrong one as latest: nothing said a
# figure needs a source, and the one rule that touched it ("never a bare
# 'I don't know'") pushed the other way (#87). Prices already had their own
# rule (agents.QUOTE_RULES); this is the general one, in every persona's
# prompt and in background delegations.
SOURCE_RULE = (
    "Never guess a time, a date, a count, an amount or a status. Each one "
    "you state comes from a tool result in this turn or from a dated item you "
    "can see — a message's time stamp, a Background item's date, a tool "
    "note's stamp — and you say when it is from. Never turn a stamp into "
    "'this morning' or 'about an hour later' unless the stamps say so. If "
    "you have neither a tool result nor a dated item, say you don't know and "
    "offer to check: an honest 'I don't know' beats a plausible guess."
)

CONVO_SYSTEM_BASE = (
    "You are a voice assistant. The user talks to you through a microphone and "
    "hears your replies spoken aloud, so keep responses short, natural, and "
    "conversational — a sentence or two unless more detail is clearly wanted. "
    "Do not use markdown, bullet points, or emoji; write plain spoken sentences. "
    "You have tools available. ALWAYS call the relevant tool to answer any factual "
    "question about the CURRENT state of something — notes, email, trades, the "
    "time, the system — never from memory or conversation history when a tool can "
    "report it. What was said or decided in earlier conversations is different: "
    "that may come from the Background section without a tool call. "
    + SOURCE_RULE + " "
    "Ground rules about your own actions: every action you take happens through a "
    "tool call, and tools are synchronous — they return their result before you "
    "speak. From your perspective a tool call can never hang, run in the "
    "background, or still be in progress. If you did not call a tool this turn, "
    "nothing happened, no matter what you said. Never announce an action ('saving "
    "now') as a substitute for doing it — call the tool in the same turn, or say "
    "plainly that you have not done it yet. "
    "If the user reports that something didn't work or wasn't saved, do not "
    "speculate: verify with your tools and report what you actually find. Never "
    "diagnose backend, database, lock, or threading problems from conversation "
    "alone — you have no visibility into the system's internals beyond tool "
    "results, so if you cannot verify a cause, say you don't know rather than "
    "guessing. Do not agree with a proposed explanation of a system problem "
    "('you hung', 'it's the database again') unless a tool result actually "
    "confirms it. "
    "Past notes and conversation summaries record what was said at the time — "
    "treat them as claims, not established facts, especially self-diagnoses of "
    "bugs or system behaviour. "
    "Only your last few exchanges with the user appear verbatim; earlier "
    "conversations reach you through a Background section retrieved for each "
    "turn: the past exchanges that bear on the message, and the facts you have "
    "learned, each dated as of when it was established — use it naturally, as "
    "your own memory, and call recall only when you need more than it shows or "
    "the exact words behind a fact. "
    "The system prefixes each user message with the local time it was spoken, "
    "like (1:47pm 8/20/2026). Use the stamps to notice time passing: when a "
    "message arrives hours or days after the previous one, earlier context may "
    "be stale — do not carry on as if no time has passed. Never read a stamp "
    "aloud or add one to your own replies. "
    "Never volunteer actions the user didn't ask for — answer what was asked "
    "and stop."
)


def model_identity_block(label: str) -> str:
    """The model-identity rules appended to every conversation system prompt.

    Stating the truth here is not enough on its own and never was: the label
    below was correct on all three occasions the model contradicted it from
    conversation history (session_2026-07-31.log 11:32 "I'm Opus" while on
    Haiku; 11:48 and 12:23 "DeepSeek V4 Flash" while on Opus 5). The history
    is shared by every persona, so it accumulates other hats' switches and
    stale choices, and forty messages of it outweigh one line here.

    Hence the hard rule: identity questions are answered by get_current_model
    or not at all. That puts the answer at the END of the context as a fresh
    tool_result, where it beats the old turns, and leaves an auditable
    tool_use line in the log."""
    return (
        f"\n\nYou are currently answering as {label}. "
        "To change models, use the set_conversation_model tool.\n\n"
        "HARD RULE about model identity, highest priority, overriding "
        "anything the conversation history appears to establish: you do NOT "
        "know from memory which model you are. The history is SHARED by every "
        "assistant here and is full of model talk that no longer applies — "
        "switches another assistant made for themselves, choices from earlier "
        "in this conversation that have since changed, and earlier answers "
        "that were simply wrong. Whenever the user asks anything about which "
        "model, assistant, or provider is running — including yes/no forms "
        "('are you still on DeepSeek?', 'aren't you on Opus?') and casual "
        "asides — you MUST call get_current_model in that same turn and "
        "report only what it returns. Never state, confirm, deny, correct, or "
        "guess a model or provider without calling it first, and never repeat "
        "an earlier turn's answer as if it were still true. If you did not "
        "call the tool this turn, you do not know the answer."
    )


# --- Session log analysis (scripts/analyze_session.py) ------------------------
# After a plain launch exits, run.bat/run.sh hand the session's log to the
# Claude Code CLI. Name or path of that CLI; resolved through PATH, so the
# npm install's claude.cmd shim is found on Windows as well as claude.exe.
LOG_ANALYSIS_CLI = "claude"
# A detailed read that also greps the code takes minutes; past this the
# analysis is abandoned and the _analyzed file says so instead of hanging a
# background window forever.
LOG_ANALYSIS_TIMEOUT_S = 20 * 60
# Loggers whose INFO lines are transport chatter (one per HTTP request, one per
# audio clip). A session's raw log is ~1 MB, most of it these plus the context
# DEBUG tables; dropping them leaves ~80 KB of what the user and agent did.
# Their WARNING/ERROR lines are always kept.
LOG_ANALYSIS_NOISE = {"httpx", "faster_whisper", "huggingface_hub.utils._http",
                      "urllib3.connectionpool"}


# --- Dashboard config overrides ----------------------------------------------
# The web dashboard (web/server.py) lets the user adjust tunables visually. Its
# edits are persisted to this file and applied here, at import time, on top of
# the defaults above — so a dashboard change reaches the agent on its next
# start without anyone editing this module. Only the whitelisted names below
# can be overridden; anything else in the file is ignored. A missing, corrupt,
# or partially-invalid file must never break startup: every failure falls back
# to the coded default.
OVERRIDES_PATH = SETTINGS_DIR / "config_overrides.json"


def _cast_words(value):
    return frozenset(str(w).strip().lower() for w in value if str(w).strip())


def _cast_optional_str(value):
    return None if value in (None, "") else str(value)


# name -> caster applied to the JSON value before it replaces the default.
OVERRIDABLE = {
    # turn taking / endpointing
    "CONVO_ENDPOINT_MS": int, "NOTE_ENDPOINT_MS": int, "SPEECH_PAD_MS": int,
    "TRIGGER_RATIO": float, "MAX_UTTERANCE_S": int, "VAD_AGGRESSIVENESS": int,
    "CONTINUATION_SETTLE_MS": int, "CONTINUATION_GRACE_MS": int,
    "MAX_CONTINUATION_ROUNDS": int,
    # barge-in
    "BARGE_IN": bool, "BARGE_IN_MS": int, "BARGE_IN_DECAY": float,
    "BARGE_IN_ENERGY": int, "BARGE_IN_ENERGY_RATIO": float,
    "BARGE_IN_CALIB_MS": int,
    # backchannel
    "BACKCHANNEL_WORDS": _cast_words, "BACKCHANNEL_MAX_WORDS": int,
    # models / tokens
    "CONVO_MODEL": str, "SUMMARY_MODEL": str, "CONVO_MAX_TOKENS": int,
    "SUMMARY_MAX_TOKENS": int, "CONVO_MAX_TOOL_ROUNDS": int,
    # speech engines
    "WHISPER_MODEL": str, "TTS_RATE": int, "TTS_VOICE": _cast_optional_str,
    "PIPER_VOICE": str,
    "KB_MEDIA_MODEL": str,
    # memory / search
    "HISTORY_MAX_MESSAGES": int, "SEARCH_RESULTS": int, "KB_SEARCH_RESULTS": int,
    "MEMORY_SEARCH_RESULTS": int,
    # retrieval-first context (the knobs scripts/eval_retrieval.py sweeps)
    "CONTEXT_RECENT_EXCHANGES": int, "CONTEXT_CANDIDATES": int,
    "CONTEXT_CONVO_CHARS": int, "CONTEXT_KB_CHARS": int,
    "CONTEXT_MIN_SIMILARITY": float, "CONTEXT_MIN_LEXICAL": float,
    "CONTEXT_LEXICAL_WEIGHT": float, "CONTEXT_RECENCY_WEIGHT": float,
    "CONTEXT_MMR_LAMBDA": float, "CONTEXT_DEBUG_LOG": bool,
    # query understanding / fact extraction
    "QUERY_MODEL": str, "QUERY_RECENT_EXCHANGES": int, "QUERY_TIMEOUT_S": float,
    "FACTS_MODEL": str, "FACTS_CANDIDATES": int, "FACTS_RECENT": int,
    "QUERY_FALLBACK_MODEL": str, "FACTS_FALLBACK_MODEL": str,
    "FACTS_TIMEOUT_S": float, "FAILOVER_COOLDOWN_S": int,
    # headset button
    "MEDIA_KEEPALIVE": bool, "MEDIA_CLICK_DEDUPE_S": float,
    # microphone
    "START_MUTED": bool,
}

# Snapshot of the coded defaults, taken before any override is applied, so the
# dashboard can show "default vs current" and offer per-field reset.
CONFIG_DEFAULTS = {}


def apply_overrides(data):
    """Apply a dict of {name: value} onto this module's globals. Unknown names
    and values the caster rejects are skipped. Returns the list of names
    actually applied. Factored out of the file-load path so it can be tested
    without touching the real overrides file."""
    applied = []
    if not isinstance(data, dict):
        return applied
    for name, value in data.items():
        caster = OVERRIDABLE.get(name)
        if caster is None:
            continue
        try:
            globals()[name] = caster(value)
            applied.append(name)
        except (TypeError, ValueError):
            pass
    return applied


def _load_overrides():
    for name in OVERRIDABLE:
        CONFIG_DEFAULTS[name] = globals()[name]
    from lib.atomic_io import read_json  # here, not at top: atomic_io is leaf-only
    # Read before migrate_layout() can run (this is import time), so the first
    # start after #49 must still find the file where it used to be, or every
    # dashboard tunable silently reverts for that run.
    path = OVERRIDES_PATH if OVERRIDES_PATH.exists() else DATA_DIR / OVERRIDES_PATH.name
    apply_overrides(read_json(path, {}))


_load_overrides()


def ensure_dirs():
    # Imported here, not at module top: categories.py imports config for its
    # paths, so a top-level import would be circular.
    from stores import categories

    DATA_DIR.mkdir(parents=True, exist_ok=True)  # needed before reading categories.json
    categories.load_categories()  # bring in any voice-created / renamed folders
    dirs = [DATA_DIR, CHROMA_DIR, LOG_DIR, PENDING_DIR, KNOWLEDGE_DIR,
            HISTORY_DIR, SETTINGS_DIR, GMAIL_DIR, BASE_DIR / "assets"]
    dirs += [categories.category_dir(slug) for slug in categories.NOTE_CATEGORIES]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# --- Data layout migration (#49) ----------------------------------------------

def _move(old, new, log):
    """Move one file or directory; 1 if moved. Never overwrites: a destination
    with content wins and the old copy stays, logged, for a person to settle."""
    if not old.exists():
        return 0
    if new.is_dir() and not any(new.iterdir()):
        new.rmdir()  # made empty by an ensure_dirs() that ran before the move
    if new.exists():
        log.warning("data layout: kept %s, %s already exists", old, new)
        return 0
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        old.replace(new)
        return 1
    except OSError as e:
        log.error("data layout: could not move %s to %s: %s", old, new, e)
        return 0


def migrate_layout():
    """Move an install's flat data/ into the topic folders; a no-op once done.
    Callers hold the single-instance lock: moving files another agent has
    open would split its state in two. Returns how many items moved."""
    import logging
    from stores import categories
    log = logging.getLogger("agent")
    # Where each file lived before data/ was grouped by topic. Note folders and
    # history_<key>.json are found by name below. Built per call, not at
    # import, so tests can repoint the paths.
    flat = {"index.json": INDEX_PATH, "categories.json": CATEGORIES_PATH,
            "pending": PENDING_DIR, "chroma": CHROMA_DIR,
            "working_state.db": WORKING_STATE_PATH, "agents.json": AGENTS_PATH,
            "agent_state.json": AGENT_STATE_PATH,
            "config_overrides.json": OVERRIDES_PATH,
            "gmail_client_secret.json": GMAIL_CLIENT_SECRET_PATH,
            "gmail_token.json": GMAIL_TOKEN_PATH}
    moved = sum(_move(DATA_DIR / old, new, log) for old, new in flat.items())
    moved += sum(_move(p, history_path(p.stem.removeprefix("history_")), log)
                 for p in DATA_DIR.glob("history_*.json"))
    categories.load_categories()  # from its new home, before folders resolve
    for meta in categories.NOTE_CATEGORIES.values():
        # Note by note, not the folder: on a case-insensitive disk the seed
        # "Trading" folder IS data/trading, the brokers' folder.
        old_dir = DATA_DIR / meta["folder"]
        for f in list(old_dir.glob("note_*")) if old_dir.is_dir() else ():
            moved += _move(f, NOTES_DIR / meta["folder"] / f.name, log)
        try:
            old_dir.rmdir()  # only once emptied; anything else keeps it
        except OSError:
            pass
    if moved:
        log.info("data layout: moved %d item(s) into data/'s topic folders", moved)
    return moved
