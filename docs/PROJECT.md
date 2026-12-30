# Voice AI Notetaking Agent — Project Description

A local, voice-driven notetaking assistant (Windows, macOS, Linux). You talk to it through a
headset; it answers aloud, records notes, files them into folders, and remembers
past conversations. Everything runs on-device except the Claude API calls (the
reasoning and the note summaries).

This document is the detailed technical description of the project — how it is
structured, how a turn flows through it, where data lives, and how to extend it.
It is also the knowledge source the agent uses to answer questions about itself
(via the `describe_project` tool), so it is kept accurate and current.

---

## 1. What it does

Two modes, switched by a headset button:

- **Conversation mode** (default): a spoken back-and-forth with Claude. Ask about
  saved notes, Discord trade alerts, ingested trading books, the time, or past
  conversations. Manage note folders by voice. Save part of a conversation as a
  note. Switch which Claude model answers.
- **Notetaking mode**: a silent recorder. It listens without speaking; on stop it
  writes a transcript, generates an AI summary, files it into a category folder
  (decided through a short spoken dialogue), and reads the summary back.

Local components: microphone capture + voice-activity detection (webrtcvad),
speech-to-text (faster-whisper), text-to-speech (the OS's own engine — SAPI on
Windows, NSSpeechSynthesizer on macOS, Piper on Linux), and semantic
search (Chroma + sentence-transformers embeddings). Only the language model is
remote.

---

## 2. Architecture at a glance

The code is layered: hardware/IO services at the bottom, a thin orchestration
layer on top, and pure logic pulled out into standalone, testable modules.

```
                  voice_agent.py  (Agent: main loop + orchestration; root)
                   |         |            |             |            |
     +-------------+         |            |             |            +---------+
     |                       |            |             |                      |
  speech/                 speech/      media_control/ brain/llm/          web/server.py
  audio.py (mic+VAD)      tts/         gestures.py   (Claude)             (dashboard,
  barge_in.py (interrupt) sound/       media_control  |     |              embedded)
                          (speak/cue)  (SMTC button)  |     |
                                            brain/history.py, memory.py   tools/ (registry)
                                            stores/ notes, knowledge,     |
                                                    discord_data,   ------+
                                                    categories

  config.py (root) — constants shared by everything;  lib/ — leaf utilities
```

Design principle: **each module is a self-contained service with a small API and
no knowledge of the others.** The tricky, bug-prone logic (history repair,
barge-in detection, click-gesture decoding) lives in pure modules that can be
unit-tested without a microphone, speakers, or an API key.

---

## 3. Module map

### Orchestration
- **`voice_agent.py`** — entry point and the `Agent` class. Owns the main loop,
  the two modes (`run_conversation_turn`, `run_notetaking`), the `say()` speech
  path (with barge-in orchestration), hotkey handling, and the
  listen-while-thinking logic. Also holds CLI subcommands: `--selftest`,
  `--miccheck`, `--ingest`, `--kb-list`, `--resync`.

### Audio IO
- **`speech/audio.py`** — `AudioEngine`: one always-on input stream pushing fixed-size
  frames onto a queue. `collect_utterance` pulls whole utterances using VAD so
  long silences cost almost nothing. `poll_speech` and `pushback` support
  barge-in (retaining the audio consumed while detecting an interruption).
- **`speech/stt.py`** — `Transcriber`: faster-whisper wrapper (`small.en` by default,
  `vad_filter=True` to reject hallucinated text from silence).
- **`speech/tts/`** — `Speaker` (in `main.py`): one native backend per OS, each
  in its own variant file — `windows.py` (SAPI), `macos.py`
  (NSSpeechSynthesizer), `linux.py` (Piper, a local neural voice played
  through sounddevice on a callback stream, then speech-dispatcher if piper
  isn't installed) — each with async speak + purge (which is what enables
  barge-in) and pause/resume (which is what lets a mute click leave a reply
  intact), with a synchronous pyttsx3 fallback (`fallback.py`). Piper's
  voices are files: the configured default is fetched once on first use, the
  way faster-whisper fetches its model. The variant files also carry the second-voice
  announce and the dashboard's voice enumeration for their OS. `Announcer` is a
  deliberately separate second voice — one SpVoice serialises its utterances,
  so a notice that must be heard *over* a playing reply ("Muted.") needs its
  own voice object, in its own thread and COM apartment.
- **`speech/sound/`** — `IdleSound` (in `main.py`): loops a "thinking" WAV while
  the agent waits on the model. Idempotent, thread-safe, never raises (missing
  file = silence). Playback variants: `windows.py` (winsound), `posix.py`
  (sounddevice, shared by macOS and Linux).

### Button / interruption logic (extracted, pure-ish, tested)
- **`speech/barge_in.py`** — `BargeInDetector`: decides when the user's voice should
  interrupt playback. Calibrates an echo baseline from the first part of
  playback, then requires frames that are both voiced (VAD) and louder than that
  baseline; a *leaky* counter tolerates brief mid-word dropouts. Retains the
  consumed frames so the user's opening words aren't lost on interruption.
- **`media_control/gestures.py`** — `ClickGestureDecoder`: turns raw button presses into
  single/double/triple gestures. Dedupes presses that arrive on both listener
  channels, counts clicks within a window, and fires the gesture on a timer.
  Thread-safe.
- **`media_control/windows.py`** — `MediaButtonListener`: a Windows System Media Transport
  Controls (SMTC) session so Bluetooth-native headset buttons (AVRCP, which never
  appear as key events) are received, plus the silent keepalive stream.
  **`media_control/linux.py`** is its Linux twin: an MPRIS player on the
  session D-Bus (`dbus-fast`, served from its own thread), which is where the
  desktop's media-key daemon forwards headset presses — and the only channel
  that works under Wayland. On macOS the keyboard hook is the sole channel, with
  `media_control/macos.py` swallowing the macOS media keys so a press doesn't
  also launch Music.app. `media_control/main.py` wires whichever channels the
  running OS provides into the agent's callbacks. See
  `MEDIA_CONTROL.md` for the hardware reasoning.

### Language model
- **`brain/llm/`** — `Claude` (in `main.py`): the conversation loop (`converse`,
  with the tool-call loop), the folder-choice dialogue
  (`choose_folder_via_dialogue`), note summarisation (`summarize`), the
  boot-time index backfill and extractor catch-up (`index_saved_threads`),
  and the memory worker — one thread that indexes and learns each exchange
  after the reply is already being spoken (`_remember`). Holds a
  `ToolContext` and reads the active conversation model from it each call. Provider machinery is isolated in the variant files:
  `anthropic.py` and `deepseek.py` own their client construction, endpoint,
  and quirks — the engine itself never knows more than one provider exists.
- **`brain/llm/failover.py`** — `Failover`: one per provider-bound call site
  (the conversation, the query rewrite, fact extraction). A failure moves
  the call to a standby on the other provider (`FAILOVER_MODELS`,
  `QUERY_FALLBACK_MODEL`, `FACTS_FALLBACK_MODEL`) and retries it; for
  `FAILOVER_COOLDOWN_S` the default is skipped, then the next real call
  probes it and a success moves back. Only the switch and the return are
  announced — queued on `Claude._notices` from any thread and spoken ahead
  of the next reply. The conversation fails over on an empty balance only
  (other errors are `explain_error`'s); the rewrite and the extractor on any
  failure, the extractor now under `FACTS_TIMEOUT_S` (a hung call once held
  the single memory worker for 901 s). The user's model choice is never
  overwritten — `model_for` reports the standby during an outage, and
  `set_conversation_model` clears it.
- **`brain/history.py`** — pure functions over the message list: `sanitize` (drop any
  tool_use whose tool_result never arrived, and merge adjacent same-role turns),
  `trim` (rolling window that starts on a clean user message), `load`/`save`
  (which also stamp each message with the local `ts` the dashboard dates the
  transcript by). This is what makes a conversation persisted mid-tool-loop safe
  to reload — see §6.
- **`brain/memory.py`** — `HybridStore` (a Chroma collection read dense +
  BM25, with the shared failure handling) and `ConversationMemory`: the
  EPISODIC store, one exchange per record under two keys, embedded into the
  persona's `conversations_<key>` as its turn ends (`index_exchanges`, the
  single write path; `exchanges_of` is the one derivation the index and the
  extractor share). `search` / `fetch` back the `recall` tool with the same
  ranking the Background uses.
- **`brain/facts.py`** — `FactStore`: the SEMANTIC store, what is true now,
  derived from the exchanges by an extractor with add / update / supersede
  semantics (`learn`, `catch_up`), read by key (`current`) or by rank; every
  fact names its source exchanges and the store is rebuildable from them.
- **`brain/query.py`** — `understand`: the small model call before retrieval —
  a self-contained query, a time window when a time was named, the tracked
  entities the utterance is about; falls back to the raw utterance.
- **`brain/context.py`** — the per-turn Background: facts about the named
  entities by key first, then exchanges and facts fused (relative-score
  fusion plus a recency term), gated on relevance, filled to a character
  budget by marginal score (MMR), then knowledge; renders the block that goes
  after the frozen system prompt. Logs every pull.

### Stores
- **`stores/notes.py`** — `NoteStore`: note storage, retrieval, semantic search, folder
  management (create/rename/delete/move), and a `resync` repair pass.
- **`stores/knowledge.py`** — `KnowledgeStore`: ingests reference PDFs/text/video into a
  Chroma `knowledge` collection (idempotent, content-hashed via `manifest.json`)
  and searches it. Video/audio is transcribed by Whisper first and chunked with
  timestamps, so hits cite a moment rather than a page; because that costs ~20 min
  per hour of recording, the agent's boot scan passes `include_media=False` and
  only reports new media. `run.bat` covers the gap by running `--ingest` as a
  separate process *before* launching the agent, so a plain double-click still
  absorbs everything — with console progress, and with the single-instance lock
  released before the agent asks for it. Encrypted PDFs need `cryptography`
  (in requirements.txt); without it pypdf fails with "AES algorithm" and the
  scan reports the file as failed.
- **`stores/working_state.py`** — each persona's *working record*: what it is in
  the middle of for the user (Tom's campaigns, Linda's Coaches Notebook, Alice's
  list). SQLite (`data/memory/working_state.db`, the trade log's connection-per-call
  shape): records with an open/closed lifecycle and a current-state body, plus
  dated entries. Writes take the writer's key only; `block(owner)` packs the
  open records into the always-shown prompt block (§7).
- **`stores/discord_data.py`** — `DiscordData`: read-only view over a sibling "Discord
  Notifier" project's captured messages and trade alerts.
- **`stores/categories.py`** — the note-folder registry: seed folders, the
  voice-created/renamed overlay (persisted to `data/notes/categories.json`),
  `category_dir`, and the add/rename/delete API. This is runtime-mutable *state*,
  deliberately separate from `config.py`.

### Configuration
- **`config.py`** — pure constants: paths, audio/VAD parameters, barge-in
  thresholds, model ids, the system prompt, and `ensure_dirs()`. At import it
  overlays `data/settings/config_overrides.json` (whitelisted tunables only) so values
  adjusted in the dashboard reach the agent on its next start.

### Dashboard
- **`web/server.py`** + **`web/static/`** — the web dashboard
  (http://127.0.0.1:8765). Served two ways from the same module: **embedded in
  the agent process** (`serve_embedded`, started by `Agent.run()`, fails soft
  on a taken port), or **standalone** (`python -m web.server` /
  `dashboard.bat`) for browsing/config/ingest while the agent is off. Browse
  notes/folders/transcripts, inspect the live conversation history, the
  knowledge base, Discord captures, and session logs — and edit
  the tunable config values from a form. Stdlib-only and read-mostly: it writes
  `data/settings/config_overrides.json` (atomically) and accepts knowledge uploads. Its
  search is a plain substring scan — semantic search stays a voice feature.
  - The **Knowledge page is laid out for a user with tunnel vision**: a single
    ~560px column, numbered steps, 17px+ text, full-width 54px buttons, and
    stacked rows instead of a multi-column table (horizontal scanning is the
    pattern to avoid). A `@media (max-width: 620px)` rule tightens padding so
    the same layout survives heavy browser zoom. Keep new UI here to that shape.
  - **Knowledge upload/ingest** is the one heavyweight path. Files dropped on
    the Knowledge page stream to `knowledge/` via a `.part` rename, and
    "Ingest" runs a real ingest on a background thread. Pending (not-yet-
    ingested) files can be deleted from the page; ingested ones cannot, since
    their chunks live in Chroma — `remove_pending` refuses anything the manifest
    claims. That thread imports
    `KnowledgeStore` *inside itself*, so a dashboard that never ingests still
    starts instantly and loads no embedding model, and it holds the agent's
    single-instance lock for the duration — embedding writes the same Chroma
    store the agent has open, so an ingest and a live agent are mutually
    exclusive by design. The UI disables the button and says so while the agent
    runs; the server re-checks the lock regardless.
  - **Live controls** (the sidebar mute button, and the Conversation
    page's chat composer) are the one
    place the dashboard touches a *running* agent — and embedded, that touch
    is a direct method call: `/api/control/<name>` dispatches through the
    `CONTROL_ACTIONS` table onto `server.agent` (`agent.set_mute`,
    `agent.queue_typed_message` — public methods, called from HTTP handler
    threads exactly as the headset-button thread calls them). Standalone,
    `server.agent` is None and the routes answer honestly: "agent not
    running", or "the agent is running — use its dashboard" when the lock
    says one is alive in its own process. **To add a control**: one handler
    in `CONTROL_ACTIONS` (validate the payload, raise `ValueError` for a bad
    one → 400), one public Agent method, one button POSTing
    `/api/control/<name>`; the dispatch — which carries the one provenance
    log line — never changes. Typed messages ride the agent's existing
    interjection wake-up: queued, answered aloud at the next utterance
    boundary, never truncating speech, and working while muted.

### Display window
- **`display/`** — the visual aid for trading answers (#28): a native
  `pywebview` window in its **own process** (pywebview must own a main
  thread, and `Agent().run()` holds the agent's), launched by `Agent.run()`
  and polling the embedded dashboard's read-only `/api/display`. The card is
  set from `tools.dispatch`: a tool registered with `display=` leaves a card
  in `ctx.card`, built from the fixed blocks in `display/card.py` (a total
  first, sections per account, rows with a word badge, a label, a value and
  detail lines) in the same loop and from the same formatted figures as its
  returned sentence; dispatch hands it to `ctx.show` (the Agent's
  `show_card`). A tool that leaves none — a refusal, an error — is shown as
  its text. A value's kind decides colour: only `pnl` is coloured, by sign.
  `display/page.html` renders the blocks and nothing else; a new kind of
  answer picks from them rather than adding layout. A new card bumps a
  version; the window comes forward only on a version change, via the variant files
  (`windows.py`: SetWindowPos topmost-then-not with SWP_NOACTIVATE;
  `posix.py`: pywebview's `on_top`), and is created non-activating so it
  never takes the keyboard. It closes with the agent that launched it (#46):
  the agent passes `--agent-pid`, and each poll checks that process through
  the variant files' `agent_alive` (the process, not the route, so a slow
  reply never closes it). It once outlived the agent; the orphan held the
  display lock, every card relaunched a process that exited at once, and each
  launch reached the agent as an SMTC Pause, muting it unasked. The lock
  (`data/display.lock`) still keeps two windows from stacking; a card
  arriving while the window is closed reopens it.
  Delegated tasks get no `show`, so a background answer never swaps the card.

### Tools package
- **`tools/`** — the tool registry (§5). `__init__.py` holds the `@tool`
  decorator, the `ToolContext` dataclass, `api_tools()` (schemas for the API
  call), and `dispatch()`. Each `*_tools.py` module registers handlers for one
  domain.

### Trading package
- **`trading/`** — real trading on two brokers, as a variant package:
  multi-leg option strategy building (19 named strategies, validated against
  the live option chain), live quotes, order dry-run → confirmed submit →
  cancel, and realized/unrealized P&L from transaction history and live
  marks. `main.py` is the broker registry; `schwab.py` and `tastytrade.py`
  are the variants, each exposing the same module surface (client, chain
  fetch, order payload, parsers, quotes), and everything else — the ticket,
  the order gate, the engine, the P&L math — sees only the dataclasses in
  `models.py`. One engine per broker (`engine.get_engine(key)`), each with
  its own ticket, audit log and (Schwab) token file under
  `data/trading/<broker>/`, so a draft built on one account can never reach
  the other. Self-contained: the agent reaches it only through
  `tools/trading_tools.py`, the dashboard through lazily imported
  `/api/trading/*` routes (every route names its broker), and an
  unconfigured broker degrades to a friendly "not configured" message.
  - **Which broker a tool acts on is the persona's**, never the model's:
    `brain/agents.py` gives each hat a `brokers` tuple (Tom `schwab`, Bonny
    `tastytrade`, Linda both, read-only) and the tools resolve it from
    `ctx.active_agent`. Asking Tom for tastytrade is refused by name.
  - **Which account, one level down** (`trading/accounts.py`): a login can
    reach several accounts (the user's Schwab login shares two). They are
    discovered from the broker, never configured; the user's nicknames
    ("IRA") and each persona's chosen account live in
    `data/trading/<broker>/accounts.json`, set by voice with `set_account` or
    the Trading page's account buttons — the same choice. The choice is
    persisted on purpose (an account is a standing choice; retrieval focus
    isn't). Every answer names its account; `account` reaches another one or
    `"all"` (one block each, then a combined line added up in the sentence)
    without moving the choice. Orders act on one account: the ticket carries
    it, the review fingerprint includes it, so switching accounts after a
    review forces a new one. `SCHWAB_ACCOUNT_ID` / `TASTY_ACCOUNT_ID` are
    only defaults now. On 2026-10-15 two accounts stopped Tom cold and he
    told the user to edit a config file — that path is gone.
  - **tastytrade**: OAuth refresh token from `.env` (`TASTY_*`, or
    `TASTY_ENV_FILE`); sandbox unless `TASTY_ENV=live`; DXLink stream.
  - **Schwab**: three-legged OAuth2 whose refresh token dies after 7 days
    (`schwab.Client.auth_state` warns a day ahead; a lapsed one makes every
    call raise `BrokerError(code="auth")` with the sign-in hint, and the
    dashboard's Trading page runs the sign-in). No sandbox, no futures
    (Schwab's API), and REST quotes rather than a stream — Schwab allows one
    stream per user, which two processes would fight over, and `/quotes`
    already carries the greeks. Schwab's transactions are normalized into
    tastytrade's shape so `pnl.py` stays one copy.
  - Submitting requires a dry-run review of the exact current ticket
    (fingerprint-checked) plus an explicit spoken confirmation — the gate
    lives in `trading/orders.py`, shared by voice, web and both brokers.
    Design + API research: **TRADING_PLAN.md**, **TRADING_RESEARCH.md**.

- **The trade log** (`trading/trade_log.py`, `statement.py`,
  `trade_positions.py`; tools in `tools/trade_log_tools.py`) — Tom's SQLite
  ledger of the user's thinkorswim/Schwab fills, where most of the user's
  trading happens.
  - **Storage:** one row per broker order, keyed `(account, ref)`, with its
    legs in their own table.
  - **Writers:**
    - Email fill alerts, via `log_trade`. The alert text is parsed in code,
      cash is exact, and fees stay pending.
    - Account statements, via `import_statement`. They must tie out to their
      TOTAL row. Split fills of one order are merged. Statements are
      authoritative, so they replace the alert rows of the span they cover —
      an alert's `#` is not the statement's REF # for the same fill. The
      Trading page's drop zone (`POST /api/trading/statement`) runs the same
      import (`import_statement_text`). It keeps a copy in `STATEMENTS_DIR`
      only after a successful import, so the voice tool's "latest statement"
      is never a refused file. That folder defaults to `data/` because a
      personal path doesn't belong in the repo.
    - The Schwab API, via `sync_trades` (`schwab.trade_log_rows`). It
      writes the statement's own rows: a TRD row's REF # is the
      transaction's `orderId`, and a RAD (expiration) row's REF # is its
      `activityId`. Local time equals the statement's to the second, and
      the option items' `cost` sums to AMOUNT and the fee items' to the
      fees, to the cent. Verified on 83 of 83 statement rows (2026-10-15),
      so the `(account, ref)` key dedupes a sync against any import. It is
      authoritative like a statement: it supersedes alert rows in its span,
      up to a minute past its last fill, because alerts carry the fill's own
      time. It resumes a day before the log's newest non-alert row.
      Statements remain for history older than Schwab's one-year cap and
      for accounts not shared with the app.
  - **Fill grammar:** thinkorswim's line format, proven on all 110 fills of
    the 2026-09-20 statement. Anything else (iron condors, /ES futures
    options) is refused, not guessed.
  - **Positions are explicit** — a `positions` table, each trade carrying
    its `position_id` — because rebuilding positions per query gave three
    different short legs for one diagonal on 2026-10-15. Legs are never
    stored: a position's open legs are the net of its trades. **The
    one-match rule** (`trade_positions.closing`, applied by
    `trade_log.auto_assign`): a fill that closes or partly closes an open
    leg of exactly one position in its account joins it, so roll chains
    follow their position. No match, or several, and the user decides
    (`assign_trades`). The walk is chronological over the whole account, so
    out-of-order alerts don't matter. A statement import hands each
    superseded alert row's position to the statement row with the same legs
    nearest in time, then re-runs the rule (its expirations close legs).
  - **Unassigned trades follow the user's rule** — the minimal set of trades whose
    legs net to zero — computed by `trade_positions.group_positions`: each
    trade closes the smallest zero-sum subset of open trades that includes
    it, with ties going FIFO.
  - **Readers:** `query_trade_log` and `trade_log_positions`, for both Tom
    and Linda. Both ask which account rather than guess when there are
    several.

### Tests & scripts
- **`tests/`** — `unittest` suite over the pure logic (history, barge-in,
  gestures, summary parsing, model + project tools). Run:
  `python -m unittest discover tests`.
- **`scripts/`** — manual hardware probes (`test_pynput.py`, `test_rawinput*.py`)
  used while developing button handling; not part of the test suite.

---

## 4. How a conversation turn flows

1. `run_conversation_turn` calls `audio.collect_utterance` — blocks (cheaply)
   until a spoken utterance is captured, using VAD + endpointing.
2. `stt.transcribe` turns the audio into text.
3. `_converse_with_followups` **settles before calling**: after the utterance
   ends it listens for `CONTINUATION_SETTLE_MS` (`_await_continuation`); if the
   user resumes, the continuation is captured, merged, and the window restarts.
   Only once they've finished does it call `llm.converse` — **once**, with the
   complete utterance. This is what keeps a multi-part question (spoken with
   pauses) to a single billed model call. (An earlier design fired a speculative
   `converse` at each pause and discarded the reply when the user kept talking;
   that billed a full call per pause — §11.)
4. `converse` sanitizes + trims the transcript, appends the user message,
   **reads the utterance** (`brain/query.py`: one small model call over the
   last few exchanges → a self-contained query, a time window if a time was
   named, the tracked entities it is about), **pulls the Background**
   (`brain/context.py`: the facts about those entities by key, then the most
   relevant past exchanges, facts and knowledge chunks by rank), then loops: call the
   model with the frozen system prompt + Background + the last
   `CONTEXT_RECENT_EXCHANGES` exchanges verbatim → if it returned `tool_use`,
   dispatch each tool via the registry and feed results back → repeat until
   the model returns plain text. The "thinking" cue loops the whole time.
5. `say()` speaks the reply. While speaking, every mic frame is fed to a
   `BargeInDetector`; if it fires, TTS stops, the captured speech is pushed back
   for the next turn, and (optionally) the unsaid tail is remembered for a
   "continue" command. Every exit records how much was actually spoken
   (`last_heard`): SAPI reports the word it is on (`Speaker.spoken_chars`);
   the other backends are estimated from speaking time, pauses excluded. A
   reply held because the user was already talking was heard not at all.
   `llm.settle_reply` then rewrites the reply in history to that heard part,
   marked `REPLY_CUT_MARK` / `REPLY_UNHEARD_MARK` — the agent once argued
   from an answer it never said aloud (113 unspoken replies in two weeks,
   issue #26). A "continue" resume settles again with the longer part.
6. `_after_reply` drains, in fixed order, everything the reply's tool calls
   deferred: background delegations start (`ask_agent`), a prepared note runs
   the folder-choice dialogue and is filed (`save_conversation_note`), and a
   persona hand-off is performed (`switch_agent`, answering any forwarded
   question in the new voice). A note prepared *inside* a forwarded turn is
   drained right there — deferred work must never outlive the turn that
   created it (that leak once ate a "switch me back" command).
7. The transcript is saved to `data/conversation_history/<key>.json` after the turn. The
   exchange is handed to the memory worker (`_remember`) once settled —
   so memory holds what the user heard — and the worker embeds it into the
   persona's index and runs the fact extractor over it (`brain/facts.py`)
   on its own thread; nothing blocks the next turn. A turn nobody settles
   (a script, a turn that raised) is remembered whole at the next one.

### Personas and background delegation

Alice (general), Bob (notes/memory), Tom (trading on Schwab), Bonny
(trading on tastytrade) and Linda (coach) each keep their OWN
conversation with the user (`brain/agents.py`, one history file per persona)
and their own private memory. Switching personas swaps the whole thread
(`Claude.switch_to`): what one persona was told, another cannot see, and
context crosses over only as an `ask_agent` summary — ask Tom what you told
Alice and he says he doesn't have access and that Alice has it. Isolation
is structural (which files and Chroma collections get read), never a prompt
rule; the registry's `reads` grants are the one deliberate exception (a
future reviewer persona may be granted read access to a specialist's private
stores). Knowledge splits the same way: the shared `knowledge` collection
plus a private `knowledge_<key>` per persona, chosen per ingest.

A request can move between personas two ways, and the difference is the core
of the design:

- **`switch_agent` — the user moves.** They talk to the other persona from now
  on. Announced aloud with the persona's model ("Bob here, running on Haiku
  4.5") because the model is the one part of a switch you can't hear.
- **`ask_agent` — a task moves, and only on request.** The call goes through
  only when the user's current message names that persona
  (`agents.named_in`, any alias; `ToolContext.user_text`). Left to their own
  initiative, personas sent Bob "confirm it" and "check your log" jobs nobody
  asked for (2026-10-06); since the working record, a persona answers "do you
  remember…" from its own record and memory instead. A delegated save that
  names its folder files straight there (`Agent._direct_folder`); only a
  save without one runs the spoken folder dialogue. The other persona runs it in the background
  (`Claude.run_delegated_task`: an isolated mini tool-loop on its own thread,
  its own message list and `ToolContext` scoped to the delegate — so a
  delegated Alice searches ALICE's memory, which is what makes "ask Alice
  what we discussed" work), while the user keeps talking to the persona they
  were with. The result is
  queued as a spoken **interjection**, delivered in the worker persona's own
  voice at the next utterance boundary: after the current reply finishes, or
  immediately if the agent is idle (a `wake` event ends the listening wait,
  but never mid-utterance — the user is never cut off, and never spoken
  over). The delivery announcement is deliberately not interruptible: it is
  the one moment the background work has to reach the user. If the task
  prepared a note, the interjection runs the normal folder-choice dialogue —
  so it is the *worker* persona's voice asking "which folder?". What happened
  is folded back into the active persona's history via `record_tool_event`,
  and a note still waiting for its folder question at quit is rescued into
  its suggested folder rather than lost.

---

## 5. The tool registry

Tools are how the model reaches the app's data and actions. Each tool is a
decorated handler co-located with its JSON schema:

```python
@tool({"name": "...", "description": "...", "input_schema": {...}})
def my_tool(ctx, args):
    return "spoken-friendly result string"
```

- **`ctx`** is the shared `ToolContext` (the stores: `store`, `discord`, `kb`,
  `memory`; plus mutable session state: `pending_note`, `pending_switch`,
  `pending_delegations`, `convo_model`, `active_agent`, `focus`). Retrieval
  tools pass `ctx.active_agent` as the caller and the stores resolve what it
  may read (`agents.readable_owners`) — there is no parameter through which a
  tool can name another persona's collection.
- **`args`** is the raw input dict from the model.
- The return string becomes the `tool_result` fed back to the model.

`@tool(schema, display=heading_fn)` also puts every answer the tool gives on
the display window (§3, Display window), under `heading_fn(ctx, args)`: the
card the handler left in `ctx.card` (`display/card.py` blocks), or its text.
Trading's are `trading_tools.display_heading("Open positions")`; a future
domain (notes, email) needs only its own `display=`.

`api_tools()` produces the `tools=` list for the API call (optionally excluding
some, e.g. during the folder dialogue). `dispatch()` runs one call and turns any
exception into a `"Tool error: ..."` string so a tool bug can never kill the
conversation loop.

**Adding a capability is one function in one file** under `tools/` — no edits to a
central list or dispatch chain.

### Current tools by domain
- **notes** (`note_tools.py`): `search_notes`, `list_recent_notes`, `read_note`,
  `list_folders`, `create_folder`, `rename_folder`, `delete_folder`, `move_note`,
  `count_notes`, `save_conversation_note`.
- **discord** (`discord_tools.py`): `get_recent_discord_messages`,
  `search_discord_messages`, `get_recent_trades`.
- **time** (`time_tools.py`): `get_current_time`.
- **memory** (`memory_tools.py`): `recall` — the one tool past the Background:
  the caller's OWN exchange index (never another persona's, never the
  pre-isolation shared archive) by topic, by time window, or by exchange
  id (a fact's `from`), plus the reference material the caller may read
  (common + private), cited. §7.
- **working record** (`working_state_tools.py`, Tom/Linda/Alice):
  `update_record` (create, or replace title/body/kind; returns the record for
  read-back), `add_entry`, `close_record` (outcome required), `read_record`
  (full history, or the open + recently closed list). Owner is always
  `ctx.active_agent`; when each persona writes is its `record_rules` in
  `agents.py`. Excluded from the folder dialogue. §7.
- **focus** (`focus_tools.py`, Tom only): `set_focus`, `clear_focus`,
  `get_focus` — narrow retrieval to a strategy/underlying until cleared.
  A hard metadata filter on private collections, soft (fall back to
  unfiltered) on common; the active focus is folded into the system prompt so
  the model knows its retrieval is narrowed. Session state, never persisted.
- **project focus** (`focus_project` in `working_state_tools.py`, Tom only):
  work inside one open record, across sessions. Adds to retrieval rather than
  narrowing it, which is why it can persist where `set_focus` can't. §7.
- **model** (`model_tools.py`): `get_current_model` — a live read of which
  model and provider are answering, and as which persona. It resolves the same
  expression `converse()` routes the API call with, so it cannot disagree with
  reality. It exists because the model answers "which model are you?" from
  conversation history, which carries model choices that have since changed.
  The system prompt has always stated the truth, and the model overrode it
  from history three times in one session — "I'm Opus" while on Haiku,
  "DeepSeek V4 Flash" while on Opus 5 (session_2026-07-31.log 11:32 / 11:48 /
  12:23; histories were still shared across personas then, but a persona's
  own stale turns reproduce the failure fine).
  `config.model_identity_block` therefore makes it a hard rule: identity
  questions are answered by this tool or not at all. The tool result lands at
  the *end* of the context, where it outweighs old turns, and leaves an
  auditable `tool_use` line in the log.
- **model** (`model_tools.py`): `set_conversation_model` — switch the
  conversation model between Haiku 4.5, Sonnet 5.5, Opus 5.5, and (when
  `DEEPSEEK_API_KEY` is set) DeepSeek Flash / V4 Pro by voice. DeepSeek runs
  through its Anthropic-compatible endpoint via `Claude.client_for`, so every
  model shares one code path; `config.model_provider` is the routing *name*,
  and `brain/llm/deepseek.py` owns the endpoint, key, and quirks.
  A mid-session choice is remembered **per persona** (`Claude._model_overrides`)
  and follows that persona everywhere: `Claude.model_for(key)` is the one
  resolver behind `converse()`, background delegation, and the switch
  announcement ("Bob here, running on Haiku 4.5" — spoken because the model is
  the one part of a switch you can't hear). Delegation deliberately shares it:
  when it ran on the registry default instead, a delegated Alice answered
  "Haiku" seconds before the switch announcement said "DeepSeek V4 Flash"
  (session_2026-08-10.log 18:22).
- **project** (`project_tools.py`): `describe_project` — returns this document so
  the agent can answer questions about its own design.
- **agents** (`agent_tools.py`): `switch_agent` — hand the user over to another
  persona (deferred via `pending_switch`, so the goodbye finishes in the old
  voice); `ask_agent` — delegate a task to another persona in the background
  (deferred via `pending_delegations`; result spoken as an interjection — §4);
  `create_agent` (Tom only, #72) — a new persona under a new name, a copy of
  the caller with a fresh context: its coded entry is the caller's coded
  parent's (tools, brokers and record rules follow Tom's code), it starts with
  the caller's dashboard edits, and every store, thread and record is keyed by
  the new key, so all start empty. Listed in
  `data/settings/created_agents.json`, apart from `agents.json` so a dashboard
  reset can't delete one; refused unless the user's message says the name.
  No delete yet, by request.
- **trading** (`trading_tools.py`): `trading_status`, `get_quote`,
  `list_expirations`, `build_strategy`, `adjust_leg`, `set_order_terms`,
  `price_order` (live quotes + dxFeed greeks per leg and net; no broker
  call, so buying power can't block it — a rejected dry run once hid the
  price and Tom decided he couldn't price options, 2026-10-05),
  `review_order` (the dry run only), `submit_order` (requires review + explicit confirmation),
  `list_orders`, `cancel_order`, `get_positions`, `get_pnl`, `get_balance`
  (net liquidating value, cash, buying power), `set_account` (choose or name
  an account), `clear_ticket` — real trading on the persona's broker (Tom →
  Schwab, Bonny → tastytrade; see the trading package above). The read tools
  take an optional `account` (nickname, last digits, or `all`) and `broker`
  (for Linda, who covers both brokers); totals across accounts or brokers are
  only ever summed in the sentence.
- **trade log** (`trade_log_tools.py`): `log_trade` (an email fill alert →
  one logged order), `import_statement` (a thinkorswim statement CSV →
  authoritative rows with fees; refused unless it ties out to its TOTAL row),
  `sync_trades` (the same authoritative rows straight from the Schwab API,
  every shared account, resuming where the log ends),
  `query_trade_log` (trades + exact totals + open legs, filtered by period,
  account, symbol, strategy, refs, `position`, or `record` — the positions
  serving a campaign), `trade_log_positions` (named positions, then
  unassigned trades under the user's zero-net rule, with exact P&L),
  `assign_trades` (the user's answer for an ambiguous fill: an existing
  position or a new named one, optionally tied to a campaign record).
  `log_trade` says where each new fill landed, or what to ask. A position
  names its campaign by record id; `working_state.title` is the permission
  check, so neither store reads the other's tables. Writers are Tom's; the
  two readers are Linda's too. Details under the trading package above.

---

## 6. Conversation history & the invariant that once bricked the app

Each persona's live conversation is persisted to `data/conversation_history/<key>.json`
after every turn and restored on the next boot (the pre-isolation shared
`history.json` is parked as `.bak` by a one-time migration). The Anthropic API enforces invariants a saved history
can silently violate: every `tool_use` must be answered by a `tool_result` in the
next turn, and roles must alternate. A turn abandoned mid-tool-loop (e.g. by the
barge-in / listen-while-thinking path) could persist an assistant `tool_use` with
no matching `tool_result`. Because the file reloads on every launch, one such bad
save caused a `400 Bad Request` on startup **every time** — the app was bricked,
not merely crashed once.

`history.sanitize()` fixes this: it drops any `tool_use` without a result (and any
orphaned `tool_result`), then merges adjacent same-role turns so alternation
holds. It runs on load, before every send, and before every save, so a history
can never be persisted — or replayed — in a shape the API rejects. `converse`
also catches per-turn API errors so one bad request logs and continues instead of
taking down the whole session.

**The one local-only field.** Saved messages carry a `ts` (local ISO time)
beside `role` and `content`, so the dashboard can date the transcript.
`history.save()` stamps it — the single point every persisted message passes
through, chosen over the five append sites because one of those would
eventually be missed. The cost is that the stamp is the *end of the turn*, so a
question answered after a long tool loop is labelled seconds late; the
alternative bought precision nobody asked for at the price of a field that goes
missing. Messages restored from a pre-`ts` file get `""` (time unknown, shown
without a time) rather than today's date. The API rejects fields it doesn't
define, so `llm.cached()` — the one place a stored history is handed to the
API — copies each message down to `role` and `content` on the way out.

---

## 7. Memory: verbatim tail, retrieved exchanges, derived facts, notes/knowledge

What the model sees about the past is chosen by relevance and recency — and
by key when the question names a thing it tracks — never by a fixed window.
The design follows the field's baseline for conversational agent memory
rather than inventing one: round-level records as the VALUE (LongMemEval
found one-exchange records read better than session summaries), hybrid
dense + BM25 retrieval (the "minimum viable baseline" of every production
RAG guide; embeddings miss exact tickers, names and numbers), an
exponential-decay recency term (Park et al.'s Generative Agents memory
stream), write-time fact extraction with update semantics for what is true
NOW (the Mem0 pattern), a query rewrite before retrieval, and a frozen,
cached system prefix with the volatile Background after it (Anthropic's
prompt-caching layout).

1. **Verbatim tail** — the last `CONTEXT_RECENT_EXCHANGES` exchanges go to the
   model word for word, as a coherence anchor for "yes, do that". The
   persisted transcript (`data/conversation_history/<key>.json`, capped at
   `HISTORY_MAX_MESSAGES`) is the *dashboard's* record, not what the model
   sees; `history.tail_start` picks the tail in exchanges, not messages, so an
   exchange that used a tool is never split.
2. **Exchange index** — every exchange is embedded into `conversations_<key>`
   the moment its turn ends (`ConversationMemory.index_exchanges`, also called
   at boot over the saved threads, idempotently — deterministic ids, so a
   deferred self-note overwrites its exchange). Each exchange is stored under
   TWO keys that share one value: the parent record (the whole
   `user:…/assistant:…` text) and a companion (`<id>:a`, the LEAD LINE of the
   reply, carrying the parent id and the full text in metadata). The lead
   line is the sentence that frames the exchange; the user's turn and the
   rest of the reply are its substance, and a vector over the substance
   matched neither — for "what is my to-do list" the read-back ranked 93rd
   keyed on the whole exchange, 69th on the whole reply, 9th on its lead line
   (measured 2026-09-18 over 259 exchanges). Hits
   collapse to the parent id before fusion and BM25 indexes one entry per
   exchange, so a record never counts twice. The collections are in cosine
   space (chromadb lets the embedding function choose it), which
   `context.similarity` reads from `chroma_store.SPACE` — until 2026-09-18 it
   assumed squared-L2 and the relevance gate never fired. Each turn
   `brain/context.py` pulls candidates, dense and lexical, fuses them
   (`score = cosine + 0.5·bm25_rel + 0.3·recency`, gated at
   `CONTEXT_MIN_SIMILARITY` / `CONTEXT_MIN_LEXICAL`), fills
   `CONTEXT_CONVO_CHARS` by *marginal* score (MMR, `CONTEXT_MMR_LAMBDA`: a
   redundancy penalty against what is already kept — the top of a ranking is
   often a cluster of near-duplicates, and nine exchanges *about* keeping a
   list once filled the budget ahead of the list itself), then knowledge
   chunks into `CONTEXT_KB_CHARS` plus the leftover, and renders the
   Background as the last system block. Before any of this the utterance is
   READ (`brain/query.py`, one `QUERY_MODEL` call over the last
   `QUERY_RECENT_EXCHANGES` exchanges): "what about the other one?" becomes
   a query that can retrieve; "this morning at 9:41" becomes a time window —
   a `where` on `epoch` that replaces the gate on both memory stores, since
   time words carry no embedding signal (the exchanges it means sat at
   cosine 0.02–0.09; LongMemEval's time-aware expansion); and the tracked
   entities it names are read by key (item 3). The rewrite never blocks a
   turn: a failure or a `QUERY_TIMEOUT_S` timeout retrieves on the raw words.
   Records whose stamp is a flush time rather than a speech time (the old
   staging file's) are marked `approx`, render as "on or before …", and never
   satisfy a window. The pre-isolation `conversations` collection stays on
   disk, untouched, and no persona reads it, not even as a fallback (#74): a
   brand-new assistant once opened on July's summaries as its own past.
3. **Fact store** (`brain/facts.py`, `facts_<key>`) — what is TRUE NOW,
   derived from the exchanges. Retrieval over exchanges answers "what was
   said"; it answers "what is the current state of X" badly by construction,
   because the state is spread over every exchange that changed it and top-k
   under a budget has to find all of them — six to-do items arrived in six
   exchanges on 2026-09-18 and the persona could recall one. After each
   reply, off the speaking path, the memory worker hands the finished
   exchange and the current facts it may touch — by hybrid search on its
   text, plus the most recently established ones (the list being built now,
   whatever the new item's words) and every current fact of the entities
   those name — to an extractor (`FACTS_MODEL`), which answers with add /
   update / supersede
   operations: a list is ONE fact whose value is its complete current
   contents, so "add item four" updates it rather than adding a fourth loose
   record. Nothing is deleted — a superseded fact leaves retrieval but keeps
   its `superseded_by` / `superseded_epoch`. Every fact names its source
   exchanges (`source_ids`, rendered as `from=` so the model can read the
   words behind it with `recall`) and is labelled `source="fact"` with
   `as_of` — derived, not a quote. Facts about an entity the query names are
   pinned first in the Background and never cut to the per-hit cap; the rest
   rank with the exchanges. The store is a DERIVED INDEX:
   `scripts/rebuild_facts.py` drops it and re-reads every exchange, so an
   extractor bug is fixed in the prompt, never in the data; a boot reads
   whatever the worker had not reached (the `extracted` mark on the parent
   record), oldest first, in the background.
4. **recall** — the one tool past the Background: a second question the model
   only knows to ask after reading the first answer, the exact exchanges
   behind a fact (`ids`), a stretch of time read in order (`period` /
   `since` / `until`, with or without a topic), or more depth than the budget
   holds (`MEMORY_SEARCH_RESULTS`, `KB_SEARCH_RESULTS`). It runs the same
   ranking as the Background, never returns the verbatim tail (a persona once
   read its own answers from three minutes earlier back as corroboration),
   and covers the reference material too.
5. **Notes and knowledge** — deliberate, saved artifacts, filed in category
   folders and semantically searchable, plus the shared `knowledge`
   collection. Notes and common knowledge are the SHARED write paths:
   information meant for every persona belongs there, not in a private
   thread.
6. **Working record** (`stores/working_state.py`) — the one layer that is NOT
   chosen by relevance. Everything above has to win a ranking every turn, and
   what loses might as well not exist: the 9/30 campaign plan lost to course
   transcripts, and Tom used the "red" account nickname in 8 of 8 turns where
   the fact reached him and 0 of 16 where it didn't
   (`docs/analysis/2026-10-01-tracking-failures.md`). So what a persona is in
   the middle of — Tom's campaigns, Linda's Coaches Notebook, Alice's list —
   is written by the persona itself (`update_record` / `add_entry` /
   `close_record`, on concrete triggers in its `record_rules`) and shown every
   turn in full. Its prompt block sits between the static system prompt and
   the Background with its own cache breakpoint, so it is re-cached only when
   a write changes it; it is built once per turn (a mid-turn rebuild would
   cost later rounds the history cache), packed to `WORKING_RECORD_CHARS` by a
   fixed order — headers by recency (title-only past the budget), each
   record's last `WORKING_RECENT_ENTRIES` entries, then the newest of the
   rest — and declared authoritative over the Background. Bodies over
   `WORKING_BODY_CHARS` are refused, not truncated, so no rule is silently
   cut. Overlap with facts is by design for now: facts are learned
   automatically about everything, the record holds what is in progress, and
   the record wins when they disagree. `record_rules` is code, not an
   overlayable field — a dashboard persona once replaced Linda's coded one,
   check-in instruction included. Every write logs one `records` line, which
   `scripts/audit_sessions.py` counts per persona per day.
7. **Project focus** (#63) — one memory, with one record lifted out of it on
   the user's say-so. A project is an open record; the `focus` table in
   `working_state.db` holds which one, so it survives a restart and closing
   the record ends it in the same transaction. A turn ending in focus stamps
   `project` on its user message (like `ts`, stripped by `llm.cached`), and the
   exchange and the facts it produces carry that label; a fact updated outside
   focus keeps its label. `build_context` then runs the ordinary pull untouched
   and adds `project_candidates`: the project's own records, searched with its
   title in the words, filling `CONTEXT_PROJECT_CHARS` on top. In regular mode
   labels are ignored. Three decisions came from replaying the 2026-11-02
   Rooftop failure, where "did we save the draft?" found no trace of a save:
   telling the rewrite model the project's name didn't help, because the recent
   turns said "SPX"; a score boost on the shared ranking was either too weak or,
   once strengthened, left 1 of 10 usual memories for a question about another
   position; a separate budget does neither, so everything the ordinary pull
   keeps is still kept. In focus, `update_record` with no id is refused rather
   than creating or overwriting, since an id-less call is what made the
   duplicate on 2026-11-01. Delegations can't change focus. Older conversations
   have no label and stay reachable through the ordinary pull. Focus only helps
   once the user asks for it: Tom never enters it himself.

Every turn logs the rewrite (`query` logger), one `context pull` line and,
with `CONTEXT_DEBUG_LOG`, the per-candidate table and the block itself
(DEBUG on the `context` logger); every learned exchange logs its fact counts
(`remembered exchange`). The thresholds in `config.py` are tuned from those
lines and from `scripts/eval_retrieval.py`, which replays logged questions
against a copy of the store as it stood at the time — `--extract` runs the
extractor on the copy, `--understand` the rewrite, `--set KEY=VALUE` sweeps
a knob — and reports where each expected exchange, or a fact built from it,
ranked. The two per-turn model calls were the levers deliberately left
unpulled while their value was unproven; the 2026-09-17/18 list incidents
settled it — context quality first, cost and latency after (the user's
call, 2026-09-22). A cross-encoder rerank was measured on 2026-09-18
(`ms-marco-MiniLM-L6-v2`, on the harness's own candidates) and rejected: it
put a July summary first but lost the list read-backs the plain fill kept —
MS MARCO passage relevance prefers exchanges that restate the question over
the one that answers it, on short spoken exchanges asked about as a
conversation. MMR at the fill fixed those cases without a second model.

---

## 8. Where data lives

```
data/notes/<Folder>/       notes: <id>.md (summary + frontmatter) + <id>.transcript.md
data/notes/_pending/       transient live transcript while recording
data/notes/index.json      ordered record of every note (title, date, category)
data/notes/categories.json voice-created/renamed folders overlaid on the seed defaults
data/conversation_history/<key>.json  each persona's transcript (sanitized on every save)
data/memory/chroma/        Chroma index: notes, knowledge, per-agent knowledge_<key>,
                           conversations_<key> (two key records per exchange) and
                           facts_<key> (derived from them; rebuildable), plus the
                           pre-isolation shared conversations archive (kept, never read)
data/memory/working_state.db   each persona's working record (campaigns, notebook, list)
data/settings/             dashboard edits: agents.json, config_overrides.json,
                           and agent_state.json (the active persona)
data/gmail/client_secret.json  Google OAuth client (from the Cloud console)
data/gmail/token.json          Gmail token, written by `python -m lib.gmail_auth`
data/trading/trade_log.db      Tom's SQLite log of thinkorswim/Schwab fills
data/trading/<broker>/         per broker: ticket.json, orders_log.json,
                               accounts.json (nicknames + chosen account), and
                               Schwab's tokens.json (the 7-day sign-in)
data/agent.lock, display.lock  single-instance locks (transient)
knowledge/           reference PDFs/text/video you ingest + manifest.json
logs/                dated session logs
```

Everything under `data/`, `logs/`, `knowledge/`, and `.env` is gitignored — the
user's content and keys never enter version control. An install from before
the topic folders (#49) is moved into them once, by `config.migrate_layout()`
under the single-instance lock at the agent's (or standalone dashboard's)
start; it never overwrites, and logs anything it leaves behind.

Only one agent may run against this directory at a time. At startup
`lib/single_instance/` takes an OS lock on `data/agent.lock` (`msvcrt` in
`windows.py`, `fcntl.flock` in `posix.py`); a second
launch finds it held and exits with a spoken notice, so two instances can't race
on `history.json` / the Chroma index (which would corrupt them) or talk over each
other. The OS drops the lock when the process exits — including on a crash — so
no stale lock is ever left behind.

Every state file the app rewrites — `history_<key>.json`, `index.json`, `categories.json`, the knowledge `manifest.json`, and each note's
`.md` summary — is written **atomically** via `atomic_io`
(`write_text_atomic` / the `write_json_atomic` convenience wrapper): temp file,
fsync, then `os.replace` (an atomic same-volume rename). A power loss mid-save
therefore leaves either the complete old file or the complete new one, never a
torn or empty file. The two intentional exceptions are the live-transcript
*append* (incremental durability by design) and the WAV keepalive (not user
data). Chroma is SQLite, already crash-safe by design.

---

## 9. Headset button & barge-in

One physical play/pause button drives everything, listened for on two channels at
once (keyboard hook for wired/dongle headsets; SMTC for Bluetooth-native ones).
`ClickGestureDecoder` dedupes across channels and resolves gestures: **1 click =
mute, 2 = toggle notetaking, 3 = quit**. Every accepted press immediately
*pauses* output (the "hush" path) because a state-tracking dongle swallows the
next press if playback continues through it — but pausing, not purging, because
at press time the gesture hasn't resolved yet. `_hold_for_gesture` then waits for
it: **mute deafens the microphone at once and lets the reply finish** (muting
stops listening, not talking), while notetaking and quit end the reply for good.
Mute is also the one command that never abandons a turn — a click while the
model is still thinking leaves the answer to arrive and be spoken; only
notetaking and quit abort (the `silence` event marks which is which). The
acknowledgement rides a second `Announcer` voice so it overlaps the reply
instead of queueing behind it. A press with no gesture behind it resumes after
`GESTURE_VERDICT_TIMEOUT_S`, and a backend that can't pause falls back to
stopping. Voice barge-in is separate:
while the agent speaks, start talking and `BargeInDetector` stops it and captures
your words. See `MEDIA_CONTROL.md` for the full hardware story.

---

## 10. Extending the project

### Where each kind of addition goes

Each row is meant to be the ONLY place you touch. If a change starts spreading
past its row, that is the signal to stop and look for the seam you're missing
rather than to keep editing — see the duplication rule in `CLAUDE.md`.

| To add… | Edit | Notes |
| --- | --- | --- |
| **A voice tool** | one decorated function under `tools/`, plus its module import at the bottom of `tools/__init__.py` | the `@tool` schema IS the content; the body should be a call into a store (§5) |
| **A dashboard control** (button that acts on the live agent) | one handler in `CONTROL_ACTIONS` (`web/server.py`), one public `Agent` method, one front-end button POSTing `/api/control/<name>` | never the dispatch or routing — they are generic and carry the one provenance log line |
| **A persona** | one entry in `brain/agents.py`'s `AGENTS` (`name, role, persona, aliases, model, tools, tts_voice, tts_rate`) | aliases must stay globally unique or `match_address` becomes ambiguous |
| **A note folder** | created by voice at runtime; or seed one in `stores/categories.py` | |
| **A tunable** | the constant in `config.py` (with its rationale comment), its type in `OVERRIDABLE`, and a `TUNABLES` row in `web/server.py` | the row generates the Config-page control AND its server-side validation |
| **A dashboard page** | a `views.<name>` function in `web/static/app.js`, a nav link in `index.html`, and its read-only API route | 12 views exist; copy the nearest one's shape |
| **A different speech/embedding engine** | `speech/stt.py`, `speech/tts/` (a variant file), or the store's `_ensure_chroma` | orchestration never names a backend |
| **A shared test fake** | `tests/agent_fixtures.py`, `tests/llm_fixtures.py`, `tests/trading_fixtures.py` | extend these; a fourth copy of a fake is the bug this convention exists to stop |

### Limits, and the number that triggers each

None of these are bugs — they are deliberate bounds. They are written down
because code that *assumes* a limit away breaks quietly: the dashboard's chat
box first shipped watching the history message count grow, which a full
history never does.

| Limit | Now | What happens past it |
| --- | --- | --- |
| Conversation transcript | **40 messages** (`HISTORY_MAX_MESSAGES`, adjustable 4–200 on the Config page) | oldest turns fall off the saved thread — scrolling up on the Conversation page pages them back in from the exchange index (`ConversationMemory.page_before`); they were indexed the moment they ended (§7), so the model can still retrieve them; the count stops growing |
| Model context per turn | last **2 exchanges** verbatim + **4000 + 3000 chars** of retrieved Background (`CONTEXT_*`, Config page) | lower-ranked candidates are dropped (facts about an entity the question names come first and are never cut); the `context pull` log line shows what was kept |
| Dashboard note search | every note file opened per query (**291 notes** when this was written — check the Overview page for today's count) | linear; fine at hundreds, slow in the low thousands. Deliberately a substring scan — semantic search stays a voice feature (Chroma), so this path never loads the embedding model |
| Turns | **one at a time** | the loop is blocking. A typed message waits for an utterance boundary; during note-taking it waits for the note to end. Background delegations (`ask_agent`) are the exception — they run on threads and speak their result at the next gap |
| Tool rounds per turn | **15** conversation, **8** delegated | the loop bails with a spoken "I got stuck repeating tool calls" rather than billing forever |
| Knowledge ingest | mutually exclusive with a running agent | both write the same Chroma store; the single-instance lock enforces it, so the dashboard's Ingest button is dead while the agent runs |
| Agent instances | **one** | the lock (`lib/single_instance/`). A second would double the Whisper + embedding memory and race on history and the index |
| Typed message | **4000 chars** (`MAX_MESSAGE_CHARS`) | rejected with a 400; a message is a question, not a document |
| One utterance | **30 s** (`MAX_UTTERANCE_S`) | capture is cut and transcribed as-is |

### Tuning

Audio thresholds, models, endpointing, barge-in sensitivity, the transcript
cap, and the retrieval budgets/floor are constants in `config.py`, adjustable visually on the dashboard's
Config page — edits persist to `data/settings/config_overrides.json` and apply at the
agent's next start.

### Roadmap (not yet built)
- **Event-driven core** — replace the blocking loop with actors (Ears, Mouth,
  Brain, Buttons) coordinated by an explicit state machine, so features like
  streaming replies, a wake word, or a second IO surface become declarative
  transitions instead of interleaved polling.
- **Engine interfaces** — formal `SpeechToText` / `TextToSpeech` / `ChatModel`
  protocols so backends (streaming Whisper, neural TTS, streaming Claude) are
  swappable without touching orchestration.

---

## 11. One reply per turn (and why the model isn't called until you finish)

Speech recognition ends an utterance after `CONVO_ENDPOINT_MS` of trailing
silence — but a natural pause mid-thought can be longer than that, so the app
must tolerate you continuing after it thinks you stopped.

The **original** approach fired `converse()` speculatively the instant the
utterance endpointed, in a background thread, while watching the mic. If you
kept talking, it waited for that in-flight call to finish, threw the reply away
(`discard_last_turn`), and re-asked with the merged text. Because Anthropic's
non-streaming `messages.create` generates (and bills) the whole response
server-side, **every mid-thought pause cost a full, discarded model call** — and
more if the speculative call fanned out into a tool loop. On a pricier model
(the `set_conversation_model` tool can switch to Opus) that adds up fast.

The **current** approach settles first: after the utterance ends,
`_await_continuation` listens for `CONTINUATION_SETTLE_MS`; if you resume, the
continuation is captured, merged, and the window restarts; only once you've
truly finished is `converse()` called — exactly once, with the complete
utterance. You hear the same single reply you always did (the speculative
intermediate replies were never spoken anyway), but nothing is generated or
billed until the turn is complete. The cost is a small, tunable latency
(`CONTINUATION_SETTLE_MS`) before each reply. The behaviour is covered by
`tests/test_continuation.py` (one `converse` per turn, continuations merged,
coughs and hotkeys cost nothing).
