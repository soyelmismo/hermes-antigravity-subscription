# Antigravity Subscription DirectSDK Provider for Hermes Agent

> [!WARNING]
> **Deprecated as of v1.0.36.** Existing installations can still use this provider. For new setups, choose a maintained provider in `hermes model`.

<p align="center">
  <img src="assets/banner.jpg" alt="Antigravity Subscription DirectSDK Banner" width="100%" />
</p>

[![Hermes Agent Plugin](https://img.shields.io/badge/Hermes%20Agent-Plugin-purple.svg)](https://hermes-agent.nousresearch.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tested with Hermes](https://img.shields.io/badge/Hermes-v0.21%2B-green.svg)](https://github.com/nousresearch/hermes-agent)

Hermes Agent model provider that routes inference through an active Google Antigravity account using the local `agy` binary.

This plugin lets Hermes use Gemini and Claude models through your existing Antigravity quota.

---

## How It Works

- **Token streaming**: Reads stdout chunks from `agy --output-format stream-json` and yields standard completion deltas as they arrive on both plain and tool-enabled turns (holding only incomplete `<tool_call>` frames until closed), keeping TTFT accurate and resetting Hermes's stale-stream timer on long generations. Set `ANTIGRAVITY_BUFFER_TOOL_TURNS=1` to restore provisional buffering on streaming tool-enabled turns. Non-streaming requests (`stream=False`) still buffer until validation. Older Hermes versions without streaming support keep the non-streaming path.
- **Stream timeouts**: Streaming calls use the read budget of the `httpx.Timeout` Hermes passes (for `agy://local`, normally `HERMES_API_TIMEOUT`, 1800 s) as the turn deadline. Scalar timeouts are unchanged; with no timeout the 300 s default applies. A turn that ends without agy's `result` event reports why reading stopped (`stream deadline` or `stdout closed`), the elapsed time, and the age of the last stdout line.
- **Tool call routing**: The model emits `<tool_call>` tags in text. The plugin parses these into OpenAI function call deltas, so Hermes executes tools on the host instead of `agy`. A literal `</tool_call>` inside a JSON argument does not end the frame, multiple calls in one turn get unique indices and ids, a stream that ends inside an unfinished block fails the turn instead of returning the raw block as assistant text, and if the model emits a simulated `Tool Result (<id>):` header after valid tool calls, the plugin terminates the runaway `agy` subprocess immediately and finishes with `finish_reason="tool_calls"`.
- **Prompt size**: Continuation turns skip an unchanged assistant reply that `agy` already has, including tool calls whose JSON was only reformatted by Hermes. On full sends, oversized tool calls older than the last eight assistant tool-call messages become plain historical notes, not executable frames. Recent calls and the active user request stay intact.
- **Early quota detection**: While waiting for the first content event, a log watcher aborts the turn on `RESOURCE_EXHAUSTED`/429 or credit-cap lines written during that turn. Log mtimes are compared in wall-clock time; `init` alone does not disarm the watcher, the first non-init event does.
- **Optional custom agent (opt-in)**: Starting in `agy` 1.5.17, Google bills custom-agent conversations (`--agent`) at 4x Gemini 5-hour and weekly quota per token (`google-antigravity/antigravity-cli#1890`), so the plugin runs `agy`'s default agent by default at the standard 1x rate. Setting `ANTIGRAVITY_ENABLE_CUSTOM_AGENT=1` opts back into spawning `agy` (1.5.16+) with `--agent hermes-inference-backend`, a Markdown agent written under the isolated HOME (`.gemini/config/agents/`) with `excludeDefaultComponents: true` and `read_file` as its only native tool. Older `agy` versions, `ANTIGRAVITY_DISABLE_CUSTOM_AGENT=1`, an `--agent` already present in `ANTIGRAVITY_ARGS`, or a spawn `agy` rejects all fall back to the default agent.
- **Tool execution guard**: `agy` registers local system tools by default. This plugin runs `agy` in headless mode without permissions skip flags. If `agy` attempts to execute an internal tool step, the stream closes and terminates the child process. On the first blocked worker turn with host tools, the plugin discards provisional output and Hermes can retry with a concrete `<tool_call>` example. A second blocked attempt raises a provider error eligible for configured fallback instead of delivering a notice as the assistant reply.
- **Thinking effort mapping**: Maps Hermes reasoning effort settings (`low`, `medium`, `high`, and `xhigh` where the model supports it) to backend model variants (`gemini-3.8-flash-low`, `gemini-3.8-flash-high`).
- **Subagent concurrency**: Each completion turn runs in its own process group (`start_new_session=True`). Multiple Hermes subagents can request completions concurrently without shared state.
- **Windows console suppression**: On Windows, every console-subsystem child (`agy`, `cmdkey`, `taskkill`, and `agy models`) is spawned with `CREATE_NO_WINDOW`, so a GUI-hosted Hermes without a console of its own gets no visible console window per call. `AGY_CLI_DISABLE_AUTO_UPDATE=true` is set in the child environment so `agy`'s background updater cannot open one either.
- **Filesystem isolation**: Subprocesses run in an isolated, private temporary working directory per client and slash commands are disabled. Local `GEMINI.md` and `AGENTS.md` project files are not read.
- **Tool output pruning**: Old tool results (diffs, directory trees, test output) dominate wire payload in long sessions. The prompt builder keeps the last 8 tool results intact and caps older tool outputs at 300 characters. A 20k character safety limit with head/tail preservation guards individual tool calls. In a 336-message session, this cut wire payload from 600 KB to 180 KB (70% reduction).
- **Error classification and recovery**: `classify_api_error` detects `agy` PubSub stalls (`subscriber fell behind updates, stalled for 5s`), trajectory limits, and empty SUCCESS status (returning `context_overflow` with `should_compress: True`). It classifies credit balance exhaustion and billing caps as `billing` for immediate failover, and maps account verification and Terms of Service notices to `auth_permanent` to surface resolution links without retry loops.
- **Tool-call argument repair**: models escape shell and Python commands by hand inside `<tool_call>` JSON and slip in two ways: a backslash before a character JSON cannot escape (`find \( ... \)`, `grep 'a\|b'`) and a bare `"` inside a string (`f'{"DIR" if d else "FILE"}'`). The plugin repairs both at the decoder's error position by inserting a backslash (`\'` is the exception: JSON never escapes a single quote, so it becomes a plain `'`) and checks the repaired object against the tool schema. Only repaired arguments are checked against the schema; valid JSON passes through unchanged and Hermes validates it as before. A call it cannot repair is never handed to Hermes: on a worker the model is asked to re-emit only that call (at most twice); otherwise the turn fails without executing anything.
- **Prompt and cache usage**: `agy` reports fresh input and cache reads separately. The Chat Completions response reports their sum as `prompt_tokens` and preserves cache reads in `prompt_tokens_details.cached_tokens`. `total_tokens` adds completion tokens to the full prompt. This is token telemetry, not the subscription quota meter.
- **Usage after a resumed worker**: a worker reaped while idle resumes its agy conversation with `--conversation`, whose usage counters continue from the session total. The respawned worker starts from the previous worker's usage snapshot, so its first turn reports that call only instead of the whole session.

---

## Models

| Model | Suffix | LLM Context | Plugin Declared | Supported Efforts |
| :--- | :--- | :--- | :--- | :--- |
| `gemini-4-hydrogen` | `-low`, `-medium`, `-high`, `-xhigh` | 1M tokens | 460k tokens | `low`, `medium`, `high`, `xhigh` |
| `gemini-3.8-flash` | `-low`, `-medium`, `-high` | 1M tokens | 460k tokens | `low`, `medium`, `high` |
| `gemini-3.7-flash` | `-low`, `-medium`, `-high` | 1M tokens | 460k tokens | `low`, `medium`, `high` |
| `gemini-3.6-flash` | `-low`, `-medium`, `-high` | 1M tokens | 460k tokens | `low`, `medium`, `high` |
| `gemini-3.1-pro` | `-low`, `-high` | 2M tokens | 460k tokens | `low`, `high` |
| `gpt-oss-120b` | `-medium` only | 128k tokens | 128k tokens | `medium` |
| `claude-sonnet-4-6` | None | 200k tokens | 239k tokens | None (agy rejects `--effort`) |
| `claude-opus-4-6-thinking` | None | 200k tokens | 239k tokens | None (agy rejects `--effort`) |

**Dynamic discovery per account.** Available models and supported reasoning efforts are discovered dynamically from `agy models`. The picker reflects the exact models available on the user's account and subscription tier (including preview models or custom models configured in `agy` settings). A model that agy lists by bare name takes no `--effort`. A requested effort that the model lacks maps to the nearest supported one, the stronger on a tie (`medium` on `gemini-3.1-pro` becomes `high`). `xhigh` is a level of its own above `high` on agy 1.5.16: `gemini-4-hydrogen` takes it, a model without it gets `high`, and Hermes' `max` and `ultra` resolve to it. On the same prompt `gemini-4-hydrogen` spent 22.7k tokens thinking at `xhigh` against 13.1k at `high`. The result is cached for 15 minutes; a model the cached snapshot does not list triggers one re-probe per minute, so a family agy added resolves from the catalog instead of the prefix heuristics (issue #56 in `soyelmismo/hermes-antigravity-subscription`). When `agy models` fails, `models.py` serves an emergency fallback marked as a placeholder and logs one `warning` per minute with the cause (issue #55 in `soyelmismo/hermes-antigravity-subscription`), so a failed probe is not served as if it were the account's list. An `-xhigh` variant that `agy models` reports groups into its base model as the `xhigh` effort and is never listed as a separate bare-name model.

> **Claude Model Aliases**: Requests for `claude-sonnet-5-5` or `claude-opus-5-5` resolve dynamically if present in the user's `agy models` catalog; if the account lacks them, they gracefully fall back to `claude-sonnet-4-6` and `claude-opus-4-6-thinking`.

> **Gemini full sends are split into parts**: `agy` silently cuts one long Gemini user message and keeps only its head (a 397k-char history arrived with its middle and end missing). When a full send (new worker, gateway restart, history rewritten by compaction) is heavier than one part (`HERMES_ANTIGRAVITY_SEGMENT_WEIGHT`, default 90,000: one unit per ASCII character, two per non-ASCII character, about 60k tokens), the plugin sends it as consecutive turns of one `agy` conversation. Parts 1..N-1 ask for a bare `ACK`; those replies are consumed and never reach Hermes, and the usage Hermes sees is the final call alone. Cuts fall on message boundaries, so `<tool_call>` frames and tool results stay whole whenever they fit one part; a single message heavier than a part is split at line boundaries with continuation markers, so a frame inside it can straddle two parts. Each part is one extra model call (about 8-10 s each measured on `gemini-4-neon-low`). Gemini routes declare 460,000 tokens: one conversation accepted eleven ~56k-token turns with no error, but after a turn reports more than ~512k context `agy` runs its own checkpoint summary, so Hermes must compact first (460k = 512k - 32k output reserve - ~19k margin). Setting `HERMES_ANTIGRAVITY_SEGMENT_WEIGHT=0` disables splitting and returns Gemini routes to the 75,000-token single-message ceiling.

> **Trajectory Persistence & Context Length**: Multi-turn sessions persist across worker restarts via `agy --conversation <id>`, sending only incremental deltas on each turn. This bypasses `agy`'s single-message prompt trimmer. The plugin declares 239,000 tokens for Claude routes to Hermes (configurable via `HERMES_ANTIGRAVITY_CONTEXT_LENGTH` or `ANTIGRAVITY_CONTEXT_LENGTH`), ensuring Hermes auto-compaction triggers safely below `agy`'s internal checkpoint threshold (239,616 tokens / 256k - 16k output tokens) and preserves sovereign context control. Conversation databases are strictly isolated inside the worker's private temp directory and automatically purged on session resets (`/new`).

### Prompt recovery and delivery diagnostics

Hermes prompt-cache warming is unsupported on the Antigravity CLI route. `agy`
does not expose an enforceable replay output-token cap, so Hermes skips warm-up
requests rather than sending unbounded completions. Normal cache reads still work
and are reported when `agy` returns them. If cache reuse matters, group related
work and minimize long pauses between turns. See [issue #83](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/83).

The prompt builder budgets each request in UTF-8 bytes as well as tokens, keeping
wire prompts below the observed 191,583-byte single-turn limit by default. It
reduces older context first and can learn a smaller limit from explicit `agy`
truncation notices. Set `HERMES_ANTIGRAVITY_PROMPT_BYTES` to override the budget's
underlying cap (`0` disables this byte guard). See [issue #80](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/80).

Tool-result turns restate the latest real user request in both full prompts and
worker deltas. Empty-response recovery nudges remain in the transcript, but do not
replace that request as the active objective. The provider recognizes the exact
known core nudge when private message markers have been stripped by the transport.
A new real user message still supersedes the previous objective.

Output-token-limit errors are retryable server errors without context compression.
Trajectory/context exhaustion continues to request compression.

The delivery warning from `delivery.py` is a heuristic, not a delivery guarantee.
It compares only fresh-context full sends on the same model/effort route. Worker
deltas and concurrent oneshots are excluded because their character counts cannot
be compared with whole-context usage. Cached input counts toward the diagnostic,
without changing the usage reported to Hermes. Missing usage does not erase the
previous valid sample. Set `ANTIGRAVITY_DISABLE_DELIVERY_WATCH=1` to disable it.

Blind spots: the first request, stable-size truncation, and normal incremental tool
loops. Changes in text density can still cause false positives. This warning does
not prevent or repair the upstream tail truncation tracked in
[issue 29](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/29).
Split large single-shot inputs or use a provider that delivers them intact.
Reasoning text in `stream-json` remains blocked upstream: `agy` exposes no flag for it
([issue 31](https://github.com/soyelmismo/hermes-antigravity-subscription/issues/31)).

### Model Compatibility

`agy`'s default agent embeds its own system prompt ("you are Antigravity, you have `run_command`, `view_file`, ...") before the plugin's preamble. Some models obey `agy`'s prompt over the plugin's `<tool_call>` protocol and attempt native tool calls. The plugin terminates the worker on a disallowed native step and never forwards that invocation to Hermes.

| Model | `<tool_call>` Protocol | Notes |
| :--- | :--- | :--- |
| `gemini-4-hydrogen` | Follows | Runs Hermes' full toolset through the plugin's agent on `agy` 1.5.16 (Linux arm64). Not measured with `agy`'s default agent. |
| `gemini-3.8-flash` | Follows | Tested with full toolset (~40 tools) |
| `gemini-3.7-flash` | Follows | Tested with full toolset |
| `gemini-3.6-flash` | Ignores | Goes native even with a single tool schema |
| `gemini-3.1-pro` | Follows | Tested with full toolset |
| `claude-opus-4-6-thinking` | Follows | Tested with full toolset |
| `claude-sonnet-4-6` | Partial | Works with moderate toolsets (tested up to 10 tools); refuses or flips to native with large toolsets (~40 tools) |
| `gpt-oss-120b` | Follows | Tested with full toolset |

When Hermes supplied tools, a blocked worker turn discards its provisional answer and lets Hermes retry once with a concrete `<tool_call>` example in the prompt. A second native attempt is reported as an incomplete provider response, not assistant text, so Hermes can use a configured fallback. The table describes `agy`'s default agent, which is what runs on `agy` older than 1.5.16.

On `agy` 1.5.16 or newer the plugin runs its own agent instead (see **Own agent instead of agy's** above), so the persona prompt and the `run_command`/`write_file` tools are not there to obey. Measured on `claude-sonnet-4-6` with Hermes' 37-tool schema and a prompt that needs the `terminal` tool, 8 runs each: the default agent emitted `<tool_call>` 6 times and went native (`run_command`, neutralized, turn lost) twice; the plugin's agent emitted `<tool_call>` 8 times. `read_file` stays available for media, so a model can still attempt a native read of a non-media path; that step is neutralized as before. `gemini-3.6-flash` was not on the account used for the measurement, so its row is unverified under the plugin's agent.

---

## Environment passed to `agy`

Hermes often runs with gateway and dashboard secrets in its environment (`SLACK_BOT_TOKEN`, `TELEGRAM_BOT_TOKEN`, `*_API_KEY`, ...). `agy` is a closed-source binary and does not need any of them, so by default the child environment is the parent environment **minus credential-looking variables**: names containing `TOKEN`, `SECRET`, `PASSWORD`, `API_KEY`, `ACCESS_KEY`, `PRIVATE_KEY`, `CREDENTIAL(S)`, `AUTH`, `WEBHOOK`, `DSN` or `COOKIE`, and database/broker URLs (`DATABASE_URL`, `REDIS_URL`, `MONGO_URI`, ...). `SSH_AUTH_SOCK`, proxy and certificate variables are kept.

This default is a **name heuristic**: it cannot know what an arbitrarily named variable holds. For a guarantee of exactly what `agy` sees, use strict mode.

| Variable | Effect |
| :--- | :--- |
| `ANTIGRAVITY_ENV_PASSTHROUGH` | Comma-separated names to keep even if they look like credentials. |
| `ANTIGRAVITY_ENV_STRICT` | `1`, `true`, `yes` or `on`: pass only the baseline below plus `ANTIGRAVITY_ENV_ALLOWLIST` and `ANTIGRAVITY_ENV_PASSTHROUGH`. |
| `ANTIGRAVITY_ENV_ALLOWLIST` | Comma-separated names to add in strict mode. |

Strict baseline: `PATH`, `LANG`, `LANGUAGE`, `LC_*`, `TZ`, `TERM`, `TMPDIR`/`TEMP`/`TMP`, `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` (and their lowercase spellings on POSIX), `SSL_CERT_FILE`, `SSL_CERT_DIR`, `SSH_AUTH_SOCK`, `DBUS_SESSION_BUS_ADDRESS` and `XDG_RUNTIME_DIR` (Linux keyring sign-in), `SYSTEMROOT`, `WINDIR`, `COMSPEC`, `PATHEXT` (Windows), `AGY_CLI_DISABLE_AUTO_UPDATE` and `AGY_CLI_MODEL_API_MAX_RETRIES`. Names are matched case-insensitively on Windows.

---

## Security Model

```
┌─────────────────────────────────────────────────────────────┐
│                        Hermes Agent                         │
│  - Prompts and system instructions                          │
│  - Tool definitions and approvals                           │
│  - Host execution                                           │
└──────────────┬───────────────────────────────▲──────────────┘
               │ Prompt + tool schemas         │ Text with <tool_call> tags
               │                               │ parsed into completion chunks
┌──────────────▼───────────────────────────────┴──────────────┐
│       Antigravity Subscription DirectSDK Plugin             │
│                                                             │
│  1. Preamble tells the model to emit tool tags in text.     │
│  2. Omits --dangerously-skip-permissions to deny agy tools. │
│  3. Stream watcher kills agy if it emits a tool step.       │
│  4. Runs in private temp dir to ignore rules files.         │
└──────────────────────────────┬──────────────────────────────┘
                               │ Stdin / stdout (NDJSON pipes)
┌──────────────────────────────▼──────────────────────────────┐
│               Local `agy` CLI binary (Go)                   │
└─────────────────────────────────────────────────────────────┘
```

## Multimodal media

Image, video and audio attachments are embedded natively: the plugin materializes each attachment (local path, `file://` URI or remote URL) to a cache file and references it in the prompt as `[Image](/abs/path)`, which `agy` reads through its native `read_file` tool and uploads to Google as real pixels. No transcription, no auxiliary descriptions.

Hardening of the materialization path (`prompt.py`):

- Remote downloads only from publicly fetchable hosts: loopback, private, link-local, reserved, multicast and metadata addresses are refused, re-validating every redirect hop.
- Downloads stream to a `.part` file with a hard cap (25 MB) and are renamed into the cache only after passing the cap.
- Only `image/*`, `video/*` and `audio/*` content types are accepted; local paths and `file://` URIs must carry a known media extension. Rejected media is dropped fail-closed, never degraded to a raw reference.
- The cache lives under Hermes' own home (`get_hermes_home()/cache/agy_media`) and files are deleted when the session closes.

`agy` reads `settings.json` permissions only at spawn. When a turn references media the live worker's permission set does not cover, the plugin writes exact `read_file(<path>)` rules and respawns the worker with `--conversation`, preserving the agy conversation (verified end to end: red image on turn 1, worker respawn, blue image on turn 2, both read natively). Only the request that owns the worker turn may recycle it: a concurrent oneshot merges its rules into `settings.json` for its own spawn without terminating the active worker, already-authorized media skips the rewrite, and a settings failure releases the turn without discarding a healthy conversation.

The plugin also declares vision capability to Hermes' image router (`agent/models_dev` canonical schema): `gemini-*` and `claude-*` model ids (any effort suffix, aliases resolved, future families included) advertise `supports_vision`, so with `agent.vision_capability_first: true` user-attached images attach natively to the plugin's models and the configured `auxiliary.vision` describer stays reserved for text-only models. The declaration is prefix-based and does not depend on the agy model catalog being warm.

## Session resume across clients

Hermes' gateway builds a new agent, and with it a new client, for every incoming message, and runs its background review on another. A client only knew its own conversation, so each of those re-sent the whole history as a split full send (6 parts, ~350k characters per group message with a Gemini route).

The provider profile now forwards Hermes' session id to the client (`hermes_session_id`). After every worker turn the client snapshots `conversations/<id>.db` (SQLite backup API, safe while `agy` runs) into a private directory on disk together with the messages it contains. A later client of the same session whose messages strictly extend a snapshot restores the file into its own isolated HOME, spawns `agy --conversation <id>` and sends only the delta, the same path an idle-reaped worker takes.

- The key is the session id, model, effort, account token path and system prompt. A change in any of them starts a fresh conversation.
- Snapshots are immutable and adopted by copy. A fork that shares the prefix (Hermes' background review) gets its own child snapshot and never becomes the state the main line continues from.
- agy answers `--conversation <id>` for an unknown id with a new conversation and SUCCESS. A resumed worker prints its `init` event (with the conversation id) before it reads input, and the client compares that id with the one it asked for before sending the delta. On a mismatch, or when no id is reported within 30 s, the worker is terminated, the conversation and the adopted snapshot are dropped, a WARNING is logged and the turn is sent as a full send. This covers idle-reap resumes as well; nothing the refused worker could say reaches Hermes.
- One in-flight turn per conversation id, across processes: while a client in any process has a turn running on conversation X, no other client adopts a snapshot of X (it takes a full send instead). The claim is an exclusive `flock` on `claims/<id>.lock` in the store. It is released when the turn has been snapshotted, fails, is abandoned, when the worker is reaped and at `close()`; it also dies with its client or its process and is ignored after an hour.
- A request that does not extend a snapshot (context compression, an unrelated call with the same session id) is a full send, as before. A live client still prefers its own state.
- Snapshots survive a restart and are shared by every Hermes process of the profile (gateway, dashboard, cron, CLI). They live in `$HERMES_HOME/cache/agy-session-snapshots/` (the profile of the current request, so a shared gateway keeps each profile apart; `ANTIGRAVITY_SESSION_STORE_DIR` overrides it). The directory is `0700` and every file `0600`: the files hold whole conversations. Each snapshot is a `.db` copy plus a write-once `.json` with its history; `index.json` is rewritten with temp file + rename under an `flock` on `index.lock`. A corrupt index or snapshot reads as "no snapshot", i.e. a full send.
- Clean-up runs when a process first opens the store and after every publish: snapshots idle longer than `ANTIGRAVITY_SESSION_TTL_SECONDS` go first, then the least recently used beyond 3 per session, `ANTIGRAVITY_SESSION_MAX_SNAPSHOTS` in total and `ANTIGRAVITY_SESSION_MAX_BYTES` on disk. A snapshot of a short conversation measured 426 KB (`.db` 425,984 bytes, `.json` 432 bytes). Temp directories of the earlier in-memory design (`hermes_agy_sessions_<pid>_*`) are removed once their process is gone.
- Every worker turn logs one INFO line, `Antigravity worker send: pid=<pid> branch=delta|full conversation=<id> messages=<sent>/<total> chars=<n>`, and an adopted snapshot logs `adopted conversation <id>` followed by `resume confirmed` once agy reports the same id.

## Ephemeral sessions and cleanup

Every client runs `agy` with an isolated `HOME` inside a temp dir (`hermes_agy_*`); the user's real `~/.gemini` sessions, conversation index and brain are never touched. Cleanup layers:

1. `close()` kills the worker and removes the temp dir plus any materialized media files.
2. A Linux `/proc` sweep on client init (`reap_orphaned_plugin_workers`) terminates leftover plugin workers whose owning temp dir was already deleted — a Hermes process that dies without `close()` would otherwise leave an orphaned worker (PPID 1) holding a conversation open on the account; a 17-hour orphan was observed tangling other sessions' turns (2026-11-11).
3. Leftover temp dirs under Hermes' scratch are pruned by the normal 24h idle sweep.

Hermes Stop calls the client's `cancel()` hook to terminate its worker and concurrent
oneshots. Cancellation rejects buffered output and prevents automatic retries of the
stopped request. It retires that request client: Hermes poisons its request slot and
uses a fresh client for the next turn, sending the current transcript once without
resuming the stopped agy conversation. Workspace and media deletion remain the
responsibility of the owner's later `close()`. Inside an asyncio event loop, process
cleanup runs on a dedicated daemon thread.

Footprint is ~14 MB per live session (conversation DBs and logs). Nothing persists on disk after close, and nothing is created server-side beyond the account's normal conversations.

Multiple agy sessions on one account contend for the shared OAuth token: whoever refreshed last wins, and the loser logs "You are not logged into Antigravity" / "error getting token source" and produces no result. The plugin re-syncs the isolated token before every spawn and retries a turn once when the exact contention signature appears. Concurrent cascades are serialized server-side by subscription capacity: a second simultaneous session can surface a 503 "No capacity available" until the first turn finishes.

---

## Requirements

1. **Antigravity CLI**:
   `agy` must be installed and authenticated on the system.
   ```bash
   agy --version
   ```
2. **Hermes Agent**:
   Version `0.21.4` or higher (the `requires_hermes` floor in `plugin.yaml`).
   ```bash
   hermes --version
   ```
3. **`agy` version**:
   No minimum is enforced. On `agy` 1.5.16 or newer the plugin runs its own agent; older versions fall back to `agy`'s default agent (see **Model Compatibility**). The `xhigh` effort needs 1.5.16.

> **Optional: Linux keyring detection.**
> On Linux with a D-Bus session, `agy` keeps its session in the freedesktop
> Secret Service instead of a token file (credentials `service`/`gemini` +
> `username`/`antigravity`, the go-keyring convention). Detection uses
> `secret-tool`, falling back to `python3` with `secretstorage` when the CLI is
> absent or cannot answer (missing, spawn failure, timeout or non-zero exit).
> `secret-tool` prints the credential on its own stdout, so the plugin closes
> that stream and reads only the attribute lines on stderr; the scripted
> fallback reads attributes and labels and never asks for the secret. Either way
> the plugin never receives the stored secret. Installing `secret-tool` is not
> strictly neutral: the CLI path answers on the exact attribute pair, while the
> scripted path additionally matches a credential whose go-keyring label embeds
> "antigravity". Headless systems without a D-Bus session keep using the token-file
> path, so nothing extra is required there.
> ```bash
> command -v secret-tool   # optional: faster than the python3 fallback
> ```
> Install it with `libsecret-tools` (Debian/Ubuntu) or `libsecret` (Fedora/Arch).

> **SSH session variables.**
> `agy` switches to file-based token storage when it detects `SSH_CONNECTION`,
> `SSH_CLIENT`, or `SSH_TTY`. When no token file exists (credential lives in the
> OS keyring), the plugin strips these variables from the child environment so
> `agy` uses keyring authentication instead of failing. `SSH_AUTH_SOCK` is
> preserved. When a token file exists, the environment is unchanged.

> **macOS keychain.** On macOS `agy` keeps its session in the login keychain
> (a generic password with service `gemini` and account `antigravity`).
> Detection runs `/usr/bin/security find-generic-password` without `-g` or
> `-w`, which prints only the item's attributes, so the plugin never receives
> the secret and no keychain prompt appears. The keychain is found through
> `$HOME/Library/Keychains`, so the plugin links that directory into the
> isolated HOME it gives `agy`; otherwise the child `agy` would ask you to log
> in again. Nothing extra is required. Setting `ANTIGRAVITY_CONFIG_DIR` turns
> both off and keeps the token-file path.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HERMES_ANTIGRAVITY_CONTEXT_LENGTH` | `239000` (Claude), `460000` (Gemini) | Override the declared context window (tokens). Also checks `ANTIGRAVITY_CONTEXT_LENGTH`. Hermes triggers auto-compression based on this value (e.g. at a 0.8 threshold, ~191k tokens for Claude routes and ~368k for Gemini routes). |
| `HERMES_ANTIGRAVITY_CONTEXT_LENGTHS` | (none) | Per-model overrides as a JSON object mapping a model name or family prefix to a token count, e.g. `{"gemini-4-argon": 200000}`. Also checks `ANTIGRAVITY_CONTEXT_LENGTHS`. The global `*_CONTEXT_LENGTH` override wins; malformed entries are ignored. |
| `HERMES_ANTIGRAVITY_SEGMENT_WEIGHT` | `90000` (Gemini), off (Claude) | Largest single message of a full send, in weight units (1 per ASCII character, 2 per non-ASCII character). Heavier full sends are split into consecutive turns of one conversation. Setting it applies to every model; `0` disables splitting (Gemini then declares 75,000). Also checks `ANTIGRAVITY_SEGMENT_WEIGHT`. |
| `ANTIGRAVITY_COMMAND` | `agy` | Path to the `agy` binary. Also checks `AGY_CLI_PATH` and `ANTIGRAVITY_CLI_PATH`. |
| `ANTIGRAVITY_ARGS` | (none) | Extra arguments to pass to the `agy` subprocess. |
| `ANTIGRAVITY_ENABLE_CUSTOM_AGENT` | `false` | `1`, `true`, `yes` or `on`: opt into spawning `agy` (1.5.16+) with `--agent hermes-inference-backend` (strips `agy`'s default persona prompt and built-in tools beyond `read_file`). Disabled by default because `agy` 1.5.17+ bills `--agent` conversations at 4x Gemini quota (`google-antigravity/antigravity-cli#1890`). |
| `ANTIGRAVITY_DISABLE_CUSTOM_AGENT` | `false` | `1`, `true`, `yes` or `on`: force `agy`'s default agent even if `ANTIGRAVITY_ENABLE_CUSTOM_AGENT` is set. Kept for backwards compatibility. |
| `ANTIGRAVITY_CONFIG_DIR` | (none) | Override the config directory, bypassing keyring and token-file detection. |
| `ANTIGRAVITY_DEBUG_PROMPT_DIR` | (none) | Directory to dump outgoing prompts sent to `agy` for offline diagnosis. |
| `ANTIGRAVITY_WORKER_IDLE_SECONDS` | `900` | Terminate the persistent `agy` worker after this many seconds without a finished turn. The next turn starts a fresh worker with the full prompt. `0` or a negative value disables the bound. |
| `ANTIGRAVITY_SESSION_RESUME` | `1` | Let a new client continue the `agy` conversation of an earlier client of the same Hermes session (see [Session resume](#session-resume-across-clients)). `0` turns it off. |
| `ANTIGRAVITY_SESSION_TTL_SECONDS` | `21600` | How long an idle conversation snapshot is kept for resume. `0` or a negative value disables resume. |
| `ANTIGRAVITY_SESSION_STORE_DIR` | `$HERMES_HOME/cache/agy-session-snapshots` | Directory of the persistent session snapshots. |
| `ANTIGRAVITY_SESSION_MAX_SNAPSHOTS` | `64` | Most snapshots kept in the store, least recently used evicted first. |
| `ANTIGRAVITY_SESSION_MAX_BYTES` | `536870912` | Most bytes the store may hold (512 MiB). The newest snapshot is always kept. |
| `ANTIGRAVITY_SESSION_MAX_PER_KEY` | `3` | Most snapshots kept per session line (session, model, effort, account, system prompt). |
| `ANTIGRAVITY_WORKER_ABANDON_SECONDS` | one idle window | Terminate a worker that stays silent **and** burns no CPU for this long while its turn still holds the worker lock — the state an abandoned stream leaves behind, because its `finally` runs only when the reference cycle is collected. Silence alone is not enough: a live turn can be quiet for minutes while it reasons, and callers may set a read deadline longer than the grace, so the check also requires under `1` CPU-second of progress since the worker last spoke (Linux only, `/proc/<pid>/stat`; where CPU time cannot be read the worker is left alone). The default is one idle window floored at one read deadline plus a minute (`360`); an explicit value is honoured verbatim. `0` or a negative value disables the check and restores the old re-arm-forever behaviour. |
| `ANTIGRAVITY_STREAM_STALL_SECONDS` | `300` | Seconds without output from `agy` after which the turn counts as stuck. The `agy` process is terminated and the turn fails with `agy silent for Ns` in its message, so Hermes retries instead of waiting out the whole read budget (1800 s under the gateway's default timeout). `0` disables it. |
| `ANTIGRAVITY_BUFFER_TOOL_TURNS` | `false` | `1`, `true`, `yes` or `on`: hold non-final chunks on streaming tool-enabled turns until the turn finishes validation, so a late native tool attempt cannot deliver provisional preamble text before failing. |
| `ANTIGRAVITY_PROXY` | (none) | Proxy URL (e.g. `http://127.0.0.1:8080` or `socks5h://127.0.0.1:1080`) agy's subprocess should use. Sets `HTTP(S)_PROXY` and `ALL_PROXY` (both casings) and adds loopback to `NO_PROXY`. Unset means agy inherits the parent process's proxy environment unchanged. |
| `ANTIGRAVITY_ENV_PASSTHROUGH` | (none) | Comma-separated variable names to preserve in the child environment even if they match secret heuristics. |
| `ANTIGRAVITY_ENV_STRICT` | `false` | When enabled (`1`, `true`), only passes variables from `ANTIGRAVITY_ENV_ALLOWLIST` plus a minimal runtime baseline. |
| `ANTIGRAVITY_ENV_ALLOWLIST` | (none) | Additional variables to pass through when `ANTIGRAVITY_ENV_STRICT` is active. |

---

## Installation

Install through the Hermes plugin manager:

```bash
hermes plugins install https://github.com/soyelmismo/hermes-antigravity-subscription
hermes plugins enable antigravity-subscription-directsdk
```

Or clone into the local plugins folder:

```bash
git clone https://github.com/soyelmismo/hermes-antigravity-subscription.git \
  ~/.hermes/plugins/antigravity-subscription-directsdk

hermes plugins enable antigravity-subscription-directsdk
```

> **Directory naming tip**: Hermes Agent discovers plugins by scanning directories in `~/.hermes/plugins/` alphabetically. If you keep backup copies (such as `antigravity-subscription-directsdk.backup`), place them outside `~/.hermes/plugins/` so a later-sorting directory does not override the active plugin.

---

## Usage

### Interactive model picker

Open the model picker inside Hermes:

```text
/model
```

Select **Antigravity Subscription DirectSDK**, then pick a model and effort level.

### Command line flag

```bash
hermes --provider antigravity-subscription-directsdk --model gemini-3.8-flash
```

### Configuration file

Add to `~/.hermes/config.yaml`:

```yaml
agent:
  provider: antigravity-subscription-directsdk
  model: gemini-3.8-flash
  reasoning_effort: high
```

### Multiple Accounts (Credential Pool Rotation)

To rotate automatically across multiple Google Gemini Ultra / Antigravity accounts behind this single provider:

1. Sign each additional account into its own `HOME` so its OAuth token does not overwrite `~/.gemini/antigravity-cli`:

```bash
mkdir -p ~/.agy-account-2 && chmod 700 ~/.agy-account-2
HOME=~/.agy-account-2 agy
```

2. Add each account's `antigravity-cli` directory (e.g. `~/.gemini/antigravity-cli` and `~/.agy-account-2/.gemini/antigravity-cli`, or `config_dir:<path>`) as an entry in Hermes' credential pool for `antigravity-subscription-directsdk` (`auth.json`).

When Hermes selects or rotates a pooled credential, `AntigravityClient` and `fetch_account_usage()` bind to that entry's config directory (failing closed if no token is present), isolate session-resume keys and usage caches per account, and mark quota/billing exhaustion and 429 rate-limit errors with `should_rotate_credential: True` so Hermes fails over to the next account before falling back to other providers.

### Subscription Quota & Usage Tracking

The provider profile implements `fetch_account_usage()`, exposing subscription quota limits to Hermes `/usage`, the TUI status bar, and the desktop app via `AccountUsageSnapshot`.

Note: Custom plugin tools and slash commands are not available for `kind: model-provider` plugins because Hermes core skips calling `register(ctx)` for model providers (`hermes_cli/plugins_discovery.py:286`, `hermes_cli/plugin_validate.py:253-258`). All quota visibility is provided through the native `fetch_account_usage()` interface.

Quota queries execute `agy -p "/usage" --output-format json` under an isolated HOME environment without consuming any model tokens or inference turns. Results are cached thread-safely for 60 seconds. Refreshes use single-flight execution so concurrent callers share a single subprocess. An unforced query failure serves the stale cache. Distinct quota groups reported by `agy` (such as Gemini 4 Argon on paid plans alongside pooled Gemini Models) retain distinct labels in `/usage`.

---

## Tests

Run the test suite:

```bash
PYTHONPATH=/usr/local/lib/hermes-agent:. pytest
```

The suite is hermetic. `conftest.py` isolates two host facts that would
otherwise decide which copy of the plugin answers `get_provider_profile()`:

- `$HERMES_HOME/plugins/` may hold another copy of this plugin, for example on a
  development box where the plugin is installed. Hermes discovers it on the
  first lookup and re-registers it under the same name, so field differences
  between the two copies fail assertions that pass on a clean checkout.
- The repository root is itself a Python package, because the plugin entry
  point is `__init__.py`. pytest imports it while collecting and the test
  modules import it again under their own names. Each import runs
  `register_provider()` and the registry is last-writer-wins, so which copy
  answers depends on collection order.

`HERMES_HOME` is pointed at an empty throwaway directory for the first case,
and the source tree's profile is re-registered before every test for the
second.

---

## License

MIT
