"""Streaming iterator and response assembly for Antigravity stream-json events."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Generator, Iterator, NamedTuple

try:
    from .custom_agent import note_custom_agent_rejection
    from .process import _check_early_quota_error
    from .prompt import (
        _TOOL_CALL_CLOSE,
        _canonical_tool_call_arguments,
        _MarkdownCodeState,
        _find_tool_call_close,
        _find_unquoted_tool_call_open,
        _has_closed_tool_call_frame,
        _has_unfinished_tool_call_frame,
        _has_unparseable_tool_call_frame,
        _longest_tool_call_prefix_match,
        _parse_tool_block,
        media_reference_paths,
    )
except ImportError:
    from custom_agent import note_custom_agent_rejection
    from process import _check_early_quota_error
    from prompt import (
        _TOOL_CALL_CLOSE,
        _canonical_tool_call_arguments,
        _MarkdownCodeState,
        _find_tool_call_close,
        _find_unquoted_tool_call_open,
        _has_closed_tool_call_frame,
        _has_unfinished_tool_call_frame,
        _has_unparseable_tool_call_frame,
        _longest_tool_call_prefix_match,
        _parse_tool_block,
        media_reference_paths,
    )

logger = logging.getLogger(__name__)

try:  # plugin package import
    from .agy_context import note_truncation
except ImportError:  # standalone import (tests, plugin dev)
    from agy_context import note_truncation  # type: ignore[no-redef]


class NativeToolProtocolError(RuntimeError):
    """agy attempted a native tool instead of speaking the Hermes protocol."""

    code = "agy_native_tool_protocol"


# agy's media pipeline attaches pixels THROUGH a native read: the model calls
# read_file/view_file on the path referenced as [Image](path) and the CLI then
# inlines the file as a media block into the turn. Blanket-neutralizing every
# native tool step (the pre-multimodality posture) made that attach impossible,
# which is exactly why media turns answered "no puedo verlo". The allowlist is
# scoped to the media contract only: read-only tools, targeting paths that this
# turn references as media, or that sit under Hermes' media cache roots. Every
# other native tool (run_command, write_to_file, edit_file, ...) stays
# neutralized: the host executes nothing unreviewed, and credential locations
# (~/.gemini, ~/.hermes/auth.json, ~/.ssh) are outside every allowed root.
_NATIVE_MEDIA_TOOLS = frozenset({"read_file", "view_file"})


def _native_media_roots() -> tuple[str, ...]:
    try:
        from hermes_constants import get_hermes_home
    except ImportError:
        def get_hermes_home():
            return os.path.join(os.path.expanduser("~"), ".hermes")

    hermes_home = str(get_hermes_home())
    roots = [
        os.path.join(hermes_home, "cache"),
        os.path.join(hermes_home, "uploads"),
        os.path.join(hermes_home, "attachments"),
        os.path.join(hermes_home, "browser_screenshots"),
        os.path.join(hermes_home, "composer-pastes"),
    ]
    try:
        import tempfile

        roots.append(tempfile.gettempdir())
    except Exception:
        roots.append("/tmp")
    return tuple(os.path.realpath(r) for r in roots)


# Fallback for free-form tool_info strings only: POSIX absolute paths
# (/home/u/.hermes/...) and drive-rooted Windows paths with either separator
# (C:\Users\u\... or C:/Users/u/...). The lookbehind keeps it from matching a
# suffix of a relative path (relative/tmp/x.png must not yield /tmp/x.png).
# Matching only "/..." made every Windows media-attach read fail the allowlist.
_TOOL_INFO_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-\\/])(?:[A-Za-z]:[\\/][A-Za-z0-9_\-./\\]+|/[A-Za-z0-9_\-./]+)"
)
_WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_absolute_path_value(value: str) -> bool:
    """An absolute POSIX or drive-rooted Windows path, independent of the host OS."""
    return value.startswith("/") or bool(_WINDOWS_ABS_PATH_RE.match(value))


def _collect_path_values(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        stripped = value.strip()
        if _is_absolute_path_value(stripped):
            out.append(stripped)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_path_values(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_path_values(item, out)


def _tool_info_paths(tool_info: Any) -> list[str]:
    """Every path a native tool step targets.

    agy reports ``tool_info`` as a structured object
    (``{"name": "read_file", "parameters": {"Path": "C:\\\\Users\\\\u\\\\a b (1).jpg"}}``),
    so path values are read from it whole: spaces, parentheses and non-ASCII
    characters survive. A JSON or dict-repr string is parsed the same way; a
    bare absolute path string is taken as is; any other string falls back to
    regex scanning.
    """
    if isinstance(tool_info, (dict, list, tuple)):
        scope = tool_info.get("parameters", tool_info) if isinstance(tool_info, dict) else tool_info
        paths: list[str] = []
        _collect_path_values(scope, paths)
        return paths
    if not isinstance(tool_info, str):
        return []
    text = tool_info.strip()
    if not text:
        return []
    if text[0] in "{[":
        parsed: Any = None
        try:
            parsed = json.loads(text)
        except ValueError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                parsed = None
        if isinstance(parsed, (dict, list, tuple)):
            return _tool_info_paths(parsed)
    if _is_absolute_path_value(text):
        return [text]
    return _TOOL_INFO_PATH_RE.findall(text)


def _path_is_native_media_target(path: str, referenced: set[str]) -> bool:
    normalized = os.path.normpath(path)
    if normalized in referenced:
        return True
    # Windows paths are case-insensitive: agy may report C:\users\... while the
    # roots resolve to C:\Users\... normcase is the identity on POSIX.
    key = os.path.normcase(normalized)
    if any(key == os.path.normcase(os.path.normpath(ref)) for ref in referenced):
        return True
    real = os.path.normcase(os.path.realpath(normalized))
    # Resolved at use time: a Hermes process serving several profiles must
    # evaluate the roots of the profile owning this session (review
    # 5887913331, point 2).
    for root in _native_media_roots():
        root = os.path.normcase(root)
        # rstrip: a drive or filesystem root (C:\ or /) already ends in a separator.
        if real == root or real.startswith(root.rstrip(os.sep) + os.sep):
            return True
    return False


class _TurnUsage(NamedTuple):
    """Per-turn agy counters, with fresh and cached input kept separate."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int

    @property
    def prompt_tokens(self) -> int:
        """Chat Completions prompt_tokens includes cache reads."""
        return self.input_tokens + self.cache_read_tokens

    def as_chat_usage(self) -> SimpleNamespace:
        # agy's total_tokens is not a Chat Completions total: it can omit
        # cache reads. Derive the total from the same buckets as the prompt.
        return SimpleNamespace(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.output_tokens,
            total_tokens=self.prompt_tokens + self.output_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=self.cache_read_tokens),
        )


def _counter_delta(usage_data: dict[str, Any], baseline: dict[str, int], field: str) -> int:
    """Per-turn delta of one cumulative usage counter reported by a worker.

    agy 1.2.10+ persistent workers report cumulative session usage, so each
    turn must subtract the snapshot captured after the previous turn. The
    baseline is updated in place with the latest snapshot. A missing field
    contributes 0 and leaves the baseline untouched, so an omitted optional
    field never resets unrelated counters. A value below the baseline means
    the CLI restarted its counters for this session: the current value is
    already this turn's usage and becomes the new baseline.

    Known limitations of the remaining handling (kept on purpose; no code
    change, no better signal exists in the delta alone):

    * A value below the baseline is a SUFFICIENT but not a definitive restart
      detector. A CLI restart whose counter already reports >= the old
      baseline reads as a small positive delta: the pre-restart usage is
      attributed to that (in fact empty) turn instead of restarting the
      accounting.
    * A counter first reported mid-session (no previous snapshot, e.g.
      cache_read_tokens appearing only once the prompt cache warms) is
      attributed in full to the current turn. How that session-to-date value
      splits across earlier turns is unknowable, so this turn over-reports.
    """
    if field not in usage_data:
        return 0
    value = int(usage_data[field] or 0)
    previous = baseline.get(field)
    if previous is None or value < previous:
        baseline[field] = value
        return value
    delta = value - previous
    baseline[field] = value
    return delta


def _delta_worker_usage(usage_data: dict[str, Any], baseline: dict[str, int]) -> _TurnUsage:
    """Convert cumulative worker-session usage into per-turn deltas.

    The baseline dict belongs to the worker session that produced this usage
    and is updated in place. Callers must hand in the baseline captured when
    the worker stream was created, so a stream left over from a terminated
    session can never corrupt the baseline of the session that replaced it.
    """
    return _TurnUsage(
        input_tokens=_counter_delta(usage_data, baseline, "input_tokens"),
        output_tokens=_counter_delta(usage_data, baseline, "output_tokens"),
        cache_read_tokens=_counter_delta(usage_data, baseline, "cache_read_tokens"),
    )


async def _ready(value: Any) -> Any:
    """Trivial coroutine that immediately returns *value*.

    The return channel of every ``__await__`` in this module: awaiting an
    already-completed result must produce that result without doing any work
    (no re-execution, no re-reading of the subprocess).
    """
    return value


class _AwaitableCompletion(SimpleNamespace):
    """A completed ChatCompletion that is also awaitable, yielding itself.

    Hermes' async auxiliary path awaits ``create()`` even for clients that
    declare ``HERMES_SKIP_ASYNC_WRAP`` ("already async-safe"): the plugin is
    expected to return something legal to ``await`` from its synchronous,
    already-finished round-trip. A plain ``SimpleNamespace`` is not awaitable,
    which surfaced as ``TypeError: object SimpleNamespace can't be used in
    'await' expression`` on vision/auxiliary calls (issue #8).

    The attribute shape is exactly ``SimpleNamespace``'s
    (``.id/.choices/.usage/.model``); only awaitability is added, so sync
    callers see byte-identical objects.
    """

    def __await__(self) -> Any:
        # Yield a coroutine that immediately returns self. Deliberately NOT
        # `iter([self])`: a Task receiving a non-Future yield crashes with
        # "Task got bad yield", so the yield must come from a real coroutine.
        return _ready(self).__await__()


_MAX_TOOL_CALL_CORRECTIONS = 2

# Seconds without a stdout line from agy after which a turn counts as stuck
# and the process is terminated (issue #65). The turn then fails with the
# stall in its message and Hermes retries it, instead of waiting out the
# whole read budget (1800 s under the gateway's default timeout). 300 s: on
# agy 1.5.16 a healthy claude-sonnet-4-6 turn with a thinking prompt showed
# 115 s of silence before its first line, so the 120 s the issue proposes
# would kill live turns.
_DEFAULT_STREAM_STALL_SECONDS = 300.0
_STREAM_STALL_ENV = "ANTIGRAVITY_STREAM_STALL_SECONDS"
_BUFFER_TOOL_TURNS_ENV = "ANTIGRAVITY_BUFFER_TOOL_TURNS"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

# Models occasionally emit simulated "Tool Result (<id>):" headers after
# <tool_call> blocks, wasting tokens, inventing follow-up calls, or stalling.
_HALLUCINATED_TOOL_RESULT_RE = re.compile(
    r"(?:^|\n)[ \t]*Tool Result \([^)\r\n]{1,128}\):"
)
_HALLUCINATION_TAIL_LIMIT = 256


def _buffer_tool_turns() -> bool:
    """Whether to buffer tool-enabled chunks until turn validation completes."""
    return os.environ.get(_BUFFER_TOOL_TURNS_ENV, "").strip().lower() in _TRUTHY_VALUES


def _truncate_after_hallucinated_tool_result(
    text: str, state: _MarkdownCodeState | None = None
) -> str:
    """Drop text from a hallucinated ``Tool Result (<id>):`` after a closed ``<tool_call>``."""
    if "Tool Result (" not in text or "<tool_call" not in text:
        return text
    probe = state.clone() if state is not None else _MarkdownCodeState()
    pos = 0
    saw_call = False
    while pos < len(text):
        idx = _find_unquoted_tool_call_open(text[pos:], probe)
        if idx == -1:
            if saw_call:
                match = _HALLUCINATED_TOOL_RESULT_RE.search(text[pos:])
                if match is not None:
                    return text[:pos + match.start()]
            return text
        segment = text[pos:pos + idx]
        if saw_call:
            match = _HALLUCINATED_TOOL_RESULT_RE.search(segment)
            if match is not None:
                return text[:pos + match.start()]
        probe.advance(segment)
        open_pos = pos + idx
        close_idx = _find_tool_call_close(text, open_pos)
        if close_idx == -1:
            return text
        pos = close_idx + len(_TOOL_CALL_CLOSE)
        saw_call = True
    return text


def _stream_stall_seconds() -> float:
    """Stall budget from ``ANTIGRAVITY_STREAM_STALL_SECONDS``; ``0`` disables it."""
    raw = os.environ.get(_STREAM_STALL_ENV, "").strip()
    if not raw:
        return _DEFAULT_STREAM_STALL_SECONDS
    try:
        return max(float(raw), 0.0)
    except ValueError:
        return _DEFAULT_STREAM_STALL_SECONDS


def _tool_schemas_by_name(tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    """``{tool name: parameters schema}`` from OpenAI-style tool definitions."""
    schemas: dict[str, Any] = {}
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            schemas[fn["name"]] = fn.get("parameters")
    return schemas


def _tool_call_correction_prompt(rejected: list[tuple[str, str]], accepted_count: int) -> str:
    lines = [
        "[HOST] Your previous reply had tool call(s) whose arguments are not valid JSON, "
        "so they were NOT executed:"
    ]
    lines.extend(f"- {name}: {error}" for name, error in rejected)
    if accepted_count:
        lines.append(
            f"The other {accepted_count} tool call(s) in that reply were accepted and will run; do not repeat them."
        )
    lines.append(
        "Re-emit ONLY the rejected call(s), each as one <tool_call> block, and nothing else. "
        "Give \"arguments\" as a JSON object, not a string, for example "
        '<tool_call>{"id": "call_1", "type": "function", "function": {"name": "terminal", '
        '"arguments": {"command": "grep -n \\"a\\\\|b\\" f.txt"}}}</tool_call> '
        "Inside a JSON string write every double quote as \\\" and every backslash as \\\\."
    )
    return "\n".join(lines)


class AntigravityStream(Iterator[Any]):
    """Streaming iterator yielding OpenAI ChatCompletionChunk objects from CLI stream-json."""

    response: Any = None  # Mock response attribute for Hermes Relay compatibility

    def __init__(
        self,
        *,
        proc: subprocess.Popen,
        client: Any,
        model: str,
        timeout: float,
        tools: list[dict[str, Any]] | None = None,
        is_worker: bool = False,
        worker_lock: threading.Lock | None = None,
        worker_lock_held: bool | None = None,
        messages: list[dict[str, Any]] | None = None,
        usage_baseline: dict[str, int] | None = None,
        prompt_chars: int = 0,
        prompt_bytes: int = 0,
        delivery_watch: Any = None,
        delivery_sample_key: str = "",
        followup_segments: list[str] | None = None,
        close_stdin_after_segments: bool = False,
        native_block_retry: bool = False,
        media_paths: set[str] | frozenset[str] | None = None,
        buffer_tool_turns: bool | None = None,
    ):
        # Loud pairing, not a defaulted bool (review nit): a future site
        # passing worker_lock WITHOUT worker_lock_held would silently never
        # release it -- a permanent _worker_lock leak that degrades every
        # later turn to the oneshot path with no error anywhere. An
        # explicit raise (not an assert: `python -O` strips asserts and
        # would restore the fail-silent default) keeps the pairing from
        # ever drifting apart again.
        if (worker_lock is None) != (worker_lock_held is None):
            raise ValueError(
                "worker_lock and worker_lock_held must be passed together: "
                "the stream of a turn that failed to acquire _worker_lock "
                "must not hold (or release) it, and the stream of a turn "
                "that acquired it must carry the ownership flag so its "
                "cleanup can release it."
            )
        self.proc = proc
        self.client = client
        self.model = model
        self.timeout = timeout
        self.has_tools = bool(tools)
        self._buffer_tool_turns = (
            _buffer_tool_turns() if buffer_tool_turns is None else bool(buffer_tool_turns)
        )
        self._native_block_retry = native_block_retry
        self.is_worker = is_worker
        self.worker_lock = worker_lock
        self.messages = messages
        # Media paths referenced by this turn's messages: the allowlist for
        # agy's native media-attach reads (see _is_permitted_native_media_step).
        self._media_paths = (
            set(media_paths) if media_paths is not None else self._collect_media_reference_paths()
        )
        # Ownership record for the worker request lock. threading.Lock is
        # NOT owner-bound: locked() is true and release() succeeds from any
        # thread, so a lock()/locked() probe cannot tell "my lock" from
        # "someone else's". The client sets this True ONLY for the stream
        # built for the turn whose `_worker_lock.acquire(blocking=False)`
        # actually succeeded (worker streams of turns that fell back to
        # oneshot, and oneshot streams, never pass it). Every release goes
        # through _release_worker_lock_once, which consults this flag
        # instead of probing state it does not own.
        self._worker_lock_held: bool = bool(worker_lock_held and worker_lock is not None)
        # Cumulative usage snapshot of the worker session that owns this
        # stream; only worker streams receive one (see client._create_chat_completion).
        self.usage_baseline = usage_baseline
        # Size of the prompt this stream's process was fed, so the usage chunk
        # can be checked against it (delivery.py, issue #29).
        self.prompt_chars = max(int(prompt_chars or 0), 0)
        # UTF-8 size of the same prompt: agy's per-frame cap is counted in
        # bytes, and a truncation notice is checked against this number.
        self.prompt_bytes = max(int(prompt_bytes or 0), 0) or self.prompt_chars
        # Captured per request, not looked up on a mutable client at completion.
        # Worker deltas and concurrent oneshots must never share samples.
        self.delivery_watch = delivery_watch
        self.delivery_sample_key = delivery_sample_key
        # Segmented full send (prompt._format_messages_as_segments): the
        # caller already wrote part 1; every result that arrives while parts
        # remain is a priming ACK. It is consumed here, never yielded, and
        # the next part is written. Oneshots close stdin after the last part.
        self._pending_segments: list[str] = list(followup_segments or [])
        self._segment_step_usage: dict[str, Any] | None = None
        self._segment_total = len(self._pending_segments) + 1
        # The final call's input spans every part, so the delivery check
        # (issue #29) compares it against the size of all parts together.
        self.prompt_chars += sum(len(seg) for seg in self._pending_segments)
        self._segments_acked = 0
        self._close_stdin_after_segments = bool(close_stdin_after_segments)
        # Oneshot processes start with fresh counters but report cumulative
        # usage across their own turns, so a segmented oneshot needs a private
        # baseline to report only the final call. Workers use usage_baseline.
        self._segment_usage_baseline: dict[str, int] | None = (
            {} if self._pending_segments and not is_worker else None
        )
        # Tool calls whose arguments could not be made valid JSON are never
        # handed to Hermes (it would treat the turn as truncated and retry
        # with the same mistake). A worker turn asks the model to re-emit
        # them instead; see _send_tool_call_correction.
        self._tool_schemas = _tool_schemas_by_name(tools)
        self._rejected_calls: list[tuple[str, str]] = []
        self._corrections_sent = 0
        self._yielded_call_keys: set[tuple[str, str]] = set()
        self.conversation_id = ""
        self._closed = False
        self._interrupted = False
        self._finished = False
        self._early_error: str | None = None
        # Issue #65. Set by the stall watchdog thread while it lives. The
        # thread itself never references the stream (see _stream_generator),
        # so an abandoned stream stays collectable.
        self._stall_done: threading.Event | None = None
        self._emitted_content_parts: list[str] = []
        self._emitted_tool_calls: list[tuple[str, str, str]] = []
        self._turn_mutated = False
        self._generator = self._stream_generator()
        # Private single-thread executor for the async path, created lazily on
        # the first __anext__ (sync consumers never create one, and a retired
        # reference is what keeps a stale submit loud). Retired -- shutdown
        # (wait=False, cancel_futures=False) -- by close() OR by exhaustion in
        # __next__, so no idle thread outlives either end of life. See
        # __anext__ for why this is not the shared default executor.
        self._async_executor: ThreadPoolExecutor | None = None

    def __iter__(self) -> "AntigravityStream":
        return self

    def _raise_if_cancelled(self) -> None:
        if getattr(self.client, "_cancelled", False) is True:
            self._interrupted = True
            self.close()
            raise RuntimeError("Antigravity request cancelled.")

    def __next__(self) -> Any:
        self._raise_if_cancelled()
        if self._closed:
            raise StopIteration
        try:
            chunk = next(self._generator)
            self._raise_if_cancelled()
            return chunk
        except StopIteration:
            self._closed = True
            # Exhaustion is end of life for the stream even when the worker
            # lives on (the success path deliberately does not close()), so
            # the private async executor is retired here too; otherwise its
            # idle thread lingers until the stream object is collected. Covers
            # sync and async consumption alike, because __anext__ reaches this
            # point through _pull_chunk -> __next__.
            self._retire_executor()
            if not self.is_worker:
                self.close()
            raise
        except Exception:
            self.close()
            raise

    def _release_worker_lock_once(self) -> None:
        """Release the worker request lock exactly once, and only if ours.

        Ownership, not a locked() probe. ``threading.Lock`` is not
        owner-bound: ``locked()`` reports any holder's state and
        ``release()`` succeeds from any thread, so the old
        ``if self.worker_lock.locked(): release()`` probe could not tell
        "my lock" from "someone else's". A stream that finished normally
        releases here on its success path (clearing the flag), but if such
        a stream was abandoned WITHOUT close(), its generator is only
        finalized later by the cyclic GC -- at an arbitrary moment on an
        arbitrary thread, long after another turn may have acquired the
        lock. Probing then would release the LIVE turn's lock underneath
        its owner, letting a third request acquire it and write to the
        same worker concurrently: protocol corruption. The flag is set
        only for the stream of the turn that actually acquired the lock
        and is cleared on first release, so a finalizer racing its own
        owner's release (or running after it) is inert.
        """
        if self._worker_lock_held:
            self._worker_lock_held = False
            with contextlib.suppress(Exception):
                self.worker_lock.release()
            # The turn is over: free its conversation id for other clients
            # (session resume). Runs on every ending, success or not.
            release = getattr(self.client, "_release_session_claim", None)
            if release is not None:
                release()

    def _retire_executor(self) -> None:
        """Shut down the private async executor, if the async path created one.

        Called from close() and from the exhaustion path in __next__, so the
        discipline lives here once and both ends of life behave the same.

        wait=False is mandatory: retirement also runs ON the executor thread
        (the exhaustion path is reached from _pull_chunk, and the error path
        from close()), so joining would deadlock on the caller.
        cancel_futures=False: an in-flight _pull_chunk has already started and
        cannot be cancelled -- and it does not need to be, because the
        terminating process makes its readline() return EOF, so the worker
        thread finishes on its own. The reference is kept (not None'd) so a
        stale submit after retirement fails loudly instead of silently
        starting a new executor; __anext__ guards that with its _closed check
        first.
        """
        executor = self._async_executor
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=False)

    def __await__(self) -> Any:
        """Allow ``chunks = await create(stream=True)`` on the async wire.

        Same contract as :class:`_AwaitableCompletion`: the stream (and the
        subprocess round-trip behind it) is already fully constructed, so
        awaiting yields the stream itself without consuming any chunk;
        consumption goes through ``__aiter__``/``__anext__`` below.
        """
        return _ready(self).__await__()

    def __aiter__(self) -> "AntigravityStream":
        return self

    def _pull_chunk(self) -> tuple[bool, Any]:
        """Run one sync ``__next__``; ``(True, None)`` means the stream is done.

        End of stream must be reported as a *value*: StopIteration cannot be
        raised into a Future (asyncio and ``concurrent.futures`` reject it
        with "StopIteration interacts badly with generators"), so letting it
        escape the worker thread would wedge the awaiting coroutine forever
        instead of ending the ``async for``. Runs on this stream's private
        executor (see ``__anext__``), so a blocking readline occupies one
        private thread for at most the request timeout.
        """
        try:
            return False, self.__next__()
        except StopIteration:
            return True, None

    async def __anext__(self) -> Any:
        """One blocking subprocess read per await, off the event loop.

        Each ``next()`` runs on this stream's PRIVATE single-thread executor
        (created lazily on the first async pull; sync consumers never create
        one). The shared default executor is deliberately not used: one
        ``readline()`` can occupy its thread for the whole request timeout
        (300s by default), and starving every other ``run_in_executor(None,
        ...)`` user in the host loop for that long is not acceptable.

        The closed check comes FIRST, before the executor is touched: after
        ``close()`` or exhaustion the executor is retired, and submitting to a
        dead executor raises RuntimeError -- a closed stream is simply done,
        so ``StopAsyncIteration`` is the caller-visible outcome.

        The worker-side stop sentinel from ``_pull_chunk`` is mapped back to
        ``StopAsyncIteration`` so ``async for`` terminates exactly like the
        sync ``for`` loop; every other exception propagates unchanged, after
        the same ``close()`` the sync path performs.

        Known limitation (documented, deliberately not fixed): awaiting the
        stream object itself only yields the stream, so a consumer still
        drives the subprocess chunk by chunk from worker threads. Per-chunk,
        not per-request, non-blocking is the best a plugin can do without a
        Hermes hook that would hand out a coroutine from create().

        Cancelling an in-flight ``__anext__`` (e.g. a ``wait_for`` timeout)
        leaves the stream unclosed: the worker lock stays held, the worker
        process stays alive, and the private executor's worker stays blocked
        in ``readline()`` until something calls ``close()``. Hermes' own
        ``_aggregate_chat_stream_async`` supplies that ``close()`` on
        realistic paths -- its ``finally`` runs ``_close_chunk_stream(chunks,
        allow_aclose=True)``, which finds this class's sync ``close()`` --
        matching the sync behavior of abandoning a stream without calling
        ``close()``. No ``CancelledError`` handler is added here on purpose:
        reacting to cancellation would change the close/terminate semantics,
        which is out of scope for this fix. A stream neither consumed nor
        closed keeps its executor thread (non-daemon, like every
        ThreadPoolExecutor thread) blocked until the process exits; the same
        is true of an abandoned sync stream's subprocess, and closing the
        client terminates the child, unblocking the read.
        """
        self._raise_if_cancelled()
        if self._closed:
            raise StopAsyncIteration
        executor = self._async_executor
        if executor is None:
            executor = self._async_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="agy-stream"
            )
        stream_exhausted, chunk = await asyncio.get_running_loop().run_in_executor(
            executor, self._pull_chunk
        )
        self._raise_if_cancelled()
        if stream_exhausted:
            raise StopAsyncIteration
        return chunk

    async def aclose(self) -> None:
        """Async close for ``async with contextlib.aclosing(stream)`` consumers.

        Deliberately synchronous inside (``self.close()``). Reasons: Hermes'
        own ``_close_chunk_stream(chunks, allow_aclose=True)`` prefers the
        plain ``close`` attribute anyway, so this exists for direct-await
        consumers and ``aclosing``, not for the Hermes wire; close() is
        bounded (process terminate + ``wait(2)`` + kill fallback); routing it
        through the DEFAULT executor would re-introduce the shared-executor
        occupancy that ``__anext__`` avoids, and routing it through THIS
        stream's executor would deadlock when close() runs on that very
        thread (see ``close``).
        """
        self.close()

    def _close_blocking(self) -> None:
        """Blocking close body: process termination, lock release, executor retirement.

        Extracted so ``close()`` can dispatch this to a daemon thread when
        called from a thread with a running asyncio event loop, avoiding a
        ~2 s block on ``proc.wait(timeout=2)`` inside ``terminate_process``.
        The operation order is identical to the pre-extraction ``close()``
        body; every invariant documented on the individual steps still holds.
        """
        if self._stall_done is not None:
            # Stop the stall watchdog now rather than at the generator's exit:
            # an abandoned generator never reaches that finally.
            self._stall_done.set()
        if self.is_worker:
            # Terminate the worker only if it is still OURS. The interrupted
            # path runs at an arbitrary later time on an arbitrary thread --
            # close() called by a GC finalizer long after this stream was
            # abandoned -- and by then client._worker_proc may be a fresh
            # worker serving a later turn. Killing it would take down a
            # healthy live request; a stream whose worker was replaced must
            # leave the current one alone (issue #10 follow-up).
            if not self._finished and self.proc is self.client._worker_proc:
                self._interrupted = True
                self.client._terminate_worker()
            self._release_worker_lock_once()
        else:
            with self.client._lock:
                # A concurrent owner close may delete the workspace as soon
                # as ownership disappears. Reap before releasing this lock.
                self.client._terminate_process(self.proc)
                self.client._active_processes.discard(self.proc)
        # Retire the private async executor, if the async path created one.
        # Same discipline as the exhaustion path in __next__ (see
        # _retire_executor); a second call is a harmless no-op because an
        # already-shut-down executor accepts shutdown() again.
        self._retire_executor()

    def _collect_media_reference_paths(self) -> set[str]:
        """Paths this turn's messages reference as media (``[Image](/abs/path)``).

        agy attaches pixels through a native read on that exact path, so the
        references ARE the allowlist for the media-attach tool steps.
        """
        return media_reference_paths(self.messages)

    def _is_permitted_native_media_step(self, tool_name: str, tool_info: Any) -> bool:
        """True when a native tool step is exactly the media-attach read.

        Read-only tools only, and EVERY target must be a path this turn
        references as media (or sit under Hermes' media cache roots, so a
        resumed conversation can still re-read an earlier attachment). A
        read whose target cannot be verified, or that names any path outside
        the allowlist next to a permitted one, is denied: fail closed.
        """
        if tool_name not in _NATIVE_MEDIA_TOOLS:
            return False
        candidates = _tool_info_paths(tool_info)
        return bool(candidates) and all(
            _path_is_native_media_target(candidate, self._media_paths)
            for candidate in candidates
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # When called from a thread that owns a running asyncio event loop
        # (e.g. Hermes' _aggregate_chat_stream_async finally block), the
        # blocking cleanup -- proc.terminate() + proc.wait(timeout=2) inside
        # terminate_process, plus the client RLock acquisition in
        # _terminate_worker -- would stall the loop for up to ~2 s. Detect
        # that situation and dispatch the work to a dedicated daemon thread
        # so close() returns immediately. Outside an event loop (the common
        # sync path, GC finalizers, explicit close() from user code) the
        # cleanup runs inline, preserving the original synchronous contract.
        #
        # The daemon thread is NOT the stream's private async executor and
        # NOT the loop's default executor: the private executor may already
        # be shut down (or its single thread may be blocked in readline),
        # and the default executor must not be occupied for ~2 s (the same
        # starvation __anext__ avoids). A fresh daemon thread costs one
        # stack allocation and exits as soon as cleanup finishes; daemon
        # status ensures it cannot keep the process alive past interpreter
        # shutdown.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running loop: synchronous close, same as before.
            self._close_blocking()
            return
        # Running loop detected: defer blocking work.
        threading.Thread(
            target=self._close_blocking,
            name="agy-stream-close",
            daemon=True,
        ).start()

    def _make_chunk(
        self,
        *,
        content: str | None = None,
        tool_calls: list[Any] | None = None,
        finish_reason: str | None = None,
    ) -> Any:
        if content:
            self._emitted_content_parts.append(content)
        if tool_calls:
            for tc in tool_calls:
                fn = getattr(tc, "function", None)
                # Record arguments in the canonical form Hermes puts on the
                # wire for assistant tool calls, so the next turn's echoed copy
                # compares equal (see client._assistant_matches_emitted).
                raw_args = getattr(fn, "arguments", "") or "" if fn else ""
                self._emitted_tool_calls.append(
                    (
                        str(getattr(tc, "id", "") or ""),
                        str(getattr(fn, "name", "") or "") if fn else "",
                        _canonical_tool_call_arguments(raw_args),
                    )
                )
        delta = SimpleNamespace(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            reasoning=None,
            reasoning_content=None,
        )
        choice = SimpleNamespace(
            index=0,
            delta=delta,
            finish_reason=finish_reason,
        )
        return SimpleNamespace(
            id=self.conversation_id or f"agy-{int(time.time() * 1000)}",
            choices=[choice],
            model=self.model,
            usage=None,
        )

    def _usage_totals(self, usage_data: dict[str, Any]) -> _TurnUsage:
        """Get per-turn agy buckets before translating to Chat Completions."""
        baseline = self.usage_baseline if self.is_worker else self._segment_usage_baseline
        # A plain oneshot starts at zero and never touches the worker baseline.
        return _delta_worker_usage(usage_data, baseline if baseline is not None else {})

    def _empty_result_message(
        self,
        *,
        saw_result: bool,
        status: str,
        process_exit: int | None,
        has_evidence: bool,
        stop_detail: str = "",
    ) -> str:
        """Detail for a turn that ended without proving success.

        One formatter for both branches so the oneshot and worker paths raise
        the same style of message: Hermes' retry/fallback logic treats these
        like the other transient ``Antigravity execution failed: ...``
        failures. ``process_exit`` is ``None`` when the process is still
        alive (a worker that outlived the broken turn).

        ``has_evidence`` (output already produced this turn) splits the
        concluded-turn case in two: with output, the status merely failed to
        be a success one ("unsuccessful"/"unconfirmed result" -- calling
        that "empty" would misreport a turn whose partial text was already
        delivered); without output the result genuinely carried nothing
        ("empty result", the wording the pre-existing tests pin).
        """
        if saw_result:
            if has_evidence:
                detail = (
                    f"unsuccessful result (status='{status}')"
                    if status
                    else "unconfirmed result (no status reported)"
                )
            elif status:
                detail = f"empty result (status='{status}')"
            else:
                detail = "empty result (no status reported)"
            if process_exit not in (None, 0):
                detail += f", process exited with return code {process_exit}"
            return detail
        suffix = f" ({stop_detail})" if stop_detail else ""
        if process_exit is None:
            return "no result event, process still alive" + suffix
        return f"no result event, process exited with return code {process_exit}" + suffix

    def _get_stderr_tail(self) -> str:
        """Retrieve bounded stderr tail from the drainer, or fall back to direct read."""
        drainer = getattr(self.proc, "_stderr_drainer", None)
        if drainer is not None and hasattr(drainer, "get_tail"):
            return drainer.get_tail(timeout=1.0)
        stream = getattr(self.proc, "stderr", None)
        if stream is not None and hasattr(stream, "read") and callable(stream.read):
            try:
                out = stream.read()
                return out if isinstance(out, str) else ""
            except Exception:
                return ""
        return ""

    def _accept_calls(self, calls: list[Any]) -> list[Any]:
        """Calls that may reach Hermes; records the ones that must not.

        A call with ``arguments_error`` is withheld and queued for a
        correction turn. After a correction, a re-emitted call identical to
        one already yielded this turn is dropped so it never runs twice.
        """
        accepted = []
        for call in calls:
            fn = getattr(call, "function", None)
            name = getattr(fn, "name", "") if fn else ""
            args = getattr(fn, "arguments", "") if fn else ""
            error = getattr(call, "arguments_error", None)
            if error:
                logger.warning("Withholding <tool_call> %s from Hermes: %s", name, error)
                if (name, error) not in self._rejected_calls:
                    self._rejected_calls.append((name, error))
                continue
            key = (name, args)
            if self._corrections_sent and key in self._yielded_call_keys:
                logger.info("Dropping re-emitted duplicate <tool_call> %s after correction", name)
                continue
            self._yielded_call_keys.add(key)
            accepted.append(call)
        return accepted

    def _can_correct_tool_calls(self, res: dict[str, Any]) -> bool:
        """True when a rejected call can be sent back to this turn's model.

        Only a worker keeps stdin open after the prompt; a oneshot fails the
        request instead (Hermes retries it).
        """
        return (
            bool(self._rejected_calls)
            and self.is_worker
            and self._corrections_sent < _MAX_TOOL_CALL_CORRECTIONS
            and res.get("status") == "SUCCESS"
            and not res.get("error")
            and getattr(self.client, "_cancelled", False) is not True
            and self.proc.stdin is not None
        )

    def _send_tool_call_correction(self, res: dict[str, Any]) -> None:
        """Ask the model to re-emit its rejected calls in a follow-up turn.

        The finished turn's usage advances the cumulative baseline exactly as
        a priming part does, so the usage chunk reports the last call only.
        """
        usage = res.get("usage")
        if isinstance(usage, dict) and self.usage_baseline is not None:
            _delta_worker_usage(usage, self.usage_baseline)
        rejected, self._rejected_calls = self._rejected_calls, []
        self._corrections_sent += 1
        prompt = _tool_call_correction_prompt(rejected, len(self._yielded_call_keys))
        logger.warning(
            "Asking agy to re-emit %d rejected tool call(s) (correction %d/%d)",
            len(rejected),
            self._corrections_sent,
            _MAX_TOOL_CALL_CORRECTIONS,
        )
        self._raise_if_cancelled()
        try:
            self.proc.stdin.write(json.dumps({"event": "user", "message": {"content": prompt}}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._raise_if_cancelled()
            raise RuntimeError(
                "Antigravity execution failed: could not ask the model to re-emit "
                f"invalid tool call arguments: {exc}"
            ) from exc

    def _check_priming_step(self, step: dict[str, Any]) -> None:
        """Verdict on a step_update of a priming turn; discards everything else.

        A priming part asks for a bare ACK, so the only step that can matter
        is a native tool step. The media-attach read stays allowed (history
        may reference media); any other native tool aborts the request the
        same way a normal turn neutralizes it, but as an error: no answer
        exists yet that could carry the explanation.
        """
        usage = step.get("usage")
        if isinstance(usage, dict):
            # The non-priming path accepts usage from either channel; a part
            # that reports it only here would otherwise leave the baseline
            # short and the final part over-reporting.
            self._segment_step_usage = usage
        if step.get("step_type") != "tool":
            return
        tool_name = str(step.get("tool_name") or "")
        if self._is_permitted_native_media_step(tool_name, step.get("tool_info")):
            logger.info("Antigravity native media attach allowed during context priming: %s", tool_name)
            return
        logger.warning(
            "Antigravity attempted native tool invocation '%s' while priming context part %d/%d; "
            "aborting the request.",
            tool_name,
            self._segments_acked + 1,
            self._segment_total,
        )
        raise RuntimeError(
            "Antigravity execution failed: native tool invocation "
            f"'{tool_name}' while priming context part {self._segments_acked + 1}/{self._segment_total}; "
            "nothing was executed"
        )

    def _note_agent_rejection(self, detail: object) -> None:
        """Record that agy refused the plugin's agent, if this client named it.

        The record is process-wide and matches on error text. A client whose
        ANTIGRAVITY_ARGS name another agent, or one that opted out, must not
        switch the feature off for every other client in the process.
        """
        if getattr(self.client, "_custom_agent_named", False):
            note_custom_agent_rejection(detail)

    def _finish_priming_turn(self, res: dict[str, Any]) -> None:
        """Consume the result of a priming part and send the next part.

        The ACK reply is dropped. Its usage advances the cumulative baseline,
        so the usage chunk of the final part reports that call alone (whose
        input already spans every part) rather than the sum of all parts.
        """
        part = self._segments_acked + 1
        status = res.get("status", "")
        error = res.get("error")
        if error or status != "SUCCESS":
            if error:
                # A split full send raises here, before the result handler
                # that records a refused agent. Record it here too.
                self._note_agent_rejection(error)
                raise RuntimeError(f"Antigravity model error: {error}")
            raise RuntimeError(
                "Antigravity execution failed: context priming part "
                f"{part}/{self._segment_total} ended with status {status!r}"
            )
        if self.conversation_id and self.is_worker and self.client and hasattr(self.client, "_set_worker_conversation_id"):
            self.client._set_worker_conversation_id(self.conversation_id)
        usage = res.get("usage") or self._segment_step_usage
        self._segment_step_usage = None
        baseline = self.usage_baseline if self.is_worker else self._segment_usage_baseline
        if isinstance(usage, dict) and baseline is not None:
            _delta_worker_usage(usage, baseline)
        self._segments_acked = part
        segment = self._pending_segments.pop(0)
        self.prompt_bytes = len(segment.encode("utf-8", "replace"))
        logger.info(
            "Antigravity context part %d/%d acknowledged; sending part %d (%d chars)",
            part,
            self._segment_total,
            part + 1,
            len(segment),
        )
        self._raise_if_cancelled()
        try:
            stdin = self.proc.stdin
            if stdin is None:
                raise OSError("stdin is not available")
            stdin.write(json.dumps({"event": "user", "message": {"content": segment}}) + "\n")
            stdin.flush()
            if not self._pending_segments and self._close_stdin_after_segments:
                stdin.close()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._raise_if_cancelled()
            raise RuntimeError(
                "Antigravity execution failed: could not send context part "
                f"{part + 1}/{self._segment_total}: {exc}"
            ) from exc

    def _terminate_runaway_process(self) -> None:
        """Kill an agy subprocess still generating ignored hallucinated output."""
        if self.is_worker and self.proc is getattr(self.client, "_worker_proc", None):
            self.client._terminate_worker()
        else:
            self.client._terminate_process(self.proc)

    def _stream_generator(self) -> Iterator[Any]:
        if not self.has_tools or not self._buffer_tool_turns:
            yield from self._read_turn()
            return

        # Opt-in provisional buffering (ANTIGRAVITY_BUFFER_TOOL_TURNS=1): hold
        # non-final chunks until the turn passes its protocol checks.
        pending: list[Any] = []
        with contextlib.closing(self._read_turn()) as turn:
            for chunk in turn:
                choices = chunk.choices
                if choices and not choices[0].finish_reason:
                    pending.append(chunk)
                    continue
                if pending:
                    # A deliberately neutralized turn closes its worker before
                    # emitting the empty finish used for the corrective retry.
                    if not self._closed:
                        yield from pending
                    pending.clear()
                yield chunk

    def _read_turn(self) -> Generator[Any, None, None]:
        deadline = time.monotonic() + self.timeout
        text_buffer = ""
        usage_data: dict[str, Any] = {}
        has_tool_calls = False
        used_tool_call_ids: set[str] = set()
        for msg in self.messages or []:
            if not isinstance(msg, dict):
                continue
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id.strip():
                        used_tool_call_ids.add(tc_id.strip())
            prior_id = msg.get("tool_call_id")
            if isinstance(prior_id, str) and prior_id.strip():
                used_tool_call_ids.add(prior_id.strip())
        next_tool_call_index = 0

        def identify_calls(calls: list[Any]) -> Iterator[Any]:
            """Give every emitted call a unique OpenAI index and id.

            ``_parse_tool_block`` numbers calls from zero inside a single
            block. Several blocks in one turn would therefore all report
            index 0, and repeated or missing model ids would collide. The
            host keys deltas by (index, id), so both must be unique for the
            whole turn.
            """
            nonlocal next_tool_call_index
            for call in calls:
                call.index = next_tool_call_index
                next_tool_call_index += 1
                if getattr(call, "protocol_mutated", False):
                    self._turn_mutated = True
                call_id = getattr(call, "id", "")
                if not call_id or call_id in used_tool_call_ids:
                    self._turn_mutated = True
                    suffix = next_tool_call_index
                    call_id = f"call_{suffix}"
                    while call_id in used_tool_call_ids:
                        suffix += 1
                        call_id = f"call_{suffix}"
                    call.id = call_id
                used_tool_call_ids.add(call_id)
                yield call

        has_content = False
        in_tool_call = False
        tool_close_scan_from = 0
        md_state = _MarkdownCodeState()
        last_activity_noted_at = float("-inf")
        error_msg = ""
        status = ""
        # Positive evidence about how the stream ended: did a `result`
        # event conclude the turn, and did the run abort early because
        # agy attempted a native tool invocation (security neutralization)?
        saw_result = False
        neutralized_tool_step = False
        hallucinated_tool_result = False
        hallucination_tail = ""
        success = False

        def _saw_hallucinated_tool_result(text: str) -> bool:
            nonlocal hallucination_tail
            if not has_tool_calls or not text:
                return False
            combined = hallucination_tail + text
            if _HALLUCINATED_TOOL_RESULT_RE.search(combined):
                return True
            hallucination_tail = combined[-_HALLUCINATION_TAIL_LIMIT:]
            return False
        start_time = time.monotonic()
        # File mtimes are wall-clock epoch seconds; durations and deadlines
        # use the monotonic clock. Keep the two apart: passing a monotonic
        # value as a file-date bound made every log look newer than the turn,
        # so a stale quota line from a previous run could abort a healthy one.
        start_wall = time.time()
        # Why the read loop ended (diagnostics for missing-result failures):
        # None after the loop means the absolute deadline expired.
        stop_reason: str | None = None
        last_stdout_at: float | None = None
        stall_done: threading.Event | None = None

        gemini_dir = getattr(self.client, "_isolated_gemini_dir", None)
        watchdog_stop = threading.Event()
        watchdog_thread: threading.Thread | None = None

        if gemini_dir:
            def _watchdog_loop() -> None:
                while not watchdog_stop.wait(timeout=0.3):
                    if time.monotonic() - start_time < 1.0:
                        continue
                    quota_err = _check_early_quota_error(gemini_dir, min_mtime=start_wall)
                    if quota_err:
                        self._early_error = quota_err
                        logger.warning(
                            "Antigravity process hit early quota limit: %s; terminating to prevent hang.",
                            quota_err,
                        )
                        self.client._terminate_process(self.proc)
                        break

            watchdog_thread = threading.Thread(
                target=_watchdog_loop,
                name="agy-quota-watchdog",
                daemon=True,
            )
            watchdog_thread.start()

        # Stall watchdog (issue #65): agy can open its upstream request and
        # then emit nothing and close nothing, which parks readline() until
        # the whole read deadline. Any stdout line counts as life, so a model
        # that thinks for minutes before its first token only has to beat the
        # budget. Deliberately a second thread and free of `self`: the quota
        # loop above closes over the stream, and a stream an abandoned
        # consumer never closed is cyclic-GC-collectable only once every
        # thread holding it is gone.
        stall_seconds = _stream_stall_seconds()
        stall_thread: threading.Thread | None = None
        stall_detail: list[str] = []
        # Written for every stdout line, watchdog on or off, so they exist in both cases.
        idle_since = [time.monotonic()]
        saw_output = [False]
        if stall_seconds > 0:
            proc = self.proc
            terminate = self.client._terminate_process
            started = time.monotonic()

            def _stall_loop() -> None:
                # Sleeps exactly until the next moment that can matter, so
                # close() wakes it at once instead of within a poll period.
                while True:
                    now = time.monotonic()
                    elapsed = now - started
                    if elapsed < 1.0:
                        wake_in = 1.0 - elapsed
                    else:
                        if proc.poll() is not None:
                            break
                        idle = now - idle_since[0]
                        if idle >= stall_seconds:
                            # A flag, not a clock comparison: Windows' ~15 ms
                            # tick can stamp the first line with `started`.
                            phase = "after its last output" if saw_output[0] else "since start"
                            stall_detail.append(
                                f"agy silent for {idle:.0f}s {phase} "
                                f"({_STREAM_STALL_ENV}={stall_seconds:g}); process terminated"
                            )
                            logger.warning("Antigravity stream stalled: %s", stall_detail[0])
                            terminate(proc)
                            break
                        wake_in = stall_seconds - idle
                    if stall_done.wait(timeout=wake_in):
                        break

            stall_done = threading.Event()
            self._stall_done = stall_done
            stall_thread = threading.Thread(
                target=_stall_loop,
                name="agy-stall-watchdog",
                daemon=True,
            )
            stall_thread.start()

        try:
            while time.monotonic() < deadline:
                self._raise_if_cancelled()
                if self._early_error:
                    raise RuntimeError(f"Antigravity model error: {self._early_error}")

                line = self.proc.stdout.readline() if self.proc.stdout else ""
                self._raise_if_cancelled()
                if self._early_error:
                    raise RuntimeError(f"Antigravity model error: {self._early_error}")

                if not line:
                    if self.proc.poll() is not None:
                        stop_reason = stall_detail[0] if stall_detail else "stdout closed"
                        break
                    time.sleep(0.01)
                    continue

                last_stdout_at = time.monotonic()
                idle_since[0] = last_stdout_at
                saw_output[0] = True
                if self.is_worker and (last_stdout_at - last_activity_noted_at) >= 1.0:
                    # The idle countdown reads this to tell a busy worker from
                    # one whose turn died holding the worker lock. Sampling at
                    # 1 Hz avoids opening /proc/<pid>/stat on every token delta
                    # while keeping the multi-minute abandon grace accurate.
                    self.client._note_worker_activity(self.proc)
                    last_activity_noted_at = last_stdout_at
                line = line.strip()
                if not line.startswith("{"):
                    continue

                try:
                    event = json.loads(line)
                except Exception:
                    continue

                event_type = event.get("event")
                # init alone is handshake, not progress: an early quota
                # abort can arrive after it and before any content. Every
                # other parsed event (step_update, result, an unknown future
                # type) proves the turn moved past the early-quota window.
                if event_type != "init":
                    watchdog_stop.set()
                if not self.conversation_id:
                    self.conversation_id = event.get("conversation_id", "")

                if event_type == "init":
                    init_data = event.get("init", {})
                    if not self.conversation_id:
                        self.conversation_id = init_data.get("conversation_id", "")
                    if self.conversation_id and self.is_worker and self.client and hasattr(self.client, "_set_worker_conversation_id"):
                        self.client._set_worker_conversation_id(self.conversation_id)

                elif event_type == "step_update":
                    step = event.get("step_update", {})
                    if not self.conversation_id:
                        self.conversation_id = step.get("conversation_id", "")
                    if self._pending_segments:
                        # Priming turn: its ACK text is discarded, never
                        # yielded; only native tool steps need a verdict.
                        self._check_priming_step(step)
                        continue
                    if step.get("step_type") == "tool":
                        tool_name = str(step.get("tool_name") or "")
                        if self._is_permitted_native_media_step(
                            tool_name, step.get("tool_info")
                        ):
                            # The media-attach read: agy copies the referenced
                            # file into its session media store and inlines the
                            # pixels. The step carries no content; the next
                            # agent_response deltas carry the visual answer.
                            logger.info(
                                "Antigravity native media attach allowed: %s", tool_name
                            )
                        else:
                            logger.warning(
                                "Antigravity attempted native tool invocation '%s'; neutralizing to prevent host execution.",
                                step.get("tool_name"),
                            )
                            # No provisional chunk is released by the outer
                            # iterator. Only the first block on the owned worker
                            # can request Hermes' corrective retry.
                            if not (
                                self.has_tools
                                and self._worker_lock_held
                                and not self._native_block_retry
                                and (self._buffer_tool_turns or (not has_content and not has_tool_calls))
                            ):
                                if self.is_worker and hasattr(self.client, "_discard_poisoned_snapshots"):
                                    self.client._discard_poisoned_snapshots()
                                raise NativeToolProtocolError(
                                    "Antigravity native tool protocol failure: "
                                    f"blocked {tool_name!r}. Use Hermes tool calls, not agy native tools."
                                )
                            self.client._note_native_block(self.messages)
                            self.close()
                            neutralized_tool_step = True
                            stop_reason = "native tool step neutralized"
                            break
                    if "usage" in step:
                        usage_data = step["usage"]

                    text_delta = step.get("text_delta")
                    if text_delta:
                        if not self.has_tools:
                            has_content = True
                            yield self._make_chunk(content=text_delta)
                        else:
                            text_buffer += text_delta
                            while text_buffer:
                                if in_tool_call:
                                    if text_buffer.find(_TOOL_CALL_CLOSE, tool_close_scan_from) == -1:
                                        tool_close_scan_from = max(0, len(text_buffer) - len(_TOOL_CALL_CLOSE) + 1)
                                        break
                                    end_idx = _find_tool_call_close(text_buffer)
                                    if end_idx != -1:
                                        full_end = end_idx + len(_TOOL_CALL_CLOSE)
                                        block = text_buffer[:full_end]
                                        text_buffer = text_buffer[full_end:]
                                        in_tool_call = False
                                        tool_close_scan_from = 0
                                        parsed_calls, extra_text = _parse_tool_block(
                                            block, tool_schemas=self._tool_schemas
                                        )
                                        if (
                                            not parsed_calls
                                            and self.has_tools
                                            and _has_closed_tool_call_frame(extra_text)
                                        ):
                                            logger.warning(
                                                "Unparseable <tool_call> block in stream; falling back to plain text"
                                            )
                                            md_state.advance(block)
                                            if not has_tool_calls:
                                                has_content = True
                                                yield self._make_chunk(content=block)
                                        else:
                                            accepted_calls = self._accept_calls(parsed_calls)
                                            if accepted_calls:
                                                has_tool_calls = True
                                                hallucination_tail = ""
                                                for call_delta in identify_calls(accepted_calls):
                                                    yield self._make_chunk(tool_calls=[call_delta])
                                            if extra_text and not has_tool_calls:
                                                md_state.advance(extra_text)
                                                has_content = True
                                                yield self._make_chunk(content=extra_text)
                                    else:
                                        tool_close_scan_from = max(0, len(text_buffer) - len(_TOOL_CALL_CLOSE) + 1)
                                        break
                                else:
                                    idx = _find_unquoted_tool_call_open(text_buffer, md_state)
                                    if idx != -1:
                                        if idx > 0:
                                            safe_text = text_buffer[:idx]
                                            md_state.advance(safe_text)
                                            if _saw_hallucinated_tool_result(safe_text):
                                                hallucinated_tool_result = True
                                                text_buffer = ""
                                                stop_reason = "hallucinated tool result truncated"
                                                break
                                            if not has_tool_calls:
                                                has_content = True
                                                yield self._make_chunk(content=safe_text)
                                        hallucination_tail = ""
                                        text_buffer = text_buffer[idx:]
                                        in_tool_call = True
                                        tool_close_scan_from = 0
                                    else:
                                        k = _longest_tool_call_prefix_match(text_buffer)
                                        if k > 0:
                                            safe_text = text_buffer[:-k]
                                            probe = md_state.clone()
                                            probe.advance(safe_text)
                                            if probe.in_code():
                                                md_state.advance(text_buffer)
                                                if _saw_hallucinated_tool_result(text_buffer):
                                                    hallucinated_tool_result = True
                                                    text_buffer = ""
                                                    stop_reason = "hallucinated tool result truncated"
                                                    break
                                                if not has_tool_calls:
                                                    has_content = True
                                                    yield self._make_chunk(content=text_buffer)
                                                text_buffer = ""
                                            else:
                                                if safe_text:
                                                    md_state.advance(safe_text)
                                                    if _saw_hallucinated_tool_result(safe_text):
                                                        hallucinated_tool_result = True
                                                        text_buffer = ""
                                                        stop_reason = "hallucinated tool result truncated"
                                                        break
                                                    if not has_tool_calls:
                                                        has_content = True
                                                        yield self._make_chunk(content=safe_text)
                                                text_buffer = text_buffer[-k:]
                                                break
                                        else:
                                            md_state.advance(text_buffer)
                                            if _saw_hallucinated_tool_result(text_buffer):
                                                hallucinated_tool_result = True
                                                text_buffer = ""
                                                stop_reason = "hallucinated tool result truncated"
                                                break
                                            if not has_tool_calls:
                                                has_content = True
                                                yield self._make_chunk(content=text_buffer)
                                            text_buffer = ""
                            if hallucinated_tool_result:
                                logger.warning(
                                    "Antigravity emitted hallucinated Tool Result after tool call(s); "
                                    "terminating process and returning emitted tool calls."
                                )
                                self._terminate_runaway_process()
                                break

                elif event_type == "result":
                    res = event.get("result", {})
                    if not self.conversation_id:
                        self.conversation_id = res.get("conversation_id", "")
                    if self._pending_segments:
                        self._finish_priming_turn(res)
                        # Each part is its own model call: the read budget
                        # restarts with it, as it would for separate turns.
                        deadline = time.monotonic() + self.timeout
                        continue
                    if (
                        self.has_tools
                        and self.is_worker
                        and self._corrections_sent < _MAX_TOOL_CALL_CORRECTIONS
                    ):
                        # Judge every call of this turn before deciding on a
                        # correction: a frame can still sit in the buffer (or
                        # arrive only in result.response).
                        if not text_buffer and not has_content and not has_tool_calls:
                            text_buffer = res.get("response", "") or ""
                        if text_buffer and in_tool_call and _TOOL_CALL_CLOSE in text_buffer:
                            # Odd unescaped quotes inside a tool call can mask </tool_call>
                            # from strict string-aware scanning; recover at turn end.
                            parsed_calls, extra_text = _parse_tool_block(
                                text_buffer,
                                state=md_state,
                                tool_schemas=self._tool_schemas,
                                allow_raw_close=True,
                            )
                            if parsed_calls:
                                in_tool_call = False
                                tool_close_scan_from = 0
                                accepted_calls = self._accept_calls(parsed_calls)
                                if accepted_calls:
                                    has_tool_calls = True
                                    for call_delta in identify_calls(accepted_calls):
                                        yield self._make_chunk(tool_calls=[call_delta])
                                text_buffer = extra_text
                        if text_buffer and not in_tool_call and _has_closed_tool_call_frame(text_buffer, md_state):
                            trimmed = _truncate_after_hallucinated_tool_result(text_buffer, md_state)
                            parsed_calls, extra_text = _parse_tool_block(
                                trimmed, state=md_state, tool_schemas=self._tool_schemas
                            )
                            accepted_calls = self._accept_calls(parsed_calls)
                            if accepted_calls:
                                has_tool_calls = True
                                for call_delta in identify_calls(accepted_calls):
                                    yield self._make_chunk(tool_calls=[call_delta])
                            if parsed_calls:
                                text_buffer = extra_text
                    if self._can_correct_tool_calls(res):
                        self._send_tool_call_correction(res)
                        text_buffer = ""
                        in_tool_call = False
                        tool_close_scan_from = 0
                        md_state = _MarkdownCodeState()
                        deadline = time.monotonic() + self.timeout
                        continue
                    if self.conversation_id and self.is_worker and self.client and hasattr(self.client, "_set_worker_conversation_id"):
                        self.client._set_worker_conversation_id(self.conversation_id)
                    status = res.get("status", "")
                    if "usage" in res:
                        usage_data = res["usage"]
                    if "error" in res:
                        error_msg = res["error"]
                        # agy reports an agent it cannot run as a failed
                        # result. Recorded here so the retry of this turn
                        # spawns without the agent.
                        self._note_agent_rejection(error_msg)
                    saw_result = True
                    # Fold a response that never streamed as deltas into the
                    # buffer so the post-loop flush emits it as content.
                    if error_msg:
                        note_truncation(str(error_msg), self.prompt_bytes, learn=True)
                    final_resp = res.get("response", "")
                    if final_resp:
                        # Model output is untrusted: log truncation notices
                        # without mutating the process-global learned cap.
                        note_truncation(final_resp, self.prompt_bytes, learn=False)
                    if final_resp and not has_content and not has_tool_calls and not text_buffer:
                        text_buffer = final_resp
                    # POSITIVE success evidence only: status SUCCESS *and* an
                    # answer that actually exists (streamed content, tool
                    # calls, buffered text, or a response field) *and* no
                    # error field. Absence of "ERROR" is NOT evidence: a
                    # persistent worker can emit a result with status
                    # CANCELLED, "" or an unknown value while carrying no
                    # response (observed live when agy's pubsub channel was
                    # killed mid-turn and the worker survived), and such a
                    # turn must fail the request instead of being recorded as
                    # an empty answer. Usage presence is deliberately NOT
                    # evidence: a legitimate turn (especially a worker's
                    # first) may report no usage at all.
                    #
                    # `not error_msg` is evaluated HERE, at the origin of the
                    # success verdict, and not only at the post-loop
                    # `if error_msg` raise: a turn that fails on its error
                    # field must NOT reach the finally's success branch,
                    # which would append the FAILED turn to the worker
                    # history (and skip the worker teardown the failure
                    # deserves). Fail-closed on the field's name alone --
                    # agy's contract for "error" on a SUCCESS result is
                    # unverified -- and it mirrors `if error_msg` exactly:
                    # the same falsy test, no extra validation invented.
                    success = (
                        status == "SUCCESS"
                        and not error_msg
                        and bool(has_content or has_tool_calls or text_buffer or final_resp)
                    )
                    break

            if not saw_result and stop_reason is None:
                stop_reason = f"stream deadline {self.timeout:g}s reached"
            now = time.monotonic()
            stop_detail = f"{stop_reason or 'result'} after {now - start_time:.1f}s"
            stop_detail += (
                f", last stdout {now - last_stdout_at:.1f}s ago"
                if last_stdout_at is not None
                else ", no stdout received"
            )
            if self._pending_segments:
                stop_detail += (
                    f", while priming context part {self._segments_acked + 1}/{self._segment_total}"
                )
            # A stream that ends inside a <tool_call> frame was truncated.
            # The old flush then re-emitted the raw block as assistant text
            # and sealed the turn with finish_reason="stop", presenting a
            # broken tool call as a successful answer. Fail the turn instead.
            # The same frame scanner as the incremental splitter decides what
            # is unfinished, so a complete block delivered only in
            # result.response is parsed rather than rejected, and a stream cut
            # inside the opening tag, JSON body, or closing tag fails. Checked
            # even after a complete call so a truncated second block is not
            # silently dropped. Native-tool neutralization is a deliberate
            # abort, not truncation, and never re-flushes buffered text.
            if (
                self.has_tools
                and not neutralized_tool_step
                and in_tool_call
                and _TOOL_CALL_CLOSE in text_buffer
            ):
                # End-of-stream recovery when an odd unescaped quote inside a
                # JSON string hid the closing </tool_call> tag from the strict
                # incremental scanner.
                parsed_calls, extra_text = _parse_tool_block(
                    text_buffer,
                    state=md_state,
                    tool_schemas=self._tool_schemas,
                    allow_raw_close=True,
                )
                if parsed_calls:
                    in_tool_call = False
                    accepted_calls = self._accept_calls(parsed_calls)
                    if accepted_calls:
                        has_tool_calls = True
                        for call_delta in identify_calls(accepted_calls):
                            yield self._make_chunk(tool_calls=[call_delta])
                    text_buffer = extra_text

            if (
                self.has_tools
                and not neutralized_tool_step
                and (
                    in_tool_call
                    or (text_buffer and _has_unfinished_tool_call_frame(text_buffer, md_state))
                )
            ):
                raise RuntimeError(
                    "Antigravity execution failed: incomplete tool call block "
                    f"in stream ({stop_detail})"
                )
            # A closed frame that parsed to no call is malformed protocol markup.
            # Log a warning and fall back to emitting it as plain assistant text
            # rather than aborting the stream.
            if (
                self.has_tools
                and not neutralized_tool_step
                and text_buffer
                and _has_unparseable_tool_call_frame(text_buffer, md_state, self._tool_schemas)
            ):
                logger.warning(
                    "Unparseable <tool_call> block at end of stream (%s); falling back to plain text",
                    stop_detail,
                )
            if text_buffer and not has_tool_calls and not neutralized_tool_step:
                if self.has_tools or "<tool_call>" in text_buffer:
                    trimmed = _truncate_after_hallucinated_tool_result(text_buffer, md_state)
                    parsed_calls, extra_text = _parse_tool_block(
                        trimmed, state=md_state, tool_schemas=self._tool_schemas
                    )
                    accepted_calls = self._accept_calls(parsed_calls)
                    if accepted_calls:
                        has_tool_calls = True
                        for call_delta in identify_calls(accepted_calls):
                            yield self._make_chunk(tool_calls=[call_delta])
                    if extra_text and not has_tool_calls:
                        has_content = True
                        yield self._make_chunk(content=extra_text)
                    elif not parsed_calls:
                        has_content = True
                        yield self._make_chunk(content=text_buffer)
                else:
                    has_content = True
                    yield self._make_chunk(content=text_buffer)

            if self._rejected_calls and not neutralized_tool_step:
                # Never hand Hermes a call it cannot decode: it would execute
                # nothing useful or retry the turn with the same mistake.
                names = ", ".join(name for name, _error in self._rejected_calls)
                raise RuntimeError(
                    "Antigravity execution failed: tool call arguments for "
                    f"{names} are not valid JSON and could not be repaired "
                    f"({self._rejected_calls[0][1]}); nothing was executed"
                )

            if not self.is_worker:
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.client._terminate_process(self.proc)

                stderr_out = self._get_stderr_tail()
                # Raw poll(), NOT `poll() or 0`: a process that is still
                # alive (None) must stay None. The old coercion fabricated
                # "exited 0" for it, and the empty-result message then named
                # a return code for a process that had never exited.
                # _empty_result_message already formats None as "process
                # still alive"; the guard below uses the same
                # `not in (None, 0)` test as the worker branch.
                returncode = self.proc.poll()

                if self._early_error:
                    raise RuntimeError(f"Antigravity model error: {self._early_error}")

                # A result carrying an "error" field fails the turn whatever
                # its status says (status was not the only failure channel:
                # agy can report a killed pubsub channel with a non-ERROR
                # status), and a terminal ERROR status fails it with no field
                # at all -- the pre-PR `if status == "ERROR"` route, restored
                # for its user-visible wording (a bare
                # "Antigravity model error: "). Wording, not routing: that
                # message and the generic empty-result raise below classify
                # identically for Hermes (FailoverReason.unknown, retryable,
                # no fallback), so the user-visible text is what is pinned.
                # Checked before the quota and exit-code raises below, where
                # the pre-PR status check sat. Fail-closed on the field's
                # name alone -- agy's contract for a non-empty "error" on a
                # SUCCESS result is unverified -- and mirrored in the success
                # verdict above, so this failed turn can never reach the
                # worker-history update.
                if error_msg or status == "ERROR":
                    if stall_detail:
                        # The stall watchdog killed agy and it had time to
                        # report `interrupted`. Name the stall, or the turn
                        # reads as a model refusal rather than a hang.
                        raise RuntimeError(
                            f"Antigravity execution failed: {stall_detail[0]}; agy reported: {error_msg}"
                        )
                    raise RuntimeError(f"Antigravity model error: {error_msg}")

                # `not in (None, 0)`, not `!= 0`: with the raw poll() above,
                # None means "still alive", and an alive process that
                # produced nothing is the empty-result raise's job below,
                # not this exit-code one. A real nonzero exit keeps the
                # quota/exit-code raise's priority over the generic one.
                if not neutralized_tool_step and not has_tool_calls and not has_content and returncode not in (None, 0):
                    quota_err = _check_early_quota_error(gemini_dir, min_mtime=start_wall)
                    if quota_err:
                        raise RuntimeError(f"Antigravity model error: {quota_err}")
                    err_detail = error_msg or stderr_out.strip() or f"Process exited with return code {returncode}"
                    # An agy that refuses the spawn says so on stderr and
                    # exits (3) without a result event.
                    self._note_agent_rejection(err_detail)
                    raise RuntimeError(f"Antigravity execution failed: {err_detail}")

                # Precedence: this positive-evidence raise comes AFTER the
                # quota and exit-code checks above because those are the more
                # specific failure signals. The old code fell through here
                # when returncode == 0 and no result event had been seen,
                # emitting a finish chunk and Hermes then recorded an empty
                # assistant turn as a legitimate response.
                #
                # Success is now REQUIRED to emit finish/usage, the security
                # neutralization above being the only exception (pinned by
                # test_native_tool_step_neutralization_in_stream): a partial
                # answer with no result event used to slip through on the
                # strength of its own deltas (saw_result False, has_content
                # True) and was delivered as a complete stop turn while the
                # broken worker lived on. No result event is never a
                # legitimate conclusion, and the deltas already yielded
                # cannot be retracted -- Hermes aggregates a stream that
                # raises mid-way, so failing the turn is the only honest
                # outcome.
                if not neutralized_tool_step and not hallucinated_tool_result and not success:
                    raise RuntimeError(
                        "Antigravity execution failed: "
                        + self._empty_result_message(
                            saw_result=saw_result,
                            status=status,
                            process_exit=returncode,
                            has_evidence=has_content or has_tool_calls,
                            stop_detail=stop_detail,
                        )
                    )
            else:
                if self._early_error:
                    raise RuntimeError(f"Antigravity model error: {self._early_error}")

                # A result carrying an "error" field fails the turn whatever
                # its status says. This is the incident shape: agy's pubsub
                # channel died mid-turn, the worker survived (poll() None),
                # and the result event carried neither a response nor an
                # "ERROR" status. The terminal ERROR status still fails the
                # turn with no field at all -- the pre-PR
                # `if status == "ERROR"` route, restored for its user-visible
                # wording (bare "Antigravity model error: "); wording, not
                # routing, because both messages classify identically for
                # Hermes (FailoverReason.unknown, retryable, no fallback).
                # Either way success is False (the verdict demands SUCCESS),
                # so this failed turn can never reach the worker-history
                # update; the deltas already yielded cannot be retracted --
                # Hermes aggregates a stream that raises mid-way.
                if error_msg or status == "ERROR":
                    if stall_detail:
                        # The stall watchdog killed agy and it had time to
                        # report `interrupted`. Name the stall, or the turn
                        # reads as a model refusal rather than a hang.
                        raise RuntimeError(
                            f"Antigravity execution failed: {stall_detail[0]}; agy reported: {error_msg}"
                        )
                    raise RuntimeError(f"Antigravity model error: {error_msg}")

                worker_exit = self.proc.poll()
                if not neutralized_tool_step and not has_tool_calls and not has_content and worker_exit not in (None, 0):
                    quota_err = _check_early_quota_error(gemini_dir, min_mtime=start_wall)
                    if quota_err:
                        raise RuntimeError(f"Antigravity model error: {quota_err}")
                    stderr_out = self._get_stderr_tail()
                    err_detail = error_msg or stderr_out.strip() or f"worker process exited with return code {worker_exit}"
                    self._note_agent_rejection(err_detail)
                    raise RuntimeError(f"Antigravity execution failed: {err_detail}")

                # Positive-evidence verdict, placed AFTER the quota and
                # exit-code checks (the more specific signals) and BEFORE the
                # usage/baseline finalization below. The old code fell
                # through here whenever the worker was alive (poll() None) or
                # had exited 0 with a non-ERROR status, so an empty failed
                # turn was emitted as a legitimate response AND (success was
                # True) appended to the worker history.
                #
                # Baseline (usage accounting) is deliberately NOT advanced on
                # this raise path: the turn failed, but agy did spend tokens.
                # Advancing it here would change no outcome -- the usage
                # chunk is never yielded on a raised turn, so the spent
                # tokens reach no consumer either way -- and NOT advancing is
                # provably safe: the finally below closes this worker
                # (success is False), and client._terminate_worker_locked /
                # _get_or_spawn_worker reset _worker_usage_baseline on
                # termination and on respawn, so the stale snapshot is
                # discarded together with the dead session instead of
                # poisoning the respawned worker's deltas. Oneshot streams
                # carry no baseline at all.
                #
                # Success is now REQUIRED to emit finish/usage, the security
                # neutralization above being the only exception (pinned by
                # test_native_tool_step_neutralization_in_stream): partial
                # deltas with no result event used to slip through on the
                # strength of their own content (saw_result False,
                # has_content True), sealing the turn as a complete stop AND
                # leaving the broken worker alive because _finished was
                # already True when close() ran. No result event is never a
                # legitimate conclusion, and the deltas already yielded
                # cannot be retracted -- Hermes aggregates a stream that
                # raises mid-way -- so the turn fails, and the finally's
                # close() terminates the worker that broke it.
                if not neutralized_tool_step and not hallucinated_tool_result and not success:
                    raise RuntimeError(
                        "Antigravity execution failed: "
                        + self._empty_result_message(
                            saw_result=saw_result,
                            status=status,
                            process_exit=worker_exit,
                            has_evidence=has_content or has_tool_calls,
                            stop_detail=stop_detail,
                        )
                    )

            finish_reason = "tool_calls" if has_tool_calls and not neutralized_tool_step else "stop"

            # Resolve usage (advancing the cumulative worker baseline) BEFORE
            # emitting the finish-reason chunk. The common client pattern
            # `for chunk in stream: if finish_reason: break` abandons the
            # stream right here without calling close(), finalizing this
            # generator at this yield: the usage chunk below is then never
            # received, but the turn's tokens were already spent, so the
            # baseline must not wait for that chunk or the next turn's delta
            # absorbs them. There is no yield between this computation and
            # the finish-reason yield, so chunk emission order is unchanged.
            turn_usage = self._usage_totals(usage_data)

            # Heuristic only (issue #29), restricted to comparable full sends.
            # Include cache reads conservatively; never change reported usage.
            watch = self.delivery_watch
            if watch is not None and self.prompt_chars and not hallucinated_tool_result:
                watch.observe(
                    self.prompt_chars, turn_usage.prompt_tokens,
                    sample_key=self.delivery_sample_key,
                )

            yield self._make_chunk(finish_reason=finish_reason)

            yield SimpleNamespace(
                id=self.conversation_id or f"agy-{int(time.time() * 1000)}",
                choices=[],
                model=self.model,
                usage=turn_usage.as_chat_usage(),
            )
            if not hallucinated_tool_result:
                self._finished = True
        except Exception:
            # A turn that already set success=True at its result event can
            # still fail afterwards: _early_error surfacing in the post-loop
            # (the watchdog race), a quota/exit-code raise, or _usage_totals
            # raising. Left as-is, the finally below would take the success
            # branch for such a turn: appending the FAILED exchange to the
            # worker history and releasing the worker request lock while the
            # worker is still alive -- close() only runs afterwards, from
            # __next__, once the exception propagates. Resetting the verdict
            # here funnels every failure through close(), which terminates
            # the worker and only then releases the lock.
            #
            # Exception, not BaseException: GeneratorExit (a consumer
            # abandoning the stream after the finish chunk, or the GC
            # finalizer) is deliberately NOT reset -- the pinned success
            # semantics of an abandoned successful stream (worker survives,
            # history recorded) must survive this handler.
            success = False
            raise
        finally:
            watchdog_stop.set()
            if stall_done is not None:
                stall_done.set()
            if stall_thread and stall_thread.is_alive():
                stall_thread.join(timeout=0.2)
            if watchdog_thread and watchdog_thread.is_alive():
                watchdog_thread.join(timeout=0.2)
            if self.is_worker:
                if (success and not hallucinated_tool_result and not self._interrupted
                        and getattr(self.client, "_cancelled", False) is not True):
                    last_assistant = (
                        None
                        if (self._turn_mutated or self._corrections_sent > 0 or neutralized_tool_step)
                        else {
                            "content": "".join(self._emitted_content_parts).strip() or None,
                            "tool_calls": list(self._emitted_tool_calls),
                        }
                    )
                    self.client._update_worker_history(self.messages)
                    if hasattr(self.client, "_set_last_worker_assistant"):
                        self.client._set_last_worker_assistant(last_assistant)
                    self._release_worker_lock_once()
                else:
                    self.close()
            else:
                self.close()


def collect_stream_completion(stream: AntigravityStream) -> Any:
    """Consume an AntigravityStream completely and assemble a non-streaming ChatCompletion object.

    The returned object is a :class:`_AwaitableCompletion`: identical in shape
    to the plain ``SimpleNamespace`` this used to return, plus awaitable
    (``await`` yields the very same object) so the async wire can
    ``await client.chat.completions.create(...)`` without a TypeError.
    """
    conversation_id = ""
    model = stream.model
    content_parts: list[str] = []
    tool_calls: list[Any] = []
    finish_reason: str | None = None
    usage: Any = None

    for chunk in stream:
        if not conversation_id and getattr(chunk, "id", None):
            conversation_id = chunk.id
        if getattr(chunk, "model", None):
            model = chunk.model
        if getattr(chunk, "usage", None):
            usage = chunk.usage

        for choice in getattr(chunk, "choices", []):
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason
            delta = getattr(choice, "delta", None)
            if delta:
                if getattr(delta, "content", None):
                    content_parts.append(delta.content)
                if getattr(delta, "tool_calls", None):
                    for tc in delta.tool_calls:
                        tool_calls.append(
                            SimpleNamespace(
                                id=getattr(tc, "id", "call_1"),
                                type="function",
                                function=SimpleNamespace(
                                    name=getattr(tc.function, "name", ""),
                                    arguments=getattr(tc.function, "arguments", "{}"),
                                ),
                            )
                        )

    full_content = "".join(content_parts).strip() or None

    # Fallback tool call extraction if tools weren't pre-configured in stream
    if not tool_calls and full_content and "<tool_call>" in full_content:
        extracted_calls, cleaned = _parse_tool_block(full_content)
        # A call whose arguments could not be made valid is never returned.
        withheld = [c for c in extracted_calls if getattr(c, "arguments_error", None)]
        if withheld:
            # The streaming path raises here. Returning the rest would run a
            # subset of what the model asked for, or nothing, without a word.
            names = ", ".join(dict.fromkeys(c.function.name for c in withheld))
            raise RuntimeError(
                "Antigravity execution failed: tool call arguments for "
                f"{names} are not valid JSON and could not be repaired "
                f"({withheld[0].arguments_error}); nothing was executed"
            )
        if extracted_calls:
            tool_calls = extracted_calls
            full_content = cleaned or None
            finish_reason = "tool_calls"

    message = SimpleNamespace(
        role="assistant",
        content=full_content,
        tool_calls=tool_calls if tool_calls else None,
        reasoning=None,
        reasoning_content=None,
        reasoning_details=None,
    )
    choice = SimpleNamespace(
        index=0,
        message=message,
        finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
    )
    if not usage:
        usage = SimpleNamespace(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        )

    return _AwaitableCompletion(
        id=conversation_id or f"agy-{int(time.time() * 1000)}",
        choices=[choice],
        usage=usage,
        model=model,
    )
