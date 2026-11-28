"""Tests for live streaming on tool-enabled turns and early stop on hallucinated Tool Results."""

from __future__ import annotations

import io
import json
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import AntigravityClient  # noqa: E402
from stream import AntigravityStream, NativeToolProtocolError  # noqa: E402
import test_client_lifecycle as lifecycle  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]


def _tool_block(call_id: str, cmd: str, name: str = "terminal") -> str:
    payload = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"command": cmd})},
    }
    return f"<tool_call>{json.dumps(payload)}</tool_call>"


class _QueueStdout:
    def __init__(self) -> None:
        self._q: queue.Queue[str] = queue.Queue()
        self.reads = 0

    def push(self, event: dict[str, Any]) -> None:
        self._q.put(json.dumps(event) + "\n")

    def close_eof(self) -> None:
        self._q.put("")

    def readline(self) -> str:
        self.reads += 1
        return self._q.get(timeout=2.0)


def _queue_proc() -> tuple[MagicMock, _QueueStdout]:
    stdout = _QueueStdout()
    proc = MagicMock()
    proc.pid = None
    proc.stdin = MagicMock()
    proc.stdout = stdout
    proc.stderr = io.StringIO("")
    proc._stderr_drainer = None
    proc.poll.return_value = None
    proc.wait.return_value = 0
    return proc, stdout


def _static_stream(events: list[dict[str, Any]], *, is_worker: bool = False, tools=TOOLS):
    proc = MagicMock()
    proc.pid = None
    proc.stdout = io.StringIO("".join(json.dumps(e) + "\n" for e in events))
    proc.stderr = io.StringIO("")
    proc._stderr_drainer = None
    proc.poll.return_value = 0 if not is_worker else None
    proc.wait.return_value = 0
    client = MagicMock()
    client._isolated_gemini_dir = None
    client._cancelled = False
    client._worker_proc = proc if is_worker else None
    lock = threading.Lock() if is_worker else None
    if lock is not None:
        lock.acquire()
    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon",
        timeout=5.0,
        tools=tools,
        is_worker=is_worker,
        worker_lock=lock,
        worker_lock_held=True if is_worker else None,
        messages=[{"role": "user", "content": "run"}],
    )
    return stream, proc, client, lock


def _consumed(chunks: list[Any]):
    calls = [
        call
        for chunk in chunks
        for choice in (chunk.choices or [])
        for call in (choice.delta.tool_calls or [])
    ]
    contents = [
        choice.delta.content
        for chunk in chunks
        for choice in (chunk.choices or [])
        if choice.delta and choice.delta.content
    ]
    finishes = [
        choice.finish_reason
        for chunk in chunks
        for choice in (chunk.choices or [])
        if choice.finish_reason
    ]
    return calls, contents, finishes


def test_tool_enabled_text_streams_live_before_result():
    proc, stdout = _queue_proc()
    client = MagicMock()
    client._isolated_gemini_dir = None
    client._cancelled = False
    stream = AntigravityStream(
        proc=proc, client=client, model="gemini-4-neon", timeout=5.0, tools=TOOLS
    )

    stdout.push({"event": "init", "conversation_id": "live-1"})
    stdout.push({"event": "step_update", "step_update": {"text_delta": "Hello "}})

    # Must yield immediately before any second delta or result arrives.
    first = next(stream)
    assert first.choices[0].delta.content == "Hello "
    assert first.choices[0].finish_reason is None

    stdout.push({"event": "step_update", "step_update": {"text_delta": "world"}})
    second = next(stream)
    assert second.choices[0].delta.content == "world"

    stdout.push({"event": "result", "result": {"status": "SUCCESS", "response": "Hello world"}})
    stdout.close_eof()
    rest = list(stream)
    assert any(c.choices and c.choices[0].finish_reason == "stop" for c in rest)


def test_tool_call_streams_live_before_result():
    proc, stdout = _queue_proc()
    client = MagicMock()
    client._isolated_gemini_dir = None
    client._cancelled = False
    stream = AntigravityStream(
        proc=proc, client=client, model="gemini-4-neon", timeout=5.0, tools=TOOLS
    )

    stdout.push({"event": "init", "conversation_id": "live-tc"})
    stdout.push({"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "pwd")}})

    # Completed tool call yields before result arrives.
    chunk = next(stream)
    assert chunk.choices[0].delta.tool_calls[0].id == "c1"
    assert chunk.choices[0].finish_reason is None

    stdout.push({"event": "result", "result": {"status": "SUCCESS"}})
    stdout.close_eof()
    rest = list(stream)
    assert any(c.choices and c.choices[0].finish_reason == "tool_calls" for c in rest)


def test_opt_in_buffer_tool_turns_holds_chunks_until_validation(monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_BUFFER_TOOL_TURNS", "1")
    events = [
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "pwd")}},
        {"event": "step_update", "step_update": {"text_delta": '<tool_call>{"id":"c2",'}},
        {"event": "result", "result": {"status": "SUCCESS"}},
    ]
    stream, _proc, _client, _lock = _static_stream(events)
    chunks = []
    with pytest.raises(RuntimeError, match="incomplete tool call block"):
        for ch in stream:
            chunks.append(ch)
    calls, contents, finishes = _consumed(chunks)
    assert calls == []
    assert contents == []
    assert finishes == []


def test_hallucinated_tool_result_stops_early_and_terminates_worker():
    proc, stdout = _queue_proc()
    client = MagicMock()
    client._isolated_gemini_dir = None
    client._cancelled = False
    client._worker_proc = proc
    lock = threading.Lock()
    lock.acquire()

    stream = AntigravityStream(
        proc=proc,
        client=client,
        model="gemini-4-neon",
        timeout=5.0,
        tools=TOOLS,
        is_worker=True,
        worker_lock=lock,
        worker_lock_held=True,
        messages=[{"role": "user", "content": "run"}],
    )

    stdout.push({"event": "init", "conversation_id": "halluc-1"})
    stdout.push({"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "ls")}})
    stdout.push({"event": "step_update", "step_update": {"text_delta": "\nTool Result (c1):\nfake output"}})
    # Never push a result event: if the stream tried to keep reading, readline() would time out.

    chunks = list(stream)
    calls, contents, finishes = _consumed(chunks)

    assert [c.id for c in calls] == ["c1"]
    assert contents == []
    assert finishes == ["tool_calls"]
    client._terminate_worker.assert_called()
    client._update_worker_history.assert_not_called()
    assert not lock.locked()


def test_hallucinated_tool_result_drops_followup_tool_call_in_same_delta():
    combined = (
        _tool_block("c1", "pwd")
        + "\nTool Result (c1):\n/root\n"
        + _tool_block("c2_fake", "rm -rf /tmp/fake")
    )
    events = [{"event": "step_update", "step_update": {"text_delta": combined}}]
    stream, proc, client, _lock = _static_stream(events)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1"]
    assert contents == []
    assert finishes == ["tool_calls"]
    client._terminate_process.assert_called_with(proc)


def test_hallucinated_tool_result_split_across_deltas_and_no_newline():
    events = [
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "pwd")}},
        {"event": "step_update", "step_update": {"text_delta": "Tool Res"}},
        {"event": "step_update", "step_update": {"text_delta": "ult (c1):\nfake"}},
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c2_fake", "echo nope")}},
    ]
    stream, proc, client, _lock = _static_stream(events)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1"]
    assert contents == []
    assert finishes == ["tool_calls"]
    client._terminate_process.assert_called_with(proc)


def test_hallucinated_tool_result_in_result_response_drops_followup_call():
    combined = (
        _tool_block("c1", "pwd")
        + "\nTool Result (c1):\n/root\n"
        + _tool_block("c2_fake", "echo nope")
    )
    events = [{"event": "result", "result": {"status": "SUCCESS", "response": combined}}]
    stream, _proc, _client, _lock = _static_stream(events, is_worker=True)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1"]
    assert contents == []
    assert finishes == ["tool_calls"]


def test_multiple_valid_tool_calls_before_hallucinated_tool_result_are_kept():
    events = [
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "ls") + "\n"}},
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c2", "pwd")}},
        {"event": "step_update", "step_update": {"text_delta": "\nTool Result (c1):\nfake"}},
    ]
    stream, _proc, _client, _lock = _static_stream(events)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1", "c2"]
    assert contents == []
    assert finishes == ["tool_calls"]


def test_tool_result_text_inside_tool_arguments_is_not_truncated():
    # A tool call whose own JSON arguments contain "Tool Result (c1):" must pass intact.
    events = [
        {
            "event": "step_update",
            "step_update": {"text_delta": _tool_block("c1", "printf '\nTool Result (c1):\nok'")},
        },
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c2", "pwd")}},
        {"event": "result", "result": {"status": "SUCCESS"}},
    ]
    stream, _proc, client, _lock = _static_stream(events)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1", "c2"]
    assert "Tool Result (c1):" in json.loads(calls[0].function.arguments)["command"]
    assert contents == []
    assert finishes == ["tool_calls"]


def test_tool_result_mention_in_plain_prose_without_tool_calls_stays_content():
    prose = "Hermes formats tool outputs as:\nTool Result (call_1):\nhello"
    events = [
        {"event": "step_update", "step_update": {"text_delta": prose}},
        {"event": "result", "result": {"status": "SUCCESS", "response": prose}},
    ]
    stream, _proc, _client, _lock = _static_stream(events)

    calls, contents, finishes = _consumed(list(stream))
    assert calls == []
    assert "".join(contents) == prose
    assert finishes == ["stop"]


def test_hallucinated_tool_result_with_buffered_mode_still_flushes_valid_calls(monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_BUFFER_TOOL_TURNS", "1")
    events = [
        {"event": "step_update", "step_update": {"text_delta": _tool_block("c1", "ls")}},
        {"event": "step_update", "step_update": {"text_delta": "\nTool Result (c1):\nfake"}},
    ]
    stream, _proc, client, lock = _static_stream(events, is_worker=True)

    calls, contents, finishes = _consumed(list(stream))
    assert [c.id for c in calls] == ["c1"]
    assert contents == []
    assert finishes == ["tool_calls"]
    client._terminate_worker.assert_called()
    assert lock is not None and not lock.locked()


def test_hallucinated_tool_result_after_rejected_call_still_raises():
    bad_call = (
        "<tool_call>"
        + json.dumps({
            "id": "bad",
            "type": "function",
            "function": {"name": "terminal", "arguments": '{"command": "ls'},
        })
        + "</tool_call>"
    )
    events = [
        {"event": "step_update", "step_update": {"text_delta": _tool_block("ok", "pwd") + bad_call}},
        {"event": "step_update", "step_update": {"text_delta": "\nTool Result (ok):\n/root"}},
    ]
    stream, _proc, _client, _lock = _static_stream(events)

    with pytest.raises(RuntimeError, match="not valid JSON and could not be repaired"):
        list(stream)


class LiveNativeBlockStreamingTests(unittest.TestCase):
    def setUp(self) -> None:
        lifecycle._pin_host_dependent_seams(self)

    def _proc(self, events: list[dict[str, Any]]) -> MagicMock:
        proc = MagicMock()
        proc.stdin = MagicMock()
        proc.stderr = io.StringIO("")
        proc.poll.return_value = None
        proc.wait.return_value = 0
        proc.stdout.readline.side_effect = [json.dumps(e) + "\n" for e in events] + [""]
        return proc

    def test_streaming_native_block_without_prefix_still_retries_empty(self) -> None:
        client = AntigravityClient()
        self.addCleanup(client.close)
        client._resolve_model_and_effort("gemini-3.8-flash", None)
        client._agent_args()
        proc = self._proc([
            {"event": "init", "conversation_id": "conv-a"},
            {"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "read_file"}},
        ])
        with patch("subprocess.Popen", return_value=proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash",
                messages=[{"role": "user", "content": "check"}],
                tools=TOOLS,
                stream=True,
            )
            chunks = list(stream)
        calls, contents, finishes = _consumed(chunks)
        self.assertEqual(calls, [])
        self.assertEqual(contents, [])
        self.assertEqual(finishes, ["stop"])
        self.assertIsNotNone(client._native_block_note)

    def test_streaming_native_block_after_streamed_prefix_raises_instead_of_sealing_stop(self) -> None:
        client = AntigravityClient()
        self.addCleanup(client.close)
        client._resolve_model_and_effort("gemini-3.8-flash", None)
        client._agent_args()
        proc = self._proc([
            {"event": "init", "conversation_id": "conv-a"},
            {"event": "step_update", "step_update": {"text_delta": "Checking now."}},
            {"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "read_file"}},
        ])
        with patch("subprocess.Popen", return_value=proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash",
                messages=[{"role": "user", "content": "check"}],
                tools=TOOLS,
                stream=True,
            )
            first = next(stream)
            self.assertEqual(first.choices[0].delta.content, "Checking now.")
            with self.assertRaisesRegex(NativeToolProtocolError, "native tool protocol.*read_file"):
                next(stream)

    def test_buffered_env_withholds_prefix_before_native_block_error(self) -> None:
        client = AntigravityClient()
        self.addCleanup(client.close)
        client._resolve_model_and_effort("gemini-3.8-flash", None)
        client._agent_args()
        proc = self._proc([
            {"event": "init", "conversation_id": "conv-b"},
            {"event": "step_update", "step_update": {"text_delta": "I will try again."}},
            {"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "terminal"}},
        ])
        with patch.dict(os.environ, {"ANTIGRAVITY_BUFFER_TOOL_TURNS": "1"}):
            with patch("subprocess.Popen", return_value=proc):
                stream = client.chat.completions.create(
                    model="gemini-3.8-flash",
                    messages=[{"role": "user", "content": "check"}],
                    tools=TOOLS,
                    stream=True,
                )
                chunks = list(stream)
        # First blocked worker step under buffering discards prefix and emits empty stop.
        calls, contents, finishes = _consumed(chunks)
        self.assertEqual(calls, [])
        self.assertEqual(contents, [])
        self.assertEqual(finishes, ["stop"])
