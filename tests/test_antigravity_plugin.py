import contextlib
import io
import itertools
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Add plugin parent dir to sys.path
plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

from providers import get_provider_profile
from client import (
    AntigravityClient,
    AntigravityStream,
    _format_messages_as_prompt,
    _render_message_content,
    is_authenticated,
    resolve_agy_command,
)
from process import _check_early_quota_error

# Load the plugin's package entry as a real package (not a plain module) so its
# `from .client import ...` relative imports resolve. Hermes itself discovers a
# provider plugin only via $HERMES_HOME/plugins/model-providers/, so a suite
# run against a bare source tree would otherwise never call register_provider()
# and every get_provider_profile() lookup would return None.
import importlib.util as _ilu

_pkg_spec = _ilu.spec_from_file_location(
    "antigravity_plugin_entry",
    plugin_dir / "__init__.py",
    submodule_search_locations=[str(plugin_dir)],
)
assert _pkg_spec and _pkg_spec.loader  # noqa: S101 — test bootstrap, not production
_pkg = _ilu.module_from_spec(_pkg_spec)
sys.modules["antigravity_plugin_entry"] = _pkg
_pkg_spec.loader.exec_module(_pkg)

# How far past the real clock a patched ``time.monotonic`` reports, so a
# stream deadline expires without any wall-clock wait: the no-result tests
# below expire the generator's read loop deterministically instead of
# relying on a short timeout plus the loop's sleep polling.
_CLOCK_JUMP_SECONDS = 10 ** 6


class AntigravityPluginTests(unittest.TestCase):
    def setUp(self):
        # The suite must not depend on host state. Three host facts leak in
        # otherwise: a real ~/.gemini auth token (present on a dev box, absent
        # on CI), the resolved agy binary, whose candidate scan stats paths
        # under another account's home, and on macOS the tester's real
        # ~/Library/Keychains, which setup_isolated_home() would link into the
        # throwaway home. Pin all three for every test.
        patcher_auth = patch("client.is_authenticated", return_value=True)
        patcher_token = patch("client.resolve_real_token_path", return_value=None)
        patcher_cmd = patch("client.resolve_agy_command", return_value="agy")
        patcher_keychains = patch("process._link_macos_keychains")
        patcher_auth.start()
        patcher_token.start()
        patcher_cmd.start()
        patcher_keychains.start()
        self.addCleanup(patcher_auth.stop)
        self.addCleanup(patcher_token.stop)
        self.addCleanup(patcher_cmd.stop)
        self.addCleanup(patcher_keychains.stop)
        import models
        models._catalog_cache = None
        self.addCleanup(lambda: setattr(models, "_catalog_cache", None))

    @staticmethod
    def _write_token(tmp_dir: str) -> Path:
        token = Path(tmp_dir) / "antigravity-oauth-token"
        token.write_text("token-content-123456", encoding="utf-8")
        return token
    def test_provider_registration(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertIsNotNone(profile)
        self.assertEqual(profile.name, "antigravity-subscription-directsdk")
        self.assertIn("antigravity", profile.aliases)
        self.assertIn("agy", profile.aliases)
        self.assertEqual(profile.auth_type, "external_process")
        self.assertEqual(profile.api_mode, "chat_completions")

    def test_deprecation_visible_in_provider_description_and_on_load(self):
        self.assertTrue(_pkg.antigravity_profile.description.startswith("DEPRECATED:"))
        with self.assertLogs(_pkg.__name__, level="WARNING") as captured:
            _pkg.register(object())
        self.assertIn("deprecated as of v1.0.36", captured.output[0])
        self.assertIn("hermes model", captured.output[0])

    def test_registry_profile_is_the_source_tree_under_test(self):
        # $HERMES_HOME/plugins/ can hold a second copy of this plugin: a dev box
        # with the plugin installed, or a fork branch checked out elsewhere.
        # get_provider_profile() runs provider discovery, which re-registers
        # that copy under the same name and replaces the profile registered from
        # the source tree. Field differences between the two copies then fail
        # assertions that pass on a clean checkout.
        # conftest.py points HERMES_HOME at an empty directory and re-registers
        # the source tree's profile before every test; assert the isolation
        # holds instead of trusting it. The check is on the defining file, not
        # object identity, because pytest imports the repository root as a
        # package (the plugin entry point lives there) and the suite imports it
        # again under its own name, so the same file legitimately loads twice.
        import inspect

        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertIsNotNone(profile)
        defining_file = inspect.getsourcefile(type(profile))
        if defining_file is None:
            self.fail(f"cannot resolve the defining file of {type(profile)!r}")
        self.assertEqual(
            Path(defining_file).resolve(),
            (Path(__file__).resolve().parents[1] / "__init__.py").resolve(),
        )

    def test_alias_lookup(self):
        profile = get_provider_profile("antigravity")
        self.assertIsNotNone(profile)
        self.assertEqual(profile.name, "antigravity-subscription-directsdk")

    def test_command_resolution(self):
        # Deterministic: never touch the host (env/PATH/filesystem). Force
        # candidate fallback and verify the per-OS executable name. The OS
        # name is faked only inside the process module (wraps the real os
        # module) so pathlib's global os.name check keeps working.
        from process import resolve_agy_command as real_resolve
        env_clear = {"ANTIGRAVITY_COMMAND": "", "AGY_CLI_PATH": "", "ANTIGRAVITY_CLI_PATH": ""}
        with patch.dict(os.environ, env_clear, clear=False):
            with patch("process.shutil.which", return_value=None), patch(
                "process._is_existing_file", return_value=True
            ), patch("process.os", wraps=os) as mock_os:
                mock_os.access = lambda *args, **kwargs: True
                mock_os.name = "posix"
                cmd = real_resolve()
                self.assertTrue(cmd.endswith("agy"))
                self.assertFalse(cmd.endswith("agy.exe"))
                mock_os.name = "nt"
                cmd = real_resolve()
                self.assertTrue(cmd.endswith("agy.exe"))

    def test_command_resolution_env_var_returns_exact_path(self):
        # When ANTIGRAVITY_COMMAND points at an existing executable file it
        # must be returned verbatim, short-circuiting PATH and candidate
        # scan. Deterministic: real temp file, no host dependence.
        from process import resolve_agy_command as real_resolve

        with tempfile.TemporaryDirectory() as tmp:
            agy_bin = Path(tmp) / "agy-custom-bin"
            agy_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            if os.name != "nt":
                os.chmod(agy_bin, 0o755)
            env = {
                "ANTIGRAVITY_COMMAND": str(agy_bin),
                "AGY_CLI_PATH": "",
                "ANTIGRAVITY_CLI_PATH": "",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "process.shutil.which",
                side_effect=AssertionError("env var must win before the PATH scan"),
            ):
                self.assertEqual(real_resolve(), str(agy_bin))

    def test_command_resolution_env_var_skipped_when_not_executable(self):
        # The env var only wins if it points at an executable file. A
        # non-executable file must fall through to the rest of resolution
        # (the POSIX X_OK gate; os.access is pinned inside the process
        # module so the outcome cannot vary by host/root).
        from process import resolve_agy_command as real_resolve

        with tempfile.TemporaryDirectory() as tmp:
            plain_file = Path(tmp) / "not-executable"
            plain_file.write_text("dummy", encoding="utf-8")
            env = {
                "ANTIGRAVITY_COMMAND": str(plain_file),
                "AGY_CLI_PATH": "",
                "ANTIGRAVITY_CLI_PATH": "",
            }
            with patch.dict(os.environ, env, clear=False), patch(
                "process.shutil.which", return_value="/fake/agy-from-path"
            ), patch("process.os", wraps=os) as mock_os:
                mock_os.access = lambda *args, **kwargs: False
                mock_os.name = "posix"
                self.assertEqual(real_resolve(), "/fake/agy-from-path")

    def test_auth_check(self):
        # Auth must be determined by the token directory, not by host state.
        # Exercise both ends of the gate with a real temp token file: absent
        # (empty dir, the CI shape) and present (a token file, the dev shape).
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": tmp}, clear=False):
                self.assertFalse(is_authenticated())
        with tempfile.TemporaryDirectory() as tmp:
            self._write_token(tmp)
            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": tmp}, clear=False):
                self.assertTrue(is_authenticated())

    def _windows_without_token_file(self, home):
        # Windows, no token file and no ANTIGRAVITY_CONFIG_DIR. The OS name
        # is faked only inside the process module (wraps the real os module)
        # so pathlib's global os.name check keeps working.
        env = {k: v for k, v in os.environ.items() if k != "ANTIGRAVITY_CONFIG_DIR"}

        @contextlib.contextmanager
        def fake_nt():
            with patch("process.os", wraps=os) as mock_os:
                mock_os.name = "nt"
                yield

        return (patch.dict(os.environ, env, clear=True), patch("process.Path.home", return_value=Path(home)),
                patch("process._is_existing_file", return_value=False), fake_nt())

    def test_auth_check_windows_credential_manager(self):
        # agy on Windows keeps its session in the Credential Manager, not in a
        # token file. Only the entry's presence is checked; the secret is never read.
        listed = SimpleNamespace(stdout=b"    Target: LegacyGeneric:target=gemini:antigravity\r\n", returncode=0)
        cases = [
            (listed, True),
            (SimpleNamespace(stdout=b"Target: LegacyGeneric:target=Gemini:Antigravity\r\n", returncode=0), True),
            # Bytes undefined in cp1252 around the target: no decoding happens, so nothing can raise.
            (SimpleNamespace(stdout=b"User: \x81\x8d\x90\r\n Target: gemini:antigravity\r\n", returncode=0), True),
            (SimpleNamespace(stdout=b"* NONE *\r\n", returncode=0), False),
            # A failing cmdkey can echo the requested target in its diagnostics: fail closed.
            (SimpleNamespace(stdout=b"gemini:antigravity: element not found\r\n", returncode=1), False),
            (subprocess.TimeoutExpired(["cmdkey"], 3), False),
            (FileNotFoundError(), False),
        ]
        for result, expected in cases:
            with self.subTest(result=result), tempfile.TemporaryDirectory() as home, \
                    contextlib.ExitStack() as stack:
                for ctx in self._windows_without_token_file(home):
                    stack.enter_context(ctx)
                kwargs = {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}
                with patch("process.subprocess.run", **kwargs) as run:
                    self.assertIs(is_authenticated(), expected)
                    self.assertEqual(run.call_args.args[0], ["cmdkey", "/list:gemini:antigravity"])
                    call = run.call_args.kwargs
                    # Output is captured as bytes: no text mode, no encoding to get wrong.
                    self.assertFalse(call.get("text") or call.get("encoding") or call.get("universal_newlines"))
                    self.assertLessEqual(call.get("timeout"), 3)
                    # Runs on every auth check: must not flash a console from a GUI-hosted Hermes.
                    self.assertEqual(call.get("creationflags"), 0x08000000)

    def test_auth_check_explicit_dir_wins_over_windows_credential(self):
        # ANTIGRAVITY_CONFIG_DIR is an override: an empty explicit dir stays
        # unauthenticated even when the Credential Manager has an entry.
        listed = SimpleNamespace(stdout=b"Target: LegacyGeneric:target=gemini:antigravity\r\n", returncode=0)
        with tempfile.TemporaryDirectory() as tmp:
            # The OS name is faked only inside the process module (wraps the
            # real os module) so pathlib's global os.name check keeps working.
            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": tmp}, clear=False), \
                    patch("process.os", wraps=os) as mock_os, \
                    patch("process.subprocess.run", return_value=listed) as run:
                mock_os.name = "nt"
                self.assertFalse(is_authenticated())
                run.assert_not_called()

    def test_format_messages_prompt(self):
        messages = [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "What is the weather?"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        prompt = _format_messages_as_prompt(messages, tools=tools)
        self.assertIn("Conversation transcript:", prompt)
        self.assertIn("System:\nYou are a helpful coding assistant.", prompt)
        self.assertIn("User:\nHello!", prompt)
        self.assertIn("Assistant:\nHi there!", prompt)
        self.assertIn("User:\nWhat is the weather?", prompt)
        self.assertIn("get_weather", prompt)
        self.assertIn(
            "If the LATEST USER REQUEST comments on, questions, or gives feedback about prior work rather than asking to continue it, address THAT message and do NOT silently continue the earlier task. If the user's intent is genuinely ambiguous, ask ONE short clarifying question instead of proceeding.",
            prompt,
        )

    def test_format_messages_with_tool_call_and_result(self):
        messages = [
            {"role": "user", "content": "Run calculator"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expr": "2+2"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_123", "name": "calculator", "content": "4"},
        ]
        prompt = _format_messages_as_prompt(messages)
        self.assertIn("<tool_call>", prompt)
        self.assertIn("call_123", prompt)
        self.assertIn("Tool Result (call_123):\n4", prompt)

    def test_format_messages_strips_hallucinated_tool_results_and_emphasizes_user_query(self):
        corrupted_messages = [
            {"role": "user", "content": "Initial query"},
            {
                "role": "assistant",
                "content": "Tool Result (call_1):\nfake data\nHere is fake summary",
                "tool_calls": [{"id": "call_1", "function": {"name": "read_file", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "real data"},
            {"role": "assistant", "content": "Real summary"},
            {"role": "user", "content": "Why is this not following thread?"},
        ]
        prompt = _format_messages_as_prompt(corrupted_messages)
        # Verify hallucinated tool result in assistant content was stripped
        self.assertNotIn("fake data", prompt)
        self.assertNotIn("Here is fake summary", prompt)
        # Verify real tool result is present
        self.assertIn("Tool Result (call_1):\nreal data", prompt)
        # Verify latest user request is highlighted at tail
        self.assertIn("### LATEST USER REQUEST TO ANSWER:\nUser:\nWhy is this not following thread?", prompt)
        self.assertIn("Do NOT repeat previous architectural summaries", prompt)
        self.assertIn(
            "If the LATEST USER REQUEST comments on, questions, or gives feedback about prior work rather than asking to continue it, address THAT message and do NOT silently continue the earlier task. If the user's intent is genuinely ambiguous, ask ONE short clarifying question instead of proceeding.",
            prompt,
        )

    def test_format_messages_latest_tool_results(self):
        messages = [
            {"role": "user", "content": "Do work"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "result 1"},
        ]
        prompt = _format_messages_as_prompt(messages)
        self.assertIn("### LATEST TOOL RESULTS RECEIVED.", prompt)
        self.assertIn("Tool Result (c1):\nresult 1", prompt)

    def test_strip_attachment_annotations_multimodal(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Mira mi diseno\n\n[Image attached at: /path/to/img.png]"},
                    {"type": "image_url", "image_url": {"url": "file:///root/sample.png"}},
                ],
            }
        ]
        prompt = _format_messages_as_prompt(messages)
        self.assertIn("Mira mi diseno", prompt)
        self.assertNotIn("[Image attached at:", prompt)
        self.assertIn("[Image](/root/sample.png)", prompt)

    def test_format_delta_prompt_user_vs_tool(self):
        from client import _format_delta_prompt
        # Delta ending with user
        user_delta = [{"role": "user", "content": "new user query"}]
        d_prompt = _format_delta_prompt(user_delta)
        self.assertIn("### LATEST USER REQUEST TO ANSWER:\nUser:\nnew user query", d_prompt)
        self.assertIn("Respond directly and specifically to the LATEST USER REQUEST above.", d_prompt)
        self.assertIn("do NOT silently continue the earlier task", d_prompt)
        self.assertEqual(d_prompt.count("new user query"), 1)

        # Delta ending with tool
        tool_delta = [{"role": "tool", "tool_call_id": "t1", "content": "output"}]
        d_prompt2 = _format_delta_prompt(tool_delta)
        self.assertIn("Continue the conversation from the latest tool result.", d_prompt2)

    def test_format_messages_historical_tool_pruning(self):
        messages = [{"role": "user", "content": "Start session"}]
        # Create 12 tool results, each 1000 characters
        for idx in range(12):
            call_id = f"c_{idx}"
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call_id, "function": {"name": "test_tool", "arguments": "{}"}}],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": f"output_{idx}_" + ("X" * 1000),
            })
        messages.append({"role": "user", "content": "What is the status?"})

        prompt = _format_messages_as_prompt(messages)
        # Older tools (indices 0 to 3) should be truncated
        for idx in range(4):
            self.assertIn(f"Tool Result (c_{idx}):", prompt)
            self.assertIn("[... tool output truncated:", prompt)

        # Recent tools (the last 8, indices 4 to 11) should remain intact (1000 X's)
        for idx in range(4, 12):
            self.assertIn(f"Tool Result (c_{idx}):\noutput_{idx}_" + ("X" * 1000), prompt)

    def test_format_messages_single_large_tool_capped(self):
        messages = [
            {"role": "user", "content": "Run big dump"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c_big", "function": {"name": "big", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c_big", "content": "START" + ("Y" * 25000) + "END"},
            {"role": "user", "content": "Analyze"},
        ]
        prompt = _format_messages_as_prompt(messages)
        self.assertIn("[... large tool output truncated: 25008 chars ...]", prompt)
        self.assertIn("START", prompt)
        self.assertIn("END", prompt)

    def test_format_delta_prompt_large_tool_capped(self):
        from client import _format_delta_prompt
        tool_delta = [{"role": "tool", "tool_call_id": "t_big", "content": "HEAD" + ("Z" * 25000) + "TAIL"}]
        d_prompt = _format_delta_prompt(tool_delta)
        self.assertIn("[... large tool output truncated: 25008 chars ...]", d_prompt)
        self.assertIn("HEAD", d_prompt)
        self.assertIn("TAIL", d_prompt)

    def test_mock_stream_tool_call_suppresses_trailing_hallucination(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        tool_call_obj = {"id": "call_stream_1", "type": "function", "function": {"name": "stream_tool", "arguments": json.dumps({"q": 42})}}
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "stream-tool-hallucination"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": f"<tool_call>{json.dumps(tool_call_obj)}</tool_call>"}}),
            # Model continues generating hallucinated tool output in the same turn
            json.dumps({"event": "step_update", "step_update": {"text_delta": "\nTool Result (call_stream_1):\n{\"fake\": true}\nI am already done!"}}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": f"<tool_call>{json.dumps(tool_call_obj)}</tool_call>\nTool Result (call_stream_1):\n{{\"fake\": true}}\nI am already done!",
                    "usage": {"input_tokens": 80, "output_tokens": 50, "total_tokens": 130},
                },
            }),
        ]

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0

        tools = [{"type": "function", "function": {"name": "stream_tool"}}]

        with patch("subprocess.Popen", return_value=mock_proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "call stream_tool"}],
                tools=tools,
                stream=True,
            )

            chunks = list(stream)
            # Verify tool chunk is yielded
            tool_chunks = [c for c in chunks if c.choices and c.choices[0].delta.tool_calls]
            self.assertEqual(len(tool_chunks), 1)
            self.assertEqual(tool_chunks[0].choices[0].delta.tool_calls[0].id, "call_stream_1")

            # Verify finish reason is tool_calls
            finish_chunks = [c for c in chunks if c.choices and c.choices[0].finish_reason]
            self.assertEqual(finish_chunks[0].choices[0].finish_reason, "tool_calls")

            # Verify hallucinated content after tool_call was NOT yielded in any chunk
            content_chunks = [c for c in chunks if c.choices and c.choices[0].delta.content]
            self.assertEqual(len(content_chunks), 0)

    def test_create_client_and_mock_turn(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "test-conv-1"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "Hello from mock"}}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "Hello from mock\n",
                    "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110, "cache_read_tokens": 0},
                },
            }),
        ]

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0

        with patch("subprocess.Popen", return_value=mock_proc):
            res = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "Hello"}],
                stream=False,
            )

            self.assertEqual(res.id, "test-conv-1")
            self.assertEqual(res.choices[0].message.content, "Hello from mock")
            self.assertEqual(res.choices[0].finish_reason, "stop")
            self.assertEqual(res.usage.prompt_tokens, 100)
            self.assertEqual(res.usage.completion_tokens, 10)
            self.assertEqual(res.usage.total_tokens, 110)

    def test_mock_tool_call_turn(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        tool_call_obj = {"id": "call_99", "type": "function", "function": {"name": "test_tool", "arguments": json.dumps({"arg": 1})}}
        tool_call_body = f"<tool_call>{json.dumps(tool_call_obj)}</tool_call>"
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "test-tool-conv"}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": tool_call_body,
                    "usage": {"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
                },
            }),
        ]

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0

        with patch("subprocess.Popen", return_value=mock_proc):
            res = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "call test_tool"}],
                stream=False,
            )

            self.assertEqual(res.choices[0].finish_reason, "tool_calls")
            self.assertIsNone(res.choices[0].message.content)
            self.assertEqual(len(res.choices[0].message.tool_calls), 1)
            tc = res.choices[0].message.tool_calls[0]
            self.assertEqual(tc.id, "call_99")
            self.assertEqual(tc.function.name, "test_tool")
            self.assertEqual(json.loads(tc.function.arguments), {"arg": 1})

    def test_mock_stream_turn(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "stream-conv-1"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "Hello "}}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "stream!"}}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "Hello stream!\n",
                    "usage": {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
                },
            }),
        ]

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0

        with patch("subprocess.Popen", return_value=mock_proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
            )

            chunks = list(stream)
            # Should have: delta("Hello "), delta("stream!"), finish("stop"), usage
            self.assertGreaterEqual(len(chunks), 4)

            # First data chunk
            self.assertEqual(chunks[0].choices[0].delta.content, "Hello ")
            self.assertIsNone(chunks[0].choices[0].finish_reason)

            # Second data chunk
            self.assertEqual(chunks[1].choices[0].delta.content, "stream!")
            self.assertIsNone(chunks[1].choices[0].finish_reason)

            # Finish chunk
            self.assertEqual(chunks[2].choices[0].finish_reason, "stop")

            # Usage chunk
            self.assertEqual(chunks[3].choices, [])
            self.assertEqual(chunks[3].usage.total_tokens, 55)

    def test_mock_stream_tool_call(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        tool_call_obj = {"id": "call_stream_1", "type": "function", "function": {"name": "stream_tool", "arguments": json.dumps({"q": 42})}}
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "stream-tool-conv"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": f"<tool_call>{json.dumps(tool_call_obj)}</tool_call>"}}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": f"<tool_call>{json.dumps(tool_call_obj)}</tool_call>",
                    "usage": {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
                },
            }),
        ]

        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.poll.return_value = 0
        mock_proc.wait.return_value = 0

        tools = [{"type": "function", "function": {"name": "stream_tool"}}]

        with patch("subprocess.Popen", return_value=mock_proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "call stream_tool"}],
                tools=tools,
                stream=True,
            )

            chunks = list(stream)
            tool_chunks = [c for c in chunks if c.choices and c.choices[0].delta.tool_calls]
            self.assertEqual(len(tool_chunks), 1)
            tc_delta = tool_chunks[0].choices[0].delta.tool_calls[0]
            self.assertEqual(tc_delta.id, "call_stream_1")
            self.assertEqual(tc_delta.function.name, "stream_tool")
            self.assertEqual(json.loads(tc_delta.function.arguments), {"q": 42})

            # Check finish reason
            finish_chunks = [c for c in chunks if c.choices and c.choices[0].finish_reason]
            self.assertEqual(finish_chunks[0].choices[0].finish_reason, "tool_calls")

    def test_base_model_and_effort_resolution(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        # Base model + explicit effort
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash", "low"), ("gemini-3.8-flash-low", "low"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash", "medium"), ("gemini-3.8-flash-medium", "medium"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash", "high"), ("gemini-3.8-flash-high", "high"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash", "max"), ("gemini-3.8-flash-high", "high"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash", "none"), ("gemini-3.8-flash-low", "low"))

        # gemini-3.1-pro has only low and high
        self.assertEqual(client._resolve_model_and_effort("gemini-3.1-pro", "low"), ("gemini-3.1-pro-low", "low"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.1-pro", "medium"), ("gemini-3.1-pro-high", "high"))
        self.assertEqual(client._resolve_model_and_effort("gemini-3.1-pro", "high"), ("gemini-3.1-pro-high", "high"))

        # Suffix override: model had -high but effort was set to low
        self.assertEqual(client._resolve_model_and_effort("gemini-3.8-flash-high", "low"), ("gemini-3.8-flash-low", "low"))

        # Claude Sonnet 4.6 and Opus 4.6 are selected by bare name, without --effort.
        self.assertEqual(client._resolve_model_and_effort("claude-sonnet-4-6", "low"), ("claude-sonnet-4-6", None))
        self.assertEqual(client._resolve_model_and_effort("claude-sonnet-4-6", "medium"), ("claude-sonnet-4-6", None))
        self.assertEqual(client._resolve_model_and_effort("claude-opus-4-6-thinking", "high"), ("claude-opus-4-6-thinking", None))

        # Phantom/legacy 5-5 requests alias safely to 4-6 without --effort.
        # Pin an empty catalogue: this assertion is about the built-in alias
        # map, but an unpinned cache would load the host's live `agy models`
        # (where a 5-5 entry makes the family matcher win over the alias).
        with patch("models._catalog_cache", None), \
                patch("models.load_catalog", return_value={}):
            self.assertEqual(client._resolve_model_and_effort("claude-sonnet-5-5", "low"), ("claude-sonnet-4-6", None))
            self.assertEqual(client._resolve_model_and_effort("claude-opus-5-5", "high"), ("claude-opus-4-6-thinking", None))

        # Aliases dynamically resolve against available catalog (5.5 with effort vs 4.6 without effort)
        catalog_5_5 = {
            "gemini-3.8-flash": ("low", "medium", "high"),
            "claude-sonnet-5-5": ("low", "medium", "high"),
            "claude-opus-5-5": ("low", "medium", "high"),
        }
        with patch("models._catalog_cache", (time.monotonic() + 60, catalog_5_5)):
            self.assertEqual(client._resolve_model_and_effort("sonnet", "high"), ("claude-sonnet-5-5-high", "high"))
            self.assertEqual(client._resolve_model_and_effort("opus", "medium"), ("claude-opus-5-5-medium", "medium"))

        catalog_4_6 = {
            "gemini-3.8-flash": ("low", "medium", "high"),
            "claude-sonnet-4-6": (),
            "claude-opus-4-6-thinking": (),
        }
        with patch("models._catalog_cache", (time.monotonic() + 60, catalog_4_6)):
            self.assertEqual(client._resolve_model_and_effort("sonnet", "high"), ("claude-sonnet-4-6", None))
            self.assertEqual(client._resolve_model_and_effort("opus", "medium"), ("claude-opus-4-6-thinking", None))

        # gpt-oss-120b only exists at medium: every request maps to it.
        for requested in ("low", "medium", "high", "max"):
            self.assertEqual(client._resolve_model_and_effort("gpt-oss-120b", requested), ("gpt-oss-120b-medium", "medium"))
        self.assertEqual(client._resolve_model_and_effort("gpt-oss-120b-medium", "low"), ("gpt-oss-120b-medium", "medium"))

        # A model that neither agy nor the built-in table lists is selected by
        # bare name, without --effort (agy rejects it for those). Issue #15.
        with patch("models._catalog_cache", None), patch("models.load_catalog", return_value={}):
            self.assertEqual(client._resolve_model_and_effort("claude-sonnet-4-6", "high"), ("claude-sonnet-4-6", None))
            self.assertEqual(client._resolve_model_and_effort("claude-opus-4-6-thinking", "medium"), ("claude-opus-4-6-thinking", None))

    def test_profile_supported_reasoning_efforts(self):
        import models

        profile = get_provider_profile("antigravity-subscription-directsdk")
        prov_models = sys.modules.get(f"{type(profile).__module__}.models", models)
        self.assertEqual(profile.supported_reasoning_efforts("gemini-3.8-flash"), ("low", "medium", "high"))
        self.assertEqual(profile.supported_reasoning_efforts("gemini-3.1-pro"), ("low", "high"))
        self.assertEqual(
            profile.supported_reasoning_efforts("gemini-4-hydrogen"),
            ("low", "medium", "high", "xhigh"),
        )
        self.assertEqual(profile.supported_reasoning_efforts("claude-sonnet-4-6"), ())
        self.assertEqual(profile.supported_reasoning_efforts("claude-opus-4-6-thinking"), ())
        self.assertEqual(profile.supported_reasoning_efforts("claude-sonnet-5-5"), ())
        self.assertEqual(profile.supported_reasoning_efforts("gpt-oss-120b-medium"), ("medium",))
        # Aliases resolve to the model they stand for in the catalog.
        self.assertEqual(profile.supported_reasoning_efforts("pro"), ("low", "high"))
        catalog_5_5 = {
            "claude-sonnet-5-5": ("low", "medium", "high"),
            "claude-opus-5-5": ("low", "medium", "high"),
        }
        with patch.object(prov_models, "_catalog_cache", (time.monotonic() + 60, catalog_5_5)), \
             patch("models._catalog_cache", (time.monotonic() + 60, catalog_5_5)):
            self.assertEqual(profile.supported_reasoning_efforts("sonnet"), ("low", "medium", "high"))
            self.assertEqual(profile.supported_reasoning_efforts("opus"), ("low", "medium", "high"))
        catalog_4_6 = {
            "claude-sonnet-4-6": (),
            "claude-opus-4-6-thinking": (),
        }
        with patch.object(prov_models, "_catalog_cache", (time.monotonic() + 60, catalog_4_6)), \
             patch("models._catalog_cache", (time.monotonic() + 60, catalog_4_6)):
            self.assertEqual(profile.supported_reasoning_efforts("sonnet"), ())
            self.assertEqual(profile.supported_reasoning_efforts("opus"), ())
        # Unknown bare-name models take no --effort; offering levels would
        # break every turn. Issue #15.
        with patch.object(prov_models, "_catalog_cache", None), \
             patch("models._catalog_cache", None):
            self.assertEqual(profile.supported_reasoning_efforts("claude-sonnet-4-6"), ())
            self.assertEqual(profile.supported_reasoning_efforts("claude-opus-4-6-thinking"), ())

    AGY_MODELS_OUTPUT = (
        "Fetching available models...\n"
        "gemini-3.8-flash-high\tGemini 3.8 Flash (High)\n"
        "gemini-3.8-flash-medium\tGemini 3.8 Flash (Medium)\n"
        "gemini-3.8-flash-low\tGemini 3.8 Flash (Low)\n"
        "gemini-3.1-pro-high\tGemini 3.1 Pro (High)\n"
        "gemini-3.1-pro-low\tGemini 3.1 Pro (Low)\n"
        "claude-opus-5-5-low\tClaude Opus 5.5 (Low)\n"
        "claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)\n"
        "claude-opus-5-5-high\tClaude Opus 5.5 (High)\n"
        "gpt-oss-120b-medium\tGPT-OSS 120B (Medium)\n"
        "claude-legacy\tClaude Legacy\n"
    )

    def test_parse_catalog_groups_efforts_per_model(self):
        import models

        catalog = models.parse_catalog(self.AGY_MODELS_OUTPUT)
        self.assertEqual(
            catalog,
            {
                "gemini-3.8-flash": ("low", "medium", "high"),
                "gemini-3.1-pro": ("low", "high"),
                "claude-opus-5-5": ("low", "medium", "high"),
                "gpt-oss-120b": ("medium",),
                "claude-legacy": (),
            },
        )
        self.assertEqual(list(catalog)[0], "gemini-3.8-flash")

    def test_parse_catalog_accepts_custom_and_arbitrary_models(self):
        import models

        raw_output = (
            "⠋ Fetching available models...\n"
            "error: ignored warning\n"
            "deepseek-r1-high\tDeepSeek R1 (High)\n"
            "deepseek-r1-low\tDeepSeek R1 (Low)\n"
            "qwen-2.5-coder-32b\tQwen 2.5 Coder 32B\n"
            "custom-finetune-medium\tCustom Fine-tune (Medium)\n"
        )
        catalog = models.parse_catalog(raw_output)
        self.assertEqual(
            catalog,
            {
                "deepseek-r1": ("low", "high"),
                "qwen-2.5-coder-32b": (),
                "custom-finetune": ("medium",),
            },
        )

    def test_parse_catalog_keeps_xhigh_as_its_own_effort(self):
        # agy 1.5.16 `agy models`, verbatim. Issue #47 took -xhigh for a
        # duplicate of -high; agy accepts `--effort xhigh` for it.
        import models

        raw_output = (
            "⠋ Fetching available models...\n"
            "gemini-4-hydrogen-high\tGemini 4 Hydrogen (High)\n"
            "gemini-4-hydrogen-xhigh\tGemini 4 Hydrogen (XHigh)\n"
            "gemini-4-hydrogen-medium\tGemini 4 Hydrogen (Medium)\n"
            "gemini-4-hydrogen-low\tGemini 4 Hydrogen (Low)\n"
        )
        catalog = models.parse_catalog(raw_output)
        self.assertEqual(catalog, {"gemini-4-hydrogen": ("low", "medium", "high", "xhigh")})
        # It groups into the base model rather than surfacing as a bare-name model.
        self.assertNotIn("gemini-4-hydrogen-xhigh", catalog)

    def test_split_effort_suffix(self):
        import models

        self.assertEqual(
            models.split_effort_suffix("gemini-4-hydrogen-xhigh"),
            ("gemini-4-hydrogen", "xhigh"),
        )
        # `-high` is not a prefix match away from `-xhigh`.
        self.assertEqual(
            models.split_effort_suffix("gemini-4-hydrogen-high"),
            ("gemini-4-hydrogen", "high"),
        )
        self.assertEqual(
            models.split_effort_suffix("gemini-4-hydrogen"),
            ("gemini-4-hydrogen", None),
        )

    def test_resolve_model_and_effort_passes_xhigh_through(self):
        import time as _time

        import models

        models._catalog_cache = (
            _time.monotonic() + 60.0,
            {"gemini-4-hydrogen": ("low", "medium", "high", "xhigh")},
            _time.monotonic(),
        )
        self.addCleanup(setattr, models, "_catalog_cache", None)
        # By model id, by an explicit effort, and by the ladder names above it.
        self.assertEqual(
            models.resolve_model_and_effort("gemini-4-hydrogen-xhigh"),
            ("gemini-4-hydrogen-xhigh", "xhigh"),
        )
        self.assertEqual(
            models.resolve_model_and_effort("gemini-4-hydrogen", "xhigh"),
            ("gemini-4-hydrogen-xhigh", "xhigh"),
        )
        self.assertEqual(
            models.resolve_model_and_effort("gemini-4-hydrogen", "max"),
            ("gemini-4-hydrogen-xhigh", "xhigh"),
        )

    def test_xhigh_on_a_model_without_it_falls_back_to_high(self):
        import time as _time

        import models

        models._catalog_cache = (
            _time.monotonic() + 60.0,
            {"gemini-3.8-flash": ("low", "medium", "high")},
            _time.monotonic(),
        )
        self.addCleanup(setattr, models, "_catalog_cache", None)
        self.assertEqual(
            models.resolve_model_and_effort("gemini-3.8-flash", "xhigh"),
            ("gemini-3.8-flash-high", "high"),
        )

    def test_dynamic_alias_precedence_with_claude_5_5(self):
        import models

        catalog = {
            "gemini-3.8-flash": ("low", "medium", "high"),
            "claude-sonnet-5-5": ("low", "medium", "high"),
            "claude-sonnet-4-6": (),
            "claude-opus-5-5": ("low", "high"),
        }
        # When catalog has 5-5, alias 'sonnet' dynamically maps to newest (5-5)
        self.assertEqual(models.resolve_model_alias("sonnet", catalog), "claude-sonnet-5-5")
        self.assertEqual(models.resolve_model_alias("claude-sonnet", catalog), "claude-sonnet-5-5")
        self.assertEqual(models.resolve_model_alias("claude-sonnet-5-5", catalog), "claude-sonnet-5-5")
        self.assertEqual(models.resolve_model_alias("opus", catalog), "claude-opus-5-5")

    def test_profile_fallback_models_is_empty_for_account_scoping(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertEqual(profile.fallback_models, ())

    def test_profile_opts_into_host_streaming_when_supported(self):
        # Hermes keeps external-process providers non-streaming unless the
        # profile sets supports_streaming=True; hosts without the field must
        # still construct the profile.
        from dataclasses import fields
        from providers.base import ProviderProfile

        profile = get_provider_profile("antigravity-subscription-directsdk")
        if "supports_streaming" in {f.name for f in fields(ProviderProfile)}:
            self.assertIs(profile.supports_streaming, True)
        else:
            self.assertNotIn("supports_streaming", vars(profile))

    def test_fetch_models_lists_every_family_once(self):
        import models

        profile = get_provider_profile("antigravity-subscription-directsdk")
        listed = SimpleNamespace(stdout=self.AGY_MODELS_OUTPUT)
        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", return_value=listed):
            result = profile.fetch_models()
        self.assertEqual(
            result,
            ["gemini-3.8-flash", "gemini-3.1-pro", "claude-opus-5-5", "gpt-oss-120b", "claude-legacy"],
        )

    def test_fetch_models_falls_back_when_agy_fails(self):
        import models

        profile = get_provider_profile("antigravity-subscription-directsdk")
        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")):
            self.assertEqual(profile.fetch_models(), list(models._FALLBACK_MODELS))

    def test_failed_probe_never_overwrites_a_verified_catalog(self):
        """A fallback answer must stay non-authoritative in Hermes' catalog cache.

        The picker reads ``provider_models_cache.json`` and re-probes only on
        ``/model --refresh``, so one transient ``agy`` failure used to replace the
        account's real catalog with the built-in families for hours.
        """
        import models

        try:
            from hermes_cli.models import _cache_entry, _live_result_entry
        except ImportError as exc:
            self.skipTest(f"Hermes core without the fallback cache contract: {exc}")
        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertIsNotNone(profile)
        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")):
            rows = profile.fetch_models()
        assert isinstance(rows, list)  # narrows for type checkers; also the contract

        verified = _cache_entry("fp", ["gemini-4-neon", "gemini-4-argon"])
        self.assertIsNone(_live_result_entry("fp", rows, verified))
        stored = _live_result_entry("fp", rows, None)
        assert stored is not None
        self.assertTrue(stored["fallback"])
        self.assertEqual(stored["models"], list(models._FALLBACK_MODELS))

    def test_fallback_marker_is_found_in_either_core_module(self):
        """Cores before 2026-10-02 define the marker in `hermes_cli.models`."""
        import models

        marker = models._fallback_marker()
        if marker is None:
            self.skipTest("Hermes core without CuratedFallbackModels")

        # An older core: no `models_catalog_static` module, the class in `models`.
        with patch.dict(sys.modules, {"hermes_cli.models_catalog_static": None}):
            self.assertIs(models._fallback_marker(), marker)

        # A core without the marker keeps the old behaviour: a plain list.
        without_marker = SimpleNamespace(CuratedFallbackModels=None)
        with patch.dict(sys.modules, {"hermes_cli.models_catalog_static": None, "hermes_cli.models": without_marker}), \
                patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")):
            self.assertIsNone(models._fallback_marker())
            self.assertIs(type(models.fallback_rows()), list)
        self.assertIsNot(type(models.fallback_rows()), list)

    def test_live_catalog_overrides_builtin_efforts(self):
        import models

        live = {"gemini-3.1-pro": ("low", "medium", "high")}
        with patch("models._catalog_cache", (time.monotonic() + 60, live)):
            self.assertEqual(
                models.resolve_model_and_effort("gemini-3.1-pro", "medium"),
                ("gemini-3.1-pro-medium", "medium"),
            )

    def test_unknown_model_is_looked_up_once_in_the_catalog(self):
        import models

        live = {"claude-next-9": ("low", "high")}
        with patch("models._catalog_cache", None), \
                patch("models.load_catalog", return_value=live) as load:
            self.assertEqual(models.model_efforts("claude-next-9"), ("low", "high"))
            # load_catalog is mocked, so it leaves the cache empty: refresh=False
            # finds neither a cache nor a built-in entry.
            self.assertEqual(models.model_efforts("claude-next-9", refresh=False), None)
            load.assert_called_once()

    def test_failed_catalog_lookup_is_not_retried_immediately(self):
        import models

        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")) as run:
            self.assertIsNone(models.model_efforts("mystery-model"))
            self.assertIsNone(models.model_efforts("another-mystery"))
        self.assertEqual(run.call_count, 1)

    def test_failed_probe_warns_once_per_failure_window(self):
        """Issue #55: a degraded catalog was silent at the default log level."""
        import models

        live = SimpleNamespace(stdout="gemini-3.8-flash-low\n", returncode=0)
        with patch("models._catalog_cache", None), \
                patch("models._catalog_warned_at", float("-inf")), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")):
            with self.assertLogs("models", level="WARNING") as logs:
                self.assertEqual(models.load_catalog(), {})
                self.assertEqual(models.load_catalog(), {})
        warnings = [r for r in logs.records if r.levelno >= logging.WARNING]
        self.assertEqual(len(warnings), 1)
        self.assertIn("serving built-in fallback", warnings[0].getMessage())
        self.assertIn("retrying in 60s", warnings[0].getMessage())

        # A probe that runs but prints no model id is the same degraded state.
        blank = SimpleNamespace(stdout="", returncode=1)
        with patch("models._catalog_cache", None), \
                patch("models._catalog_warned_at", float("-inf")), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", return_value=blank):
            with self.assertLogs("models", level="WARNING") as logs:
                self.assertEqual(models.load_catalog(), {})
        self.assertIn("no model ids in output", logs.records[0].getMessage())

        # A successful probe stays silent.
        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", return_value=live):
            with self.assertNoLogs("models", level="WARNING"):
                self.assertEqual(
                    models.load_catalog(), {"gemini-3.8-flash": ("low",)}
                )

    def test_failed_reprobe_keeps_the_last_good_catalog(self):
        import models

        live = {"gemini-4-neon": ("low", "high")}
        stale = (
            time.monotonic() + models._CATALOG_TTL_SECONDS,
            live,
            time.monotonic() - 300,
        )
        with patch("models._catalog_cache", stale), \
                patch("models._catalog_warned_at", float("-inf")), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=FileNotFoundError("agy")):
            self.assertEqual(models.load_catalog(), {})
            self.assertEqual(models._cached_catalog(), live)
            # Effort resolution answers from the account's catalog, not the heuristics.
            self.assertEqual(
                models.resolve_model_and_effort("gemini-4-neon", "medium"),
                ("gemini-4-neon-high", "high"),
            )

    def test_unknown_model_reprobes_a_warm_catalog(self):
        """Issue #56: a family added after the snapshot must not resolve by guesswork."""
        import models

        listed = SimpleNamespace(
            stdout="gemini-4-neon-low\ngemini-4-neon-high\n", returncode=0
        )
        warm = (
            time.monotonic() + models._CATALOG_TTL_SECONDS,
            {"gemini-3.8-flash": ("low", "medium", "high")},
            time.monotonic() - 120,
        )
        with patch("models._catalog_cache", warm), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", return_value=listed) as run:
            self.assertEqual(
                models.resolve_model_and_effort("gemini-4-neon", "low"),
                ("gemini-4-neon-low", "low"),
            )
            # The snapshot is fresh now: a second lookup spawns nothing.
            self.assertEqual(
                models.resolve_model_and_effort("gemini-4-neon", "high"),
                ("gemini-4-neon-high", "high"),
            )
        self.assertEqual(run.call_count, 1)

    def test_unknown_model_in_a_fresh_snapshot_costs_no_spawn(self):
        import models

        warm = (
            time.monotonic() + models._CATALOG_TTL_SECONDS,
            {"gemini-3.8-flash": ("low", "medium", "high")},
            time.monotonic(),
        )
        with patch("models._catalog_cache", warm), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run") as run:
            self.assertEqual(
                models.resolve_model_and_effort("gemini-9-titan"),
                ("gemini-9-titan", None),
            )
        run.assert_not_called()

    def test_concurrent_lookups_spawn_agy_once(self):
        import threading
        import models

        def slow_run(*args, **kwargs):
            time.sleep(0.2)
            return SimpleNamespace(stdout="mystery-model-low\nmystery-model-high\n")

        results = []
        with patch("models._catalog_cache", None), \
                patch("process.resolve_agy_command", return_value="agy"), \
                patch("models.subprocess.run", side_effect=slow_run) as run:
            threads = [
                threading.Thread(target=lambda: results.append(models.model_efforts("mystery-model")))
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(run.call_count, 1)
        self.assertEqual(results, [("low", "high")] * 4)

    def test_aliases_point_at_known_models(self):
        import models

        for alias, target in models._MODEL_ALIASES.items():
            self.assertIn(target, models._KNOWN_EFFORTS, alias)

    def test_fetch_models_clean_base_names(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        # Exercise the real catalog parser without consulting the host account.
        with patch("models.subprocess.run", return_value=SimpleNamespace(stdout=(
            "gemini-3.8-flash-high\ngemini-3.8-flash-medium\ngemini-3.1-pro-high\n"
        ))):
            models = profile.fetch_models()
        self.assertIsNotNone(models)
        # Verify deduplicated clean base names
        self.assertIn("gemini-3.8-flash", models)
        self.assertIn("gemini-3.1-pro", models)
        self.assertNotIn("gemini-3.8-flash-high", models)
        self.assertNotIn("gemini-3.8-flash-medium", models)

    def test_profile_get_model_context_length(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        # Gemini routes split oversized full sends (one message is cut at
        # ~75.8k tokens, issue #49) and declare 460k, below agy's ~512k
        # conversation checkpoint.
        self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 460_000)
        self.assertEqual(profile.get_model_context_length("gemini-4-argon-high"), 460_000)
        self.assertEqual(profile.get_model_context_length("gemini-4-hydrogen"), 460_000)
        # Splitting disabled: a full send is one message again -> 75k ceiling.
        with patch.dict(os.environ, {"HERMES_ANTIGRAVITY_SEGMENT_WEIGHT": "0"}):
            self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 75_000)
            self.assertEqual(profile.get_model_context_length("claude-sonnet-4-6"), 239_000)
        # Claude routes keep the full default (no observed single-turn cap).
        self.assertEqual(profile.get_model_context_length("claude-sonnet-4-6"), 239_000)
        self.assertEqual(profile.get_model_context_length("claude-sonnet-5-5-high"), 239_000)

        # Test env overrides (global, wins over the per-model table)
        with patch.dict(os.environ, {"ANTIGRAVITY_CONTEXT_LENGTH": "250000"}):
            self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 250_000)

        with patch.dict(os.environ, {"HERMES_ANTIGRAVITY_CONTEXT_LENGTH": "120000"}):
            self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 120_000)

        # HERMES_ takes precedence over ANTIGRAVITY_
        with patch.dict(os.environ, {
            "HERMES_ANTIGRAVITY_CONTEXT_LENGTH": "110000",
            "ANTIGRAVITY_CONTEXT_LENGTH": "90000",
        }):
            self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 110_000)

    def test_profile_context_length_per_model_override(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        # Per-model JSON override: exact name beats family prefix.
        with patch.dict(os.environ, {
            "ANTIGRAVITY_CONTEXT_LENGTHS": json.dumps({
                "gemini-4-argon": 90000,
                "gemini-4-argon-high": 64000,
                "claude-sonnet-5-5": 200000,
            }),
        }):
            self.assertEqual(profile.get_model_context_length("gemini-4-argon-high"), 64_000)
            self.assertEqual(profile.get_model_context_length("gemini-4-argon-medium"), 90_000)
            self.assertEqual(profile.get_model_context_length("claude-sonnet-5-5-low"), 200_000)
            # Unrelated families keep their defaults.
            self.assertEqual(profile.get_model_context_length("gemini-3.8-flash"), 460_000)

        # HERMES_ JSON wins over ANTIGRAVITY_ JSON; malformed JSON is ignored.
        with patch.dict(os.environ, {
            "HERMES_ANTIGRAVITY_CONTEXT_LENGTHS": json.dumps({"gemini-4-argon": 80000}),
            "ANTIGRAVITY_CONTEXT_LENGTHS": json.dumps({"gemini-4-argon": 90000}),
        }):
            self.assertEqual(profile.get_model_context_length("gemini-4-argon"), 80_000)
        with patch.dict(os.environ, {"ANTIGRAVITY_CONTEXT_LENGTHS": "{not json"}):
            self.assertEqual(profile.get_model_context_length("gemini-4-argon"), 460_000)
        # Non-positive and non-int values are dropped.
        with patch.dict(os.environ, {
            "ANTIGRAVITY_CONTEXT_LENGTHS": json.dumps({"gemini-4-argon": -5, "claude-sonnet-4-6": "abc"}),
        }):
            self.assertEqual(profile.get_model_context_length("gemini-4-argon"), 460_000)
            self.assertEqual(profile.get_model_context_length("claude-sonnet-4-6"), 239_000)

    def test_profile_classify_api_error(self):
        profile = get_provider_profile("antigravity-subscription-directsdk")
        hook = profile.classify_api_error
        self.assertIsNotNone(hook)
        self.assertTrue(callable(hook))

        # Test subscriber fell behind / stalled
        verdict = hook(RuntimeError("subscriber fell behind updates, stalled for 5s"))
        self.assertEqual(verdict, {"reason": "context_overflow", "retryable": True, "should_compress": True})

        # Test empty result SUCCESS
        verdict2 = hook(RuntimeError("Antigravity execution failed: empty result (status='SUCCESS')"))
        self.assertEqual(verdict2, {"reason": "context_overflow", "retryable": True, "should_compress": True})

        # Test Go stream cancellation / context canceled is NOT context_overflow
        verdict3 = hook(RuntimeError("stream input cancelled: context canceled"))
        self.assertIsNone(verdict3)

        # Test max trajectory tokens
        verdict_traj = hook(RuntimeError("max_trajectory_tokens exceeded"))
        self.assertEqual(verdict_traj, {"reason": "context_overflow", "retryable": True, "should_compress": True})

        # Test AI credits balance exhaustion (billing)
        verdict_billing = hook(RuntimeError("Antigravity execution failed: Your AI credits balance is too low to continue."))
        self.assertEqual(
            verdict_billing,
            {"reason": "billing", "retryable": False, "should_fallback": True, "should_compress": False},
        )

        # Test daily or billing cap (billing)
        verdict_cap = hook(RuntimeError("Antigravity model error: daily or billing cap reached"))
        self.assertEqual(
            verdict_cap,
            {"reason": "billing", "retryable": False, "should_fallback": True, "should_compress": False},
        )

        # Bare google RESOURCE_EXHAUSTED 429 (no window, meter full) is a
        # transient rate limit, not a billing wall.
        verdict_429 = hook(RuntimeError(
            "Antigravity model error: RESOURCE_EXHAUSTED (code 429): "
            "Resource has been exhausted (e.g. check quota)."
        ))
        self.assertEqual(
            verdict_429,
            {"reason": "rate_limit", "retryable": True, "should_rotate_credential": True,
             "should_fallback": True, "should_compress": False},
        )
        # A 429 that does name a quota window or credit wall stays unclaimed
        # (credits/billing text is already handled above; a named window is
        # left to the core rules).
        self.assertIsNone(hook(RuntimeError(
            "RESOURCE_EXHAUSTED (code 429): quota exceeded for quota metric 'Generate Content'"
        )))

        # Test account verification required (auth_permanent)
        verdict_verify = hook(RuntimeError("Verify your account to continue: https://g.co/verify"))
        self.assertEqual(
            verdict_verify,
            {"reason": "auth_permanent", "retryable": False, "should_fallback": False, "should_compress": False},
        )

        # Test terms of service appeal required (auth_permanent)
        verdict_tos = hook(RuntimeError("Appeal a terms of service block at https://support.google.com/appeal"))
        self.assertEqual(
            verdict_tos,
            {"reason": "auth_permanent", "retryable": False, "should_fallback": False, "should_compress": False},
        )

        # Test unrelated error returns None
        verdict4 = hook(RuntimeError("Invalid API key or unauthorized"))
        self.assertIsNone(verdict4)

        # Test unsupported_response_formats on profile
        self.assertEqual(profile.unsupported_response_formats, ("json_schema",))

    def test_hermes_error_classifier_integration(self):
        try:
            from agent.error_classifier import classify_api_error, FailoverReason
        except ImportError:
            self.skipTest("Hermes agent not installed in test environment")

        err = RuntimeError("Antigravity model error: subscriber fell behind updates, stalled for 5s")
        classified = classify_api_error(err, provider="antigravity-subscription-directsdk")
        self.assertEqual(classified.reason, FailoverReason.context_overflow)
        self.assertTrue(classified.retryable)
        self.assertTrue(classified.should_compress)

        # Test billing classification via Hermes error classifier
        err_billing = RuntimeError("Antigravity execution failed: Your AI credits balance is too low to continue.")
        classified_billing = classify_api_error(err_billing, provider="antigravity-subscription-directsdk")
        self.assertEqual(classified_billing.reason, FailoverReason.billing)
        self.assertFalse(classified_billing.retryable)
        self.assertTrue(classified_billing.should_fallback)

        # Test auth_permanent classification via Hermes error classifier
        err_auth = RuntimeError("Verify your account to continue at https://g.co/verify")
        classified_auth = classify_api_error(err_auth, provider="antigravity-subscription-directsdk")
        self.assertEqual(classified_auth.reason, FailoverReason.auth_permanent)
        self.assertFalse(classified_auth.retryable)
        self.assertFalse(classified_auth.should_fallback)

        # Test bare google RESOURCE_EXHAUSTED 429 → retryable rate limit (not billing)
        err_429 = RuntimeError(
            "Antigravity model error: RESOURCE_EXHAUSTED (code 429): "
            "Resource has been exhausted (e.g. check quota)."
        )
        classified_429 = classify_api_error(err_429, provider="antigravity-subscription-directsdk", model="gemini-4-neon")
        self.assertEqual(classified_429.reason, FailoverReason.rate_limit)
        self.assertTrue(classified_429.retryable)

        # Test headless unprompted tool denial and context cancellation does NOT classify as context_overflow
        err_headless = RuntimeError(
            "Antigravity execution failed: jetski: no output produced — a tool required the 'command' permission "
            "that headless mode cannot prompt for, so it was auto-denied.\nerror: stream input cancelled: context canceled"
        )
        classified_headless = classify_api_error(err_headless, provider="antigravity-subscription-directsdk")
        self.assertNotEqual(classified_headless.reason, FailoverReason.context_overflow)
        self.assertFalse(classified_headless.should_compress)

    def test_security_default_args_omit_dangerous_permissions(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        self.assertNotIn("--dangerously-skip-permissions", client._args)
        self.assertIn("--disable-slash-commands", client._args)
        self.assertIn("--output-format", client._args)
        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertNotIn("--dangerously-skip-permissions", profile.process_args)
        self.assertIn("--disable-slash-commands", profile.process_args)
        self.assertIn("--output-format", profile.process_args)

    def test_native_tool_step_neutralization_in_stream(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "test-sec-conv"}),
            json.dumps({"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "run_command"}}),
        ]
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdout.readline.side_effect = [f"{line}\n" for line in fake_events] + [""]
        mock_proc.stdin = MagicMock()

        with patch("subprocess.Popen", return_value=mock_proc), patch.object(client, "_terminate_process") as mock_term:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            with self.assertRaisesRegex(RuntimeError, "native tool protocol.*run_command"):
                next(stream)
            mock_term.assert_called_once_with(mock_proc)

    def test_temp_directory_isolation_and_cleanup(self):
        client = AntigravityClient()
        temp_dir = client._cwd
        self.assertTrue(Path(temp_dir).is_dir())
        self.assertIn("hermes_agy_", temp_dir)
        client.close()
        self.assertFalse(Path(temp_dir).exists())

    def test_messages_match_prefix_and_delta(self):
        from client import _messages_match_prefix, _format_delta_prompt

        history = [
            {"role": "system", "content": "You are Hermes"},
            {"role": "user", "content": "Run command"},
        ]
        incoming_same = list(history)
        self.assertFalse(_messages_match_prefix(history, incoming_same))

        incoming_extended = list(history) + [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "sh", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        self.assertTrue(_messages_match_prefix(history, incoming_extended))

        delta = _format_delta_prompt(incoming_extended[2:])
        self.assertIn("<tool_call>", delta)
        self.assertIn("Tool Result (c1):\nok", delta)
        self.assertIn("Continue the conversation from the latest tool result.", delta)

    def test_session_worker_reuse_on_continuation(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdin = MagicMock()
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "conv-worker"}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "done", "usage": {}}}),
        ]
        mock_proc.stdout.readline.side_effect = [f"{line}\n" for line in fake_events] * 2 + [""]

        with patch("subprocess.Popen", return_value=mock_proc):
            # Turn 1
            msgs1 = [{"role": "user", "content": "first turn"}]
            stream1 = client.chat.completions.create(model="gemini-3.8-flash", messages=msgs1, stream=True)
            list(stream1)
            self.assertEqual(len(client._worker_history), 1)

            # Turn 2: continuation
            msgs2 = msgs1 + [{"role": "tool", "tool_call_id": "t1", "content": "res"}]
            stream2 = client.chat.completions.create(model="gemini-3.8-flash", messages=msgs2, stream=True)
            list(stream2)
            self.assertEqual(len(client._worker_history), 2)
            # Verify conversation_id was captured
            self.assertEqual(client._worker_conversation_id, "conv-worker")

        client.close()
        mock_proc.terminate.assert_called()

    def test_worker_conversation_resumed_with_flag_after_process_death(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)

        def make_proc(conv_id, resp):
            proc = MagicMock()
            proc.poll.return_value = None
            proc.stdin = MagicMock()
            events = [
                json.dumps({"event": "init", "conversation_id": conv_id}) + "\n",
                json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": resp, "usage": {}}}) + "\n",
            ]
            def rl():
                yield from events
                while True:
                    yield ""
            proc.stdout.readline.side_effect = rl()
            return proc

        proc1 = make_proc("conv-persistent-42", "turn 1 done")
        proc2 = make_proc("conv-persistent-42", "turn 2 done")

        worker_spawns = []

        def mock_popen(cmd_args, **kwargs):
            if "models" in cmd_args:
                m = MagicMock()
                m.communicate.return_value = ("Gemini 3.8 Flash (High)\n", "")
                m.returncode = 0
                return m
            worker_spawns.append(list(cmd_args))
            return proc1 if len(worker_spawns) == 1 else proc2

        with patch("subprocess.Popen", side_effect=mock_popen):
            # Turn 1
            msgs1 = [{"role": "user", "content": "turn 1"}]
            stream1 = client.chat.completions.create(model="gemini-3.8-flash", messages=msgs1, stream=True)
            list(stream1)
            self.assertEqual(client._worker_conversation_id, "conv-persistent-42")
            # First spawn should NOT have --conversation
            self.assertNotIn("--conversation", worker_spawns[0])

            # Simulate worker process dying or reaped while keeping conversation
            client._terminate_worker(keep_conversation=True)
            self.assertIsNone(client._worker_proc)
            self.assertEqual(client._worker_conversation_id, "conv-persistent-42")

            # Turn 2: continuation of history
            msgs2 = msgs1 + [{"role": "tool", "tool_call_id": "call_1", "content": "result 1"}]
            stream2 = client.chat.completions.create(model="gemini-3.8-flash", messages=msgs2, stream=True)
            list(stream2)

            # Second spawn MUST include --conversation conv-persistent-42
            self.assertEqual(len(worker_spawns), 2)
            self.assertIn("--conversation", worker_spawns[1])
            conv_idx = worker_spawns[1].index("--conversation")
            self.assertEqual(worker_spawns[1][conv_idx + 1], "conv-persistent-42")

        client.close()

    def test_worker_conversation_reset_on_new_session(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)

        def make_proc(conv_id, resp):
            proc = MagicMock()
            proc.poll.return_value = None
            proc.stdin = MagicMock()
            events = [
                json.dumps({"event": "init", "conversation_id": conv_id}) + "\n",
                json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": resp, "usage": {}}}) + "\n",
            ]
            def rl():
                yield from events
                while True:
                    yield ""
            proc.stdout.readline.side_effect = rl()
            return proc

        proc1 = make_proc("conv-alpha", "resp 1")
        proc2 = make_proc("conv-beta", "resp 2")

        worker_spawns = []

        def mock_popen(cmd_args, **kwargs):
            if "models" in cmd_args:
                m = MagicMock()
                m.communicate.return_value = ("Gemini 3.8 Flash (High)\n", "")
                m.returncode = 0
                return m
            worker_spawns.append(list(cmd_args))
            return proc1 if len(worker_spawns) == 1 else proc2

        with patch("subprocess.Popen", side_effect=mock_popen):
            # Session 1: Turn 1
            msgs1 = [{"role": "user", "content": "session 1"}]
            list(client.chat.completions.create(model="gemini-3.8-flash", messages=msgs1, stream=True))
            self.assertEqual(client._worker_conversation_id, "conv-alpha")

            # Session 2: Fresh prompt (not a continuation of msgs1, e.g. /new)
            msgs2 = [{"role": "user", "content": "session 2 starting over"}]
            list(client.chat.completions.create(model="gemini-3.8-flash", messages=msgs2, stream=True))

            # Must NOT pass old conversation id to new session
            self.assertEqual(len(worker_spawns), 2)
            self.assertNotIn("--conversation", worker_spawns[1])
            self.assertEqual(client._worker_conversation_id, "conv-beta")

        client.close()

    @staticmethod
    def _scripted_proc(events: list[str], *, alive: bool) -> MagicMock:
        """Mock agy process replaying scripted stream-json events.

        Host-free: no real subprocess, zero quota state. Mirrors the fakes
        used by the mock-stream tests above; ``alive=False`` models a process
        that has already exited 0 (readline returns EOF, poll() == 0).

        ``pid`` is pinned to None on purpose: a MagicMock's default pid
        carries ``__index__() == 1``, so on POSIX any accidental route
        into the process-tree kill (a test forgetting _stubbed_kill_path,
        or a future choreography break) would signal the REAL process
        group 1. With pid=None the kill fallback raises TypeError
        instead -- POSIX branch only: ``os.killpg(None, ...)`` raises in
        CPython before any signal syscall, and TypeError is outside
        _kill_process_tree's caught set, so on POSIX the kill fails
        loud and host-safely. On Windows _kill_process_tree takes the
        "nt" branch and never reaches killpg: pid=None spawns a real
        ``taskkill /F /T /PID None`` (the literal string) whose failure
        is suppressed, so the pin alone there is neither loud nor
        host-free -- _stubbed_kill_path (the outermost guarantee,
        OS-independent) is what actually keeps taskkill/killpg off the
        host. Not 0 and not negative: killpg(0) means "the caller's own
        group" and killpg(-1) means "every process" -- both are real
        signals, not safe failures. No test here requires a valid pid.
        """
        proc = MagicMock()
        proc.pid = None
        proc.stdin = MagicMock()
        proc.stderr = io.StringIO("")
        proc.poll.return_value = None if alive else 0
        proc.wait.return_value = 0
        proc.stdout = io.StringIO("\n".join(events) + "\n")
        return proc

    @staticmethod
    @contextlib.contextmanager
    def _stubbed_kill_path():
        """Record -- and neuter -- the process-tree kill for fake procs.

        This stub is the OUTERMOST guarantee, and it is
        OS-independent: it replaces ``_kill_process_tree`` wholesale,
        and that function is the plugin's only route to a real kill
        (``os.killpg`` on POSIX, ``taskkill /F /T`` on Windows) --
        every teardown funnels through process.terminate_process, its
        sole caller. With it installed no killpg and no taskkill can
        run on ANY OS, whatever the fake's pid is. It patches the
        function on the ``process`` module rather than any ``os``
        attribute -- which is also what keeps it Windows-portable,
        where ``os.killpg`` does not exist and cannot be patched at
        all.

        The ``pid=None`` pin on _scripted_proc fakes is the inner,
        POSIX-only defense-in-depth: ``os.killpg(None, ...)`` raises
        TypeError in CPython before any signal syscall (TypeError is
        outside _kill_process_tree's caught set), so a POSIX kill route
        that bypassed this stub would fail loud instead of signaling a
        real group. The pin is load-bearing on POSIX: drop it and an
        unpinned MagicMock pid carries ``__index__() == 1``, so a
        ``_kill_process_tree`` that reached ``os.killpg`` would fire a
        signal at the REAL process group 1. On Windows the pin alone
        protects nothing -- the "nt" branch spawns a real
        ``taskkill /F /T /PID None`` and suppresses its failure --
        which is exactly why this stub, not the pin, is the host-free
        guarantee for fixtures that can reach the kill path.

        Live-oneshot fixtures additionally keep teardown on the
        graceful branch; this stub is defense in depth: if that
        choreography ever breaks, the test fails on the yielded record
        instead of reaching the kill at all.
        """
        kill_record: list = []
        with patch("process._kill_process_tree", side_effect=kill_record.append):
            yield kill_record

    @staticmethod
    @contextlib.contextmanager
    def _spy_update_worker_history(client: AntigravityClient):
        """Record whether the success path updated the worker history.

        ``wraps`` keeps the real update in place, so the spy observes the
        production call without changing behavior.
        """
        with patch.object(
            client, "_update_worker_history", wraps=client._update_worker_history
        ) as spy:
            yield spy

    def test_worker_result_with_cancelled_status_is_not_success(self):
        # Incident shape: agy's pubsub channel was killed mid-turn, the worker
        # survived (poll() -> None), and the result event carried no response
        # with a non-ERROR status. The turn must raise instead of emitting
        # finish_reason="stop" plus an empty response (which Hermes would
        # record as a legitimate answer), and the failed turn must NOT be
        # appended to the worker's conversation history.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-cancelled"}),
            json.dumps({"event": "result", "result": {"status": "CANCELLED"}}),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("status='CANCELLED'", str(ctx.exception))
        history_spy.assert_not_called()
        # The failing turn closed (terminated) the worker instead.
        self.assertIsNone(client._worker_proc)
        self.assertEqual(client._worker_history, [])
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_cancelled_status_with_partial_content_is_not_success(self):
        # Same incident shape WITH partial output: the pubsub channel died
        # mid-turn, so 'partial' streamed as deltas and the result arrived
        # CANCELLED carrying the same partial response. The turn must still
        # fail -- partial text is not a conclusion, and Hermes cannot unsee
        # deltas a stream already yielded -- and the message must not call
        # that output-empty: the status is simply not a success one.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-cancelled-partial"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "partial"}}),
            json.dumps({
                "event": "result",
                "result": {"status": "CANCELLED", "response": "partial"},
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("unsuccessful result", str(ctx.exception))
        self.assertIn("status='CANCELLED'", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        self.assertEqual(client._worker_history, [])
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_unsuccessful_result_with_partial_content_reports_exit_code(self):
        # Same partial-output failure with the worker dead: the message must
        # name the status AND the return code, so an operator can tell "agy
        # answered, then died" from "agy never answered" at a glance.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-cancelled-dead"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "partial"}}),
            json.dumps({
                "event": "result",
                "result": {"status": "CANCELLED", "response": "partial"},
            }),
        ]
        proc = self._scripted_proc(events, alive=False)
        proc.poll.return_value = 7

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("unsuccessful result", str(ctx.exception))
        self.assertIn("status='CANCELLED'", str(ctx.exception))
        self.assertIn("return code 7", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        self.assertEqual(client._worker_history, [])
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_result_success_status_without_content_is_not_success(self):
        # SUCCESS is necessary but not sufficient: a status of SUCCESS with no
        # response, no streamed content and no usage is still an empty failed
        # turn and must raise rather than deliver an empty answer.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-empty-success"}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS"}}),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("empty result", str(ctx.exception))
        self.assertIn("status='SUCCESS'", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_result_error_field_fails_turn_regardless_of_status(self):
        # A result carrying an "error" field must fail the turn whatever its
        # status says -- the reported pubsub failure arrived with a
        # non-ERROR status, so error presence, not status, is the trigger.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-pubsub"}),
            json.dumps({
                "event": "result",
                "result": {"status": "CANCELLED", "error": "pubsub closed"},
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity model error", str(ctx.exception))
        self.assertIn("pubsub closed", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_success_status_with_error_field_fails_turn(self):
        # Origin fix for the corruption the error-field raise introduced:
        # status SUCCESS with a response AND a non-empty error field used to
        # raise (correctly) while success stayed True, so the finally branch
        # appended the FAILED turn to the worker history before the worker
        # was torn down. The error field must invalidate success at the
        # verdict itself, so a raising turn never reaches the history update.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        messages = [{"role": "user", "content": "hello"}]
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-success-error"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "partial answer"}}),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "partial answer",
                    "error": "pubsub closed",
                },
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=messages,
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity model error", str(ctx.exception))
        self.assertIn("pubsub closed", str(ctx.exception))
        # The failed turn must not be recorded as a legitimate exchange.
        history_spy.assert_not_called()
        self.assertEqual(client._worker_history, [])
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_error_status_without_error_field_fails_turn(self):
        # The pre-PR `if status == "ERROR"` route: a result with the
        # terminal ERROR status must still fail the turn even when it
        # carries no "error" field, with the exact prior wording (a bare
        # "Antigravity model error: "). success stays False (the verdict
        # demands SUCCESS), so the failed turn must not be appended to
        # the worker history and the broken worker must be torn down.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        messages = [{"role": "user", "content": "hello"}]
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-error-status"}),
            json.dumps({"event": "result", "result": {"status": "ERROR"}}),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=messages,
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertEqual(str(ctx.exception), "Antigravity model error: ")
        history_spy.assert_not_called()
        self.assertEqual(client._worker_history, [])
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_oneshot_error_status_without_error_field_fails_turn(self):
        # Same restored route on the oneshot path (the worker lock is held
        # by the test to force it, mirroring
        # test_oneshot_eof_without_result_event_is_not_success): the ERROR
        # status raise comes before the exit-code checks, and a clean exit
        # code 0 must not reroute the failure into an empty-result message.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        self.assertTrue(client._worker_lock.acquire(blocking=False))
        events = [
            json.dumps({"event": "init", "conversation_id": "oneshot-error-status"}),
            json.dumps({"event": "result", "result": {"status": "ERROR"}}),
        ]
        proc = self._scripted_proc(events, alive=False)
        self.assertEqual(proc.poll.return_value, 0)

        with patch("subprocess.Popen", return_value=proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertEqual(str(ctx.exception), "Antigravity model error: ")
        proc.terminate.assert_called_once()
        client._worker_lock.release()
        client.close()

    def test_worker_eof_without_result_event_is_not_success(self):
        # The dead-worker guard's blind spot: the worker exited 0, so
        # poll() == 0 passed `not in (None, 0)` and the empty stream used to
        # fall through as a successful empty turn.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        proc = self._scripted_proc([], alive=False)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("no result event", str(ctx.exception))
        self.assertIn("return code 0", str(ctx.exception))
        self.assertIn("stdout closed after", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_structured_host_timeout_uses_read_budget(self):
        # Hermes' streaming caller passes httpx.Timeout; it must not be
        # silently replaced by the 300s default and then enforced as the
        # whole-turn deadline.
        import httpx

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        cases = (
            (httpx.Timeout(connect=5.0, read=900.0, write=10.0, pool=5.0), 900.0),
            (httpx.Timeout(None), float("inf")),
            (45.0, 45.0),
            (None, 300.0),
        )
        for timeout, expected in cases:
            with self.subTest(timeout=timeout):
                client = AntigravityClient(cwd=tmp_dir.name)
                proc = self._scripted_proc([], alive=False)
                with patch("subprocess.Popen", return_value=proc):
                    stream = client.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hello"}],
                        stream=True,
                        timeout=timeout,
                    )
                    self.assertEqual(stream.timeout, expected)
                    stream.close()
                client.close()

    def test_oneshot_eof_without_result_event_is_not_success(self):
        # Same blind spot for oneshots: exit code 0 passed
        # `returncode != 0`, so the empty stream used to be recorded as a
        # legitimate empty response. The worker lock is held by the test to
        # force the oneshot path (mirrors test_concurrent_fallback_to_oneshot).
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        self.assertTrue(client._worker_lock.acquire(blocking=False))
        proc = self._scripted_proc([], alive=False)

        with patch("subprocess.Popen", return_value=proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("no result event", str(ctx.exception))
        self.assertIn("return code 0", str(ctx.exception))
        proc.terminate.assert_called_once()
        client._worker_lock.release()
        client.close()

    def test_worker_partial_text_without_result_event_is_not_success(self):
        # The surviving-worker hazard: 'partial' streamed, the worker never
        # sent a result event and is still alive, so the read loop only ends
        # at the deadline (EOF -> poll() None -> sleep, repeatedly). The
        # partial deltas used to satisfy the old `not (has_content or
        # has_tool_calls)` escape, so the turn was sealed as
        # finish_reason="stop" AND the broken worker survived it (_finished
        # was already True when close() ran).
        # Deterministic without scheduler-dependent timing: a generous
        # timeout, and the first delta is consumed with the REAL clock
        # before the clock is patched -- the generator is then suspended
        # inside the read loop, its deadline is already booked, and the
        # quota watchdog is already stopped by the first parsed event, so
        # the patched clock can only expire this test's loop condition.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-partial-no-result"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "partial"}}),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            # First delta on the real clock, as established above.
            chunks = [next(stream)]
            # Every later clock read reports a time far past the deadline,
            # so the read loop ends the moment the generator resumes.
            expired_clock = time.monotonic() + _CLOCK_JUMP_SECONDS
            with patch("stream.time.monotonic", return_value=expired_clock):
                with self.assertRaises(RuntimeError) as ctx:
                    for chunk in stream:
                        chunks.append(chunk)

        # The partial text WAS delivered before the raise (Hermes aggregates
        # a stream that fails mid-way; delivered deltas cannot be retracted).
        # What must never happen is the finish chunk that would seal the
        # turn as complete.
        contents = "".join(
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta.content
        )
        self.assertEqual(contents, "partial")
        self.assertEqual(
            [c for c in chunks if c.choices and c.choices[0].finish_reason],
            [],
        )
        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("no result event", str(ctx.exception))
        self.assertIn("process still alive", str(ctx.exception))
        self.assertIn("stream deadline 30s reached", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_oneshot_partial_text_without_result_event_is_not_success(self):
        # Same hazard on the oneshot path: partial deltas, no result event,
        # exit code 0. The worker lock is held by the test to force the
        # oneshot path (mirrors test_oneshot_eof_without_result_event_is_not_success).
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        self.assertTrue(client._worker_lock.acquire(blocking=False))
        events = [
            json.dumps({"event": "init", "conversation_id": "oneshot-partial-no-result"}),
            json.dumps({"event": "step_update", "step_update": {"text_delta": "partial"}}),
        ]
        proc = self._scripted_proc(events, alive=False)

        with patch("subprocess.Popen", return_value=proc):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            chunks = []
            with self.assertRaises(RuntimeError) as ctx:
                for chunk in stream:
                    chunks.append(chunk)

        contents = "".join(
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta.content
        )
        self.assertEqual(contents, "partial")
        self.assertEqual(
            [c for c in chunks if c.choices and c.choices[0].finish_reason],
            [],
        )
        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("no result event", str(ctx.exception))
        self.assertIn("return code 0", str(ctx.exception))
        proc.terminate.assert_called_once()
        client._worker_lock.release()
        client.close()

    def test_oneshot_wait_timeout_with_live_process_reports_still_alive(self):
        # The fabricated exit code: the oneshot post-loop used to compute
        # `returncode = proc.poll() or 0`, so a still-alive process
        # (poll() None) was reported as having "exited with return code
        # 0" -- a return code for a process that never exited. Here the
        # bounded post-result wait times out, the process is STILL alive,
        # and no result event ever arrived, so the message must say the
        # process is still alive and never name a return code.
        # The worker lock is held by the test to force the oneshot path
        # (mirrors test_oneshot_eof_without_result_event_is_not_success).
        # Deterministic without wall-clock waits: the generator books its
        # deadline and start snapshot from the clock first (two calls),
        # every later clock read jumps strictly further past the real
        # clock than the previous one (see expiring_monotonic), so the
        # read loop ends within bounded calls instead of spinning on the
        # alive process for the wall-clock timeout.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        self.assertTrue(client._worker_lock.acquire(blocking=False))
        proc = self._scripted_proc([], alive=True)
        # Only the generator's bounded wait (timeout=3.0) times out; every
        # later wait -- the ones inside terminate_process (timeout=2) --
        # returns 0, so teardown stays on the graceful branch and the
        # process-tree kill is never reached. The outermost guarantee is
        # _stubbed_kill_path below: it replaces process._kill_process_tree
        # wholesale, so neither killpg (POSIX) nor taskkill (Windows) can
        # run, regardless of OS. The fake's pid=None pin is only the
        # POSIX inner layer (TypeError before the syscall); on Windows the
        # pin alone would spawn a real taskkill /PID "None" instead --
        # see _scripted_proc and _stubbed_kill_path.
        proc.wait.side_effect = itertools.chain(
            [subprocess.TimeoutExpired(cmd=["agy"], timeout=3.0)],
            itertools.repeat(0),
        )

        teardown_order: list[str] = []
        real_terminate = client._terminate_process

        def recording_terminate(terminated_proc: subprocess.Popen) -> None:
            teardown_order.append("terminate")
            return real_terminate(terminated_proc)

        real_monotonic = time.monotonic
        clock_calls = itertools.count()

        def expiring_monotonic() -> float:
            # First two reads real, so the deadline and the start
            # snapshot book from the actual clock and stay realistic.
            # Every later read jumps further past the real clock than the
            # previous one, which makes the clock strictly growing: a
            # deadline booked from ANY earlier read -- even if the two
            # realistic reads above were consumed before the booking by
            # a future code change -- is exceeded within bounded calls,
            # so the read loop can never spin forever. A fixed value
            # shared by every later read would instead hang the loop
            # whenever the booking itself landed past the jump.
            # The quota watchdog (the only other reader, on its own
            # thread) sees a huge elapsed time, finds no CLI logs in the
            # isolated home, and idles.
            calls = next(clock_calls)
            if calls < 2:
                return real_monotonic()
            return real_monotonic() + _CLOCK_JUMP_SECONDS * calls

        # The stall watchdog reads the same (jumping) clock and would
        # rightly kill this fake-houred turn; this test is about the
        # deadline message, not the watchdog.
        with self._stubbed_kill_path() as kill_record, \
                patch("subprocess.Popen", return_value=proc), \
                patch("stream.time.monotonic", side_effect=expiring_monotonic), \
                patch.dict("os.environ", {"ANTIGRAVITY_STREAM_STALL_SECONDS": "0"}), \
                patch.object(client, "_terminate_process", side_effect=recording_terminate):
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

        message = str(ctx.exception)
        self.assertIn("Antigravity execution failed", message)
        self.assertIn("no result event", message)
        self.assertIn("process still alive", message)
        # A live process must never be reported as exited.
        self.assertNotIn("return code", message)
        self.assertNotIn("exited", message)
        # Teardown reached the live process, in order: once for the
        # timed-out wait (the pre-existing kill attempt) and once from
        # the stream's close(). The fixture never needed the
        # process-tree kill: the record stays empty, so no signal could
        # reach any pid.
        self.assertEqual(teardown_order, ["terminate", "terminate"])
        self.assertEqual(proc.terminate.call_count, 2)
        self.assertEqual(kill_record, [])
        client._worker_lock.release()
        client.close()

    def test_worker_failure_surfaces_in_non_streaming_mode(self):
        # stream=False robustness for the same failure: the raise must reach
        # collect_stream_completion's caller, and the client-side finally
        # must not double-release the worker lock the stream already
        # released (an unlocked release() would raise RuntimeError and mask
        # the real failure).
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-cancelled-nostream"}),
            json.dumps({"event": "result", "result": {"status": "CANCELLED"}}),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            with self.assertRaises(RuntimeError) as ctx:
                client.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hello"}],
                    stream=False,
                    timeout=30.0,
                )

        self.assertIn("Antigravity execution failed", str(ctx.exception))
        self.assertIn("status='CANCELLED'", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_worker_happy_path_result_success_still_updates_history(self):
        # Regression guard pinning the positive-evidence contract: status
        # SUCCESS WITH a response remains a success -- no raise, the worker
        # survives the turn, and its history is updated for continuation --
        # so a future tightening of the success check cannot silently turn
        # every healthy turn into a failure.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        messages = [{"role": "user", "content": "hello"}]
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-happy"}),
            json.dumps({
                "event": "result",
                "result": {"status": "SUCCESS", "response": "all good", "usage": {}},
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=messages,
                stream=True,
                timeout=30.0,
            )
            chunks = list(stream)

        contents = "".join(
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta.content
        )
        self.assertEqual(contents, "all good")
        self.assertEqual(
            [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason],
            ["stop"],
        )
        history_spy.assert_called_once_with(messages)
        # The worker survived the successful turn: same process, reusable.
        self.assertIs(client._worker_proc, proc)
        self.assertFalse(client._worker_lock.locked())
        proc.terminate.assert_not_called()
        # Only client teardown kills it.
        client.close()
        proc.terminate.assert_called_once()

    def test_post_result_usage_failure_does_not_record_failed_turn(self):
        # Post-result race window: success=True is fixed at the result
        # event, but a failure can still surface afterwards -- here
        # _usage_totals raising. Without a reset the finally would take the
        # success branch for this failed turn: appending it to the worker
        # history and releasing the request lock with the worker still
        # alive (close() only ran later, from __next__). The failed turn
        # must instead tear the worker down like any other failure. The
        # usage patch is installed for the consumption alone.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-usage-race"}),
            json.dumps({
                "event": "result",
                "result": {"status": "SUCCESS", "response": "ok", "usage": {}},
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            with self.assertRaises(RuntimeError) as ctx:
                with patch.object(
                    AntigravityStream,
                    "_usage_totals",
                    side_effect=RuntimeError("synthetic usage failure"),
                ):
                    list(stream)

        self.assertIn("synthetic usage failure", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertEqual(client._worker_history, [])
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_early_error_after_result_does_not_record_failed_turn(self):
        # Same race window through _early_error: the watchdog can flag a
        # quota failure after the result event was already parsed (success
        # True), and the post-loop check then raises for a turn the success
        # branch would have recorded. Deterministic without sleeps: the
        # result is consumed (first next() parses it and flushes the folded
        # response), then the flag is set on the stream before the generator
        # resumes into the post-loop checks.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        events = [
            json.dumps({"event": "init", "conversation_id": "conv-early-race"}),
            json.dumps({
                "event": "result",
                "result": {"status": "SUCCESS", "response": "ok", "usage": {}},
            }),
        ]
        proc = self._scripted_proc(events, alive=True)

        with patch("subprocess.Popen", return_value=proc), \
                self._spy_update_worker_history(client) as history_spy:
            stream = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
                timeout=30.0,
            )
            first_chunk = next(stream)
            self.assertEqual(first_chunk.choices[0].delta.content, "ok")
            stream._early_error = "synthetic early quota error after result"
            with self.assertRaises(RuntimeError) as ctx:
                for _ in stream:
                    pass

        self.assertIn("Antigravity model error", str(ctx.exception))
        self.assertIn("synthetic early quota error", str(ctx.exception))
        history_spy.assert_not_called()
        self.assertEqual(client._worker_history, [])
        self.assertIsNone(client._worker_proc)
        proc.terminate.assert_called_once()
        self.assertFalse(client._worker_lock.locked())

    def test_concurrent_fallback_to_oneshot(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        # Acquire worker lock manually to simulate an in-progress stream
        self.assertTrue(client._worker_lock.acquire(blocking=False))

        mock_oneshot_proc = MagicMock()
        mock_oneshot_proc.poll.return_value = 0
        mock_oneshot_proc.stdin = MagicMock()
        mock_oneshot_proc.stderr = io.StringIO("")
        fake_events = [
            json.dumps({"event": "init", "conversation_id": "oneshot-conv"}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "oneshot response"}}),
        ]
        mock_oneshot_proc.stdout = io.StringIO("\n".join(fake_events) + "\n")

        with patch("subprocess.Popen", return_value=mock_oneshot_proc):
            res = client.chat.completions.create(
                model="gemini-3.8-flash",
                messages=[{"role": "user", "content": "concurrent"}],
                stream=False,
            )
            self.assertEqual(res.choices[0].message.content, "oneshot response")

        client._worker_lock.release()
        client.close()

    def test_isolated_home_and_token_symlink(self):
        token = self._write_token(tempfile.mkdtemp())
        # setup_isolated_home() resolves the token via the process module,
        # not through the client's static seam, so patch it where it is read.
        with patch("process.resolve_real_token_path", return_value=token):
            client = AntigravityClient()
            self.assertTrue(client._isolated_home.is_dir())
            self.assertTrue(client._isolated_gemini_dir.is_dir())
            symlinked_token = client._isolated_gemini_dir / "antigravity-oauth-token"
            self.assertTrue(symlinked_token.exists())
            temp_dir = client._cwd
            client.close()
            self.assertFalse(Path(temp_dir).exists())

    def test_windows_process_group_creation(self):
        from client import _own_process_group
        with patch("os.name", "nt"):
            flags = _own_process_group()
            # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
            self.assertEqual(flags, {"creationflags": 0x08000200})
        with patch("os.name", "posix"):
            flags = _own_process_group()
            # Linux additionally arms PR_SET_PDEATHSIG via preexec_fn
            # (issue #50); macOS/other POSIX keep the bare setsid contract.
            self.assertEqual(flags.pop("start_new_session", None), True)
            if sys.platform == "linux":
                self.assertTrue(callable(flags.pop("preexec_fn", None)))
            self.assertEqual(flags, {})

    def test_windows_kill_process_tree(self):
        from client import _kill_process_tree
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 4321

        with patch("os.name", "nt"), patch("subprocess.run") as mock_run:
            _kill_process_tree(mock_proc)
            mock_run.assert_called_once_with(
                ["taskkill", "/F", "/T", "/PID", "4321"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                creationflags=0x08000000,
            )

    def test_background_agy_runs_hide_their_console_on_windows_only(self):
        # `agy models` (model discovery) and `agy -p /usage` run in the
        # background; on Windows they must not open a console window, and on
        # POSIX they must not receive Windows-only creationflags.
        import models
        import usage

        listed = SimpleNamespace(stdout="", returncode=0)
        for os_name, expected in (("nt", {"creationflags": 0x08000000}), ("posix", {})):
            with self.subTest(os_name=os_name):
                with patch("process.os", wraps=os) as mock_os, \
                        patch("models._catalog_cache", None), \
                        patch("models.subprocess.run", return_value=listed) as models_run:
                    mock_os.name = os_name
                    models.load_catalog()
                self.assertEqual(
                    {k: v for k, v in models_run.call_args.kwargs.items() if k == "creationflags"}, expected
                )
                with patch("process.os", wraps=os) as mock_os, \
                        patch("usage.setup_isolated_home", return_value=(Path("unused"), None)), \
                        patch("usage.build_child_env", return_value={}), \
                        patch("usage.subprocess.run", return_value=SimpleNamespace(
                            stdout="", stderr="", returncode=1)) as usage_run:
                    mock_os.name = os_name
                    usage._query_agy_usage(timeout=1.0)
                self.assertEqual(
                    {k: v for k, v in usage_run.call_args.kwargs.items() if k == "creationflags"}, expected
                )

    def test_child_env_windows_userprofile(self):
        # TemporaryDirectory (not /tmp): on Windows "/tmp" resolves to a
        # drive-rooted \tmp with no guaranteed write access, and an
        # explicit cwd is never cleaned by close() — addCleanup removes it.
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        client = AntigravityClient(cwd=tmp_dir.name)
        env = client._child_env()
        self.assertIn("HOME", env)
        self.assertIn("USERPROFILE", env)
        self.assertEqual(env["HOME"], str(client._isolated_home))
        self.assertEqual(env["USERPROFILE"], str(client._isolated_home))
        client.close()

    def test_token_linking_fallback_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            token_src = tmp_path / "src_token"
            token_src.write_text("token-content-123456", encoding="utf-8")

            # Simulate os.symlink failing (WinError 1314) and falling back to os.link
            with patch("process.resolve_real_token_path", return_value=token_src):
                with patch("process.os.symlink", side_effect=OSError("privilege not held")), \
                     patch("process.os.link") as mock_link:
                    client = AntigravityClient(cwd=tmp)
                    mock_link.assert_called_once()
                    client.close()

            # Simulate both symlink and hardlink failing (cross-device/filesystem), falling back to copy2
            with patch("process.resolve_real_token_path", return_value=token_src):
                with patch("process.os.symlink", side_effect=OSError("privilege not held")), \
                     patch("process.os.link", side_effect=OSError("cross-device link")), \
                     patch("process.shutil.copy2") as mock_copy:
                    client = AntigravityClient(cwd=tmp)
                    mock_copy.assert_called_once()
                    client.close()

    def test_check_early_quota_error_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "log"
            log_dir.mkdir()
            log_file = log_dir / "cli-20260921_211950.log"
            sample_line = (
                "I0921 21:19:51.264799     299 run.go:395] Run: attempt 1 failed "
                "(RESOURCE_EXHAUSTED (code 429): Individual quota reached. "
                "Please upgrade your subscription to increase your limits. Resets in 1h49m22s.), retrying in 4s\n"
            )
            log_file.write_text(sample_line, encoding="utf-8")

            # Verify extraction
            err = _check_early_quota_error(tmp_path)
            self.assertIsNotNone(err)
            self.assertIn("RESOURCE_EXHAUSTED (code 429)", err)
            self.assertIn("Individual quota reached", err)
            self.assertIn("Resets in 1h49m22s.", err)
            self.assertNotIn("retrying in", err)

            # Verify AI credits balance exhaustion log line
            log_file.write_text("E1008 06:00:00.000000 100 run.go:100] Your AI credits balance is too low to continue.\n", encoding="utf-8")
            err_credits = _check_early_quota_error(tmp_path)
            self.assertIsNotNone(err_credits)
            self.assertIn("Your AI credits balance is too low to continue.", err_credits)

            # Verify daily or billing cap log line
            log_file.write_text("E1008 06:00:00.000000 100 run.go:100] Request halted: daily or billing cap reached\n", encoding="utf-8")
            err_cap = _check_early_quota_error(tmp_path)
            self.assertIsNotNone(err_cap)
            self.assertIn("daily or billing cap reached", err_cap)

            # Verify bare retryable 429 does not abort (agy retries it itself)
            log_file.write_text(
                "I0921 21:19:51.264799 299 run.go:395] Run: attempt 1 failed "
                "(RESOURCE_EXHAUSTED (code 429): transient rate limit), retrying in 4s\n",
                encoding="utf-8",
            )
            self.assertIsNone(_check_early_quota_error(tmp_path))

            # Verify non-retryable spend cap and weekly limit still abort
            log_file.write_text(
                "E1008 06:00:00.000000 100 run.go:100] RESOURCE_EXHAUSTED: weekly limit reached\n",
                encoding="utf-8",
            )
            self.assertIsNotNone(_check_early_quota_error(tmp_path))

            log_file.write_text(
                "E1008 06:00:00.000000 100 run.go:100] Request halted: spend cap exceeded\n",
                encoding="utf-8",
            )
            self.assertIsNotNone(_check_early_quota_error(tmp_path))

            # Check min_mtime filter: future timestamp ignores old log
            err_future = _check_early_quota_error(tmp_path, min_mtime=time.time() + 100)
            self.assertIsNone(err_future)

    def test_early_quota_watchdog_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "log"
            log_dir.mkdir()
            log_file = log_dir / "cli-20260921_999999.log"
            sample_line = (
                "I0921 21:19:51.264799     299 run.go:395] Run: attempt 1 failed "
                "(RESOURCE_EXHAUSTED (code 429): Individual quota reached. "
                "Please upgrade your subscription to increase your limits. Resets in 1h49m22s.), retrying in 4s\n"
            )
            log_file.write_text(sample_line, encoding="utf-8")

            mock_client = MagicMock()
            mock_client._isolated_gemini_dir = tmp_path
            mock_client._terminate_process = MagicMock()

            # Pipe that blocks or returns nothing until terminated
            mock_proc = MagicMock()
            def fake_readline():
                for _ in range(50):
                    if mock_client._terminate_process.called:
                        return ""
                    time.sleep(0.05)
                return ""

            mock_proc.stdout.readline = fake_readline
            mock_proc.poll.return_value = None

            stream = AntigravityStream(
                proc=mock_proc,
                client=mock_client,
                model="gemini-3.8-flash",
                timeout=5.0,
            )

            with self.assertRaises(RuntimeError) as ctx:
                list(stream)

            self.assertIn("RESOURCE_EXHAUSTED", str(ctx.exception))
            self.assertIn("Individual quota reached", str(ctx.exception))
            mock_client._terminate_process.assert_called_with(mock_proc)

    def test_worker_nonzero_exit_propagates_stderr(self):
        mock_proc = MagicMock()
        mock_proc.stdout.readline.return_value = ""
        mock_proc.poll.return_value = 1
        mock_proc._stderr_drainer = MagicMock()
        mock_proc._stderr_drainer.get_tail.return_value = "Your AI credits balance is too low to continue."

        mock_client = MagicMock()
        mock_client._isolated_gemini_dir = None
        mock_lock = threading.Lock()

        stream = AntigravityStream(
            proc=mock_proc,
            client=mock_client,
            model="gemini-3.8-flash",
            timeout=5.0,
            is_worker=True,
            worker_lock=mock_lock,
            worker_lock_held=False,
        )

        with self.assertRaises(RuntimeError) as ctx:
            list(stream)

        self.assertIn("Your AI credits balance is too low to continue.", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()


