"""Tests for multi-account credential-pool rotation in Antigravity DirectSDK."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

import client as agy_client
import process as agy_process
import usage as agy_usage
from client import AntigravityClient


class ConfigDirResolutionTests(unittest.TestCase):
    def test_placeholders_return_none(self):
        for val in (None, "", "   ", "antigravity-directsdk", "antigravity-subscription-directsdk", "agy"):
            self.assertIsNone(agy_process.resolve_config_dir_from_api_key(val))

    def test_paths_and_prefix_resolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            acct_dir = str(Path(tmp) / "agy-acct-2" / ".gemini" / "antigravity-cli")
            self.assertEqual(
                agy_process.resolve_config_dir_from_api_key(acct_dir),
                acct_dir,
            )
            self.assertEqual(
                agy_process.resolve_config_dir_from_api_key(f"config_dir:{acct_dir}"),
                acct_dir,
            )
        self.assertEqual(
            agy_process.resolve_config_dir_from_api_key("~/.agy-acct-2/.gemini/antigravity-cli"),
            str(Path("~/.agy-acct-2/.gemini/antigravity-cli").expanduser()),
        )

    def test_explicit_config_dir_overrides_env_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir1 = Path(tmp) / "acct1"
            dir2 = Path(tmp) / "acct2"
            empty = Path(tmp) / "empty"
            for d in (dir1, dir2, empty):
                d.mkdir()
            tok1 = dir1 / "antigravity-oauth-token"
            tok2 = dir2 / "antigravity-oauth-token"
            tok1.write_text("token-account-1", encoding="utf-8")
            tok2.write_text("token-account-2", encoding="utf-8")

            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": str(dir1)}, clear=False):
                self.assertEqual(agy_process.resolve_real_token_path(), tok1)
                self.assertEqual(agy_process.resolve_real_token_path(config_dir=dir2), tok2)
                self.assertIsNone(agy_process.resolve_real_token_path(config_dir=empty))

    def test_clients_with_distinct_api_key_dirs_isolate_tokens_and_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir1 = Path(tmp) / "acct1"
            dir2 = Path(tmp) / "acct2"
            cwd1 = Path(tmp) / "cwd1"
            cwd2 = Path(tmp) / "cwd2"
            for d in (dir1, dir2, cwd1, cwd2):
                d.mkdir()
            tok1 = dir1 / "antigravity-oauth-token"
            tok2 = dir2 / "antigravity-oauth-token"
            tok1.write_text("token-account-1", encoding="utf-8")
            tok2.write_text("token-account-2", encoding="utf-8")

            with patch.dict(os.environ, {"ANTIGRAVITY_CONFIG_DIR": str(dir1)}, clear=False):
                c1 = AntigravityClient(api_key=str(dir1), cwd=str(cwd1))
                c2 = AntigravityClient(api_key=str(dir2), cwd=str(cwd2))
                try:
                    link1 = c1._isolated_gemini_dir / "antigravity-oauth-token"
                    link2 = c2._isolated_gemini_dir / "antigravity-oauth-token"
                    self.assertEqual(link1.resolve(), tok1.resolve())
                    self.assertEqual(link2.resolve(), tok2.resolve())

                    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
                    key1 = c1._session_key_for("sess-1", "gemini-4-neon", "high", msgs)
                    key2 = c2._session_key_for("sess-1", "gemini-4-neon", "high", msgs)
                    self.assertIsNotNone(key1)
                    self.assertIsNotNone(key2)
                    self.assertNotEqual(key1, key2)

                    self.assertTrue(c2._sync_token())
                    self.assertEqual(link2.resolve(), tok2.resolve())
                finally:
                    c1.close()
                    c2.close()

    def test_usage_cache_is_isolated_per_config_dir(self):
        u1 = agy_usage.SubscriptionUsage(groups=(), fetched_at=agy_usage.datetime.now(agy_usage.timezone.utc), raw={"acct": 1})
        u2 = agy_usage.SubscriptionUsage(groups=(), fetched_at=agy_usage.datetime.now(agy_usage.timezone.utc), raw={"acct": 2})
        agy_usage._cached_usage_by_dir.clear()

        def fake_query(timeout=8.0, config_dir=None):
            return u1 if config_dir == "/acct/1" else u2

        with patch.object(agy_usage, "_query_agy_usage", side_effect=fake_query) as mock_q:
            r1 = agy_usage.fetch_subscription_usage(config_dir="/acct/1")
            r2 = agy_usage.fetch_subscription_usage(config_dir="/acct/2")
            r1_cached = agy_usage.fetch_subscription_usage(config_dir="/acct/1")
            self.assertEqual(r1.raw, {"acct": 1})
            self.assertEqual(r2.raw, {"acct": 2})
            self.assertIs(r1_cached, r1)
            self.assertEqual(mock_q.call_count, 2)

    def test_build_child_env_skips_token_lookup_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = {"PATH": os.environ.get("PATH", "")}
            with (
                patch.dict(os.environ, parent, clear=True),
                patch.object(agy_process.os, "name", "nt"),
                patch.object(
                    agy_process,
                    "resolve_real_token_path",
                    side_effect=RuntimeError("Could not determine home directory."),
                ) as mock_resolve,
            ):
                env = agy_process.build_child_env(tmp)
                env_cfg = agy_process.build_child_env(tmp, config_dir=tmp)
            self.assertEqual(env["HOME"], tmp)
            self.assertEqual(env["USERPROFILE"], tmp)
            self.assertEqual(env_cfg["HOME"], tmp)
            mock_resolve.assert_not_called()


class ErrorClassificationAndPoolRotationTests(unittest.TestCase):
    def test_quota_and_rate_limit_errors_enable_credential_rotation(self):
        from providers import get_provider_profile
        from agent.error_classifier import FailoverReason, classify_api_error

        profile = get_provider_profile("antigravity-subscription-directsdk")
        self.assertIsNotNone(profile)

        for msg in (
            "Antigravity model error: RESOURCE_EXHAUSTED: Individual quota reached, code 429",
            "Antigravity model error: RESOURCE_EXHAUSTED: weekly limit reached",
            "Antigravity model error: You have exhausted your capacity on this model. Your quota will reset after 2h.",
            "Antigravity model error: spend cap exceeded",
            "Antigravity execution failed: Your AI credits balance is too low to continue.",
        ):
            verdict = classify_api_error(RuntimeError(msg), provider="antigravity-subscription-directsdk")
            self.assertEqual(verdict.reason, FailoverReason.billing, msg)
            self.assertTrue(verdict.should_rotate_credential, msg)
            self.assertTrue(verdict.should_fallback, msg)
            self.assertFalse(verdict.retryable, msg)

        for msg in (
            "Antigravity model error: RESOURCE_EXHAUSTED: temporary burst",
            "Antigravity model error: HTTP 429 Too Many Requests",
        ):
            verdict = classify_api_error(RuntimeError(msg), provider="antigravity-subscription-directsdk")
            self.assertEqual(verdict.reason, FailoverReason.rate_limit, msg)
            self.assertTrue(verdict.should_rotate_credential, msg)
            self.assertTrue(verdict.should_fallback, msg)
            self.assertTrue(verdict.retryable, msg)

    def test_hermes_pool_rotates_client_from_ultra1_to_ultra2(self):
        import agent.agent_runtime_helpers as runtime_helpers
        from agent.credential_pool import AUTH_TYPE_API_KEY, CredentialPool, PooledCredential
        from agent.error_classifier import FailoverReason

        with tempfile.TemporaryDirectory() as tmp:
            dir1 = Path(tmp) / "ultra1"
            dir2 = Path(tmp) / "ultra2"
            dir1.mkdir()
            dir2.mkdir()
            tok1 = dir1 / "antigravity-oauth-token"
            tok2 = dir2 / "antigravity-oauth-token"
            tok1.write_text("u1-secret", encoding="utf-8")
            tok2.write_text("u2-secret", encoding="utf-8")

            e1 = PooledCredential(
                id="ultra1",
                provider="antigravity-subscription-directsdk",
                label="Ultra 1",
                auth_type=AUTH_TYPE_API_KEY,
                access_token=str(dir1),
                base_url="agy://local",
                priority=0,
                source="manual",
            )
            e2 = PooledCredential(
                id="ultra2",
                provider="antigravity-subscription-directsdk",
                label="Ultra 2",
                auth_type=AUTH_TYPE_API_KEY,
                access_token=str(dir2),
                base_url="agy://local",
                priority=1,
                source="manual",
            )
            pool = CredentialPool("antigravity-subscription-directsdk", [e1, e2])
            pool._persist = lambda **_: None  # keep test out of real auth.json

            selected = pool.select(model="gemini-4-neon")
            self.assertEqual(selected.id, "ultra1")

            clients: list[AntigravityClient] = []

            def swap(next_entry):
                agent.api_key = next_entry.runtime_api_key
                agent._credential_pool_entry_id = next_entry.id
                new_client = AntigravityClient(api_key=next_entry.runtime_api_key, base_url="agy://local")
                clients.append(new_client)
                agent.client = new_client
                return True

            initial_client = AntigravityClient(api_key=selected.runtime_api_key, base_url="agy://local")
            clients.append(initial_client)
            agent = SimpleNamespace(
                provider="antigravity-subscription-directsdk",
                model="gemini-4-neon",
                base_url="agy://local",
                api_key=selected.runtime_api_key,
                client=initial_client,
                _credential_pool=pool,
                _credential_pool_entry_id=selected.id,
                _credential_pool_revert_id=None,
                _swap_credential=swap,
            )

            try:
                self.assertEqual(
                    (initial_client._isolated_gemini_dir / "antigravity-oauth-token").resolve(),
                    tok1.resolve(),
                )
                with patch.object(
                    runtime_helpers,
                    "_ra",
                    return_value=SimpleNamespace(logger=logging.getLogger(__name__)),
                ):
                    recovered, _ = runtime_helpers.recover_with_credential_pool(
                        agent,
                        status_code=None,
                        has_retried_429=False,
                        classified_reason=FailoverReason.billing,
                        error_context={"message": "RESOURCE_EXHAUSTED: Individual quota reached, code 429"},
                    )
                    self.assertTrue(recovered)
                    self.assertEqual(agent._credential_pool_entry_id, "ultra2")
                    self.assertEqual(agent.api_key, str(dir2))
                    self.assertEqual(agent._credential_pool_revert_id, "ultra1")
                    self.assertEqual(
                        (agent.client._isolated_gemini_dir / "antigravity-oauth-token").resolve(),
                        tok2.resolve(),
                    )

                    # Second exhaustion benches Ultra 2 too -> no entries left -> returns False for fallback_providers.
                    recovered2, _ = runtime_helpers.recover_with_credential_pool(
                        agent,
                        status_code=None,
                        has_retried_429=False,
                        classified_reason=FailoverReason.billing,
                        error_context={"message": "RESOURCE_EXHAUSTED: Individual quota reached, code 429"},
                    )
                    self.assertFalse(recovered2)
            finally:
                for c in clients:
                    c.close()


if __name__ == "__main__":
    unittest.main()
