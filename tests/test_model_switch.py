"""One model for every call (the owner, 2026-12-05: "when I say change models I mean the entire model and all model
calling"): DCLAB_MODEL, or the Control tab's switch in control.json, sets every tier's provider and model at once, wins over
the per-tier settings, drops a caller's own model name and tier shadows, and is changed from the Admin page with its password."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_rnd import control  # noqa: E402
from dclab_rnd.accounts import admin_login  # noqa: E402
from dclab_rnd.models import settings  # noqa: E402

PASSWORD = "a long admin password"
KEYS = {"ANTHROPIC_API_KEY": "test-anthropic", "OPENROUTER_API_KEY": "test-openrouter", "DCLAB_LLM_PROVIDER": "openrouter",
        "DCLAB_BLOCK_PROVIDERS": "", "DCLAB_MODEL": "", "OLLAMA_BASE_URL": "",
        # per-tier settings the switch must win over (as .env.dev sets them for make dev)
        "DCLAB_TIER_CHEAP_BASE_URL": "http://127.0.0.1:11434/v1", "DCLAB_TIER_CHEAP_MODEL": "qwen2.5-coder:1.5b",
        "DCLAB_TIER_STANDARD_MODEL": "", "DCLAB_TIER_STRONG_MODEL": ""}


class _Transport:
    def __init__(self, tier, purpose):
        self.tier = tier
        self.thinking = None

    def complete(self, messages, tools=None, max_tokens=None, **options):
        return {"content": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}}


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {**KEYS, "DCLAB_AGENT_HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def models(self):
        return {name: (settings.tier(name)["provider"], settings.tier(name)["model"]) for name in settings.TIERS}

    def test_parse(self):
        self.assertEqual(settings.parse_model("anthropic:claude-haiku-5-5"), ("anthropic", "claude-haiku-5-5"))
        self.assertEqual(settings.parse_model("ollama:qwen3.8:27b-mlx"), ("ollama", "qwen3.8:27b-mlx"))  # a tag's colon is kept
        for off in ("", None, "tiers", "off"):
            self.assertIsNone(settings.parse_model(off))
        for bad in ("claude-haiku-5-5", "openai:gpt-5", "anthropic:", ":x"):
            with self.assertRaises(ValueError):
                settings.parse_model(bad)

    def test_off_keeps_the_per_tier_settings(self):
        self.assertIsNone(settings.model_switch())
        self.assertEqual(settings.tier("cheap")["model"], "qwen2.5-coder:1.5b")

    def test_dclab_model_sets_every_tier_over_the_per_tier_settings(self):
        with mock.patch.dict(os.environ, {"DCLAB_MODEL": "anthropic:claude-haiku-5-5"}):
            self.assertEqual(set(self.models().values()), {("anthropic", "claude-haiku-5-5")})
            t = settings.tier("cheap")
            self.assertEqual((t["base_url"], t["api_key"], t["switched"]), ("https://api.anthropic.com", "test-anthropic", "env"))
            self.assertEqual(settings.public("strong")["switched"], "env")
            self.assertEqual(settings.served_model("home_intent"), "claude-haiku-5-5")
            self.assertEqual(settings.tier(settings.TUNED)["model"], "")  # the tuned model is never the switched one

    def test_the_control_switch_wins_over_dclab_model_and_is_turned_back(self):
        with mock.patch.dict(os.environ, {"DCLAB_MODEL": "anthropic:claude-haiku-5-5"}):
            control.set_values(self.home, model="openrouter:qwen/qwen3.8-flash")
            self.assertEqual(set(self.models().values()), {("openai", "qwen/qwen3.8-flash")})  # OpenRouter speaks chat completions
            self.assertEqual(settings.tier("standard")["api_key"], "test-openrouter")
            self.assertEqual(settings.model_switch()["source"], "switch")
            control.set_values(self.home, model="ollama:qwen3.8:27b-mlx")
            t = settings.tier("standard")
            self.assertEqual((t["base_url"], t["api_key"], t["reasoning_field"], t["max_tokens_floor"]),
                             ("http://127.0.0.1:11434/v1", "local", "reasoning", 8000))
            control.set_values(self.home, model=None)  # back to .env's
            self.assertEqual(settings.model_switch()["choice"], "anthropic:claude-haiku-5-5")
        with self.assertRaises(ValueError):
            control.set_values(self.home, model="gpt-5")

    def test_a_blocked_provider_is_unavailable_never_sent_its_key(self):
        with mock.patch.dict(os.environ, {"DCLAB_MODEL": "anthropic:claude-haiku-5-5", "DCLAB_BLOCK_PROVIDERS": "anthropic"}):
            t = settings.tier("standard")
            self.assertEqual((t["api_key"], t["blocked"]), ("", "anthropic"))

    def test_the_gateway_drops_a_callers_model_and_tier_shadows(self):
        from dclab_rnd.models.gateway import Gateway

        gw = Gateway(transport=_Transport)
        with mock.patch.dict(os.environ, {"DCLAB_MODEL": "anthropic:claude-haiku-5-5"}):
            client = gw.client("route_check", model="claude-opus-5-5")  # the lead agent's second reading names its own model
            self.assertEqual(client.model, "claude-haiku-5-5")
            routing = mock.Mock(get=lambda: {})
            gw.routing = routing
            with mock.patch("dclab_rnd.models.routing.route", return_value={"serve": "strong", "shadow": "cheap"}), \
                    mock.patch("dclab_rnd.models.routing.approved", return_value=True):
                self.assertEqual(gw.route("home_intent"), ("standard", None))
        client = gw.client("route_check", model="some-model")  # off: the caller's model is kept, as before
        self.assertEqual(client.model, "some-model")


class RouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from dclab_rnd.agentic.server import create_app

        self.home = Path(tempfile.mkdtemp())
        patcher = mock.patch.dict(os.environ, {**KEYS, "DCLAB_MODEL": "anthropic:claude-haiku-5-5"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(self.home))
        self.h = {"X-DCLab-Token": self.client.get("/api/config").json()["csrf"]}

    def test_the_control_tab_shows_and_changes_the_one_model(self):
        r = self.client.get("/api/admin/control").json()
        self.assertEqual((r["model"]["source"], r["model"]["serving"], r["model"]["env_default"]),
                         ("env", "claude-haiku-5-5", "anthropic:claude-haiku-5-5"))
        self.assertIn("anthropic:claude-sonnet-5-5", [c["value"] for c in r["model"]["choices"]])
        admin_login.set_login(self.home, "owner", PASSWORD)
        self.client.cookies.set(admin_login.COOKIE, admin_login.sign_in(self.home, "owner", PASSWORD))
        self.assertEqual(self.client.post("/api/admin/control", json={"model": "anthropic:claude-sonnet-5-5", "password": "wrong password!!"},
                                          headers=self.h).status_code, 403)
        self.assertEqual(self.client.post("/api/admin/control", json={"model": "gpt-5", "password": PASSWORD}, headers=self.h).status_code, 422)
        ok = self.client.post("/api/admin/control", json={"model": "anthropic:claude-sonnet-5-5", "password": PASSWORD}, headers=self.h)
        self.assertEqual(ok.status_code, 200, ok.text)
        r = self.client.get("/api/admin/control").json()  # the server's own workspace is read, not the default one
        self.assertEqual((r["model"]["source"], r["model"]["serving"]), ("switch", "claude-sonnet-5-5"))
        _, rows = self.client.app.state.services.audit.query(100, 0)
        self.assertIn("anthropic:claude-sonnet-5-5", [(r.get("detail") or {}).get("model") for r in rows if r.get("move") == "control_set"])


if __name__ == "__main__":
    unittest.main()
