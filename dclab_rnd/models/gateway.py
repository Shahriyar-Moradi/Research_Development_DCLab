"""The model gateway: every model request DCLab makes goes through here (package A1.1).

    gateway = Gateway(open_usage(home))
    client = gateway.client("home_agent", draft_id=...)      # None when no model serves that purpose
    client.complete(messages, tools) / client.stream(messages, tools, on_text=...)

A client has the same ``complete``/``stream`` shape as ``models.client.ChatClient``, so callers do not change. The
gateway adds what no caller should do by itself: the purpose decides the tier and the timeout; a rate limit, a
provider error or an unreachable endpoint is retried with backoff (a stream only before its first word reached the
user); and every request is written to the usage log with its tokens, time, attempts and outcome.

Money (A1.2): each request's cost comes from dclab_rnd/models/prices.py (never guessed; local endpoints are free), and a
request that would pass a run, project or workspace cap is refused before it is sent.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import json
import os
import threading
from datetime import datetime, timezone
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from . import prices, settings
from .client import ChatClient
from .usage import UsageLog, month_start, now

def _number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:  # a bad value: the server refuses to start and says why (Settings.problems); a script keeps the default
        return default


RETRIES = int(_number("DCLAB_MODEL_RETRIES", 2))  # attempts after the first, for transient failures only
BACKOFF = _number("DCLAB_MODEL_BACKOFF", 1.5)  # seconds, doubled after each attempt

# A call owns its cleanup before reserve() can acquire money. Context-local ownership also handles a deadline
# interrupting reserve's return/handoff, without releasing another concurrent call's reservation.
_RESERVATION_CLEANUPS: contextvars.ContextVar[Any] = contextvars.ContextVar("model_reservation_cleanups", default=None)
# 2026-12-08: when the request in flight began and when its first word came (a streamed one), kept with its exchange
_TIMING: contextvars.ContextVar[Any] = contextvars.ContextVar("model_request_timing", default=None)
_BUDGET_UPDATE_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("model_budget_update_depth", default=0)
_DEFERRED_DEADLINE: contextvars.ContextVar[bool] = contextvars.ContextVar("model_deferred_deadline", default=False)


def defer_request_deadline() -> bool:
    """A synchronous host's deadline handler defers expiration until the tiny lease transaction commits.

    Python-level deferral is necessary: masking SIGALRM on main alone cannot stop another OS thread from
    receiving a process alarm and scheduling Python's handler on main during that transaction.
    """
    if _BUDGET_UPDATE_DEPTH.get():
        _DEFERRED_DEADLINE.set(True)
        return True
    return False


@contextlib.contextmanager
def _atomic_budget_update():
    """Defer an alarm only across in-memory lease bookkeeping, never cap callbacks, I/O or model requests."""
    token = _BUDGET_UPDATE_DEPTH.set(_BUDGET_UPDATE_DEPTH.get() + 1)
    try:
        yield
    finally:
        _BUDGET_UPDATE_DEPTH.reset(token)
        if not _BUDGET_UPDATE_DEPTH.get() and _DEFERRED_DEADLINE.get():
            _DEFERRED_DEADLINE.set(False)
            raise TimeoutError("request deadline reached after budget bookkeeping")


def _timeout(t: dict[str, Any], p: settings.Purpose) -> float:
    """The purpose's seconds, or the tier's floor when it is longer (DCLAB_TIER_<TIER>_TIMEOUT: a slow local model)."""
    return max(float(p.timeout), float(t.get("timeout_floor") or 0))


def _transport(t: dict[str, Any], p: settings.Purpose) -> ChatClient:
    if t.get("provider") == "anthropic":
        from .anthropic_client import AnthropicClient

        return AnthropicClient(model=t["model"], base_url=t["base_url"], api_key=t["api_key"], timeout=_timeout(t, p), max_retries=0)
    client = ChatClient(model=t["model"], base_url=t["base_url"], api_key=t["api_key"], timeout=_timeout(t, p), max_retries=0,
                        reasoning_field=t.get("reasoning_field"), chat_template_kwargs=t.get("chat_template_kwargs"),
                        tool_arguments=t.get("tool_arguments") or "json", max_tokens_floor=t.get("max_tokens_floor"))
    if settings._host(str(t.get("base_url") or "")) == settings.OPENROUTER_HOST:
        client.thinking = None  # Bound._think() sets this to settings.thinking_for(purpose)
    return client


NO_EMBEDDINGS = ("anthropic",)  # providers that serve no embeddings: the embedding purpose is not offered on them


def user_cap(home=None) -> tuple[float | None, str | None]:
    """The signed-in person's monthly euro limit and id (package 10.6; 25.10: their own when the owner set one in the
    workspace in ``home``); (None, None) without accounts or a person."""
    from ..accounts.principal import current

    who = current()
    if who is None or not who.user_id:
        return None, None
    from .. import limits

    if not limits.on():
        return None, None
    return limits.user_monthly(who.user_id, home), who.user_id  # 25.10: their own limit when the owner set one


def workspace_cap(home: Any = None) -> float | None:
    """The workspace's monthly euro cap: DCLAB_WORKSPACE_MONTHLY_EUR when set (it wins), else the owner's cap on the Admin page's
    Control tab (``control.json``, A3), else none."""
    raw = os.environ.get("DCLAB_WORKSPACE_MONTHLY_EUR", "").strip()
    if raw:
        return float(raw)
    from .. import control

    return control.monthly_cap(home)


_PRIVATE: contextvars.ContextVar[bool] = contextvars.ContextVar("dclab_private_data", default=False)


@contextlib.contextmanager
def private_scope(private: bool = True) -> Iterator[None]:
    """Inside this scope no model is offered to any purpose: work on data the person said must not leave (package 16.13)."""
    token = _PRIVATE.set(bool(private) or _PRIVATE.get())
    try:
        yield
    finally:
        _PRIVATE.reset(token)


class Gateway:
    def __init__(self, usage: UsageLog | None = None, transport: Callable[[dict[str, Any], settings.Purpose], Any] = _transport,
                 sleep: Callable[[float], None] = time.sleep, project_cap: Callable[[str], float | None] | None = None,
                 routing: Any = None, shadows: Any = None, shadow_runner: Callable[[Callable[[], None]], None] | None = None,
                 clock: Callable[[], str] | None = None, project_private: Callable[[str], bool] | None = None):
        """``project_cap(project_id)`` returns a project's monthly euro cap (the wizard's budget) or None. ``routing``
        (models/routing.py) moves a purpose to another tier or names a shadow; ``shadows`` (models/shadow.py) logs how
        the shadow's answers compare; ``shadow_runner`` runs a shadow request (a background thread unless a test runs it
        in line); ``clock`` stamps the shadow rows."""
        self.usage, self.transport, self.sleep, self.project_cap = usage, transport, sleep, project_cap
        self.project_private = project_private  # 16.13: a project whose data must not leave never gets a model, from any caller
        self.routing, self.shadows, self.clock = routing, shadows, clock or now
        self.shadow_runner = shadow_runner or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self._lock, self._held = threading.Lock(), {}  # euros held by requests in flight, per project ("p:<id>") and workspace ("w")

    def purpose_cap(self, purpose: str | None) -> float | None:
        """A role's own monthly cap (21.4, set in the routing by a reviewer), or None."""
        if not purpose or self.routing is None:
            return None
        from . import routing as model_routing

        try:
            return model_routing.cap(self.routing.get(), purpose)
        except Exception:  # noqa: BLE001 - an unreadable routing keeps the other caps
            return None

    def reserve(self, project_id: str | None, run: "Bound | None", estimate: float | None,
                purpose: str | None = None) -> tuple[str | None, Callable[[], None]]:
        """Before a request: refuse it if it could pass a cap, otherwise hold its upper-bound cost until it ends.

        Returns (refusal or None, release). The check and the hold happen under one lock, so requests sent at the
        same time cannot together pass a cap. A model without a price (estimate None) cannot be stopped in euros.
        """
        nothing = lambda: None  # noqa: E731
        stopped = self.stopped(run)
        if stopped:
            return stopped, nothing
        if estimate is None:
            return self.refusal(project_id, run, purpose), nothing  # only "already over" can be said without a price
        with self._lock:
            if run is not None and run.run_limit_eur is not None and run.spent_eur + run.reserved_eur + estimate > run.run_limit_eur:
                left = max(0.0, run.run_limit_eur - run.spent_eur - run.reserved_eur)
                return (f"this run has used its budget: €{run.spent_eur:.2f} of €{run.run_limit_eur:.2f}, €{left:.2f} left; "
                        f"the next request could cost up to €{estimate:.2f}"), nothing
            keys = []
            since = month_start() if self.usage is not None else None
            cap = self.project_cap(project_id) if (project_id and self.project_cap) else None
            if cap is not None and since:
                spent = self.usage.spent(since, project_id) + self._held.get("p:" + project_id, 0.0)
                if spent + estimate > cap:
                    return (f"this project has used its budget: €{spent:.2f} of €{cap:.2f} this month, €{max(0.0, cap - spent):.2f} left; "
                            f"the next request could cost up to €{estimate:.2f}. Raise the project's budget or wait for next month"), nothing
                keys.append("p:" + project_id)
            pcap = self.purpose_cap(purpose)
            if pcap is not None and since:
                spent = self.usage.spent(since, purpose=purpose) + self._held.get("r:" + purpose, 0.0)
                if spent + estimate > pcap:
                    return (f"{purpose} has used its monthly budget: €{spent:.2f} of €{pcap:.2f}, €{max(0.0, pcap - spent):.2f} left; "
                            "a reviewer raises the role's cap on the Models page"), nothing
                keys.append("r:" + purpose)
            wcap = workspace_cap(getattr(self, "home", None))
            if wcap is not None and since:
                spent = self.usage.spent(since) + self._held.get("w", 0.0)
                if spent + estimate > wcap:
                    return (f"the workspace has used its monthly budget: €{spent:.2f} of €{wcap:.2f}, €{max(0.0, wcap - spent):.2f} left"), nothing
                keys.append("w")
            ucap, uid = user_cap(getattr(self, "home", None))
            if ucap is not None and since:
                spent = self.usage.spent(since, user_id=uid) + self._held.get("u:" + uid, 0.0)
                if spent + estimate > ucap:
                    return (f"you have used your monthly model budget: €{spent:.2f} of €{ucap:.2f}, €{max(0.0, ucap - spent):.2f} left; "
                            "it resets on the 1st, or the owner raises your limit (Admin, budgets)"), nothing
                keys.append("u:" + uid)
            with _atomic_budget_update():
                active = False

                def release() -> None:
                    nonlocal active
                    with self._lock, _atomic_budget_update():
                        if not active:
                            return
                        for key in keys:
                            self._held[key] = max(0.0, self._held.get(key, 0.0) - estimate)
                        if run is not None:
                            run.reserved_eur = max(0.0, run.reserved_eur - estimate)
                        active = False

                cleanups = _RESERVATION_CLEANUPS.get()
                if cleanups is not None:
                    cleanups.append(release)
                for key in keys:
                    self._held[key] = self._held.get(key, 0.0) + estimate
                if run is not None:
                    run.reserved_eur += estimate
                active = True
        return None, release

    def stopped(self, run: "Bound | None" = None) -> str | None:
        """A3 (2026-11-03): the owner stopped live model calls for this workspace (the Admin page's Control tab, ``control.json`` in
        the gateway's own workspace). Checked before every request, so a client built earlier (an intern's session) stops too;
        a model on this machine is never stopped."""
        from .. import control

        if control.live_allowed(getattr(self, "home", None)):
            return None
        base = str((getattr(run, "tier", None) or {}).get("base_url") or "")
        if base and settings.is_local(base):
            return None
        return "live model calls are stopped on the Admin page (Control): the rules answer instead"

    def refusal(self, project_id: str | None, run: "Bound | None" = None, purpose: str | None = None) -> str | None:
        """The cap is already reached (used where no estimate is possible: an unpriced model, a client the gateway does not send for)."""
        stopped = self.stopped(run)
        if stopped:
            return stopped
        if run is not None and run.run_limit_eur is not None and run.run_limit_eur > 0 and run.spent_eur >= run.run_limit_eur:
            return f"this run has used its budget: €{run.spent_eur:.2f} of €{run.run_limit_eur:.2f}"
        if self.usage is None:
            return None
        since = month_start()
        cap = self.project_cap(project_id) if (project_id and self.project_cap) else None
        if cap is not None and self.usage.spent(since, project_id) >= cap > 0:
            return f"this project has used its budget of €{cap:.2f} this month. Raise the project's budget or wait for next month"
        pcap = self.purpose_cap(purpose)
        if pcap is not None and self.usage.spent(since, purpose=purpose) >= pcap:
            return f"{purpose} has used its monthly budget of €{pcap:.2f}"
        wcap = workspace_cap(getattr(self, "home", None))
        if wcap is not None and self.usage.spent(since) >= wcap > 0:
            return f"the workspace has used its monthly budget of €{wcap:.2f}"
        ucap, uid = user_cap(getattr(self, "home", None))
        if ucap is not None and self.usage.spent(since, user_id=uid) >= ucap > 0:
            return f"you have used your monthly model budget of €{ucap:.2f}"
        return None

    def _tier_ready(self, name: str) -> bool:
        if not settings.tier(name)["api_key"]:
            return False
        if self.transport is _transport and os.environ.get("DCLAB_NO_LIVE_MODELS") == "1":
            return False
        return self.transport is not _transport or settings.public(name)["available"]

    def route(self, purpose: str) -> tuple[str, str | None]:
        """The tier that serves a purpose now and the tier that shadows it (A6.4). A routed tier that cannot answer
        falls back to the purpose's own: a switch never leaves a purpose without its model."""
        own = settings.purpose(purpose).tier
        entry = {"shadow": None, "serve": None}
        approved = False
        if self.routing is not None:
            try:
                from .routing import NOT_ROUTED, approved as is_approved, route

                if purpose not in NOT_ROUTED:
                    entry = route(self.routing.get(), purpose)
                    approved = is_approved(entry)
            except Exception:  # noqa: BLE001 — unreadable routing: the purpose keeps its own tier and no shadow
                pass
        # the routed tier serves only while it is the model the reviewer approved, and only while it can answer
        serve = entry["serve"] if entry["serve"] in settings.ROUTABLE and approved and self._tier_ready(entry["serve"]) else own
        shadow = entry["shadow"]
        if settings.model_switch() is not None:
            # 2026-12-05: one model serves every call. Every tier is that model now, so a tier shadow would ask it twice; the
            # owner's tuned model may still shadow (logged, never used), never serve
            serve = own
            shadow = shadow if shadow == settings.TUNED else None
        if shadow == serve or shadow not in settings.ROUTABLE or not self._tier_ready(shadow) or not settings.public(shadow)["local"]:
            shadow = None
        return serve, shadow

    def available(self, purpose: str) -> bool:
        """A model serves this purpose: its tier has a key, and the SDK is installed (or a test supplies the transport).
        With DCLAB_NO_LIVE_MODELS=1 (set in every test process by tests/run_parallel.py, by every make gate that runs tests and by make product-e2e) no live endpoint serves
        anything, whatever .env says: tests use scripted transports only."""
        serve = self.route(purpose)[0]
        if purpose == "embedding" and settings.tier(serve).get("provider") in NO_EMBEDDINGS:
            return False  # evidence search keeps its lexical method
        return self._tier_ready(serve)

    def client(self, purpose: str, *, project_id: str | None = None, draft_id: str | None = None, model: str | None = None) -> "Bound | None":
        """A client for one purpose, or None when no model serves it (callers then take their deterministic path).
        ``model`` replaces the tier's model on the same endpoint (a command-line choice); the usage log records it."""
        p = settings.purpose(purpose)
        if model and purpose not in ("embedding", "memory_embedding") and settings.model_switch() is not None:
            model = None  # 2026-12-05: the owner's one model answers every call; a caller's own model name is not sent
        private = bool(project_id and self.project_private and self.project_private(project_id))
        if _PRIVATE.get() or private:
            return None  # private data (a confidential brief, 16.13): no purpose gets a model; callers take their deterministic path
        if purpose == "memory_embedding":  # 35.5: served only by the local embedding model, on this machine, or by nothing
            local = settings.embedding_tier()
            if local is None or (self.transport is _transport and os.environ.get("DCLAB_NO_LIVE_MODELS") == "1"):
                return None
            return Bound(self, purpose, p, {**local, "model": model} if model else local, project_id, draft_id, model)
        if not self.available(purpose):
            return None
        return Bound(self, purpose, p, None, project_id, draft_id, model)

    def record(self, purpose: str, model: str, usage: dict[str, Any] | None, seconds: float, attempts: int, outcome: str,
               project_id: str | None = None, draft_id: str | None = None, prompt: str | None = None, base_url: str | None = None,
               tier: str | None = None, source: dict[str, str] | None = None) -> float | None:
        """Write one usage entry. Clients that cannot be routed through the gateway (the campaign agent's NOOA client)
        call this after each request, so every request is still counted. ``tier`` is the tier that answered (a routed
        purpose's), the purpose's own by default. ``source`` is who served it (``source_of``: the bound tier's, which a fixed tier or
        a model override can make differ from the configured one); by default read from the endpoint written on the row."""
        p = settings.purpose(purpose)
        tier = tier or p.tier
        public = settings.public(tier)
        if base_url:  # a client the gateway does not send for (NOOA) names where its request went
            public = {**public, "endpoint": settings._host(base_url), "local": settings.is_local(base_url)}
        tokens_in, tokens_out = int((usage or {}).get("input_tokens") or 0), int((usage or {}).get("output_tokens") or 0)
        read, write = int((usage or {}).get("cache_read_tokens") or 0), int((usage or {}).get("cache_write_tokens") or 0)
        try:
            eur, basis = prices.cost(model, public["local"], tokens_in, tokens_out, cache_read=read, cache_write=write,
                                     cache_write_1h=int((usage or {}).get("cache_write_1h_tokens") or 0),
                                     provider_cost=(usage or {}).get("provider_cost"))
        except ValueError:  # a broken price file: the answer is kept and the request counted in tokens
            eur, basis = None, "no price"
        from .. import agent_metrics  # the agents' ledger: one line per request, whatever the usage log is

        agent_metrics.emit(purpose, "request_ok", 1.0 if outcome == "ok" else 0.0, model=model, run=draft_id or project_id,
                           extra={"seconds": round(seconds, 2), "cost_eur": eur, "tokens_in": tokens_in, "tokens_out": tokens_out, "attempts": attempts,
                                  "outcome": outcome}, home=getattr(self, "home", None))
        if self.usage is None:
            return eur
        try:
            from .. import observe as _obs  # B4: the model request's span says what it cost (names and numbers only)

            _obs.annotate(**{"dclab.purpose": purpose, "dclab.tier": tier, "gen_ai.request.model": model, "gen_ai.usage.input_tokens": tokens_in,
                             "gen_ai.usage.output_tokens": tokens_out, "gen_ai.usage.cost": eur, "dclab.outcome": outcome,
                             "dclab.seconds": round(seconds, 3), "dclab.attempts": attempts, "langfuse.observation.type": "generation",
                             "langfuse.observation.model.name": model})
            self.usage.record({"at": now(), "purpose": purpose, "tier": tier, "model": model, "endpoint": public["endpoint"],
                               "project_id": project_id, "draft_id": draft_id, "input_tokens": tokens_in, "output_tokens": tokens_out,
                               "seconds": round(seconds, 2), "attempts": attempts, "outcome": outcome,
                               "prompt": prompt if _text_kept() else None, "cost_eur": eur, "cost_basis": basis,
                               "cache_read_tokens": read or None, "cache_write_tokens": write or None,
                               **(source or source_of(public["endpoint"], bool(public["local"]), model))})  # 2026-11-11: who served it
            from .. import observe

            observe.observe_model(purpose, str(tier), outcome, tokens_in or 0, tokens_out or 0, eur)  # 12.4: model usage counters
        except Exception:  # noqa: BLE001 — a usage row that cannot be written must not lose the answer
            pass
        return eur

    def check(self, purpose: str, model: str, passed: bool, reason: str = "", tier: str | None = None) -> None:
        """Record whether a model's output passed the code that checks it (never the output itself)."""
        from .. import agent_metrics

        agent_metrics.emit(purpose, "output_check", 1.0 if passed else 0.0, model=model, ref=(reason or "")[:120] or None, home=getattr(self, "home", None))
        if self.usage is None:
            return
        try:
            self.usage.record_check({"at": now(), "purpose": purpose, "tier": tier or settings.purpose(purpose).tier, "model": model,
                                     "passed": bool(passed), "reason": (reason or "")[:300] or None})
        except Exception:  # noqa: BLE001 — a check that cannot be logged must not change the answer
            pass
        try:  # 23.10: and an event, joined to the request whose reply it judged
            from ..experience import hooks

            hooks.from_model_check(purpose, tier or settings.purpose(purpose).tier, model, bool(passed), reason)
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> dict[str, Any]:
        """What the pages show: tiers without keys, purposes with what they may see, usage, and models that keep failing."""
        routes = {k: self.route(k) for k in settings.PURPOSES}
        doc = {}
        if self.routing is not None:
            try:
                doc = self.routing.get()
            except Exception:  # noqa: BLE001
                doc = {}
        from .routing import NOT_ROUTED, approved as is_approved, route as routed
        rows = []
        if self.shadows is not None:
            from .shadow import agreement
            try:
                rows = agreement(self.shadows.rows())
            except Exception:  # noqa: BLE001
                rows = []
        return {"tiers": [settings.public(t) for t in settings.TIERS], "tuned": settings.public(settings.TUNED),
                "purposes": [{"purpose": k, "tier": v.tier, "timeout": v.timeout, "may_see": v.may_see, "cell_values": v.cell_values,
                              "serving": routes[k][0], "shadow": routes[k][1], "routing": routed(doc, k), "routable": k not in NOT_ROUTED,
                              "approval_holds": is_approved(routed(doc, k)) if routed(doc, k)["serve"] else None}
                             for k, v in settings.PURPOSES.items()],
                "agreement": rows, "routing_history": (doc.get("history") or [])[-20:],
                "usage": self.usage.totals() if self.usage else None,
                "failing": self.usage.failing(month_start()) if self.usage else []}



TRANSPORT_DECIDES = "no setting: the transport decides"  # an OpenAI-style local client that may still return reasoning

# 2026-11-11 (the move to OpenRouter Qwen): what a kept reasoning text is depends on who returned it. Claude's API returns a
# summary of its thinking; OpenRouter and a local model return an open model's reasoning itself, raw. The label says which.
THINKING_LABELS = {
    "anthropic": "API thinking summary",
    "openrouter": "model reasoning (raw, as returned by OpenRouter)",
    "local": "model reasoning (raw, as returned by the local model)",
}
OPENROUTER_SUMMARY_LABEL = "API thinking summary (via OpenRouter)"  # a closed model's summary relayed by OpenRouter
OTHER_THINKING_LABEL = "model reasoning (as returned by the endpoint)"
# vendors on OpenRouter whose models are not open weights: their answers are a commercial model's, wherever they are served
_CLOSED_VENDORS = ("anthropic/", "openai/", "google/gemini", "x-ai/", "cohere/", "amazon/", "perplexity/", "inflection/")
# families on OpenRouter filed as open weights. Qwen is the owner's decision of 2026-11-11 (plan: "OpenRouter Qwen →
# open_weights_model (hosted)"); its licence is checked before any fine-tune. Any other OpenRouter model is "unknown" until named here.
_OPEN_FAMILIES = ("qwen/", "meta-llama/", "deepseek/", "google/gemma", "microsoft/phi", "openai/gpt-oss", "allenai/", "nvidia/")


def source_of(host: str, local: bool, model: str | None = None) -> dict[str, str]:
    """Who served a request and what kind of source its words are, from the endpoint's host (never the model name alone):
    ``provider`` is anthropic, openrouter, openai, openai_compatible (another hosted endpoint), local or unknown (no endpoint);
    ``source_class`` is commercial_model, open_weights_model or unknown. On OpenRouter the model's vendor decides the class:
    a closed vendor's (``anthropic/…``, ``openai/…`` but not ``openai/gpt-oss…``) is a commercial model, a family in
    ``_OPEN_FAMILIES`` is open weights, any other is unknown (never filed as open weights by default)."""
    host = str(host or "").split(":")[0].lower()
    if local:
        return {"provider": "local", "source_class": "open_weights_model"}
    if not host or host == "not set":
        return {"provider": "unknown", "source_class": "unknown"}
    if host == settings.ANTHROPIC_HOST:
        return {"provider": "anthropic", "source_class": "commercial_model"}
    if host == settings.OPENROUTER_HOST:
        name = str(model or "").lower()
        if name.startswith(_OPEN_FAMILIES):
            kind = "open_weights_model"
        elif name.startswith(_CLOSED_VENDORS):
            kind = "commercial_model"
        else:
            kind = "unknown"
        return {"provider": "openrouter", "source_class": kind}
    if host == "api.openai.com":
        return {"provider": "openai", "source_class": "commercial_model"}
    return {"provider": "openai_compatible", "source_class": "unknown"}


def thinking_label(source: dict[str, str], reasoning_details: Any = None) -> str:
    """What a kept thinking text is. On OpenRouter a closed model's text, or one OpenRouter marks ``reasoning.summary``, is a
    summary; an open model's ``reasoning.text`` is raw."""
    if source.get("provider") == "openrouter":
        kinds = {str(d.get("type") or "") for d in reasoning_details or [] if isinstance(d, dict)}
        if source.get("source_class") == "commercial_model" or ("reasoning.summary" in kinds and "reasoning.text" not in kinds):
            return OPENROUTER_SUMMARY_LABEL
    return THINKING_LABELS.get(source.get("provider", ""), OTHER_THINKING_LABEL)


def _source_of_tier(tier: dict[str, Any] | None, model: str | None) -> dict[str, str]:
    base_url = str((tier or {}).get("base_url") or "")
    if not base_url:
        return source_of("", False, model)
    return source_of(settings._host(base_url), settings.is_local(base_url, (tier or {}).get("name")), model)


def _asked_of(transport: Any) -> str | None:
    """The thinking setting a request carried, for its kept exchange: the transport's ``thinking`` (None: off), or
    TRANSPORT_DECIDES for a transport with no such setting; None when no transport was made (the call never ran)."""
    if transport is None:
        return None
    if not hasattr(transport, "thinking"):
        return TRANSPORT_DECIDES
    value = getattr(transport, "thinking", None)
    return value if isinstance(value, str) or value is None else str(value)

MORE_ROOM_MAX = int(_number("DCLAB_RETRY_MAX_TOKENS", 32000))  # the largest limit a request is sent again with after an empty, cut answer


def empty_cut(out: Any) -> bool:
    """An answer that is no answer: cut at its limit with no word and no tool call (the limit went to the thinking)."""
    return (isinstance(out, dict) and str(out.get("finish_reason") or "").lower() in ("length", "max_tokens", "max_output_tokens")
            and not str(out.get("content") or "").strip() and not out.get("tool_calls"))


def more_room(max_tokens: int | None) -> int | None:
    """The limit to ask again with: four times the first, at least 8,000 more, never above MORE_ROOM_MAX; None when there is none to add."""
    if not isinstance(max_tokens, int) or max_tokens >= MORE_ROOM_MAX:
        return None
    return min(MORE_ROOM_MAX, max(4 * max_tokens, max_tokens + 8000))


class Bound:
    def __init__(self, gateway: Gateway, purpose: str, p: settings.Purpose, tier: dict[str, Any] | None, project_id: str | None,
                 draft_id: str | None, model: str | None = None, fixed: bool = False):
        self.gateway, self.purpose, self.p, self.project_id, self.draft_id, self._model_override = gateway, purpose, p, project_id, draft_id, model
        # 2026-11-15: a client built for one tier (a judge of another family than the arms) was moved to the purpose's routed
        # tier on its first request, silently, whenever the tier's name was not the routed one. ``fixed`` keeps it where it was put.
        self._fixed = bool(fixed and tier is not None)
        # 37.6: a caller that knows whether this request holds cell values says so (True/False); None keeps the purpose's rule.
        # A purpose allowed cells only when a tool brings them (the lead agent's query) keeps its other requests whole.
        self.request_cells: bool | None = None
        self.tier, self._shadow_tier, self._serving = {}, None, None
        if tier is not None:  # a fixed tier (older callers); otherwise the routing decides before each request
            self.tier, self._serving = tier, tier["name"]
            self.model, self._transport = tier["model"], gateway.transport(tier, p)
            self._think()
        else:
            self._route()
        self.run_limit_eur: float | None = None  # a cap for one run (an intern session); set by the caller
        self.spent_eur = 0.0  # what this run has cost so far (the intern restores it from the session before each request)
        self.reserved_eur = 0.0

    def _route(self) -> None:
        """Follow the workspace's routing (A6.4): a long-lived client (the intern's) moves when a person moves the purpose."""
        if self._serving == settings.EMBEDDING_LOCAL:  # 35.5: the local embedding model is the purpose's own; routing never moves it
            return
        if getattr(self, "_fixed", False):
            return
        serve, shadow = self.gateway.route(self.purpose)
        if serve != self._serving:
            tier = settings.tier(serve)
            self.tier = {**tier, "model": self._model_override} if self._model_override else tier
            self.model, self._transport, self._serving = self.tier["model"], self.gateway.transport(self.tier, self.p), serve
            self._think()
        self._shadow_tier = settings.tier(shadow) if shadow else None

    def _think(self) -> None:
        """Ask for the model's thinking where this purpose's runs become training data (the transport keeps a choice
        already made, the twin lane's own); the exchange kept whole then holds it."""
        if hasattr(self._transport, "thinking") and getattr(self._transport, "thinking", None) is None:
            try:
                self._transport.thinking = settings.thinking_for(self.purpose)
            except Exception:  # noqa: BLE001 - a transport that will not take it answers without thinking
                pass

    def output(self, passed: bool, reason: str = "") -> None:
        """The caller's verdict on this client's last answer: it passed the code that checks it, or why not."""
        self.gateway.check(self.purpose, self.model, passed, reason, self.tier.get("name"))

    def _shadow(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int | None, out: dict[str, Any]) -> None:
        """Send a copy of the request to the shadow, after the served model answered, and log how they compare. The
        shadow's reply goes nowhere else: not to the caller, not to the validator, not into any budget."""
        shadow, gateway = self._shadow_tier, self.gateway
        if shadow is None or gateway.shadows is None:
            return
        snapshot, served = copy.deepcopy(messages), {"tier": self.tier.get("name"), "model": self.model}
        cells = self.request_cells  # 37.6: as it was when this request was sent, never as a later request set it
        offered = {str((t.get("function") or t).get("name")) for t in tools or [] if isinstance(t, dict)}
        project_id, draft_id = self.project_id, self.draft_id

        def run() -> None:
            from .shadow import compare

            started, reply, outcome, transport = time.monotonic(), None, "ok", None
            try:
                transport = gateway.transport(shadow, self.p)
                if hasattr(transport, "thinking") and getattr(transport, "thinking", None) is None:
                    transport.thinking = settings.thinking_for(self.purpose)  # a shadow thinks as the served model does
                reply = transport.complete(snapshot, tools, max_tokens)
            except Exception as error:  # noqa: BLE001 — a shadow that fails is a row, never an error for the caller
                outcome = f"error: {type(error).__name__}"
            usage = (reply or {}).get("usage") or {}
            # the owner (2026-10-28): every model's thinking is kept for training, a shadow's too: its own exchange line, marked
            # shadow, by the same rule as the served model's (whole when shown no cells; the comparison log stays numbers only)
            import secrets as _secrets

            self._keep_exchange("mr" + _secrets.token_hex(8), snapshot, reply, outcome, tools, shadow=shadow,
                                asked=_asked_of(transport), cells=cells)
            try:
                gateway.shadows.record({"at": gateway.clock(), "purpose": self.purpose, "primary_tier": served["tier"], "primary_model": served["model"],
                                        "shadow_tier": shadow["name"], "shadow_model": shadow["model"], "project_id": project_id, "draft_id": draft_id,
                                        **compare(out, reply, offered), "outcome": outcome, "seconds": round(time.monotonic() - started, 2),
                                        "input_tokens": int(usage.get("input_tokens") or 0), "output_tokens": int(usage.get("output_tokens") or 0)})
            except Exception:  # noqa: BLE001
                pass
        try:
            gateway.shadow_runner(run)
        except Exception:  # noqa: BLE001
            pass

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, max_tokens: int | None = 1800,
                 *, single_attempt: bool = False, timeout_seconds: float | None = None,
                 require_price: bool = False, max_total_tokens: int | None = None, **options: Any) -> dict[str, Any]:
        """Strict bounds are opt-in; existing callers retain retries and shadowing.

        A single attempt also disables transport compatibility retries and shadow requests. A request timeout
        goes to the SDK without changing a shared transport. Callers must refuse a response arriving late.
        """
        if timeout_seconds is not None:
            import math

            if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise ValueError("timeout_seconds must be positive and finite")
            options["timeout"] = timeout_seconds
        if single_attempt:
            options["_single_attempt"] = True
        self._route()
        snapshot = copy.deepcopy(messages) if self._shadow_tier and not single_attempt else None
        from .. import observe

        with observe.span(name="model_request"):  # 23.11: a model request is a span of the trace it was made in; its event carries the ids
            out = self._call(lambda: self._transport.complete(messages, tools, max_tokens, **options), messages,
                             can_retry=lambda: not single_attempt, max_tokens=max_tokens, tools=tools,
                             require_price=require_price, max_total_tokens=max_total_tokens, request_options=options)
            more = more_room(max_tokens) if empty_cut(out) and not single_attempt and max_total_tokens is None else None
            if more:
                # 2026-11-15: the thinking used the whole limit and no word of the answer came (37 times in one day, each kept
                # as "ok"). Asked once more with room for both, the same thinking effort; both requests are kept and counted.
                first = out
                said = {"limit": max_tokens, "again_with": more, "first_output_tokens": (first.get("usage") or {}).get("output_tokens")}

                def again() -> dict[str, Any]:
                    answer = self._transport.complete(messages, tools, more, **options)
                    if isinstance(answer, dict):
                        answer["retried_after_empty"] = said  # on the answer before it is kept, so the kept exchange says it too
                    return answer

                try:
                    out = self._call(again, messages, can_retry=lambda: True, max_tokens=more, tools=tools,
                                     require_price=require_price, max_total_tokens=None, request_options=options)
                except RuntimeError as error:  # a cap refuses the larger request: the caller gets the empty answer it had, as before
                    if not str(error).startswith("BudgetExceeded"):
                        raise
                    out = {**first, "retry_refused": str(error)[:200]}
        if snapshot is not None:
            self._shadow(snapshot, tools, max_tokens, out)
        return out

    def embed(self, texts: list[str]) -> dict[str, Any]:
        """Embeddings through the same door as every other request: routed, capped, retried and counted in the usage log."""
        self._route()
        messages = [{"role": "user", "content": t} for t in texts]
        from .. import observe

        with observe.span(name="embedding_request"):  # 23.11: an embedding request is a span of its own, like a completion
            return self._call(lambda: self._transport.embed(texts), messages, can_retry=lambda: True, max_tokens=1)

    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, max_tokens: int | None = 1800, on_text=None) -> dict[str, Any]:
        self._route()
        heard = threading.Event()

        def relay(delta: str) -> None:
            heard.set()
            timing = _TIMING.get()
            if timing is not None and "first_token_s" not in timing:  # the wait before the first word: the thinking, mostly
                timing["first_token_s"] = round(time.monotonic() - timing["mono"], 3)
            if on_text:
                on_text(delta)
        send = getattr(self._transport, "stream", None)
        if send is None:  # a transport without streaming: answer whole, then hand the text over in one piece
            out = self.complete(messages, tools, max_tokens)
            if on_text and out.get("content"):
                on_text(out["content"])
            return out
        snapshot = copy.deepcopy(messages) if self._shadow_tier else None
        # once a word has reached the user a retry would repeat it, so only a stream that sent nothing is retried
        from .. import observe

        with observe.span(name="model_stream"):  # 23.11: a streamed request is a span of its own: two streams of one turn are two spans, not the turn's
            out = self._call(lambda: send(messages, tools, max_tokens, on_text=relay), messages, can_retry=lambda: not heard.is_set(),
                             max_tokens=max_tokens, tools=tools, streamed=True)
            more = more_room(max_tokens) if empty_cut(out) and not heard.is_set() else None
            if more:  # as complete(): the thinking used the whole limit and no word came, so nothing was heard: asked once more with room
                first = out
                said = {"limit": max_tokens, "again_with": more, "first_output_tokens": (first.get("usage") or {}).get("output_tokens")}

                def again() -> dict[str, Any]:
                    answer = send(messages, tools, more, on_text=relay)
                    if isinstance(answer, dict):
                        answer["retried_after_empty"] = said
                    return answer

                try:
                    out = self._call(again, messages, can_retry=lambda: not heard.is_set(), max_tokens=more, tools=tools, streamed=True)
                except RuntimeError as error:  # a cap refuses the larger request: the caller gets the empty answer it had
                    if not str(error).startswith("BudgetExceeded"):
                        raise
                    out = {**first, "retry_refused": str(error)[:200]}
        if snapshot is not None:
            self._shadow(snapshot, tools, max_tokens, out)  # the shadow answers whole, after the user has the served answer
        return out

    def _call(self, send: Callable[[], dict[str, Any]], messages: list[dict[str, Any]], can_retry: Callable[[], bool],
              max_tokens: int | None = None, tools: list[dict[str, Any]] | None = None,
              require_price: bool = False, max_total_tokens: int | None = None,
              request_options: dict[str, Any] | None = None, streamed: bool = False) -> dict[str, Any]:
        cleanups: list[Callable[[], None]] = []
        token = _RESERVATION_CLEANUPS.set(cleanups)
        clock = _TIMING.set({"started_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "mono": time.monotonic(),
                             **({"streamed": True} if streamed else {})})
        try:
            return self._reserved_call(send, messages, can_retry, max_tokens, tools, require_price, max_total_tokens, request_options)
        finally:
            _TIMING.reset(clock)
            _RESERVATION_CLEANUPS.reset(token)
            for release in reversed(cleanups):
                release()

    def _reserved_call(self, send: Callable[[], dict[str, Any]], messages: list[dict[str, Any]], can_retry: Callable[[], bool],
                       max_tokens: int | None, tools: list[dict[str, Any]] | None,
                       require_price: bool, max_total_tokens: int | None,
                       request_options: dict[str, Any] | None = None) -> dict[str, Any]:
        started, attempts, delay = time.monotonic(), 0, BACKOFF
        try:
            # the earlier turns' reasoning goes back to the server under its field (D2), so it is in the prompt's size too
            chars = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or [], default=str))
                        + sum(len(str(m.get(field) or "")) for field in settings.REASONING_FIELDS) for m in messages) + len(json.dumps(tools or []))
            if require_price:
                # Strict callers reserve at least one input token per UTF-8 byte, rather than the usual chars/3
                # estimate. The pricing helper divides by three; multiply here to keep that conservative bound.
                chars = 3 * len(json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False).encode())
            limit = self._transport.effective_max_tokens(max_tokens, request_options or {}) if hasattr(self._transport, "effective_max_tokens") else max_tokens
            if max_total_tokens is not None and (limit is None or limit > max_total_tokens):
                raise ValueError("the transport's output and thinking exceed the token budget")
            # the thinking's room counts too (the review of 2026-10-28): every purpose now thinks, and a cap that read only the
            # reply's limit let several calls in flight overshoot it
            estimate = prices.estimate(self.model, settings.public(self.tier.get("name") or self.p.tier)["local"], chars, limit)
            if require_price and estimate is None:
                raise ValueError("price not configured; the request's euro cap cannot be enforced")
            refusal, release = self.gateway.reserve(self.project_id, self, estimate, self.purpose)
        except ValueError as error:  # a broken price file: nothing is sent until it is fixed
            refusal, release = str(error), (lambda: None)
        if refusal:  # checked before sending: nothing reaches the provider
            self._record(messages, None, 0.0, 0, f"refused: {refusal}", tools)
            error = RuntimeError(f"BudgetExceeded: {refusal}")
            error.transient = False  # type: ignore[attr-defined]
            raise error
        try:
            return self._send(send, messages, can_retry, started, tools)
        finally:
            release()

    def _send(self, send: Callable[[], dict[str, Any]], messages: list[dict[str, Any]], can_retry: Callable[[], bool], started: float,
              tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        attempts, delay = 0, BACKOFF
        while True:
            attempts += 1
            try:
                out = send()
            except TimeoutError:
                self._record(messages, None, time.monotonic() - started, attempts, "request deadline reached", tools)
                raise
            except RuntimeError as error:
                transient = bool(getattr(error, "transient", False))
                if transient and attempts <= RETRIES and can_retry():
                    self.gateway.sleep(max(delay, float(getattr(error, "retry_after", 0) or 0)))  # a rate limit that names its wait is waited for
                    delay *= 2
                    continue
                self._record(messages, None, time.monotonic() - started, attempts, str(error).split(": ", 1)[-1][:200], tools)
                raise
            except Exception as error:  # noqa: BLE001 - anything else a transport raises: the request is recorded before it is raised
                self._record(messages, None, time.monotonic() - started, attempts, f"{type(error).__name__}: the request failed"[:200], tools)
                raise
            if isinstance(out, dict):  # a request the provider refused before the client sent it again counts as an attempt
                attempts += int(out.pop("refused_attempts", 0) or 0)
            self._record(messages, out, time.monotonic() - started, attempts, "ok", tools)
            return out

    def _keep_exchange(self, request_id: str, messages: list[dict[str, Any]], out: dict[str, Any] | None, outcome: str,
                       tools: list[dict[str, Any]] | None = None, shadow: dict[str, Any] | None = None, asked: Any = ...,
                       cells: Any = ..., timing: dict[str, Any] | None = None) -> None:
        """32.10: the whole exchange kept, never cut: every message as sent, the reply, its tool calls and the model's thinking, one
        line in ``<workspace>/model_exchanges/YYYY/MM/DD.jsonl`` (the store's model_requests keeper keeps it). Where the workspace
        keeps no model text, or the purpose was shown cell values, only its shape is kept (sizes, tokens, whether it thought).
        D2 (2026-10-23): the tools offered too, their names and a hash always, their schemas whole with a whole exchange, so a
        model trained on the record learns what it could call at that moment. ``thinking_asked`` is the thinking setting the
        request carried (the served transport's, or ``asked`` for a shadow), so an empty ``thinking`` reads as "asked, the
        model did not think" or "never asked" (live HyperAck run, 2026-10-28: home_agent and leakage_review kept none)."""
        from datetime import datetime, timezone

        from .. import experience

        try:
            home = _exchange_home(self.gateway, live=outcome == "ok" and self.gateway.transport is _transport)
            if home is None:
                return
            flag = self.request_cells if cells is ... else cells
            shown_cells = flag if flag is not None else int(getattr(self.p, "cell_values", 0) or 0) > 0
            # 2026-10-31: cells of tables code invented (a practice exam's) hide no one, so the call is kept whole. An attribute
            # of the one gateway that made those tables, never a setting: no .env can turn it on for the server or the worker
            invented = str(getattr(self.gateway, "invented_tables", "") or "").strip()
            if invented and shown_cells:
                shown_cells = False
            # the owner (2026-10-28): every model call keeps its thinking for training. Kept here, in the workspace, whole for
            # every purpose shown no cell values; whether it may leave the workspace is still the purpose's keeps_text
            # (consent.py, 23.10), written on the line as ``may_leave``. Measured that night: about 730 calls had thought and
            # kept only "thought: true", because keeping was tied to leaving.
            may_leave = bool(getattr(self.p, "keeps_text", False))
            whole = experience.model_text_allowed() and not shown_cells
            thinking = (out or {}).get("thinking") or []
            reasoning = (out or {}).get("reasoning")
            reasoning_details = (out or {}).get("reasoning_details")
            if not thinking and reasoning:
                thinking = [{"text": reasoning}]
            import hashlib

            system = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
            model = (shadow or {}).get("model") or self.model
            source = _source_of_tier(shadow or self.tier, model)  # 2026-11-11: who served it, from the endpoint's host
            doc: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="microseconds"), "model_request": request_id,
                                   "prompt_sha256": hashlib.sha256(system.encode()).hexdigest()[:16] if system else None,  # 32.22
                                   "purpose": self.purpose, "tier": (shadow or self.tier).get("name"), "model": model,
                                   "project": self.project_id, **({"shadow": True} if shadow else {}),
                                   "draft": self.draft_id, "outcome": outcome, "usage": (out or {}).get("usage"), "whole": whole,
                                   "may_leave": may_leave, **source,
                                   "thinking_label": thinking_label(source, reasoning_details),
                                   "tool_names": [str((t.get("function") or {}).get("name") or t.get("name") or "") for t in tools or []],
                                   "tools_sha256": hashlib.sha256(json.dumps(tools, sort_keys=True, default=str).encode()).hexdigest()[:16] if tools else None}
            if (out or {}).get("reasoning_request"):  # what the request asked of OpenRouter's reasoning (an effort, or enabled)
                doc["reasoning_asked"] = out["reasoning_request"]
            if out:  # 2026-11-15: how the reply ended, so a cut reply and an answer that is only a spent limit are read, not guessed
                doc["finish_reason"] = out.get("finish_reason")
                if empty_cut(out):
                    doc["empty_cut"] = True
                for name in ("tool_calls_from_text", "tool_calls_stripped", "retried_after_empty"):
                    if out.get(name):
                        doc[name] = out[name]
            # the raw reasoning (and OpenRouter's reasoning_details) is words: kept only where the words are (below, and in a
            # sealed exam's vault); a shape-only line keeps its redacted copy in thinking_redacted, as Claude's thinking does
            raw_reasoning = {**({"reasoning": reasoning} if reasoning else {}),
                             **({"reasoning_details": reasoning_details} if reasoning_details else {})}
            if asked is ...:  # the served call: its own transport's setting
                asked = _asked_of(getattr(self, "_transport", None))
            doc["thinking_asked"] = asked
            if timing:  # 2026-12-08: when it began, how long it took and, streamed, how long before its first word (numbers only)
                doc["timing"] = timing
            if invented:
                doc["tables"] = f"invented: {invented}"
            from .anthropic_client import NO_THINKING_MODELS

            if asked and not thinking and str(doc["model"]) in NO_THINKING_MODELS:  # sent without: said, never hidden (a reply with thinking was sent with it)
                doc["thinking_dropped"] = "the model refused a thinking request in this process, so it was sent without thinking"
            if whole:
                doc.update(messages=messages, reply=(out or {}).get("content"), tool_calls=(out or {}).get("tool_calls"), thinking=thinking,
                           tools=tools or [], **raw_reasoning)
            else:
                exam = os.environ.get("DCLAB_SEALED_RUN") if not experience.model_text_allowed() else None
                why = (f"an exam ({exam}): its shape only, never its words or its thinking" if exam else
                       "a purpose shown cell values: its words not kept (its thinking is kept redacted)" if shown_cells else
                       "a workspace that keeps no model text: its shape only")
                vault = os.environ.get("DCLAB_EXAM_VAULT") if exam else None
                if vault:  # 37.15 (the owner, 2026-10-30): a sealed exam is kept whole in an eval-only vault no training set reads
                    from pathlib import Path as _Path

                    day_ = datetime.now(timezone.utc)
                    vfolder = _Path(vault) / "model_exchanges" / f"{day_:%Y}" / f"{day_:%m}"
                    vfolder.mkdir(parents=True, exist_ok=True)
                    whole_doc = {**doc, "whole": True, "vault": exam, "messages": messages, "reply": (out or {}).get("content"),
                                 "tool_calls": (out or {}).get("tool_calls"), "thinking": thinking, "tools": tools or [], **raw_reasoning}
                    with open(vfolder / f"{day_:%d}.jsonl", "a", encoding="utf-8") as vh:
                        vh.write(json.dumps(whole_doc, ensure_ascii=False, default=str) + "\n")
                doc.update(messages=len(messages), reply_chars=len(str((out or {}).get("content") or "")), thought=bool(thinking), why=why,
                           **({"exam": exam} if exam else {}), **({"in_vault": True} if vault else {}))
                if thinking and shown_cells and experience.model_text_allowed():
                    # the owner (2026-10-28): the thinking is kept for training even where the prompt held cell values: its text
                    # with what could identify someone redacted, in the workspace only (may_leave stays the purpose's keeps_text)
                    from dclab_core.redact import redact_text

                    doc["thinking_redacted"] = [{**b, "text": redact_text(str(b.get("text") or ""))[0]} if isinstance(b, dict) else redact_text(str(b))[0]
                                                for b in thinking]
            day = datetime.now(timezone.utc)
            folder = home / "model_exchanges" / f"{day:%Y}" / f"{day:%m}"
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / f"{day:%d}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, ensure_ascii=False, default=str) + "\n")
        except Exception:  # noqa: BLE001 - a record of the exchange, never a reason for the request to fail
            pass

    def _record(self, messages: list[dict[str, Any]], out: dict[str, Any] | None, seconds: float, attempts: int, outcome: str,
                tools: list[dict[str, Any]] | None = None) -> None:
        prompt = "\n\n".join(f"[{m.get('role')}] {m.get('content') or ''}" for m in messages)[:20000] if _text_kept() and not int(getattr(self.p, "cell_values", 0) or 0) else None  # never a prompt shown cells
        eur = self.gateway.record(self.purpose, self.model, (out or {}).get("usage"), seconds, attempts, outcome, self.project_id, self.draft_id, prompt,
                                  tier=self.tier.get("name"), source=_source_of_tier(self.tier, self.model))
        self.spent_eur += eur or 0.0
        from ..experience import hooks  # 19.3: the request in the session's record, its prompt and reply only when kept

        from .. import experience

        usage = (out or {}).get("usage") or {}
        request_id = experience.new_model_request()
        self.last_request = request_id  # P8: the caller can join its decision to this exchange and its thinking summary
        clock = _TIMING.get() or {}
        timing = {"started_at": clock.get("started_at"), "seconds": round(seconds, 3), "attempts": attempts,
                  **{k: clock[k] for k in ("streamed", "first_token_s") if k in clock}} if clock else None
        self._keep_exchange(request_id, messages, out, outcome, tools, timing=timing)
        hooks.from_model_request({"id": request_id, "purpose": self.purpose, "tier": self.tier.get("name"), "model": self.model,
                                  "project_id": self.project_id,
                                  "draft_id": self.draft_id, "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                                  "cache_read_tokens": usage.get("cache_read_tokens"), "cache_write_tokens": usage.get("cache_write_tokens"),
                                  "cost_eur": eur, "seconds": round(seconds, 3), "outcome": outcome,
                                  **({"shown_cells": self.request_cells} if self.request_cells is not None else {})},
                                 messages, (out or {}).get("content") if isinstance((out or {}).get("content"), str) else None)


def _text_kept() -> bool:
    from .. import experience

    return experience.model_text_allowed()


def _exchange_home(gateway: Any, live: bool = False) -> Path | None:
    """The workspace folder a gateway's requests belong to: its usage file's folder, else the current experience log's,
    else, for a live model's reply, the agent home (DCLAB_AGENT_HOME, else the checkout's agent_runs): the owner
    (2026-10-28) wants every model's thinking kept, and a bare Gateway() (lake benchmark, journeys, live people) kept
    nothing. A scripted transport (every test) never falls back, so a test never writes into a real workspace."""
    path = getattr(getattr(gateway, "usage", None), "path", None)
    if path is not None:
        return Path(path).parent
    from .. import experience

    log = experience.current_log()
    if log is not None and getattr(log, "home", None):
        return Path(log.home)
    if not live:
        return None
    from .. import settings as app_settings

    configured = os.environ.get("DCLAB_AGENT_HOME", "").strip()
    return Path(configured).expanduser() if configured else app_settings.default_home()


def check_external(purpose: str, project_id: str | None = None) -> None:
    """For clients the gateway does not send for (NOOA): refuse before the request when a cap is already reached."""
    refusal = installed().refusal(project_id, purpose=purpose)
    if refusal:
        error = RuntimeError(f"BudgetExceeded: {refusal}")
        error.transient = False  # type: ignore[attr-defined]
        raise error


# One gateway per process for code that runs outside a request (the engine's stage notes). The server installs its own.
_INSTALLED: Gateway | None = None


def install(gateway: Gateway) -> None:
    global _INSTALLED
    _INSTALLED = gateway


def installed() -> Gateway:
    """The gateway of the workspace this request or job acts in (``dclab_rnd.context``), else the process's."""
    from .. import context

    current = getattr(context.services(), "gateway", None)
    return current or _INSTALLED or Gateway()


def installed_only() -> Optional[Gateway]:
    """The gateway this request, job or server installed, or None: never a bare one built from the environment. A model
    call inside a stage uses it, so a harness that installed nothing (an exam, a layer run, a baseline) sends no request
    outside its own capped gateway (the review of the Leakage Advisor, 2026-11-19)."""
    from .. import context

    return getattr(context.services(), "gateway", None) or _INSTALLED


def for_tools() -> Gateway:
    """The gateway a tool should use: the one of the request, job or server running here; else (a command-line tool outside the
    server) one that logs every request to the workspace's usage log, so no request goes unrecorded (32.10)."""
    from .. import context

    current = getattr(context.services(), "gateway", None)
    return current or _INSTALLED or for_workspace()


def for_workspace(home=None) -> Gateway:
    """A gateway that logs to the workspace's usage log, for command-line tools that run outside the server."""
    from pathlib import Path

    from .usage import open_usage

    from .routing import open_routing
    from .shadow import open_shadows

    root = Path(__file__).resolve().parents[2]
    from ..settings import default_home

    home = Path(home or os.environ.get("DCLAB_AGENT_HOME") or default_home())  # the repository's agent_runs, or ~/.dclabai when installed
    return Gateway(open_usage(home), routing=open_routing(home), shadows=open_shadows(home))  # the same routing as the server


def mark_invented_tables(gateway: Any, what: str) -> Any:
    """A runner whose every table is invented by code (seeded replicas, the Home eval's tables, generated benchmarks) says
    so on its own gateway, so the calls that saw cells are kept whole with their thinking (2026-10-31: practice runs had
    kept no words of such calls). Never a setting: the server that reads people's tables can never turn it on."""
    if os.environ.get("DCLAB_SEALED_RUN"):  # a sealed run is kept by shape here and whole only in its vault: never marked
        return gateway
    gateway.invented_tables = str(what)
    return gateway
