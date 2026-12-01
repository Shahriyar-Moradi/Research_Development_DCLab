"""Small, revision-checked cases. Only the named simulation actions can run."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from uuid import UUID, uuid4

from dclab_core import prompts as core_prompts
from dclab_rnd import control, experience, prompts
from dclab_rnd.agents import harness
from dclab_rnd.agents.person_json import first_json
from dclab_rnd.agents.specialists import check
from dclab_rnd.agents.traces import FileTraces
from dclab_rnd.models import gateway, prices, settings

from .cases import CASES, TEAM, execute, options


class Conflict(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


class LiveAgents:
    def __init__(self, home: Path, cap: float):
        from urllib.parse import urlsplit

        self.home = home
        self.gateway = gateway.for_workspace(home)
        self.gateway.home = home
        gateway.mark_invented_tables(self.gateway, "Synthetic team workspace scenarios")
        self.clients = {}
        self.cap = cap
        for purpose in ("decision_answer", "case_specialist"):
            tier = settings.tier(self.gateway.route(purpose)[0])
            if urlsplit(tier["base_url"]).hostname != "openrouter.ai":
                raise ModelUnavailable(
                    "Configure the cheap and standard tiers for OpenRouter."
                )
            client = self.gateway.client(purpose, project_id="scenario-room")
            if client is None or prices.price_of(client.model) is None:
                raise ModelUnavailable(
                    "A priced OpenRouter model and enabled gateway are required."
                )
            self.clients[purpose] = client
        self.model = self.clients["decision_answer"].model
        experience.install(experience.open_log(home))
        self.traces = FileTraces(home / "agent_steps.jsonl")

    def ask(self, purpose, system, payload):
        if not control.live_allowed(None):
            raise ModelUnavailable("Live calls are paused in DCLab settings.")
        client = self.clients[purpose]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        for token_limit in (1400, 4200):
            used = self.gateway.usage.spent("2000-01-01", "scenario-room")
            remaining = self.cap - used
            if remaining <= 0:
                raise ModelUnavailable("Demo budget reached.")
            client.run_limit_eur = client.spent_eur + remaining
            try:
                reply = client.complete(
                    messages,
                    max_tokens=token_limit,
                    single_attempt=True,
                    extra_body={"reasoning": {"max_tokens": 768}},
                    response_format={"type": "json_object"},
                    timeout_seconds=60,
                    require_price=True,
                )
            except Exception as exc:
                raise ModelUnavailable(
                    "OpenRouter could not finish the turn. Check the connection, model settings and remaining budget, then retry."
                ) from exc
            parsed = first_json(reply.get("content", ""))
            if isinstance(parsed, dict) and parsed:
                return parsed
            if reply.get("finish_reason") != "length":
                break
        raise ModelUnavailable(
            "The model did not return a usable answer. Retry this turn."
        )

    def choose(self, context, allowed):
        reply = self.ask(
            "decision_answer",
            core_prompts.text("decision_answer"),
            {
                "point": "workflow.next_action",
                "question": "Which available team task should run next on this case? Give a short case-specific reason.",
                "state": dict(context, available_tasks=allowed),
                "options": list(allowed),
            },
        )
        action = reply.get("answer")
        if isinstance(action, str):
            action = next(
                (key for key, label in allowed.items() if label == action), action
            )
        if (
            not isinstance(action, str)
            or action not in allowed
            or not isinstance(reply.get("reason"), str)
            or not reply["reason"].strip()
        ):
            raise ModelUnavailable(
                "The coordinator did not select an available task. Retry this turn."
            )
        return action, reply["reason"].strip()[:500]

    def handoff(self, context, team, action, message, evidence):
        question = (
            context.get("desk_question")
            or "What should the receiving team know after this task? Give one concise finding in English grounded in this case."
        )
        payload = {
            "team": team,
            "question": question,
            "case": context,
            "action": action,
            "tool_result": message,
            "computed_evidence": evidence,
        }
        for _ in range(2):
            reply = self.ask(
                "case_specialist", prompts.text("case_specialist"), payload
            )
            findings, _problems = check(reply)
            if findings:
                return findings[0]["text"]
            payload["validation_feedback"] = (
                "Return one finding with kind, text and field in the findings list."
            )
        raise ModelUnavailable(
            "The specialist did not return a usable handoff. Retry this turn."
        )


class Room:
    def __init__(self, home, agents):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.agents = agents

    def save(self, case):
        path = self.home / (case["id"] + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(case, ensure_ascii=False, indent=2))
        tmp.replace(path)
        return case

    def read(self, case_id):
        return json.loads((self.home / (str(UUID(str(case_id))) + ".json")).read_text())

    def create(self, scenario, limit, note=""):
        if scenario not in CASES or type(limit) is not int or not 0 <= limit <= 500:
            raise ValueError("Choose a scenario and a limit from 0 to 500.")
        return self.save(
            {
                "id": str(uuid4()),
                "scenario": scenario,
                "limit": limit,
                "note": note,
                "revision": 0,
                "completed": [],
                "events": [],
                "status": "working",
            }
        )

    def update(self, case_id, revision, command, limit=None, note="", team=None):
        case = self.read(case_id)
        if case["revision"] != revision:
            raise Conflict(
                "This case changed. Reload its latest state before continuing."
            )
        if case["status"] == "approved":
            raise Conflict("This case has already been approved.")
        key = case["scenario"]
        context = {
            "scenario": asdict(CASES[key]),
            "limit": case["limit"],
            "owner_note": case["note"],
            "completed": case["completed"],
            "recent_events": case["events"][-8:],
            "current_evidence": {
                event["action"]: event["evidence"]
                for event in case["events"]
                if event["action"] in case["completed"] and event["evidence"]
            },
        }
        if command == "consult":
            if (
                team not in set(TEAM.values())
                or not isinstance(note, str)
                or not note.strip()
                or len(note) > 500
            ):
                raise ValueError(
                    "Choose a team and enter a question of up to 500 characters."
                )
            context["desk_question"] = note.strip()
            with harness.session(
                "team",
                store=getattr(self.agents, "traces", None),
                params={"scenario": key},
            ) as session:
                answer = self.agents.handoff(
                    context,
                    team,
                    "consult",
                    "An owner requested a desk review of this case.",
                    {},
                )
                session.step("consult", {"team": team}, {"answered": True})
            event = {
                "team": team,
                "action": "consult",
                "task": "Answer the owner's question",
                "result": note.strip(),
                "evidence": {},
                "handoff": answer,
            }
        elif command == "revise":
            if (
                type(limit) is not int
                or not 0 <= limit <= 500
                or (limit == case["limit"] and not note)
            ):
                raise ValueError("Change the operating limit or add a revision note.")
            case["completed"] = [
                a for a in case["completed"] if a not in ("capacity", "terms", "brief")
            ]
            case.update(limit=limit, note=note, status="working")
            event = {
                "team": "Business owner",
                "action": "revise",
                "result": "Recheck the operating constraints before approval.",
                "evidence": {"new_limit": limit},
                "handoff": note,
            }
        elif command == "approve":
            if case["status"] != "review" or case["limit"] == 0:
                raise Conflict(
                    "Approval needs a current proposal and a positive operating limit."
                )
            case["status"] = "approved"
            event = {
                "team": "Business owner",
                "action": "approve",
                "result": "Approved the simulated plan.",
                "evidence": {},
                "handoff": "",
            }
        elif command == "step" and case["status"] == "working":
            allowed = options(key, case["completed"])
            with harness.session(
                "team",
                store=getattr(self.agents, "traces", None),
                params={"scenario": key},
            ) as session:
                action, reason = self.agents.choose(context, allowed)
                if action not in allowed:
                    raise ModelUnavailable("Invalid action.")
                result, facts = execute(key, action, case["limit"], case["events"])
                team = TEAM[action]
                handoff = self.agents.handoff(context, team, action, result, facts)
                session.step(action, {"scenario": key}, {"evidence": facts})
            event = {
                "team": team,
                "action": action,
                "task": allowed[action],
                "reason": reason,
                "result": result,
                "evidence": facts,
                "handoff": handoff,
            }
            case["completed"].append(action)
            if action == "brief":
                case["status"] = "review"
        else:
            raise Conflict("This case is waiting for an owner decision.")
        case["events"].append(event)
        case["revision"] += 1
        return self.save(case)
