"""The Home intelligence comparison with everything kept for training (the owner, 2026-11-30: "store all data for all
training models ... with all reasoning data ... everything we can collect").

    .venv/bin/python scripts/live_home_intelligence.py --cap-eur 0.5 [--resume agent_runs/live_tests/<run>]

It runs ``python -m dclab_rnd.agent_eval.home_intelligence run`` unchanged (the gate's pinned files and the lead's code
are not touched, so a run started without this launcher resumes with it) and adds, under the run folder:

- ``experience/``: the run's event log (every agent step, tool and model request the code records), installed as the
  process's log, with each play's ids bound (conversation ``hi:<case>:<arm>``).
- ``ledger/``: the decision ledger, installed the same way (the decisions the Lead's code records).
- ``capture/cases.jsonl``: every dev case as defined (its opening, cause, table view, seed), and
  ``capture/tables/<case>.parquet``: its invented table (no real person; regenerable from the seed, kept anyway).
- ``capture/plays_full.jsonl``: per play, the whole case state the Lead ended with: the case file (understanding,
  findings, versions), every turn, the computed evidence texts, the intelligence result with each role's report, the
  plan, the cards and options shown, the group names, what it consulted, its queries and spend, plus the play's own
  record (answer, turns, failure).

The model exchanges (prompts, replies, tool calls, thinking and reasoning, whole: the tables are invented) are kept by
the run's gateway in ``model_exchanges/`` as before. Nothing is sent anywhere but the model's API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--cap-eur", type=float, required=True)
ap.add_argument("--resume", default=None)
ap.add_argument("--arms", default=None)
args = ap.parse_args()

os.environ["DCLAB_LOG_PROMPTS"] = "1"
os.environ["DCLAB_DATABASE_URL"] = ""  # the run's records in its own folder
os.environ.pop("DCLAB_NO_LIVE_MODELS", None)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from dclab_rnd import experience, ledger  # noqa: E402
from dclab_rnd.agent_eval import home_intelligence as HI  # noqa: E402
from dclab_rnd.agent_eval.home_intelligence import arms, cases  # noqa: E402
from dclab_rnd.agents import case_agent as A  # noqa: E402

if args.resume:
    RUN = Path(args.resume).resolve()
else:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RUN = HI.LIVE_TESTS / f"{stamp}-home-intelligence-dev"
RUN.mkdir(parents=True, exist_ok=True)
CAP = RUN / "capture"
(CAP / "tables").mkdir(parents=True, exist_ok=True)

experience.install(experience.open_log(RUN))
ledger.install(ledger.open_ledger(RUN))


def _plain(value: Any) -> Any:
    """JSON-safe, whole: pydantic models dumped, sets sorted, anything else as text."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# every dev case, once, with its table
written = CAP / "cases.jsonl"
if not written.exists():
    with written.open("w", encoding="utf-8") as fh:
        for c in cases.dev_cases():
            frame = c.get("frame")
            if frame is not None:
                try:
                    frame.to_parquet(CAP / "tables" / f"{c['id']}.parquet", index=False)
                except Exception:  # noqa: BLE001 — no parquet engine: CSV instead
                    frame.to_csv(CAP / "tables" / f"{c['id']}.csv", index=False)
            fh.write(json.dumps({k: _plain(v) for k, v in c.items() if k != "frame"}, ensure_ascii=False, default=str) + "\n")

# the Lead's state of each play, kept whole (the harness builds it inside arms.play; a subclass records it)
KEPT: list[Any] = []


import dataclasses  # noqa: E402


@dataclasses.dataclass
class KeptState(A.CaseState):  # its own dataclass, so its __init__ calls __post_init__
    def __post_init__(self) -> None:
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()
        KEPT.append(self)


A.CaseState = KeptState
_real_play = arms.play
STATE_FIELDS = ("case", "table", "computed", "turns", "said", "shown", "asking", "cards", "queries", "query_errors",
                "budget_reached", "plan", "exposure", "group_names", "consulted", "spent_eur", "intelligence",
                "intelligence_calls", "build", "no_data_solution", "chip", "route_told", "clear_on_arrival", "wants_figures",
                "go_ahead", "personal")


def play(arm: str, case: Any, clients: Any) -> dict[str, Any]:
    KEPT.clear()
    with experience.bind(conversation=f"hi:{case['id']}:{arm}", run=RUN.name):
        played = _real_play(arm, case, clients)  # the play's start and end are in plays_full.jsonl (the log takes known kinds only)
    row: dict[str, Any] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "case": case["id"], "arm": arm,
                           "cause": case.get("cause"), "played": _plain(played)}
    if KEPT:
        state = KEPT[-1]
        row["state"] = {f: _plain(getattr(state, f, None)) for f in STATE_FIELDS}
    with (CAP / "plays_full.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return played


arms.play = play

code = HI.run_eval(
    arm_names=tuple(a.strip() for a in args.arms.split(",")) if args.arms else arms.ARMS,
    model=HI.DEFAULT_MODEL,
    cap_eur=args.cap_eur,
    yes=True,
    resume=RUN if args.resume else None,
    out_dir=None if args.resume else RUN,
)
print(f"run folder: {RUN}")
sys.exit(code)
