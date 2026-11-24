"""Comparison harness for Home Intelligence: model vs lead vs tools vs roles (Task T7).

CLI commands:
- ``plan``: prints the number of cases, plays, and estimated model calls (spends nothing).
- ``run``: runs the comparison under ``agent_runs/live_tests/<time>-home-intelligence-dev/``;
  requires ``--yes``, ``--cap-eur <= 0.5``, a pinned gate, and refuses any blocked model id.
- ``report``: summarizes a finished run folder and evaluates the pinned gate.
- ``pin``: writes ``gate_v1.sha256``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import arms, cases, gate, reader, score

ROOT = Path(__file__).resolve().parents[3]
LIVE_TESTS = ROOT / "agent_runs" / "live_tests"
DEFAULT_MODEL = "qwen/qwen3.8-flash"
MAX_CAP_EUR = 0.5
BLOCKED_TOKENS: tuple[str, ...] = ("claude", "anthropic")


def model_refusal(model_id: str) -> Optional[str]:
    low = str(model_id or "").strip().lower()
    if not low:
        return "a model id is required"
    for token in BLOCKED_TOKENS:
        if token in low:
            return f"refused model id {model_id!r}: contains blocked token {token!r}"
    return None


def plan(
    arm_names: tuple[str, ...] = arms.ARMS,
    model: str = DEFAULT_MODEL,
    reader_model: Optional[str] = None,
) -> dict[str, Any]:
    dev = cases.dev_cases()
    n_cases = len(dev)
    n_plays = n_cases * len(arm_names)
    # Rough model-call count: model=1, lead~2, tools~2, roles~5 (lead + 3 roles + answer), plus 1 reader call per play
    calls_per_arm = {"model": 1, "lead": 2, "tools": 2, "roles": 5}
    est_play_calls = sum(n_cases * calls_per_arm.get(a, 2) for a in arm_names)
    est_reader_calls = n_plays
    return {
        "gate": gate.TERMS["name"],
        "gate_pinned": gate.pinned() is None,
        "cases": n_cases,
        "arms": list(arm_names),
        "plays": n_plays,
        "estimated_model_calls": est_play_calls + est_reader_calls,
        "estimated_play_calls": est_play_calls,
        "estimated_reader_calls": est_reader_calls,
        "model": model,
        "reader_model": reader_model or model,
        "max_cap_eur": MAX_CAP_EUR,
        "spent_eur": 0.0,
    }


def report(run_dir: Path) -> dict[str, Any]:
    run_path = Path(run_dir)
    scores_file = run_path / "scores.jsonl"
    rows = [json.loads(line) for line in scores_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    summ = score.summary(rows)
    verdict = gate.judge(summ)
    return {"run_dir": str(run_path), "summary": summ, "verdict": verdict}


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.yes:
        print("refused: pass --yes to run live model plays", file=sys.stderr)
        return 2
    if args.cap_eur is None or args.cap_eur <= 0 or args.cap_eur > MAX_CAP_EUR:
        print(f"refused: --cap-eur must be > 0 and at most {MAX_CAP_EUR}", file=sys.stderr)
        return 2
    for label, mid in (("model", args.model), ("reader-model", args.reader_model or args.model)):
        why = model_refusal(mid)
        if why:
            print(f"refused ({label}): {why}", file=sys.stderr)
            return 2
    pin_err = gate.pinned()
    if pin_err:
        print(f"refused: {pin_err}", file=sys.stderr)
        return 2

    from dclab_rnd.models import FileUsage, Gateway

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = LIVE_TESTS / f"{stamp}-home-intelligence-dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    gw = Gateway(usage=FileUsage(out_dir / "model_usage.jsonl"))
    selected_arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for a in selected_arms:
        if a not in arms.ARMS:
            print(f"refused: unknown arm {a!r}", file=sys.stderr)
            return 2

    reader_mid = args.reader_model or args.model
    dev = cases.dev_cases()
    spent = 0.0
    scores_path = out_dir / "scores.jsonl"
    plays_path = out_dir / "plays.jsonl"

    for case in dev:
        for arm_name in selected_arms:
            if spent >= args.cap_eur:
                break
            clients = {
                "model": gw.client("case_agent", model=args.model, draft_id=f"hi:{case['id']}:{arm_name}"),
                "lead": gw.client("case_agent", model=args.model, draft_id=f"hi:{case['id']}:{arm_name}"),
                "specialist": gw.client("case_specialist", model=args.model, draft_id=f"hi:{case['id']}:{arm_name}"),
                "intelligence": gw.client("case_intelligence", model=args.model, draft_id=f"hi:{case['id']}:{arm_name}"),
            }
            reader_client = gw.client("case_specialist", model=reader_mid, draft_id=f"hi:{case['id']}:{arm_name}:read")
            played = arms.play(arm_name, case, clients)
            label = reader.read(reader_client, played["answer"])
            row = {"arm": arm_name, **score.score(case, played, label)}
            spent += float(played.get("euros") or 0.0)
            with plays_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"arm": arm_name, "case": case["id"], **played}, ensure_ascii=False) + "\n")
            with scores_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if spent >= args.cap_eur:
            break

    rep = report(out_dir)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dclab_rnd.agent_eval.home_intelligence", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="print play counts and estimated model calls; spends nothing")
    p_plan.add_argument("--arms", default=",".join(arms.ARMS))
    p_plan.add_argument("--model", default=DEFAULT_MODEL)
    p_plan.add_argument("--reader-model", default=None)

    p_run = sub.add_parser("run", help="run live comparison (requires --yes and --cap-eur <= 0.5)")
    p_run.add_argument("--arms", default=",".join(arms.ARMS))
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--reader-model", default=None)
    p_run.add_argument("--yes", action="store_true")
    p_run.add_argument("--cap-eur", type=float, default=None)

    p_rep = sub.add_parser("report", help="summarize a run directory and judge it against the pinned gate")
    p_rep.add_argument("run_dir")

    p_pin = sub.add_parser("pin", help="write gate_v1.sha256")
    p_pin.add_argument("--replace", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "plan":
        selected = tuple(a.strip() for a in args.arms.split(",") if a.strip())
        print(json.dumps(plan(selected, model=args.model, reader_model=args.reader_model), indent=2))
        return 0
    if args.command == "pin":
        ok, msg = gate.pin(replace=args.replace)
        print(("pinned: " if ok else "refused: ") + msg, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 2
    if args.command == "report":
        print(json.dumps(report(Path(args.run_dir)), indent=2))
        return 0
    return _cmd_run(args)


__all__ = ["DEFAULT_MODEL", "MAX_CAP_EUR", "LIVE_TESTS", "model_refusal", "plan", "report", "main"]
