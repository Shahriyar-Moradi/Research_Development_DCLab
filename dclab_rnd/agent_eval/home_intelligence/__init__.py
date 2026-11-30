"""Comparison harness for Home Intelligence: model vs lead vs tools vs roles (Tasks T7, F6-F9).

CLI commands:
- ``plan``: prints the number of cases, plays, and estimated model calls (spends nothing).
- ``run``: runs the comparison under ``agent_runs/live_tests/<time>-home-intelligence-dev/``;
  requires ``--yes``, ``--cap-eur <= 0.5``, a pinned gate, and refuses any blocked model id.
  Supports ``--resume <run_dir>``.
- ``report``: summarizes a finished run folder and evaluates the pinned gate.
- ``pin``: writes ``gate_v1.sha256``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from . import arms, cases, gate, reader, score

ROOT = Path(__file__).resolve().parents[3]
LIVE_TESTS = ROOT / "agent_runs" / "live_tests"
DEFAULT_MODEL = "qwen/qwen3.8-flash"
MAX_CAP_EUR = 0.5
BLOCKED_TOKENS: tuple[str, ...] = ("claude", "anthropic", "fable")


def model_refusal(model_id: str) -> Optional[str]:
    low = str(model_id or "").strip().lower()
    if not low:
        return "a model id is required"
    for token in BLOCKED_TOKENS:
        if token in low:
            return f"refused model id {model_id!r}: contains blocked token {token!r}"
    return None


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except Exception:
        return ""


def run_gateway(out_dir: Path) -> Any:
    """Create the run's isolated gateway under ``out_dir`` with invented-tables marking and no shadows."""
    from dclab_rnd.models.gateway import Gateway, mark_invented_tables
    from dclab_rnd.models.usage import FileUsage

    gw = mark_invented_tables(
        Gateway(FileUsage(Path(out_dir) / "usage.jsonl")),
        "home intelligence dev: invented orders tables",
    )
    gw.home = Path(out_dir)
    gw.shadows = None
    return gw


def thinking_summary(out_dir: Path) -> tuple[int, int]:
    """Count answered exchanges and how many kept thinking under ``out_dir/model_exchanges/**/*.jsonl``."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(out_dir).glob("**/model_exchanges/**/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    answered = [r for r in rows if r.get("outcome") == "ok"]
    kept = [
        r
        for r in answered
        if r.get("thinking") or r.get("reasoning") or r.get("reasoning_details") or r.get("thinking_redacted")
    ]
    return len(kept), len(answered)


def _client_spent(client: Any) -> float:
    try:
        return float(getattr(client, "spent_eur", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _sum_spent(clients: Sequence[Any]) -> float:
    seen: set[int] = set()
    total = 0.0
    for c in clients:
        if c is not None and id(c) not in seen:
            seen.add(id(c))
            total += _client_spent(c)
    return total


class PlayBudget:
    """One budget for every client of a play (G4: each client had the whole remainder, so a play of five clients could
    spend five times it). Before any client's request, that client may spend only what the play has left: its
    ``run_limit_eur`` becomes what it spent plus the remainder across all of them. With nothing left the gateway refuses
    the request, and the play stops as a failed play (never scored)."""

    def __init__(self, cap_left: float, clients: Sequence[Any]) -> None:
        self.cap_left = float(cap_left)
        self.clients: list[Any] = []
        for c in clients:
            if c is not None and all(c is not k for k in self.clients):
                self.clients.append(c)
        for c in self.clients:
            self._guard(c)

    def left(self) -> float:
        return max(0.0, self.cap_left - _sum_spent(self.clients))

    def before(self, client: Any) -> None:
        try:
            client.run_limit_eur = _client_spent(client) + self.left()
        except AttributeError:
            pass

    def _guard(self, client: Any) -> None:
        real = client.complete
        budget = self

        def complete(*args: Any, **kwargs: Any) -> Any:
            if budget.left() <= 0.0:  # nothing left: refused here too (a limit of 0 on a client that spent nothing is no limit)
                raise RuntimeError(f"the play has used its budget of EUR {budget.cap_left:.2f}")
            budget.before(client)
            out = real(*args, **kwargs)
            if isinstance(out, dict) and out.get("retry_refused"):
                # the gateway's larger retry of an empty reply was refused by this budget and it returned the empty first
                # answer: a play built on it is damaged, so it fails (third review: it was scored)
                raise RuntimeError(f"BudgetExceeded: {out['retry_refused']}")
            return out

        try:
            client.complete = complete
        except AttributeError:
            pass
        self.before(client)


# The code every arm but "model" plays through, outside the gate's pin (third review: a resume could join plays of two
# different lead agents while other sessions edit them). Kept in run.json; a resume with any of them changed is refused.
LEAD_CODE: tuple[str, ...] = (
    "dclab_rnd/agents/case_agent.py",
    "dclab_rnd/agents/specialists.py",
    "dclab_rnd/agents/runtime.py",
    "dclab_rnd/agents/context.py",
    "dclab_rnd/agents/data_tools.py",
    "dclab_rnd/agents/person_json.py",
    "dclab_rnd/prompts/case_agent.md",
    "dclab_rnd/prompts/case_agent_think_first.md",
    "dclab_rnd/prompts/case_specialist.md",
)


def lead_code() -> dict[str, str]:
    import hashlib

    return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in LEAD_CODE}


def _write_run_json(out_dir: Path, doc: dict[str, Any]) -> None:
    (out_dir / "run.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def plan(
    arm_names: tuple[str, ...] = arms.ARMS,
    model: str = DEFAULT_MODEL,
    reader_model: Optional[str] = None,
) -> dict[str, Any]:
    dev = cases.dev_cases()
    n_cases = len(dev)
    n_plays = n_cases * len(arm_names)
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
    run_json = run_path / "run.json"
    if run_json.exists():
        run_doc = json.loads(run_json.read_text(encoding="utf-8"))
        saved_fp = run_doc.get("gate_fingerprint")
        cur_fp = gate.fingerprint()
        if saved_fp and saved_fp != cur_fp:
            raise ValueError(f"run gate_fingerprint {saved_fp} does not match current pinned gate {cur_fp}")
    pin_err = gate.pinned()
    if pin_err:
        raise ValueError(pin_err)
    scores_file = run_path / "scores.jsonl"
    rows = (
        [json.loads(line) for line in scores_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if scores_file.exists()
        else []
    )
    summ = score.summary(rows)
    verdict = gate.judge(summ)
    out: dict[str, Any] = {"run_dir": str(run_path), "summary": summ}
    if verdict.get("winner") == "incomplete":
        out["complete"] = False
        out["why"] = verdict.get("why", "incomplete run")
    else:
        out["complete"] = True
        out["verdict"] = verdict
    return out


def run_eval(
    *,
    arm_names: tuple[str, ...] = arms.ARMS,
    model: str = DEFAULT_MODEL,
    reader_model: Optional[str] = None,
    cap_eur: Optional[float] = None,
    yes: bool = False,
    resume: Optional[Path] = None,
    gateway: Any = None,
    out_dir: Optional[Path] = None,
    dev_cases: Optional[Sequence[dict[str, Any]]] = None,
) -> int:
    """Execute the comparison with strict cap, failure stop, resume, and full exchange capture."""
    if not yes:
        print("refused: pass --yes to run live model plays", file=sys.stderr)
        return 2
    if cap_eur is None or cap_eur <= 0 or cap_eur > MAX_CAP_EUR:
        print(f"refused: --cap-eur must be > 0 and at most {MAX_CAP_EUR}", file=sys.stderr)
        return 2
    reader_mid = reader_model or model
    for label, mid in (("model", model), ("reader-model", reader_mid)):
        why = model_refusal(mid)
        if why:
            print(f"refused ({label}): {why}", file=sys.stderr)
            return 2
    for a in arm_names:
        if a not in arms.ARMS:
            print(f"refused: unknown arm {a!r}", file=sys.stderr)
            return 2
    pin_err = gate.pinned()
    if pin_err:
        print(f"refused: {pin_err}", file=sys.stderr)
        return 2

    from .. import harness_ablation

    owner_err = harness_ablation.owner_allows(cap_eur)
    if owner_err:
        print(f"refused: {owner_err}", file=sys.stderr)
        return 2

    cur_fp = gate.fingerprint()
    if resume is not None:
        run_path = Path(resume)
        run_json_path = run_path / "run.json"
        if not run_json_path.exists():
            print(f"refused: no run.json in {run_path}", file=sys.stderr)
            return 2
        run_doc = json.loads(run_json_path.read_text(encoding="utf-8"))
        if run_doc.get("gate_fingerprint") != cur_fp:
            print("refused: gate fingerprint changed since this run started; cannot resume", file=sys.stderr)
            return 2
        mismatch = [f"{k}: {run_doc.get(k)!r} then, {v!r} now" for k, v in
                    (("model", model), ("reader_model", reader_mid), ("arms", list(arm_names))) if run_doc.get(k) != v]
        if mismatch:  # G4: a resumed run continues the same comparison, never another model's or other arms'
            print("refused: --resume must use the run's own settings (" + "; ".join(mismatch) + ")", file=sys.stderr)
            return 2
        changed = sorted(k for k, v in lead_code().items() if (run_doc.get("lead_code") or {}).get(k) != v)
        if changed:
            print("refused: the lead's code changed since this run started (" + ", ".join(changed) + "); start a new run",
                  file=sys.stderr)
            return 2
        run_doc["status"] = "running"
        run_doc["resumed_at"] = datetime.now(timezone.utc).isoformat()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_path = Path(out_dir) if out_dir is not None else (LIVE_TESTS / f"{stamp}-home-intelligence-dev")
        run_path.mkdir(parents=True, exist_ok=True)
        run_doc = {
            "model": model,
            "reader_model": reader_mid,
            "arms": list(arm_names),
            "gate": gate.TERMS["name"],
            "gate_fingerprint": cur_fp,
            "lead_code": lead_code(),
            "git_commit": _git_commit(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "cap_eur": float(cap_eur),
            "status": "running",
        }
    _write_run_json(run_path, run_doc)

    gw = gateway if gateway is not None else run_gateway(run_path)
    scores_path = run_path / "scores.jsonl"
    plays_path = run_path / "plays.jsonl"
    failed_path = run_path / "failed.jsonl"

    done: set[tuple[str, str]] = set()
    if scores_path.exists():
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((str(row.get("case")), str(row.get("arm"))))

    case_list = list(dev_cases) if dev_cases is not None else cases.dev_cases()
    spent = 0.0
    stopped_by_cap = False
    earlier_total = float(run_doc.get("spent_eur_total", run_doc.get("spent_eur", 0.0)) or 0.0) if resume is not None else 0.0

    def totals() -> dict[str, float]:  # G4: this session's spend (what the cap holds) and the whole run's, every session
        return {"spent_eur": round(spent, 6), "spent_eur_total": round(earlier_total + spent, 6)}

    for case in case_list:
        for arm_name in arm_names:
            if (str(case["id"]), arm_name) in done:
                continue
            left = float(cap_eur) - spent
            if left <= 0.0:
                stopped_by_cap = True
                break

            if arm_name == "model":
                clients: dict[str, Any] = {
                    "model": gw.client("exam_plain", model=model, draft_id=f"hi:{case['id']}:{arm_name}"),
                }
            else:
                clients = {
                    "lead": gw.client("case_agent", model=model, draft_id=f"hi:{case['id']}:{arm_name}"),
                    "specialist": gw.client("case_specialist", model=model, draft_id=f"hi:{case['id']}:{arm_name}"),
                    "intelligence": gw.client("case_intelligence", model=model, draft_id=f"hi:{case['id']}:{arm_name}"),
                }
            reader_client = gw.client("exam_judge", model=reader_mid, draft_id=f"hi:{case['id']}:{arm_name}:read")
            all_clients = [*clients.values(), reader_client]
            PlayBudget(left, all_clients)  # G4: one remainder shared by the play's clients and its reader

            before_all = _sum_spent(all_clients)
            try:
                played = arms.play(arm_name, case, clients)
            except Exception as exc:  # noqa: BLE001 — third review: an error out of a play stops the run with its spend kept
                played = {"failed": f"the play raised {type(exc).__name__}: {str(exc)[:160]}"}
            if played.get("failed"):
                play_euros = max(0.0, _sum_spent(all_clients) - before_all)
                spent += play_euros
                reason = str(played["failed"])
                with failed_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"case": case["id"], "arm": arm_name, "reason": reason, "euros": round(play_euros, 6)}, ensure_ascii=False) + "\n")
                kept, answered = thinking_summary(run_path)
                run_doc.update({
                    "status": "stopped",
                    "stop_reason": reason,
                    **totals(),
                    "thinking_kept": kept,
                    "answered_exchanges": answered,
                })
                _write_run_json(run_path, run_doc)
                print(f"thinking kept in {kept} of {answered}")
                print(f"stopped on {case['id']} ({arm_name}): {reason}. Resume with: --resume {run_path}", file=sys.stderr)
                return 3

            try:
                label = reader.read(reader_client, played["answer"])
            except reader.ReaderFailed as exc:
                play_euros = max(0.0, _sum_spent(all_clients) - before_all)
                spent += play_euros
                reason = f"reader failed: {exc}"
                with failed_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"case": case["id"], "arm": arm_name, "reason": reason, "euros": round(play_euros, 6)}, ensure_ascii=False) + "\n")
                kept, answered = thinking_summary(run_path)
                run_doc.update({
                    "status": "stopped",
                    "stop_reason": reason,
                    **totals(),
                    "thinking_kept": kept,
                    "answered_exchanges": answered,
                })
                _write_run_json(run_path, run_doc)
                print(f"thinking kept in {kept} of {answered}")
                print(f"stopped on {case['id']} ({arm_name}): {reason}. Resume with: --resume {run_path}", file=sys.stderr)
                return 3

            play_euros = max(0.0, _sum_spent(all_clients) - before_all)
            spent += play_euros
            row = {"arm": arm_name, **score.score(case, played, label, arm=arm_name)}
            with plays_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"arm": arm_name, "case": case["id"], **played}, ensure_ascii=False) + "\n")
            with scores_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            done.add((str(case["id"]), arm_name))
            run_doc.update(totals())  # third review: a session that crashes later keeps the spend of every play it scored
            _write_run_json(run_path, run_doc)
        if stopped_by_cap:
            break

    kept, answered = thinking_summary(run_path)
    run_doc.update({
        "status": "stopped" if stopped_by_cap else "completed",
        "stop_reason": "cap_reached" if stopped_by_cap else "",
        **totals(),
        "thinking_kept": kept,
        "answered_exchanges": answered,
    })
    _write_run_json(run_path, run_doc)
    print(f"thinking kept in {kept} of {answered}")
    if stopped_by_cap:
        print(f"stopped: cap EUR {cap_eur:.2f} reached (spent EUR {spent:.4f}). Resume with: --resume {run_path}", file=sys.stderr)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    selected_arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    return run_eval(
        arm_names=selected_arms,
        model=args.model,
        reader_model=args.reader_model,
        cap_eur=args.cap_eur,
        yes=args.yes,
        resume=Path(args.resume) if args.resume else None,
    )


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
    p_run.add_argument("--resume", default=None, help="resume an earlier stopped run folder")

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
        try:
            print(json.dumps(report(Path(args.run_dir)), indent=2))
            return 0
        except ValueError as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
    return _cmd_run(args)


__all__ = [
    "LEAD_CODE",
    "lead_code",
    "PlayBudget",
    "BLOCKED_TOKENS",
    "DEFAULT_MODEL",
    "MAX_CAP_EUR",
    "LIVE_TESTS",
    "model_refusal",
    "run_gateway",
    "thinking_summary",
    "plan",
    "report",
    "run_eval",
    "main",
]
