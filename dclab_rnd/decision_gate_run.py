"""The decision classifiers judged once on their sealed decisions (package 22.3): ``make decision-gate``.

For each point, the classifier built by ``make decision-models`` (its version checked against its committed card)
answers the point's sealed decisions once; ``dclab_core.decision_gate`` (fixed before the run) judges it beside the
rule. The sealed file is read only here, and only when its contents match the fingerprint committed in the generated
sets' ``MANIFEST.json``; a point whose sealed set was judged is refused under any gate version (a later gate needs a
new sealed partition, from a new generated set), and a gate version judges every point by the same thresholds. Each
verdict is an evidence record in ``evidence/campaigns/decision_models_v1/results/DMG-NNN_<point>.json``.

    python -m dclab_rnd.decision_gate_run [--set v1|v2|images|round1] [--points p1,p2] [--answerer classifier|tuned] [--yes]

Training Round 1 (2026-12-01): any answerer may sit a point's sealed set, not only a fitted classifier: ``--answerer tuned``
asks the owner's fine-tuned model through the gateway's tuned tier (``decision_model_compare.local_gateway``: local, or
remote with ``--cap-eur``), exactly as it was trained (``decision_export.request``). The ``round1`` set is a fresh
generation (first seed 1000, never drawn by v1, the committee's set or benchgen_v2), so round 1's models have a sealed
partition no earlier gate read.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "research" / "llm-fine-tuning" / "experiments" / "decisions" / "generated_v1"
MODELS = ROOT / "research" / "llm-fine-tuning" / "experiments" / "decisions" / "models_v1"
RESULTS = ROOT / "evidence" / "campaigns" / "decision_models_v1" / "results"
DECISIONS = ROOT / "research" / "llm-fine-tuning" / "experiments" / "decisions"
SETS = {"v1": (GENERATED, MODELS), "v2": (DECISIONS / "generated_v2", DECISIONS / "models_v2"),  # 29.5: every generation's students sit their exam
        "images": (DECISIONS / "generated_images_v1", DECISIONS / "models_images_v1"),
        "real": (DECISIONS / "real_v1", DECISIONS / "models_real_v1"),
        "v3": (DECISIONS / "generated_v3", DECISIONS / "models_v3"),
        # Training Round 1 (2026-12-01): every candidate its own fresh seed block, pinned before any read, so no answerer
        # spends another's sealed set: the classifiers (with and without the providers' rows) and the tuned decision LLM
        "round1": (DECISIONS / "generated_round1", DECISIONS / "models_round1"),
        "round1_np": (DECISIONS / "generated_round1_np", DECISIONS / "models_round1_np"),
        "round1_llm": (DECISIONS / "generated_round1_llm", DECISIONS / "models_round1_llm")}
ROUNDS = {"round1": ("classifier", 1000), "round1_np": ("classifier", 1100), "round1_llm": ("tuned", 1200)}  # set -> (who may sit it, first seed)
ROUND1_GEN = ["--seeds", "24", "--first", "1000", "--out", str(DECISIONS / "generated_round1")]  # how round1 is made (make decisions-gen ARGS=...)
TRAINING_RESULTS = ROOT / "evidence" / "campaigns" / "training_v1" / "sealed"  # the round sets' verdicts
MAX_ERROR_SHARE = 0.05  # a tuned run whose requests failed on more than this share writes no record: the set is not spent by a broken endpoint


def round_gen(name: str) -> list[str]:
    """The decisions_gen arguments of a round set (24 seeds from its own first seed: blocks never overlap)."""
    return ["--seeds", "24", "--first", str(ROUNDS[name][1]), "--out", str(SETS[name][0])]


def sealed_home(version: str, base: Path | None = None) -> Path:
    """A tuned run's own live folder (CLAUDE.md rules 9-10), its exchanges kept whole only in a sealed vault: a sealed
    decision's state, the tuned model's answer and its thinking never land where the store reads (2026-12-01 review)."""
    import os
    from datetime import datetime, timezone

    from dclab_rnd import experience, ledger

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    home = (base or ROOT / "agent_runs" / "live_tests") / f"{stamp}-round1-sealed-gate"
    home.mkdir(parents=True, exist_ok=True)
    os.environ.update({"DCLAB_AGENT_HOME": str(home), "DCLAB_DATABASE_URL": ""})
    experience.install(experience.open_log(home))
    ledger.install(ledger.open_ledger(home))
    experience.sealed_run("sealed_round1_gate", vault=home / "exam_vault" / version.replace("/", "_"))
    return home


class EndpointFailed(RuntimeError):
    """The tuned endpoint failed before or during a sealed run: no record is written, the sealed set is not spent."""  # step 5 (2026-10-25): the mapped students, on seeds v2 never drew  # 29.15: real OpenML tables, their declared truths (the owner, 2026-10-25)


def sealed_fingerprint(rows: list[dict[str, Any]]) -> str:
    """The fingerprint ``make decisions-gen`` commits: what the sealed decisions hold, not only which they are."""
    content = sorted(json.dumps({k: x[k] for k in ("record", "state", "label")}, sort_keys=True, default=str) for x in rows)
    return hashlib.sha256("\n".join(content).encode()).hexdigest()


def records(results: Path = RESULTS) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results).glob("DMG-*.json"))] if Path(results).exists() else []


def spent(point: str, fingerprint: str, results: Path = RESULTS) -> bool:
    """Whether this point's sealed set (by its fingerprint) was judged, under any gate version: a sealed set is read once."""
    return any(d.get("point") == point and d.get("sealed", {}).get("fingerprint") == fingerprint for d in records(results))


def committed_fingerprint(point: str, generated: Path = GENERATED) -> str:
    return json.loads((Path(generated) / "MANIFEST.json").read_text(encoding="utf-8"))["sets"][point]["sealed_fingerprint"]


def sealed(point: str, generated: Path = GENERATED) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in (Path(generated) / "decisions" / point / "sealed.jsonl").read_text(encoding="utf-8").splitlines()]
    if sealed_fingerprint(rows) != committed_fingerprint(point, generated):
        raise ValueError(f"{point}: the sealed decisions differ from the committed fingerprint (rebuild with make decisions-gen)")
    return rows


def classifier(point: str, models: Path = MODELS) -> tuple[Any, dict[str, Any]]:
    """The fitted classifier of a point and its card (its version checked against the card)."""
    import joblib

    card = json.loads((Path(models) / f"{point}.json").read_text(encoding="utf-8"))
    model = joblib.load(Path(models) / f"{point}.joblib")
    if model.version != card["version"]:
        raise ValueError(f"{point}: the fitted model ({model.version}) is not the one its card describes ({card['version']})")
    return model, {"name": card["name"], "version": card["version"], "family": card["family"], "strength": card["strength"],
                   "trained_set": card["trained_set"], "chosen_by": card.get("chosen_by")}


def judge(point: str, generated: Path = GENERATED, models: Path = MODELS, results: Path = RESULTS, exclude: tuple = (), why: str = "",
          answerer: Any = None, about: dict[str, Any] | None = None) -> Path:
    """``exclude``: truths left out of the judged rows, decided before the sealed set is read and kept in the record with
    ``why`` (the role student on real tables: identifiers are the point column.is_identifier's, asked first).
    ``answerer``: any ``DecisionAnswerer`` (``answer(point, state, options)``), with ``about`` naming it in the record
    (its name, version, family, what it was trained on); None for the point's fitted classifier under ``models``."""
    from dclab_core import decision_gate

    fingerprint = committed_fingerprint(point, generated)
    if spent(point, fingerprint, results):
        raise ValueError(f"{point}: its sealed set was judged; it is spent under every gate (a new gate needs a new sealed set)")
    for d in records(results):  # one gate version, one set of thresholds, whatever was judged first
        if d["gate"]["version"] == decision_gate.VERSION and d["gate"]["thresholds"] != decision_gate.THRESHOLDS:
            raise ValueError(f"{decision_gate.VERSION}'s thresholds differ from those it judged {d['point']} by: a new gate needs a new version")
    if answerer is None:
        model, card = classifier(point, models)
    else:
        model, card = answerer, {"name": getattr(answerer, "name", "answerer"), "version": getattr(answerer, "version", "?"),
                                 "family": "answerer", "strength": None, "trained_set": None, **(about or {})}
    rows = [r for r in sealed(point, generated) if r.get("label") and r["label"].get("value") is not None]
    left_out = sum(1 for r in rows if r["label"]["value"] in set(exclude))
    rows = [r for r in rows if r["label"]["value"] not in set(exclude)]
    answers, errors = [], 0
    for r in rows:
        try:
            options = [o for o in r.get("options") or [] if o not in set(exclude)]  # a scoped exam: the left-out class is no answer either (DMG-014)
            got = model.answer(point, r["state"], options)
            answers.append(None if got is None else got.value)
        except Exception:  # noqa: BLE001 - an error is counted, never skipped
            answers.append(None)
            errors += 1
    if answerer is not None and rows:
        failed = int(getattr(model, "errors", 0) or 0)
        if failed / len(rows) > MAX_ERROR_SHARE:
            raise EndpointFailed(f"{point}: {failed} of {len(rows)} requests failed (over {MAX_ERROR_SHARE:.0%}): no record written, "
                                 "the sealed set is not spent; fix the endpoint and run again")
    truth = [r["label"]["value"] for r in rows]
    result = decision_gate.verdict(truth, answers, [r.get("value_used") for r in rows], [r["group"] for r in rows], errors=errors)
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    n = 1 + max([int(p.name.split("_")[0].split("-")[1]) for p in results.glob("DMG-*.json")] or [0])
    ident = f"DMG-{n:03d}"
    doc = {"id": ident, "experiment_id": ident, "campaign_id": "decision_models_v1", "kind": "decision_model_gate",
           "status": "completed", "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "point": point,
           "model": card,  # a mapped student says whose answer it maps (chosen_by); another answerer says what it is (about)
           **({"model_errors": getattr(model, "errors", 0)} if answerer is not None else {}),
           "gate": {"version": decision_gate.VERSION, "thresholds": decision_gate.THRESHOLDS},
           "sealed": {"decisions": len(rows), "fingerprint": fingerprint, **({"left_out": left_out} if exclude else {})},
           **({"scope": {"excluded_truths": list(exclude), "why": why}} if exclude else {}),
           "verdict": result, "result": "pass" if result["pass"] else "fail",
           "rule": f"One run of {card['name']} on {len(rows)} sealed decisions of "
                   + ("real OpenML tables (their uploaders' declarations)" if Path(generated).name.startswith("real") else "generated tables")
                   + ", judged by a gate written before it" + (f"; scope fixed before the read: {why}" if exclude else "")
                   + "; not evidence of production readiness."}
    path = results / f"{ident}_{point}.json"
    path.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def preflight(answerer: Any, generated: Path, point: str) -> None:
    """One dev decision asked before any sealed one: a down endpoint or a reply cut by its token limit stops here."""
    path = Path(generated) / "decisions" / point / "rows.jsonl"  # train and dev rows, each with its split (the sealed ones apart)
    rows = (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()) if path.is_file() else iter(())
    row = next((r for r in rows if r.get("split") == "dev"), None)
    if row is None:
        raise EndpointFailed(f"{point}: no dev decision to check the endpoint with")
    if answerer.answer(point, row["state"], list(row.get("options") or [])) is None:
        raise EndpointFailed(f"{point}: the tuned model gave no answer to a dev decision (down, cut at its token limit, or off its options): "
                             "nothing sealed was read")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m dclab_rnd.decision_gate_run", description=__doc__.split("\n")[0])
    parser.add_argument("--set", default="v1", choices=tuple(SETS), help="29.5: which generation's students (their homework and their cards)")
    parser.add_argument("--points", default="")
    parser.add_argument("--yes", action="store_true", help="read the sealed sets (once: they are then spent for this gate)")
    parser.add_argument("--exclude", default="", help="truths left out of the judged rows (comma-separated), decided before the read")
    parser.add_argument("--why", default="", help="why they are left out (kept in the record)")
    parser.add_argument("--answerer", default="classifier", choices=("classifier", "tuned"),
                        help="who sits the sealed set: the point's fitted classifier, or the owner's tuned model (the tuned tier)")
    parser.add_argument("--cap-eur", type=float, default=None, help="--answerer tuned on a remote endpoint: the most it may spend")
    args = parser.parse_args(argv)
    generated, models = SETS[args.set]
    results = TRAINING_RESULTS if args.set in ROUNDS else RESULTS
    if args.set in ROUNDS and ROUNDS[args.set][0] != args.answerer:
        raise SystemExit(f"--set {args.set} is sat by the {ROUNDS[args.set][0]} only (each candidate has its own sealed block)")
    cards = [p.stem for p in models.glob("*.json") if p.stem not in ("fitted", "SKIPPED") and (models / f"{p.stem}.joblib").exists()]
    if args.answerer == "tuned":
        cards = sorted(json.loads((generated / "MANIFEST.json").read_text(encoding="utf-8"))["sets"]) if (generated / "MANIFEST.json").exists() else []
    points = [p for p in args.points.split(",") if p] or sorted(cards)
    if not args.yes:
        print(f"Would judge {', '.join(points)} ({args.set}, {args.answerer}) once on their sealed decisions; add --yes to run (each set is then spent).")
        return 0
    answerer, about = None, None
    if args.answerer == "tuned":
        from dclab_core import prompts
        from dclab_core.answerers import ModelAnswerer
        from dclab_rnd.core_advisor import GatewayAdvisor
        from dclab_rnd.decision_model_compare import local_gateway

        home = sealed_home(args.set)
        gateway, info = local_gateway(None, True, args.cap_eur)
        name = info.get("model") or "tuned"
        answerer = ModelAnswerer(GatewayAdvisor(gateway, max_tokens=1024, cap_eur=args.cap_eur), points, name=f"llm:{name}",
                                 version=prompts.fingerprints()["decision_answer"])
        about = {"family": "language_model", "served_by": "tuned tier", "local": info.get("local"), "trained_set": "the round's decision export",
                 "home": str(home)}
        preflight(answerer, generated, points[0])
    for point in points:
        if spent(point, committed_fingerprint(point, generated), results):
            print(f"{point:<26} already judged: its sealed set is spent")
            continue
        excluded = tuple(x for x in args.exclude.split(",") if x)
        if excluded and not args.why:
            raise SystemExit("--exclude needs --why: the scope is part of the record")
        doc = json.loads(judge(point, generated, models, results, exclude=excluded, why=args.why, answerer=answerer, about=about).read_text(encoding="utf-8"))
        v = doc["verdict"]
        print(f"{point:<26} {doc['result']:<4}  " + "  ".join(f"{c['criterion'].split(',')[0]}={c['value']}" for c in v["criteria"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
