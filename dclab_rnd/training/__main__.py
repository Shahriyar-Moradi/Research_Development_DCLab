"""``python -m dclab_rnd.training COMMAND``: Training Round 1's commands (see ``dclab_rnd/training/__init__.py``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

COMMANDS = ["check", "inventory", "intake", "recipes", "export", "train-classifiers", "bundle", "bundle-verify", "collect",
            "exam-questions", "exam-answer", "exam-score", "score-options", "try-decision"]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dclab_rnd.training", description="Training Round 1")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("action", nargs="?", default=None, help="intake: plan (reads only) or run")
    parser.add_argument("--type", action="append", dest="types", help="a model type (repeat for check); one for export and the exam commands")
    parser.add_argument("--limit", type=int, default=None, help="check: rows per split (a quick look, never a pass); export, bundle: rows per set; exam-answer: questions")
    parser.add_argument("--store", default=None, help="the store's root (default DCLAB_STORE, else training_records/store)")
    parser.add_argument("--drive", default=None, help="intake: the drive's mount point (default /Volumes/ADATA PRO)")
    parser.add_argument("--stage", default=None, help="intake run: stage into this folder (on the Mac) instead of onto the drive")
    parser.add_argument("--yes", action="store_true", help="intake run: stage and run the store (without it, the plan only)")
    parser.add_argument("--out", default=None, help="export, bundle, collect, exam-questions, exam-answer, train-classifiers: where")
    parser.add_argument("--export", default=None, help="train-classifiers: the export folder")
    parser.add_argument("--points", default="", help="train-classifiers: only these points (comma-separated)")
    parser.add_argument("--max-rows", type=int, default=None, help="train-classifiers: at most N rows per split (a dry run)")
    parser.add_argument("--no-providers", action="store_true", help="export: leave the commercial models' rows out (the ablation)")
    parser.add_argument("--no-open-weights", action="store_true", help="export: leave the open-weights models' rows (Qwen) out (the second ablation)")
    parser.add_argument("--questions", default=None, help="exam-answer: the questions file of the bundle")
    parser.add_argument("--answers", default=None, help="exam-score: the answers file")
    parser.add_argument("--version", default=None, help="exam-answer, exam-score: the version's name")
    parser.add_argument("--home", default=None, help="exam-answer: the run's live folder (its exchanges kept whole there, sealed)")
    parser.add_argument("--run", default=None, help="score-options: a decision_llm run folder (runs/decision_llm/<stamp>)")
    parser.add_argument("--base", default=None, help="score-options: a base model alone (the model before training)")
    parser.add_argument("--bundle", default=None, help="score-options: the bundle folder (default: the run's, else round1's)")
    parser.add_argument("--data", default=None, help="score-options: the dev file (default <bundle>/data/decision_llm/valid.jsonl)")
    parser.add_argument("--per-point", type=int, default=200, help="score-options: at most N dev rows per point (0: all)")
    args = parser.parse_args(argv)
    if args.command == "score-options":
        return _score_options(args, parser)
    if args.command == "try-decision":
        return _try_decision(args, parser)
    from ..store.layout import Layout

    layout = Layout(args.store) if args.store else None
    if args.command in ("check", "inventory"):
        from . import check

        report = check.run(layout, args.types, args.limit)
        paths = check.write(report)
        if args.command == "inventory":
            print(json.dumps(check.inventory(report)["by_type"], indent=1))
        else:
            for mt, t in report["by_type"].items():
                print(f"{mt}: {t['sets']} sets {t['verdicts']} train {t['train_rows']} trainable {t['trainable_train']} rights {t['rights']}")
            print("PASSED" if report["passed"] else f"BLOCKED: {', '.join(report['blocked'])}")
        print("written:", *[str(p) for p in paths], sep="\n  ")
        return 0 if report["passed"] else 1
    if args.command == "intake":
        from . import intake

        drive = Path(args.drive) if args.drive else intake.DRIVE
        if args.action not in ("plan", "run"):
            parser.error("intake needs plan or run")
        report = intake.plan(drive) if args.action == "plan" else intake.run(drive, yes=args.yes, stage_dir=Path(args.stage) if args.stage else None)
        doc = report if args.action == "plan" else report["plan"]
        if not doc.get("mounted"):
            print(doc.get("note"))
        for t in doc.get("tars", []):
            print(f"{t['tar']}: {t['state']}; {t['files']} files; to stage: {len(t['to_stage'])} workspaces, {t['new_bytes'] / 1e6:.1f} MB new")
        for s in report.get("steps", []):
            print(("ok   " if s["ok"] else "FAIL ") + s["step"] + ("" if s["ok"] else f": {s.get('why', 'see the log')}"))
        path = intake.write(report if args.action == "run" else {"plan": report, "started": report["at"]})
        print("written:", path)
        return 0 if all(s["ok"] for s in report.get("steps", [])) else 1
    if args.command == "recipes":
        from . import recipes

        print(json.dumps(recipes.all_docs(), indent=1, default=str))
        return 0
    if args.command == "export":
        from .export import export

        if not (args.types and args.out):
            parser.error("export needs --type and --out")
        doc = export(args.types[0], Path(args.out), layout, providers=not args.no_providers, limit=args.limit, open_weights=not args.no_open_weights)
        print(json.dumps({k: v for k, v in doc.items() if k != "files"}, indent=1, default=str)[:4000])
        return 0
    if args.command == "train-classifiers":
        from .classifiers import train_all

        if not (args.export and args.out):
            parser.error("train-classifiers needs --export and --out")
        doc = train_all(Path(args.export), Path(args.out), [p for p in args.points.split(",") if p], args.max_rows)
        for r in doc["points"]:
            dev, rule = (r.get("dev") or {}), (r.get("rule_dev") or {})
            print(f"{r['point']:<40} " + (f"dev {dev.get('accuracy')} rule {rule.get('accuracy')} ({r['family']}, {r['rows']} rows)" if r["trained"] else f"not trained: {r['why']}"))
        return 0
    if args.command in ("bundle", "bundle-verify", "collect"):
        from . import bundle

        out = Path(args.out) if args.out else bundle.DEFAULT_OUT
        if args.command == "bundle":
            doc = bundle.build(out, limit=args.limit, layout=layout)
            print(json.dumps({k: v for k, v in doc.items() if k != "files"}, indent=1, default=str))
            doc = bundle.verify(out)
        elif args.command == "bundle-verify":
            doc = bundle.verify(out)
        else:
            doc = bundle.collect(out)
        print(json.dumps(doc, indent=1, default=str))
        return 0 if doc.get("ok", True) else 1
    if args.command == "exam-questions":
        from . import sit

        if not (args.types and args.out):
            parser.error("exam-questions needs --type and --out")
        print(json.dumps(sit.write_questions(args.types[0], Path(args.out), layout), indent=1))
        return 0
    if args.command == "exam-answer":
        if not (args.questions and args.out and args.version and args.home):
            parser.error("exam-answer needs --questions, --out, --version and --home")
        home = Path(args.home).resolve()
        home.mkdir(parents=True, exist_ok=True)
        os.environ.update({"DCLAB_AGENT_HOME": str(home), "DCLAB_DATABASE_URL": ""})
        os.environ.pop("DCLAB_NO_LIVE_MODELS", None)
        from .. import experience, ledger
        from ..models.gateway import Gateway, mark_invented_tables
        from . import sit

        experience.install(experience.open_log(home))
        ledger.install(ledger.open_ledger(home))
        experience.sealed_run("sealed_exam_sit", vault=home / "exam_vault" / args.version.replace("/", "_"))  # sealed words: whole in the vault, never where the store reads
        gateway = Gateway()
        mark_invented_tables(gateway, "the store's frozen exam: the owner's own runs on invented or public tables")
        with experience.bind(run=f"exam_sit:{args.version}"):
            counts = sit.answer(Path(args.questions), Path(args.out), sit.gateway_asker(gateway), args.limit)
        print(json.dumps(counts, indent=1))
        return 0
    if args.command == "exam-score":
        from . import sit

        if not (args.types and args.answers and args.version):
            parser.error("exam-score needs --type, --answers and --version")
        print(json.dumps(sit.score(args.types[0], Path(args.answers), args.version, layout=layout), indent=1, default=str))
        return 0
    return 2


def _score_options(args, parser) -> int:
    """Option scoring on the dev rows (``option_scoring``): the tuned model's probability for each option, calibrated."""
    import time

    from . import option_scoring as OS

    DEFAULT_OUT = Path(__file__).resolve().parents[2] / "training_records" / "training_bundle" / "round1"  # bundle.DEFAULT_OUT, without its imports

    if bool(args.run) == bool(args.base):
        parser.error("score-options needs --run RUN_DIR or --base REPO (one of them)")
    run_dir = Path(args.run).resolve() if args.run else None
    bundle = Path(args.bundle) if args.bundle else (run_dir.parents[2] if run_dir else DEFAULT_OUT)
    data = Path(args.data) if args.data else bundle / "data" / "decision_llm" / "valid.jsonl"
    if "sealed" in str(data):
        parser.error("score-options reads dev rows only; the sealed set is the gate's, run once")
    model, adapter, who = OS.run_model(run_dir, args.base, bundle)
    rows = OS.load_rows(data, per_point=args.per_point or None)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else (run_dir / "option_scoring" / stamp if run_dir else bundle / "runs" / "option_scoring_base" / stamp)
    print(f"{len(rows)} dev rows, model {model}" + (f" + {adapter}" if adapter else " (no adapter)"), flush=True)
    started = time.time()
    done = [0]

    def tick(_row):
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  {done[0]}/{len(rows)} rows, {time.time() - started:.0f} s", flush=True)

    scored = OS.score_rows(rows, OS.mlx_scorer(model, adapter), on_row=tick)
    scored, temps = OS.cross_fit(scored)
    doc = {**who, "data": str(data), "per_point": args.per_point, "seconds": round(time.time() - started, 1),
           **OS.summary(scored, temps)}
    paths = OS.write(out, scored, doc)
    a = doc["all"]
    print(f"accuracy {a['calibrated']['accuracy']}  ECE raw {a['raw']['ece']} -> calibrated {a['calibrated']['ece']}  "
          f"macro {doc['macro_accuracy_points_with_20_rows']}")
    for c in a["calibrated"]["abstain_curve"]:
        print(f"  p >= {c['threshold']}: answers {c['answered']} of the rows, accuracy {c['accuracy']}")
    print("written:", *[str(p) for p in paths], sep="\n  ")
    return 0


def _try_decision(args, parser) -> int:
    """Ask the decision model yourself (``try_decision``): pick a decision, change its facts, see every option's probability."""
    import time

    from . import option_scoring as OS
    from . import try_decision as TD

    if bool(args.run) == bool(args.base):
        parser.error("try-decision needs --run RUN_DIR or --base REPO (one of them)")
    run_dir = Path(args.run).resolve() if args.run else None
    bundle = Path(args.bundle) if args.bundle else (run_dir.parents[2] if run_dir else Path(__file__).resolve().parents[2] / "training_records" / "training_bundle" / "round1")
    data = Path(args.data) if args.data else bundle / "data" / "decision_llm" / "valid.jsonl"
    if "sealed" in str(data):
        parser.error("try-decision reads dev rows only")
    model, adapter, _ = OS.run_model(run_dir, args.base, bundle)
    print("Loading the model ...", flush=True)
    log = (run_dir or bundle / "runs" / "try_base") / "try_sessions" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    asked = TD.session(OS.mlx_scorer(model, adapter), data, log, TD.temperature_of(run_dir))
    print(f"{asked} questions; kept in {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
