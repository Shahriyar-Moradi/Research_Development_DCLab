"""``python -m dclab_rnd.training COMMAND``: Training Round 1's commands (see ``dclab_rnd/training/__init__.py``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

COMMANDS = ["check", "inventory", "intake", "recipes", "export", "train-classifiers", "bundle", "bundle-verify", "collect",
            "exam-questions", "exam-answer", "exam-score"]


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
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    sys.exit(main())
