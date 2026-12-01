"""Run and archive synthetic OpenRouter cases, optionally exporting public playback data."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from dclab_rnd import experience
from dclab_rnd.agent_eval.harness_ablation import capture, receipt
from dclab_rnd.archive import archive
from dclab_rnd.models.prices import price_of

from .__main__ import ROOT
from .engine import LiveAgents, ModelUnavailable, Room

LIMITS = {"delivery": 6, "renewal": 18, "price": 150}
QUESTIONS = {
    "delivery": "Which inputs were known when the order was dispatched?",
    "renewal": "Can the evidence tell us which customers will be persuaded by a call?",
    "price": "How should the business interpret the uncertainty of the revenue estimate?",
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "scenarios", nargs="*", help="delivery, renewal or price; default is all three"
    )
    cli.add_argument("--yes", action="store_true", help="Execute billable calls")
    cli.add_argument(
        "--cap-eur", type=float, default=0.05, help="Total budget for this run"
    )
    cli.add_argument("--export", type=Path, help="Destination for public playback JSON")
    args = cli.parse_args()
    keys = args.scenarios or list(LIMITS)
    if not set(keys) <= LIMITS.keys() or len(set(keys)) != len(keys):
        cli.error("Choose unique cases from delivery, renewal and price.")
    if not 0 < args.cap_eur <= 5:
        cli.error("Choose a cap above zero and at most €5.")
    if not args.yes:
        print(
            f"Would exercise {', '.join(keys)} with a total cap of €{args.cap_eur:.2f}. Add --yes to run."
        )
        return
    load_dotenv(ROOT / ".env")
    os.environ["DCLAB_DATABASE_URL"] = ""
    if not experience.model_text_allowed():
        cli.error(
            "Enable full exchange capture for this synthetic test workspace first."
        )
    run = (
        ROOT
        / "agent_runs/live_tests"
        / datetime.now(timezone.utc).strftime("scenario-room-%Y%m%dT%H%M%S%f")
    )
    run.mkdir(parents=True)
    agents = LiveAgents(run, args.cap_eur)
    room = Room(run / "projects", agents)
    write(
        run / "freeze.json",
        {
            "use": "evaluation_only",
            "scenarios": keys,
            "cap_eur": args.cap_eur,
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    write(
        run / "prices.json",
        {
            client.model: asdict(price_of(client.model))
            for client in agents.clients.values()
        },
    )
    finished = []
    failures = {}
    try:
        for key in keys:
            case = room.create(key, LIMITS[key])
            try:
                while case["status"] == "working":
                    case = room.update(case["id"], case["revision"], "step")
                    print(key, case["events"][-1]["action"], flush=True)
                case = room.update(
                    case["id"],
                    case["revision"],
                    "consult",
                    team="Data Science",
                    note=QUESTIONS[key],
                )
                case = room.update(case["id"], case["revision"], "approve")
            except ModelUnavailable as exc:
                failures[key] = str(exc)
                continue
            finished.append(
                {
                    "scenario": key,
                    "limit": case["limit"],
                    "model": agents.model,
                    "events": case["events"],
                }
            )
    finally:
        stats = capture(run)
        write(
            run / "result.json",
            {
                "completed": [r["scenario"] for r in finished],
                "failures": failures,
                "capture": stats,
            },
        )
        snapshot = archive(
            out=ROOT / "training_records", database=False, sources={"live_tests": [run]}
        )
        verified = receipt(run, Path(snapshot["snapshot"]))
        if (
            not verified["archived"]
            or not stats["ok"]
            or stats["ok"] != stats["whole"]
            or stats["ok"] != stats["with_thinking"]
        ):
            raise SystemExit(
                "Live record verification failed. Check the local archive receipt."
            )
    if failures:
        raise SystemExit("Cases stopped before approval: " + ", ".join(failures))
    if args.export:
        write(args.export, finished)
    print(
        "Verified",
        len(finished),
        "cases and",
        stats["ok"],
        "provider exchanges.",
        flush=True,
    )


if __name__ == "__main__":
    main()
