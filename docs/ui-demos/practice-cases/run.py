"""Run a fixed set of invented DCLab cases and optionally export their inputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HOME = ("fraud", "churn", "segmentation", "retention", "sizing", "marketing")
STUDIO = (
    "metric_change", "forecasting", "regression", "multiclass", "text_tabular",
    "time_to_event", "places", "matching", "entity_tables", "ranking",
    "streams", "anomaly", "rare_event",
)
CASES = HOME + STUDIO + ("price",)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def worked(key, include_inputs, directory):
    import pandas as pd

    from dclab_core.replicas import campaign_uplift, customer_behaviours, retention_actions
    from dclab_rnd.scenario_room import worked_cases as w

    builders = {
        "fraud": w.fraud, "churn": w.churn, "segmentation": w.segmentation,
        "retention": lambda: w.experiments(True), "sizing": w.sizing,
        "marketing": lambda: w.experiments(False),
    }
    case = w.attach_plan(builders[key]())
    published = next(item for item in json.loads(w.OUT.read_text(encoding="utf-8")) if item["key"] == key)
    if include_inputs:
        if key == "segmentation":
            frame = customer_behaviours.generate(w.SEED, n=750).customers
        elif key == "retention":
            frame = retention_actions.generate(w.SEED).customers
        elif key == "marketing":
            frame = campaign_uplift.generate(w.SEED).customers
        elif key == "sizing":
            frame = pd.DataFrame(case["evidence"]["tiers"])
        else:
            frame = None
        if frame is not None:
            frame.to_csv(directory / "table.csv", index=False)
    return {
        "mode": case["mode"], "passed": case == published,
        "check": "The rebuilt evidence, handoffs and decision match the published Home example.",
        **{k: case[k] for k in ("title", "question", "metrics", "decision", "limit", "source", "assignments")},
    }


def studio(key, include_inputs, directory):
    from dclab_rnd.kinds import get
    from dclab_rnd.kinds.acceptance import ENGINE_MISSING, run

    kind = get(key)
    result = run(kind, seed=0)
    if include_inputs:
        case = kind.case(seed=0)
        if key == "metric_change":
            replica = case["replica"]
            replica.footfall.to_csv(directory / "footfall.csv", index=False)
            replica.sales.to_csv(directory / "sales.csv", index=False)
            write_json(directory / "semantic-layer.json", case["layer"].model_dump(mode="json"))
        else:
            if case.files:
                case.files(directory)
            else:
                case.table.to_csv(directory / "table.csv", index=False)
                if case.labels:
                    case.labels[0].to_csv(directory / "labels.csv", index=False)
            for name, frame in (case.tables or {}).items():
                frame.to_csv(directory / f"{name}.csv", index=False)
            if key == "rare_event":
                retail, _ = kind.retail_case(seed=0)
                retail.table.to_csv(directory / "retail_returns.csv", index=False)
    gaps = [item for item in result["missing"] if item != ENGINE_MISSING]
    return {
        **result, "title": kind.title, "seed": 0,
        "mode": "DCLab Core library" if not kind.runs_in_engine else "DCLab Studio acceptance",
        "passed": bool(result["checks"]) and not gaps,
    }


def price():
    from dclab_rnd.scenario_room.cases import CASES as scenarios, execute, options

    history = []
    for action in ("scope", "audit", "simple", "enriched", "capacity", "terms", "brief"):
        if action not in options("price", [step["action"] for step in history]):
            raise RuntimeError(f"Scenario Room refused the {action} step")
        text, evidence = execute("price", action, limit=1200, history=history)
        history.append({"action": action, "finding": text, "evidence": evidence})
    final = history[-1]["evidence"]
    low, high = final["interval_95_eur"]
    return {
        "title": scenarios["price"].title, "question": scenarios["price"].question,
        "mode": "Scenario Room deterministic tools", "seed": 417,
        "passed": final["exposures_per_arm"] == 600 and low < 0 < high and final["operating_limit"] == 1200,
        "decision": "Keep the price decision open. Run a bounded follow-up pilot.",
        "metrics": final, "steps": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES, help="Repeat to run more than one case. Default: all.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for local reports.")
    parser.add_argument("--inputs", action="store_true", help="Also export the available invented input tables.")
    args = parser.parse_args()
    chosen = tuple(dict.fromkeys(args.case or CASES))
    args.output.mkdir(parents=True)
    os.environ.update(
        DCLAB_AGENT_HOME=str((args.output / "workspace").resolve()),
        DCLAB_DATABASE_URL="", DCLAB_FILES_URL="", DCLAB_NO_LIVE_MODELS="1", DCLAB_DECISION_SHADOW="0",
    )

    results = {}
    for key in chosen:
        print(f"{key}: running", flush=True)
        directory = args.output / key
        directory.mkdir()
        try:
            if key in HOME:
                result = worked(key, args.inputs, directory)
            elif key in STUDIO:
                result = studio(key, args.inputs, directory)
            else:
                result = price()
        except Exception as exc:
            result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        write_json(directory / "reference.json", result)
        results[key] = {"passed": result["passed"], "mode": result.get("mode"), "report": f"{key}/reference.json"}
        print(f"{key}: {'PASS' if result['passed'] else 'CHECK REPORT'}", flush=True)
    write_json(args.output / "summary.json", {"synthetic": True, "live_model_calls": False, "cases": results})
    print(f"{sum(item['passed'] for item in results.values())}/{len(results)} passed. Reports: {args.output}", flush=True)
    return 0 if all(item["passed"] for item in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
