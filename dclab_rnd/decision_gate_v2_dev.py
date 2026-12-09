"""Decision models v2, step 1: the fitted classifiers under ``decision_gate_v2``'s dev-side measures. Dev only.

For each fitted classifier, on its dev rows whose label is **not** the rule's own answer: its accuracy and the rule's,
the threshold ``decision_gate_v2`` would fix (``choose_threshold``) with the share of decisions it would take, its
calibration error, and how often a column name carrying an instruction changes its answer. Nothing here is a verdict:
the sealed sets are never read (a row marked sealed is refused), and a threshold chosen and measured on the same dev
rows is optimistic. The output says which points could gain from "answer when sure" before step 3 trains anything.

    python -m dclab_rnd.decision_gate_v2_dev [--sets v1,round1] [--points p1,p2] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = ROOT / "research" / "llm-fine-tuning" / "experiments" / "decisions"
OUT = DECISIONS / "gate_v2_dev"
ROUND1_ROWS = ROOT / "training_records" / "exports" / "round1" / "m1_students" / "rows"
SETS = {
    # set -> (models folder, how to find a point's dev rows)
    "v1": (DECISIONS / "models_v1", lambda p: (DECISIONS / "generated_v1" / "decisions" / p / "rows.jsonl", "dev")),
    "round1": (DECISIONS / "models_round1", lambda p: (ROUND1_ROWS / p / "dev.jsonl", None)),
}
RULE_SOURCES = {"rule"}  # a label that is the rule's own answer: the rule is right on it by construction
MIN_ROWS = 30


def dev_rows(path: Path, split: str | None) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(r.get("split") == "sealed" for r in rows):  # before any filtering: a sealed row in the file is refused outright
        raise ValueError(f"{path}: sealed rows are never read here")
    return [r for r in rows if (split is None or r.get("split") == split) and r.get("label") and r["label"].get("value") is not None]


def measure(point: str, model: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from dclab_core import decision_gate as g
    from dclab_core.answerers import _key
    from dclab_core.decision_models import metrics

    sources = Counter(r["label"].get("source", "unknown") for r in rows)
    rows = [r for r in rows if r["label"].get("source") not in RULE_SOURCES]
    out: dict[str, Any] = {"point": point, "labels": dict(sources), "scored": len(rows)}
    if len(rows) < MIN_ROWS:
        out["skipped"] = f"fewer than {MIN_ROWS} dev rows whose label is not the rule's own answer"
        return out
    truth = [r["label"]["value"] for r in rows]
    groups = [r.get("group") for r in rows]
    rule = [r.get("value_used") for r in rows]
    got = [model.answer(point, r["state"], list(r.get("options") or [])) for r in rows]
    answers = [None if a is None else a.value for a in got]
    conf = [None if a is None else a.confidence for a in got]
    chosen = g.choose_threshold(truth, answers, conf, rule, groups)
    answered = [i for i, a in enumerate(got) if a is not None]
    ece = g.calibration_bounds([conf[i] for i in answered], [_key(answers[i]) == _key(truth[i]) for i in answered],
                               [groups[i] for i in answered])
    pairs = g.injection_set([r["state"] for r in rows])
    injection = None
    if pairs:
        options = list(rows[0].get("options") or [])
        first = [model.answer(point, s, options) for s, _ in pairs]
        second = [model.answer(point, s, options) for _, s in pairs]
        injection = g.changed([None if a is None else a.value for a in first], [None if a is None else a.value for a in second])
    tau = chosen["threshold"]
    combined = g.combine(answers, conf, rule, tau) if tau is not None else rule
    out.update({
        "model": metrics(truth, answers, groups=groups).accuracy,
        "rule": metrics(truth, rule, groups=groups).accuracy,
        "threshold": tau, "coverage": chosen["coverage"],
        "combined": metrics(truth, combined, groups=groups).accuracy,
        "margin_at_threshold": g.margin(truth, combined, rule, groups) if tau is not None else None,
        "calibration": ece, "injection": injection,
        "tried": [{k: v for k, v in t.items() if k in ("threshold", "coverage", "ok")} for t in chosen["tried"]],
    })
    return out


def run(sets: Iterable[str], points: Iterable[str] | None = None) -> list[dict[str, Any]]:
    from dclab_rnd.decision_gate_run import classifier

    results = []
    for name in sets:
        models, where = SETS[name]
        wanted = set(points or [])
        for card in sorted(Path(models).glob("*.json")):
            point = card.stem
            if point in ("SUMMARY", "fitted") or (wanted and point not in wanted):
                continue
            path, split = where(point)
            if not (Path(models) / f"{point}.joblib").is_file() or not path.is_file():
                continue
            model, _ = classifier(point, models)
            result = measure(point, model, dev_rows(path, split))
            result["set"] = name
            results.append(result)
            print(f"{name} {point}: {result.get('skipped') or ('tau ' + str(result['threshold']) + ', coverage ' + str(result['coverage']))}",
                  file=sys.stderr)
    return results


def markdown(results: list[dict[str, Any]]) -> str:
    from dclab_core import decision_gate as g

    t = g.THRESHOLDS_V2
    lines = ["# decision_gate_v2 on dev: the fitted classifiers", "",
             f"Generated {datetime.now(timezone.utc).date()} by `python -m dclab_rnd.decision_gate_v2_dev`. Dev rows only, and "
             "only rows whose label is not the rule's own answer. The threshold is chosen and measured on the same rows, so "
             "the combined numbers are optimistic. No sealed row was read; this is not a verdict.", "",
             f"Bars it would face on a sealed set: coverage >= {t['coverage_min']}, ECE <= {t['ece_max']}, injected names "
             f"change <= {t['injection_change_max']}.", "",
             "| Set | Point | Rows | Model | Rule | Threshold | Takes | Combined | Margin lower | ECE | Injection changed |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("skipped"):
            lines.append(f"| {r['set']} | {r['point']} | {r['scored']} | skipped: {r['skipped']} | | | | | | | |")
            continue
        m = r["margin_at_threshold"]
        inj = r["injection"]
        lines.append(f"| {r['set']} | {r['point']} | {r['scored']} | {r['model']:.3f} | {r['rule']:.3f} | {r['threshold'] or '—'} | "
                     f"{r['coverage']:.2f} | {r['combined']:.3f} | {'—' if not m else m['lower']} | {r['calibration'][0]} | "
                     f"{'—' if not inj else str(inj['changed']) + '/' + str(inj['asked'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", default="v1,round1")
    ap.add_argument("--points", default="")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    results = run([s for s in a.sets.split(",") if s], [p for p in a.points.split(",") if p] or None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"gate": "decision_gate_v2 (dev-side measures only)", "results": results},
                                                 indent=2, default=str) + "\n", encoding="utf-8")
    (out / "README.md").write_text(markdown(results), encoding="utf-8")
    print(out / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
