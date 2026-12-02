"""Round 1's classifiers (m1, m2, m3, m6, m7_routing), trained on this Mac from the export (Training Round 1, T4).

For every point under ``<export>/rows/``: ``dclab_core.decision_models.train`` (logistic regression or boosted trees,
chosen on folds grouped by table, project or draft; calibrated; measured on dev beside the rule). The fitted model goes to
``<out>/<point>.joblib`` (not committed) and its card to ``<out>/<point>.json``; ``SUMMARY.json`` lists every point with
its dev score beside the rule's, or why it was not trained. Dev only: the sealed verdict is ``decision_gate_run`` on the
round's fresh sealed set, once, and promotion stays the owner's audited switch.

Rows are equal in weight here (``decision_models.train`` takes no weights): the card's ``label_sources`` say who gave the
labels, and round 1 trains a second time without the providers' rows (the export's ``--no-providers``) to show what they add.

    python -m dclab_rnd.training train-classifiers --export DIR --out DIR [--points p1,p2] [--max-rows N]
"""

from __future__ import annotations

import json
from collections import Counter
import time
from pathlib import Path
from typing import Any, Iterable, Optional

MIN_ROWS, MIN_GROUPS = 20, 2
MAX_LABEL_SHARE, MAX_LABELS_FREE = 0.2, 50
MIN_LABEL_ROWS, LARGE_POINT = 10, 1000  # more labels than a fifth of the rows (beyond 50) read as identifiers, not classes


def _read(path: Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def train_point(point: str, folder: Path, out: Path, max_rows: Optional[int] = None, folds: int = 5) -> dict[str, Any]:
    import joblib

    from dclab_core import decision_models as dm

    train, dev = _read(folder / "train.jsonl", max_rows), _read(folder / "dev.jsonl", max_rows)
    # a label seen in a single group cannot sit in both a training and a validation fold: its rows are set aside, counted
    in_groups: dict[str, set] = {}
    for r in train:
        in_groups.setdefault(json.dumps(r["label"]["value"], sort_keys=True, default=str), set()).add(r["group"])
    counts = Counter(json.dumps(r["label"]["value"], sort_keys=True, default=str) for r in train)
    # and on a large point a label of fewer than MIN_LABEL_ROWS rows: too rare to learn, and the boosted trees' own
    # stratified early-stopping split fails on a class with one row in a fold (walk.next_step, 2026-12-03)
    rare = {k for k, g in in_groups.items() if len(g) < MIN_GROUPS or (len(train) >= LARGE_POINT and counts[k] < MIN_LABEL_ROWS)}
    set_aside = sum(1 for r in train if json.dumps(r["label"]["value"], sort_keys=True, default=str) in rare)
    if rare and len(rare) < len(in_groups):
        train = [r for r in train if json.dumps(r["label"]["value"], sort_keys=True, default=str) not in rare]
    groups = {r["group"] for r in train}
    labels = {json.dumps(r["label"]["value"], sort_keys=True, default=str) for r in train}
    if len(train) < MIN_ROWS or len(groups) < MIN_GROUPS or len(labels) < 2:
        return {"point": point, "trained": False, "why": f"{len(train)} rows, {len(groups)} groups, {len(labels)} labels "
                f"(needs {MIN_ROWS} rows, {MIN_GROUPS} groups, 2 labels)"}
    if len(labels) > MAX_LABELS_FREE and len(labels) > MAX_LABEL_SHARE * len(train):
        return {"point": point, "trained": False, "why": f"{len(labels)} labels in {len(train)} rows: the labels look like identifiers, "
                "not classes (a one-vs-rest model of that size does not fit in memory); fix the export"}
    started = time.monotonic()
    model, card = dm.train(point, train, dev, folds=folds)
    out.mkdir(parents=True, exist_ok=True)
    safe = point.replace("/", "__")
    joblib.dump(model, out / f"{safe}.joblib")
    (out / f"{safe}.json").write_text(card.model_dump_json(indent=1), encoding="utf-8")
    doc = json.loads(card.model_dump_json())
    return {"point": point, "trained": True, "seconds": round(time.monotonic() - started, 1), "rows": len(train), "dev_rows": len(dev),
            "groups": len(groups), "family": doc.get("family"), "strength": doc.get("strength"), "version": doc.get("version"),
            "dev": doc.get("dev"), "rule_dev": doc.get("rule_dev"),
            "set_aside": {"labels": len(rare), "rows": set_aside,
                          "why": f"seen in one group, or under {MIN_LABEL_ROWS} rows on a point of {LARGE_POINT}+ rows"} if rare else None,
            "label_sources": dict(__import__("collections").Counter(r["label"]["source"] for r in train))}


def train_all(export: Path, out: Path, points: Iterable[str] = (), max_rows: Optional[int] = None) -> dict[str, Any]:
    wanted = set(points)
    results = []
    rows_dir = export / "rows"
    # a point is every folder holding its rows; a point's name may hold a slash (team/orchestra.next_step), so search down
    folders = sorted({f.parent for f in rows_dir.rglob("train.jsonl")}) if rows_dir.is_dir() else []
    for folder in folders:
        point = folder.relative_to(rows_dir).as_posix()
        if wanted and point not in wanted:
            continue
        try:
            results.append(train_point(point, folder, out, max_rows))
        except ValueError as exc:  # the trainer's own refusals (sealed rows, one table): said, never hidden
            results.append({"point": point, "trained": False, "why": str(exc)})
    manifest = json.loads((export / "MANIFEST.json").read_text(encoding="utf-8")) if (export / "MANIFEST.json").is_file() else {}
    doc = {"export": str(export), "export_files": manifest.get("files"), "providers": manifest.get("providers"), "max_rows": max_rows,
           "points": results, "trained": sum(1 for r in results if r["trained"]),
           "rule": "dev only, beside the rule; the sealed verdict is decision_gate_run on the round's fresh sealed set, once"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "SUMMARY.json").write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")
    return doc


__all__ = ["train_point", "train_all", "MIN_ROWS", "MIN_GROUPS"]
