"""D3 (2026-12-09; rule in EXPERIMENTS.md "D3", fixed before any run): the training rows of the two D3 runs.

    d3_data.py d3a     # D2's rows (big1_plain's first 162,500) without the made-up column tasks
    d3_data.py d3b     # D1's rows (d1_clean) plus the extra free tables' real-target rows, built as cross's were
Both are checked: D3a's rebuild of big1_plain must match the original file byte for byte; no table of dev, selection,
test or the unseen list is in either set. Written to sprint_data/sets/ with a manifest, then a Vast bundle in exp/colab/.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episodes as EP  # noqa: E402
import exp as E  # noqa: E402
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402

PART0 = 162500


def forbidden() -> set[str]:
    sp = json.loads((T.RUN / "split.json").read_text())
    out = set(sp.get("unseen", [])) | set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    for role in ("dev", "selection"):
        out |= {t for t, _d, _i in E.tables(role)}
    return out


def _sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def _write(name: str, lines: list[str], man: dict) -> Path:
    f = SD.SETS / f"{name}.jsonl"
    f.write_text("".join(l + "\n" for l in lines))
    man = {"name": name, **man, "rows": len(lines), "sha256": _sha(f), "made": T.now()}
    (SD.SETS / f"{name}.json").write_text(json.dumps(man, indent=1))
    print({k: v for k, v in man.items() if k not in ("tables_list",)}, flush=True)
    return f


def d3a(jobs: int = 6) -> Path:
    from joblib import Parallel, delayed
    spec = json.loads(SD.SPECS.read_text())["sets"]["big1_plain"]["episodes"]
    todo = EP.training_tables(spec.get("extra", False))
    got = Parallel(n_jobs=jobs, verbose=2)(delayed(EP._episodes)(t, e, spec) for t, e, _o in todo)
    df = pd.DataFrame([r for g in got if not isinstance(g, str) for r in g])
    df = df.iloc[np.random.default_rng(spec.get("seed", 0)).permutation(len(df))].head(spec["rows"])
    lines = [T.line(r.text, r.task, json.loads(r.labels), r.true) for r in df.itertuples()]
    orig = (SD.SETS / "big1_plain.jsonl").read_bytes()
    if hashlib.sha256("".join(l + "\n" for l in lines).encode()).hexdigest() != hashlib.sha256(orig).hexdigest():
        raise SystemExit("the rebuild of big1_plain differs from the file: the kind tags can't be trusted")
    p0 = df.head(PART0)
    if set(p0["table"]) & forbidden():
        raise SystemExit("an evaluation table in D2's rows")
    keep = p0["kind"].ne("column").to_numpy()
    return _write("d3a_no_column", [l for l, k in zip(lines[:PART0], keep) if k], {
        "from": "big1_plain's first 162,500 rows (D2's rows, order kept), rebuilt with each row's task kind and checked byte for byte",
        "kinds_in_d2": {k: int(n) for k, n in p0["kind"].value_counts().items()},
        "removed": "kind == column (the made-up '<column> is <value>' tasks)", "tables": int(p0.loc[keep, "table"].nunique())})


def d3b() -> Path:
    d1 = (SD.SETS / "d1_clean.jsonl").read_text().splitlines()
    ex = pd.read_parquet(SD.EXTRA)
    extra = sorted({t for t, _e, o in EP.training_tables(True) if o.startswith("extra:")})
    bad = set(extra) & forbidden()
    if bad:
        raise SystemExit(f"evaluation tables among the extras: {sorted(bad)[:5]}")
    add = ex[ex["table"].isin(extra) & (ex["order"] < 159)]           # cross's mix: up to a table's first 159 rows
    lines = d1 + [T.line(r.text, r.task, json.loads(r.labels), r.true) for r in add.itertuples()]
    lines = [lines[i] for i in np.random.default_rng(0).permutation(len(lines))]
    return _write("d3b_d1_plus_extra", lines, {
        "from": "d1_clean (D1's rows) + superset_extra rows of the audited, free extra tables (order < 159), shuffled with seed 0",
        "d1_rows": len(d1), "extra_rows": len(add), "extra_tables": int(add["table"].nunique()),
        "tables_list": sorted(add["table"].unique().tolist())})


def e2() -> Path:
    """E2 (rule EXPERIMENTS.md 'E2'): D3b's rows + the L1 tables' rows (each table's first 159), shuffled with seed 0."""
    d3b = (SD.SETS / "d3b_d1_plus_extra.jsonl").read_text().splitlines()
    ex = pd.read_parquet(HERE.parent / "collect" / "review213" / "extra_l1.parquet")
    bad = set(ex["table"]) & forbidden()
    if bad:
        raise SystemExit(f"evaluation tables among the L1 tables: {sorted(bad)[:5]}")
    old = set(json.loads((SD.SETS / "d3b_d1_plus_extra.json").read_text())["tables_list"])
    if set(ex["table"]) & old:
        raise SystemExit("L1 tables already in D3b")
    add = ex[ex["order"] < 159]
    lines = d3b + [T.line(r.text, r.task, json.loads(r.labels), r.true) for r in add.itertuples()]
    lines = [lines[i] for i in np.random.default_rng(0).permutation(len(lines))]
    return _write("e2_d3b_plus_l1", lines, {
        "from": "d3b_d1_plus_extra + extra_l1 rows (order < 159) of the 41 L1 tables, shuffled with seed 0",
        "d3b_rows": len(d3b), "l1_rows": len(add), "l1_tables": int(add["table"].nunique()),
        "tables_list": sorted(add["table"].unique().tolist())})


def bundle(name: str, set_name: str, like: str, what: str, batch: int) -> None:
    """exp/colab/NAME: train.jsonl, D1's dev.jsonl, colab_train.py and a recipe (LoRA r 16, like D1/D2)."""
    src, dst = E.EXP / "colab" / like, E.EXP / "colab" / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SD.SETS / f"{set_name}.jsonl", dst / "train.jsonl")
    for f in ("dev.jsonl", "colab_train.py"):
        shutil.copy2(src / f, dst / f)
    r = json.loads((src / "recipe.json").read_text())
    r.update({"name": name, "train_set": set_name, "made": T.now(), "what": what})
    r["settings"]["batch_size"] = batch
    (dst / "recipe.json").write_text(json.dumps(r, indent=1))
    n = sum(1 for _ in (dst / "train.jsonl").open())
    (dst / "manifest.json").write_text(json.dumps({"name": name, "made": T.now(), "parts": 0, "rows": {"train": n, "dev": sum(1 for _ in (dst / "dev.jsonl").open())},
        "sha256": {f: _sha(dst / f) for f in ("train.jsonl", "dev.jsonl", "recipe.json", "colab_train.py")},
        "holds": "training rows of training tables only; no selection, dev or test table row"}, indent=1))
    print(name, n, "rows bundled", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "d3a":
        d3a()
        bundle("D3a", "d3a_no_column", "D2", "D3a: D2 (G1's rows, LoRA r16, batch 16) without the made-up column tasks; rule EXPERIMENTS.md 'D3'", 16)
    elif cmd == "e2":
        e2()
    elif cmd == "bundles_1b":                                         # E1 and E2 (rules EXPERIMENTS.md 'E1', 'E2'): the 1B base
        for name, set_name, what in (("E1", "d1_clean", "E1: D1's rows and recipe on GLiNER2.5-Decide-1B; rule EXPERIMENTS.md 'E runs, final plan'"),
                                     ("E1b", "d3b_d1_plus_extra", "E1b: D3b's rows on the 1B; rule EXPERIMENTS.md 'E runs, final plan'"),
                                     ("E2", "e2_d3b_plus_l1", "E2: D3b + the 41 L1 tables' rows on the 1B; rule EXPERIMENTS.md 'E runs, final plan'")):
            bundle(name, set_name, "D3b", what, 8)
            r = json.loads((E.EXP / "colab" / name / "recipe.json").read_text())
            r["base"] = {"repo": "fastino/GLiNER2.5-Decide-1B", "revision": "da610f69e987dcba7f3df3085c1e47c3c8888d58"}
            (E.EXP / "colab" / name / "recipe.json").write_text(json.dumps(r, indent=1))
            m = json.loads((E.EXP / "colab" / name / "manifest.json").read_text())
            m["sha256"]["recipe.json"] = _sha(E.EXP / "colab" / name / "recipe.json")
            (E.EXP / "colab" / name / "manifest.json").write_text(json.dumps(m, indent=1))
    elif cmd == "d3b":
        d3b()
        bundle("D3b", "d3b_d1_plus_extra", "D1", "D3b: D1 (cross recipe, LoRA r16, batch 8) plus the extra free tables' real-target rows; rule EXPERIMENTS.md 'D3'", 8)
