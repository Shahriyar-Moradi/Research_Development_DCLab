"""Experiment X with GLiNER (EXPERIMENTS.md): the yardstick's rows and the selection tables' rows written under arms X0
(coded names) and X2 (the context card), by cards.render, the fixed renderer. X1 (today's names) is the yardstick S_y5k.

    python card_arms.py train X0|X2       # exp/sprint_data/sets/y5k_<arm>.jsonl: y5k's 5,000 rows, same labels, arm text
    python card_arms.py selection X0|X2   # texts_<arm>.parquet and arm_<arm>.json beside texts.parquet, 55 tables

Proof of sameness before any arm text is written: every row is first rendered as X1 and must equal the stored text
byte for byte (y5k's lines, the selection tables' texts.parquet). A table with no passing card keeps X1's text in X2
(as pre-registered); the counts are printed and kept in the set's manifest. No label is read to write a text.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cards as C  # noqa: E402
import exp as E  # noqa: E402
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402
import text_styles as TS  # noqa: E402

S = T.S


def card_of(t: str) -> dict[str, Any] | None:
    f = C.out_dir() / f"{t.replace('/', '__')}.json"
    if not f.exists():
        return None
    doc = json.loads(f.read_text())
    return doc["card"] if doc.get("ok") else None


def arm_of(arm: str, t: str) -> str:
    """The arm a table is actually written in: X2 falls back to X1 when the table has no passing card."""
    return "X1" if arm == "X2" and card_of(t) is None else arm


def y5k_rows() -> pd.DataFrame:
    """y5k's rows of the superset, in the set's order, by make()'s own draw; checked against the stored set line by line."""
    spec = json.loads(SD.SPECS.read_text())["sets"]["y5k"]
    df = pd.read_parquet(SD.SUPER)
    df = df[df["order"] < spec.get("per_table_cap", 159)]
    df = df.iloc[np.random.default_rng(spec.get("seed", 0)).permutation(len(df))].head(spec["rows"])
    stored = (SD.SETS / "y5k.jsonl").read_text().splitlines()
    again = [T.line(r.text, r.task, json.loads(r.labels), r.true) for r in df.itertuples()]
    if again != stored:
        raise SystemExit("y5k's draw does not replay to the stored set: stop")
    return df


def train(arm: str) -> None:
    df = y5k_rows()
    by_id = {T.table_id(e): e for e in T.candidates()}
    lines, fell_back, capped = {}, set(), 0
    for t, g in df.groupby("table", sort=False):
        X, y = T.load_table(by_id[t])
        bands = S.fit_bands(X)                                      # as the superset: bands fit on the table's rows
        labels = json.loads(g["labels"].iloc[0])
        task = g["task"].iloc[0]
        a = arm_of(arm, t)
        fell_back |= {t} if a != arm else set()
        card = card_of(t) if a == "X2" else None
        for r in g.itertuples():
            row = X.iloc[int(r.row)]
            x1, _, _ = C.render(row, bands, "X1", task, labels)
            if T.cap_text(x1) != r.text:
                raise SystemExit(f"{t} row {r.row}: X1 render differs from the superset's text: stop")
            text, task_text, lab = C.render(row, bands, a, task, labels, card)
            capped += int(T.cap_text(text) != text)
            lines[r.Index] = T.line(T.cap_text(text), task_text, [lab[w] for w in labels], lab[r.true])
    out = SD.SETS / f"y5k_{arm}.jsonl"
    out.write_text("".join(lines[i] + "\n" for i in df.index))
    man = {"name": f"y5k_{arm}", "arm": arm, "rows": len(df), "tables": int(df["table"].nunique()), "fell_back_to_X1": len(fell_back),
           "rows_capped": capped, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "made": T.now(),
           "proof": "every row rendered as X1 equals y5k's stored text; same rows, order and true labels as y5k"}
    (SD.SETS / f"y5k_{arm}.manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1), "\n", lines[df.index[0]][:400])


def selection(arm: str) -> None:
    by_id = {T.table_id(e): e for e in T.candidates()}
    tests = set(json.loads((T.RUN / "manifest.json").read_text())["test_tables"])
    fell = 0
    for n, (t, d, info) in enumerate(E.tables("selection")):
        X, rows, fit_on = TS._replay(t, by_id[t], t in tests)
        bands = S.fit_bands(fit_on)
        stored = pd.read_parquet(d / "texts.parquet")["text"].tolist()
        labels = list(info["labels"])
        a = arm_of(arm, t)
        fell += a != arm
        card = card_of(t) if a == "X2" else None
        texts, task_text, lab = [], info["task"], {w: w for w in labels}
        for i, r in enumerate(rows):
            x1, _, _ = C.render(X.iloc[int(r)], bands, "X1", info["task"], labels)
            if x1 != stored[i]:
                raise SystemExit(f"{t} row {i}: X1 render differs from texts.parquet: stop")
            text, task_text, lab = C.render(X.iloc[int(r)], bands, a, info["task"], labels, card)
            texts.append(text)
        pd.DataFrame({"text": texts}).to_parquet(d / f"texts_{arm}.parquet")
        (d / f"arm_{arm}.json").write_text(json.dumps({"arm": arm, "written_as": a, "task": task_text, "labels": lab}, ensure_ascii=False))
        print(f"{n + 1}/55 {t}: {len(texts)} rows as {a}", flush=True)
    print(f"{arm}: {fell} of 55 tables without a passing card kept X1's text")


if __name__ == "__main__":
    cmd, arm = sys.argv[1], sys.argv[2]
    if arm not in ("X0", "X2"):
        raise SystemExit("arm is X0 or X2")
    {"train": train, "selection": selection}[cmd](arm)
