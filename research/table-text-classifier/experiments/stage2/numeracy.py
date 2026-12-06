"""C8 of the sprint (EXPERIMENTS.md): numeracy rows in pre-training, aimed at Day 1's gap on numeric tables.

GLiNER reads "income: 16381 (very low)" as words; trees read the number. Here 1,000 of the yardstick's 5,000 rows are
replaced by invented rows whose answer depends only on reading a number against a threshold written in the task:

    task "is Income above 15200"     row "Age: 41 (middle); Income: 16381 (low); ..."     true "yes"

Invented tables: 4-8 numeric columns named after real numeric columns of the training tables, values drawn from
random shapes and scales, written by stage 1's own renderer (quintile words fit on the invented table's 200 rows).
Questions: above / below a threshold, or between two values, at random quantiles of the column; 10 rows a table,
half yes. No row of any real table is invented or changed; the other 4,000 rows are y5k's first 4,000.

    python numeracy.py build      # exp/sprint_data/sets/y5k_num.jsonl and its manifest
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sprint_data as SD  # noqa: E402
import stage2 as T  # noqa: E402

S = T.S
TABLES, PER, ROWS = 100, 10, 200


def names_from_y5k() -> list[str]:
    """Column names that carry a banded number in y5k's texts (real numeric columns), most common first."""
    seen: dict[str, int] = {}
    for line in (SD.SETS / "y5k.jsonl").read_text().splitlines():
        for part in json.loads(line)["input"].split("; "):
            m = re.match(r"^([A-Za-z][A-Za-z ]{1,30}): -?[0-9.e+]+ \((very low|low|middle|high|very high)\)$", part)
            if m:
                seen[m.group(1)] = seen.get(m.group(1), 0) + 1
    return [n for n, _ in sorted(seen.items(), key=lambda x: -x[1])][:400]


def column(r: np.random.Generator) -> np.ndarray:
    scale = 10 ** r.uniform(-1, 5)
    kind = r.integers(0, 3)
    x = (r.lognormal(0, r.uniform(0.3, 1.2), ROWS) if kind == 0 else r.normal(1, r.uniform(0.1, 0.5), ROWS) if kind == 1
         else r.uniform(0, 2, ROWS)) * scale
    return np.round(x) if scale > 50 or r.random() < 0.3 else x


def fmt(v: float) -> str:
    """A threshold as a row would show a number: whole above 100 (never "2.58e+03"), else stage 1's 3 digits."""
    return str(int(round(v))) if abs(v) >= 100 else S.short(v)


def build(seed: int = 0) -> None:
    r = np.random.default_rng(seed)
    names = names_from_y5k()
    synth = []
    for t in range(TABLES):
        cols = list(r.choice(names, size=int(r.integers(4, 9)), replace=False))
        X = pd.DataFrame({c: column(r) for c in cols})
        bands = S.fit_bands(X)
        c = cols[int(r.integers(0, len(cols)))]
        q = np.sort(r.uniform(0.1, 0.9, 2))
        lo, hi = (float(np.quantile(X[c], v)) for v in q)
        form = int(r.integers(0, 3))
        if form == 0:
            task, yes = f"is {c} above {fmt(lo)}", X[c] > float(fmt(lo))
        elif form == 1:
            task, yes = f"is {c} below {fmt(hi)}", X[c] < float(fmt(hi))
        else:
            task, yes = f"is {c} between {fmt(lo)} and {fmt(hi)}", (X[c] >= float(fmt(lo))) & (X[c] <= float(fmt(hi)))
        pos, neg = np.flatnonzero(yes.to_numpy()), np.flatnonzero(~yes.to_numpy())
        if len(pos) < PER // 2 or len(neg) < PER // 2:
            continue
        idx = np.concatenate([r.choice(pos, PER // 2, replace=False), r.choice(neg, PER // 2, replace=False)])
        for i in idx:
            synth.append(T.line(T.cap_text(S.to_text(X.iloc[int(i)], bands)), task, ["no", "yes"], "yes" if yes.iloc[int(i)] else "no"))
    synth = synth[:TABLES * PER]
    real = (SD.SETS / "y5k.jsonl").read_text().splitlines()[: 5000 - len(synth)]
    lines = real + synth
    lines = [lines[i] for i in np.random.default_rng(seed).permutation(len(lines))]
    out = SD.SETS / "y5k_num.jsonl"
    out.write_text("".join(x + "\n" for x in lines))
    man = {"name": "y5k_num", "rows": len(lines), "real_rows": len(real), "invented_rows": len(synth),
           "invented_tables": len(synth) // PER, "column_names_from_y5k": len(names), "seed": seed,
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "made": T.now(), "example": synth[0][:300]}
    (SD.SETS / "y5k_num.manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("usage: numeracy.py build")
    build()
