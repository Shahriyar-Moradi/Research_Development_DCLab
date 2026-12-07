"""A table row as the text the DCLab GLiNER table model reads (the few-shot section, 2026-12-07).

The same rules as ``table_text.py`` in the published model (ShahriarAILab/dclab-gliner-tables-v1); a test keeps the two
equal. A row becomes "column: value; column: value; ...". A number column with more than 5 distinct values also gets a
band word (very low / low / middle / high / very high) from quintile edges fitted on the table's rows (no labels are
read). Example: "age: 34 (high); job: technician; balance: 1.2e+03 (very high)".

    bands = fit_bands(X)                       # X: a pandas DataFrame of feature columns (no target column)
    texts = [to_text(X.iloc[i], bands) for i in range(len(X))]

Pure: numpy and pandas only.
"""


from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

WORDS5 = ("very low", "low", "middle", "high", "very high")


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def fit_bands(X: pd.DataFrame) -> dict[str, Any]:
    """Quintile edges per numeric column with more than 5 values."""
    bands: dict[str, Any] = {}
    for c in X.columns:
        s = X[c]
        if _numeric(s) and s.nunique(dropna=True) > 5:
            bands[c] = [float(e) for e in np.unique(np.nanquantile(s.astype(float), [0.2, 0.4, 0.6, 0.8]))]
    return bands


def band_word(v: float, edges: list[float]) -> str:
    i = int(np.searchsorted(edges, v, side="right"))
    if len(edges) == 4:
        return WORDS5[i]
    return ("low", "middle", "high", "very high", "very high")[min(i, 4)] if len(edges) >= 2 else ("low", "high")[min(i, 1)]


def short(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.3g}"


def to_text(row: pd.Series, bands: dict[str, Any]) -> str:
    parts = []
    for c, v in row.items():
        name = str(c).replace("_", " ").replace("-", " ")
        if v is None or (isinstance(v, float) and math.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
            parts.append(f"{name}: unknown")
        elif c in bands:
            parts.append(f"{name}: {short(float(v))} ({band_word(float(v), bands[c])})")
        elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            parts.append(f"{name}: {short(float(v))}")
        else:
            parts.append(f"{name}: {v}")
    return "; ".join(parts)


def tune_lines(texts: list[str], answers: list[str], task: str, labels: list[str]) -> str:
    """The labelled rows as GLiNER2 training lines (JSONL), one per row."""
    return "".join(json.dumps({"input": t, "output": {"classifications": [{"task": task, "labels": labels, "true_label": [a]}]}}) + "\n"
                   for t, a in zip(texts, answers))


# Settings for teaching the model a new table (step 3 of the model card): a LoRA add-on of size 16 on top of this
# model, 10 passes over your labelled rows, 8 rows at a time, learning rate 1e-5 for the main model and 3e-4 for the
# answer layer.
TUNING_SETTINGS = {"use_lora": True, "lora_r": 16, "num_epochs": 10, "batch_size": 8, "encoder_lr": 1e-5, "task_lr": 3e-4, "seed": 42}
