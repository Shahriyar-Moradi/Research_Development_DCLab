"""Experiment Z (EXPERIMENTS.md): other open decision models on the selection tables, zero-shot.

Each model answers a table's yes/no question for rows 51..250 of the pool (the rows every Phase B recipe is judged
on) without one labelled row of that table. Two texts per model: X1 (today's names) and X2 (the context card's
meanings). The predictions are saved where ``exp.scores`` reads them, as recipe ``Z_<model>_<arm>``, so the same
metrics and the same keep rule apply. No test row is read: only ``exp.check_rows``' pool rows.

    zeroshot.py check                       # how many tables and rows each arm has; no model
    zeroshot.py run deberta [--limit N]     # the NLI model on the CPU
    zeroshot.py dump                        # the inputs as JSONL for a model in its own environment (Kev, AnyJev)
    zeroshot.py report deberta              # the metrics per arm and X2 against X1
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cards as C  # noqa: E402
import exp as E  # noqa: E402

T = E.T
ARMS = ("X1", "X2")
TEMPLATE = "{question} The answer is: {label}."          # fixed before any result (EXPERIMENTS.md, experiment Z)
MODELS = {"deberta": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"}


def shown(column: str) -> str:
    return str(column).replace("_", " ").replace("-", " ")           # stage 1's own name in a row's text


def values(text: str, columns: list[str]) -> list[str] | None:
    """The value part of every column in a row's text, in column order; None when the text does not line up."""
    out, pos = [], 0
    for i, c in enumerate(columns):
        head = f"{shown(c)}: "
        if not text.startswith(head, pos):
            return None
        end = text.find(f"; {shown(columns[i + 1])}: ", pos) if i + 1 < len(columns) else len(text)
        if end < 0:
            return None
        out.append(text[pos + len(head):end])
        pos = end + 2
    return out


def card_of(table: str) -> dict[str, Any] | None:
    f = C.out_dir() / f"{table.replace('/', '__')}.json"
    if not f.exists():
        return None
    doc = json.loads(f.read_text())
    return doc["card"] if doc.get("ok") else None


def inputs(n: int, role: str = "selection", part: str = "check") -> dict[str, Any]:
    """Table n's rows under each arm: the labels, and per arm the texts, the question and the two label texts.
    part "check": rows 51..end, the rows every recipe is judged on; part "fit": rows 1..50, the rows a recipe may learn
    from (Phase B's tuning rows). Never a test row: both parts are pool rows."""
    t, d, info = E.tables(role)[n]
    end = min(E.CHECK, info["pool"])
    rows = slice(E.FIT, end) if part == "check" else slice(0, E.FIT)
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:end]
    raw = pd.read_parquet(d / "texts.parquet")["text"].tolist()[rows]
    columns = [str(c) for c in pd.read_parquet(d / "features.parquet").columns]
    negative = next(w for w in info["labels"] if w != info["positive"])
    arms: dict[str, Any] = {"X1": {"texts": [T.cap_text(x) for x in raw], "question": info["task"], "yes": info["positive"], "no": negative}}
    card = card_of(t)
    if card is not None:
        names, question, label_map = C.arm_view("X2", columns, info["task"], list(info["labels"]), card)
        texts = []
        for x in raw:
            v = values(x, columns)
            if v is None:
                texts = []
                break
            texts.append(T.cap_text(f"{str(card['row']).strip()}. " + "; ".join(f"{names[c]}: {val}" for c, val in zip(columns, v))))
        if texts:
            arms["X2"] = {"texts": texts, "question": question, "yes": label_map[info["positive"]], "no": label_map[negative]}
    return {"table": t, "y": y[rows], "arms": arms}


def out_file(model: str, arm: str, table: str, role: str = "selection") -> Path:
    return E.EXP / "runs" / f"Z_{model}_{arm}" / role / f"{table.replace('/', '__')}.json"


# ------------------------------------------------------------------ the models: each returns P(yes) for the texts
def deberta() -> Callable[[list[str], str, str, str], np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(MODELS["deberta"])
    dev = os.environ.get("ZS_DEVICE", "cpu")                        # "mps" shares the Apple GPU with whatever else runs on it
    model = AutoModelForSequenceClassification.from_pretrained(MODELS["deberta"]).eval().to(dev)
    entail = next(i for i, name in model.config.id2label.items() if str(name).lower().startswith("entail"))

    def logits(texts: list[str], hypothesis: str) -> np.ndarray:
        order = np.argsort([len(x) for x in texts])
        got = np.zeros(len(texts))
        for s in range(0, len(texts), 16):
            idx = order[s:s + 16]
            enc = tok([texts[i] for i in idx], [hypothesis] * len(idx), truncation="only_first", max_length=512, padding=True,
                      return_tensors="pt").to(dev)
            with torch.no_grad():
                got[idx] = model(**enc).logits[:, entail].float().cpu().numpy()
        return got

    def p_yes(texts: list[str], question: str, yes: str, no: str) -> np.ndarray:
        a = logits(texts, TEMPLATE.format(question=question, label=yes))
        b = logits(texts, TEMPLATE.format(question=question, label=no))
        return 1.0 / (1.0 + np.exp(b - a))                           # softmax over the two labels' entailment logits

    return p_yes


SCORERS = {"deberta": deberta}


def run(model: str, limit: int = 0, role: str = "selection") -> None:
    n_tables = len(E.tables(role))
    p_yes = None
    for n in range(n_tables if not limit else min(limit, n_tables)):
        got = inputs(n, role)
        for arm, a in got["arms"].items():
            f = out_file(model, arm, got["table"], role)
            if f.exists():
                continue
            if p_yes is None:
                p_yes = SCORERS[model]()
            t0 = time.monotonic()
            p = p_yes(a["texts"], a["question"], a["yes"], a["no"])
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"p": [float(x) for x in p], "model": MODELS.get(model, model), "arm": arm, "zero_shot": True,
                                     "question": a["question"], "yes": a["yes"], "no": a["no"], "template": TEMPLATE,
                                     "first_text": a["texts"][0], "device": os.environ.get("ZS_DEVICE", "cpu"), "made": T.now()}))
            print(f"Z {model} {arm} {n + 1}/{n_tables} {got['table']}: {len(p)} rows, {time.monotonic() - t0:.0f} s", flush=True)


def dump(role: str = "selection") -> Path:
    """Every arm's inputs as one JSONL (a line a table and arm), for a model that runs in its own environment
    (zeroshot_kev.py, zeroshot_anyjev.py): the texts, the question, the two label texts and where its answer goes."""
    out = E.EXP / "_work" / f"zeroshot_inputs_{role}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for n in range(len(E.tables(role))):
            got = inputs(n, role)
            for arm, a in got["arms"].items():
                fh.write(json.dumps({"table": got["table"], "arm": arm, "file": f"{got['table'].replace('/', '__')}.json", **a}) + "\n")
    print(out)
    return out


def check(role: str = "selection") -> None:
    rows = {arm: 0 for arm in ARMS}
    tables = {arm: 0 for arm in ARMS}
    missing = []
    for n in range(len(E.tables(role))):
        got = inputs(n, role)
        for arm, a in got["arms"].items():
            rows[arm] += len(a["texts"])
            tables[arm] += 1
        if "X2" not in got["arms"]:
            missing.append(got["table"])
    print({"tables": tables, "rows": rows, "no_X2": missing})
    got = inputs(0, role)
    for arm, a in got["arms"].items():
        print(arm, "|", TEMPLATE.format(question=a["question"], label=a["yes"]), "|", a["texts"][0][:300])


def report(model: str, role: str = "selection") -> None:
    cols = ["roc_auc", "pr_auc", "log_loss", "ece", "a1_f1", "a1_recall", "a1_precision", "a1_accuracy"]
    S = {arm: E.scores(f"Z_{model}_{arm}", role) for arm in ARMS}
    for arm, s in S.items():
        print(f"{model} {arm}: {len(s)} tables")
    common = S["X1"].index.intersection(S["X2"].index)
    print(pd.DataFrame({arm: S[arm].loc[common, cols].mean() for arm in ARMS}).round(3).T.to_string())
    g = (S["X2"].loc[common, "roc_auc"] - S["X1"].loc[common, "roc_auc"]).to_numpy()
    r = np.random.default_rng(0)
    bs = [g[r.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    print(f"X2 - X1 ROC-AUC on {len(g)} tables: {g.mean():+.4f} (95 % {np.percentile(bs, 2.5):+.4f} to {np.percentile(bs, 97.5):+.4f}),"
          f" better on {(g > 0).sum()}/{len(g)}")
    both = pd.DataFrame({"X1": S["X1"].loc[common, "roc_auc"], "X2": S["X2"].loc[common, "roc_auc"]}).round(3)
    both["gain"] = (both["X2"] - both["X1"]).round(3)
    print(both.sort_values("gain").to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0)
    elif cmd == "dump":
        dump()
    elif cmd == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
