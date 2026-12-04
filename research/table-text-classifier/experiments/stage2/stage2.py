"""TTC-005, stage 2: one GLiNER trained across many public tables, tested on tables it has never seen (2026-12-04).

The question: after reading rows of about 630 different tables, can GLiNER classify the rows of a *new* table better
than boosting, logistic regression and a random forest when only 50 (also 200, 1,000) of that table's rows are labelled?

    PY=training_records/training_bundle/round1/.venv-train/bin/python
    $PY research/table-text-classifier/experiments/stage2/stage2.py split     # tables → groups → 85 % train, 15 % unseen
    $PY .../stage2.py build                                                  # training rows; the unseen tables' pools and tests
    $PY .../stage2.py fit_set                                                # the rows the training reads (a row of 300 words at most)
    $PY .../stage2.py smoke                                                  # every step of train and evaluate on a few rows (2 min)
    $PY .../stage2.py train                                                  # the cross-table GLiNER (about 7.5 hours, Apple GPU)
    $PY .../stage2.py evaluate trees                                         # the baselines on every unseen table (minutes)
    $PY .../stage2.py evaluate gliner 50                                     # the gate's GLiNER arms (about 1.5 hours); then 200, 1000
    training_records/training_bundle/round1/.venv-tabicl/bin/python .../tabicl_arm.py   # TabICLv2 on the same rows
    $PY .../stage2.py score                                                  # reads the unseen tables' test labels, once

Tables: TTC-002's usable tables whose target the source marks or a column clearly names (never a guessed last column),
with at most 40 features. Near-copies stay on one side: tables are grouped by their name without digits and by column
names (Jaccard 0.6 or more), and whole groups are held out. The test tables: binary unseen tables with at least 2,000
rows and a minority class of at least 5 %, one a group, no free-text table (a text column averaging more than 50
characters), at most 40 of them in a seeded order; 1,000 labelled rows on the first 12.
Labels never leave this Mac's run folder; the result file holds names, counts and scores only.

Compute, measured 2026-12-04 before any training. A batch is padded to its longest row, and one row in fourteen is
longer than 128 words (the longest 5,654), so in shuffled batches the long rows set the speed: 0.61 rows a second on
the CPU, 0.71 on the Apple GPU (both while another session trained on the Mac). Two fixes, neither of which drops
data: GLiNER2's trainer knows CUDA and the CPU only, so `device()` sends it to the Apple GPU (TTC_DEVICE=cpu keeps the
CPU); and `group_by_length()` turns on the library's own length-grouped sampler (shuffle, sort inside windows of 50
batches, shuffle the batches), which it uses only for its other architecture. On a free GPU, 50 steps of 8 rows:
whole rows in grouped batches 3.73 rows a second, rows cut to 128 words in shuffled batches 2.73, both 3.98. So the
rows stay whole (300 words at most: 1.4 % of the training rows lose words, no test row) and all the built rows are read; the cut to
128 words and the 40,000 rows of the first amendment are withdrawn. The gate's rule never changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage1"))
sys.path.insert(0, str(HERE.parent / "collect"))
import index as I  # noqa: E402
import stage1 as S  # noqa: E402

RUN = S.BUNDLE / "runs" / "table_text" / "stage2"
RESULTS = HERE / "results"
INDEX = HERE.parent / "collect" / "results" / "TTC-002_index.json"
SEED = 0
MAX_FEATURES = 40
HOLD_SHARE = 0.15
TRAIN_ROWS = 100_000          # rows built (shuffled)
FIT_ROWS = 100_000            # the training reads them all: about 7.5 hours at the measured 3.73 rows a second
ROW_WORDS, PART_WORDS = 300, 300  # a row's text for GLiNER: whole "column: value" parts within 300 words
ROW_TOKENS = 512              # and within 512 of the encoder's tokens: a 300-word row of numbers reached 2,260, and a batch
                              # of such rows ran the Apple GPU out of memory (86 GB) in the first run, 2026-12-04 02:56
PER_TABLE_MIN, PER_TABLE_MAX = 20, 400
DEV_TABLES, DEV_PER = 100, 10  # validation rows from training tables (other rows), for the loss checks
READ_CAP = 200_000            # rows read from one table at most
EVAL_TABLES, EVAL_MIN_ROWS, EVAL_MIN_MINOR = 40, 2000, 0.05
KS = (50, 200, 1000)
KS_GLINER = KS                # the GLiNER arms; `evaluate gliner 50` runs one k (the gate's), a few hours a run
K1000_TABLES = 12
TEST_ROWS = 500
MAX_LABEL = 40
FREE_TEXT = 50              # a text column averaging more characters than this makes a table free text
PRE = {**S.SETTINGS, "num_epochs": 1}       # task_lr 1e-4 (stage 1's v2: v1's 5e-4 collapsed)
TUNE = {**S.SETTINGS, "num_epochs": 3}      # a few rows: three passes, no validation, the final copy

GATE = {
    "name": "TTC_GATE_v2",
    "pinned": "2026-12-04, before any stage 2 model was trained (TabICL added to the baselines the same day, also before "
              "training: published work says a tabular foundation model is the method to beat at few rows)",
    "primary": "k = 50 labelled rows of each unseen test table",
    "pass_if": ["mean ROC-AUC over the test tables of cross_tuned minus the best of boosting, logistic, random forest and TabICL "
                "(the baseline with the highest mean at k = 50) above 0, with the 2.5th percentile of a bootstrap over "
                "tables (2,000 draws) above 0",
                "mean ROC-AUC of cross_tuned minus base_tuned above 0 (the cross-table training is what helps)"],
    "reported_not_gated": "k = 200 and k = 1,000 (12 tables); cross_zero; base_zero; F1 and accuracy at 0.5 beside the "
                          "majority class's accuracy (the 2026 re-evaluation of tabular language models found near-zero "
                          "lift over the majority on binary tasks)",
    "amended": "2026-12-04, still before any stage 2 model was trained, for compute only: batches hold rows of similar "
               "length (the library's own length-grouped sampler) and training runs on the Apple GPU; a row GLiNER reads "
               "is at most 300 words (1.4 % of the training rows lose words; no row of a test table does). "
               " Rows, tables and k are as first pinned. A first amendment the same day (rows cut to 128 words, "
               "40,000 rows, no k = 1,000) was withdrawn before any training when grouped batches measured faster "
               "without it. The pass rule is unchanged.",
    "amended_2": "2026-12-04 20:00, after training and before any test label was read, by the owner: the GLiNER arms "
                 "at k = 1,000 are not run, to free the GPU for stage 2b's experiments. k = 1,000 was reported, not "
                 "gated, so the pass rule (k = 50) is unchanged; the trees' and TabICL's k = 1,000 arms are kept.",
}
ARMS_TREES = ("boosting", "logistic", "random_forest", "tabicl")   # the baselines; tabicl is written by tabicl_arm.py


def now() -> str:
    return S.now()


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


# ------------------------------------------------------------------ split
def candidates() -> list[dict[str, Any]]:
    rows = json.loads(INDEX.read_text())["rows"]
    return [r for r in rows if r.get("usable") and r.get("target_from") in ("source", "named") and r["columns"] - 1 <= MAX_FEATURES]


def folder(entry: dict[str, Any]) -> Path:
    return I.TABLES / entry["source"] / str(entry["key"]).replace("/", "__")   # HF and Kaggle keys are owner/name


def table_id(entry: dict[str, Any]) -> str:
    return f"{entry['source']}/{entry['key']}"


def split() -> None:
    cands = candidates()
    cols: dict[str, set[str]] = {}
    for e in cands:
        f = folder(e) / e["file"]
        cols[table_id(e)] = {I.norm(c) for c in I.read(f, nrows=5).columns}
    parent = {table_id(e): table_id(e) for e in cands}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)
    by_name: dict[str, str] = {}
    for e in cands:
        k = norm_name(e.get("name") or e["key"])
        if k in by_name:
            union(table_id(e), by_name[k])
        else:
            by_name[k] = table_id(e)
    ids = [table_id(e) for e in cands]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            sa, sb = cols[a], cols[b]
            if len(sa & sb) / len(sa | sb) >= 0.6:
                union(a, b)
    groups: dict[str, list[str]] = {}
    for t in ids:
        groups.setdefault(find(t), []).append(t)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(keys)
    held, n_held = [], 0
    for k in keys:
        if n_held >= HOLD_SHARE * len(ids):
            break
        held.append(k)
        n_held += len(groups[k])
    unseen = sorted(t for k in held for t in groups[k])
    train = sorted(t for t in ids if t not in set(unseen))
    by_id = {table_id(e): e for e in cands}
    eligible = [t for t in unseen if by_id[t]["task"] == "binary" and by_id[t]["rows"] >= EVAL_MIN_ROWS
                and (by_id[t].get("minority_share") or 0) >= EVAL_MIN_MINOR]
    order, groups_used, free_text = [], set(), []
    for t in sorted(eligible, key=lambda t: hashlib.sha256(f"{SEED}:{t}".encode()).hexdigest()):
        g = find(t)
        if g in groups_used:
            continue                                               # one test table a group (near-copies counted once)
        head = I.read(folder(by_id[t]) / by_id[t]["file"], nrows=200).drop(columns=[by_id[t]["target"]], errors="ignore")
        if any(head[c].dropna().astype(str).str.len().mean() > FREE_TEXT for c in head.columns if head[c].dtype == object):
            free_text.append(t)                                    # free text (tweets, sequences) is not a table to read
            continue
        groups_used.add(g)
        order.append(t)
    RUN.mkdir(parents=True, exist_ok=True)
    doc = {"made": now(), "seed": SEED, "tables": len(ids), "groups": len(groups), "train": train, "unseen": unseen,
           "test_tables": order[:EVAL_TABLES], "k1000_tables": order[:K1000_TABLES], "eligible": len(eligible),
           "skipped_free_text": free_text, "gate": GATE}
    (RUN / "split.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in doc.items() if k != "gate"}, indent=1))


# ------------------------------------------------------------------ reading one table
def load_table(entry: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    f = folder(entry) / entry["file"]
    d = I.read(f) if f.suffix.lower() == ".parquet" else I.read(f, nrows=READ_CAP)
    if len(d) > READ_CAP:
        d = d.sample(READ_CAP, random_state=SEED)
    target = entry["target"]
    d = d[d[target].notna()].reset_index(drop=True)
    y = d[target]
    X = d.drop(columns=[target])
    drop = []
    for c in X.columns:
        s = X[c]
        n = s.nunique(dropna=True)
        if n <= 1:
            drop.append(c)                                         # constant
        elif n == len(s) and not pd.api.types.is_float_dtype(s):
            drop.append(c)                                         # an identifier: one value a row
    X = X.drop(columns=drop)
    for c in X.columns:                                            # parquet / csv oddities: bytes and mixed objects as text
        if X[c].dtype == object:
            X[c] = X[c].map(lambda v: v.decode("utf-8", "replace") if isinstance(v, bytes) else v)
    return X, y


YES = {"1", "1.0", "true", "yes", "y", "t"}
NO = {"0", "0.0", "false", "no", "n", "f"}


def label_words(y: pd.Series) -> dict[Any, str]:
    vals = list(pd.unique(y))
    low = {str(v).strip().lower() for v in vals}
    if len(vals) == 2 and low <= (YES | NO) and low & YES and low & NO:
        return {v: ("yes" if str(v).strip().lower() in YES else "no") for v in vals}
    out, seen = {}, set()
    for v in vals:
        w = str(v).strip()[:MAX_LABEL] or "empty"
        while w in seen:
            w += "'"
        seen.add(w)
        out[v] = w
    return out


def task_name(entry: dict[str, Any]) -> str:
    return str(entry["target"]).replace("_", " ").replace("-", " ").strip() or "class"


def texts_for(X: pd.DataFrame, rows: np.ndarray, bands: dict[str, Any]) -> list[str]:
    return [S.to_text(X.iloc[int(i)], bands) for i in rows]


def line(text: str, task: str, labels: list[str], true: str) -> str:
    return json.dumps({"input": text, "output": {"classifications": [{"task": task, "labels": labels, "true_label": [true]}]}})


_TOKENIZER: Any = None


def tokens(text: str) -> int:
    """The encoder's token count of a text (DeBERTa-v3's tokenizer, as GLiNER2.5-Decide ships it)."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(S.gliner_base())
    return len(_TOKENIZER(text, add_special_tokens=False)["input_ids"])


def cap_text(text: str) -> str:
    """A row's text within ROW_WORDS words and ROW_TOKENS encoder tokens: whole 'column: value' parts in column order."""
    out, n, t = [], 0, 0
    for part in text.split("; "):
        w = part.split()[:PART_WORDS]
        piece = " ".join(w)
        k = tokens(piece) + 1                                       # + the separator
        if n + len(w) > ROW_WORDS or t + k > ROW_TOKENS:
            break
        out.append(piece)
        n, t = n + len(w), t + k
    return "; ".join(out)


def device() -> str:
    """'mps' after pointing GLiNER2's trainer at the Apple GPU (it picks CUDA or the CPU only), else 'cpu'."""
    import torch
    if os.environ.get("TTC_DEVICE") == "cpu" or not torch.backends.mps.is_available():
        return "cpu"
    from gliner2.training import trainer as T

    def _setup_device(self: Any) -> None:
        self.device = torch.device("mps")
        self.is_distributed = False
        self.config.fp16 = False                                    # no mixed precision on the Apple GPU
        self.config.bf16 = False
        self.model.to(self.device)
        self.model.float()
    for name in dir(T):
        if name.endswith("Trainer"):
            getattr(T, name)._setup_device = _setup_device
    return "mps"


def group_by_length() -> None:
    """Training batches of rows of similar length: the library's own sampler, which it uses only for its 'boundary' models."""
    from gliner2.training import trainer as T
    from gliner2.training.sampler import LengthGroupedSampler
    from torch.utils.data import DataLoader
    if getattr(T, "_ttc_grouped", False):
        return
    original = T.ExtractorTrainer._create_dataloader

    def grouped(self: Any, dataset: Any, batch_size: int, shuffle: bool = True, is_training: bool = True) -> Any:
        loader = original(self, dataset, batch_size, shuffle=shuffle, is_training=is_training)
        if not (is_training and shuffle):
            return loader                                           # validation keeps its order
        sampler = LengthGroupedSampler(dataset.lengths, loader.batch_size, seed=self.config.seed,
                                       window_batches=self.config.length_group_window_batches)
        return DataLoader(dataset, batch_size=loader.batch_size, sampler=sampler, num_workers=0,
                          collate_fn=loader.collate_fn, drop_last=loader.drop_last)
    for name in dir(T):
        if name.endswith("Trainer"):
            getattr(T, name)._create_dataloader = grouped
    T._ttc_grouped = True


def fit(start: str, data: Path, out: Path, settings: dict[str, Any], dev: Path | None = None, eval_steps: int = 0) -> Any:
    from gliner2.training import train_gliner2
    group_by_length()
    kw: dict[str, Any] = ({"eval_data": [str(dev)], "eval_strategy": "steps", "eval_steps": eval_steps} if dev
                          else {"eval_strategy": "no"})
    return train_gliner2(start, [str(data)], output_dir=str(out), num_workers=0, pin_memory=False, report_to_wandb=False,
                         **kw, **settings)


def load(start: str, adapter: Path | None = None, dev: str = "cpu") -> Any:
    """A GLiNER for prediction: `start` alone, or with a LoRA merged into it, on `dev`."""
    from gliner2 import GLiNER2
    m = GLiNER2.from_pretrained(start)
    if adapter is not None:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(adapter)).merge_and_unload()
    return m.to(dev) if dev != "cpu" else m


# ------------------------------------------------------------------ build
def build() -> None:
    sp = json.loads((RUN / "split.json").read_text())
    by_id = {table_id(e): e for e in candidates()}
    per = int(np.clip(TRAIN_ROWS // max(1, len(sp["train"])), PER_TABLE_MIN, PER_TABLE_MAX))
    rng = np.random.default_rng(SEED)
    dev_tables = set(sorted(sp["train"], key=lambda t: hashlib.sha256(f"dev:{t}".encode()).hexdigest())[:DEV_TABLES])
    train_lines, dev_lines, kept, skipped = [], [], {}, {}
    for n, t in enumerate(sp["train"]):
        e = by_id[t]
        try:
            X, y = load_table(e)
            if X.shape[1] == 0 or len(X) < 50:
                raise ValueError("no features or too few rows")
            words = label_words(y)
            labels = sorted(set(words.values()))
            idx = rng.permutation(len(X))
            take = idx[:min(per, len(X))]
            bands = S.fit_bands(X)                                  # no label is read to cut the bands
            for i, text in zip(take, texts_for(X, take, bands)):
                train_lines.append(line(text, task_name(e), labels, words[y.iloc[int(i)]]))
            if t in dev_tables:
                rest = idx[len(take):len(take) + DEV_PER]
                for i, text in zip(rest, texts_for(X, rest, bands)):
                    dev_lines.append(line(text, task_name(e), labels, words[y.iloc[int(i)]]))
            kept[t] = {"rows": len(take), "classes": len(labels), "features": X.shape[1]}
        except Exception as ex:  # noqa: BLE001
            skipped[t] = f"{type(ex).__name__}: {str(ex)[:120]}"
        if (n + 1) % 50 == 0:
            print(f"train tables {n + 1}/{len(sp['train'])}, rows {len(train_lines)}", flush=True)
    order = rng.permutation(len(train_lines))
    with open(RUN / "train.jsonl", "w") as f:
        for i in order:
            f.write(train_lines[i] + "\n")
    (RUN / "dev.jsonl").write_text("\n".join(dev_lines) + "\n")

    tests: dict[str, Any] = {}
    for t in sp["test_tables"]:
        e = by_id[t]
        try:
            X, y = load_table(e)
            words = label_words(y)
            counts = y.map(words).value_counts()
            pos = str(counts.idxmin())                              # the minority class is the positive one
            labels = sorted(set(words.values()))
            yb = (y.map(words) == pos).astype(int).to_numpy()
            r = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            for _ in range(100):                                    # the first 50 labelled rows hold both classes (2 each at least)
                idx = r.permutation(len(X))
                test, pool = idx[:TEST_ROWS], idx[TEST_ROWS:TEST_ROWS + max(KS)]
                if 2 <= yb[pool[:50]].sum() <= 48 and 0 < yb[test].sum() < len(test):
                    break
            bands = S.fit_bands(X.drop(index=test))                 # cut on the table's other rows, without labels
            rows = np.concatenate([pool, test])
            d = RUN / "tests" / t.replace("/", "__")
            d.mkdir(parents=True, exist_ok=True)
            X.iloc[rows].reset_index(drop=True).astype(object).where(lambda f: f.notna(), None).to_parquet(d / "features.parquet")
            pd.DataFrame({"text": texts_for(X, rows, bands)}).to_parquet(d / "texts.parquet")
            pd.DataFrame({"y": yb[pool]}).to_parquet(d / "pool_y.parquet")
            pd.DataFrame({"y": yb[test]}).to_parquet(d / "test_y.parquet")   # read only by score
            info = {"table": t, "name": e.get("name"), "licence": e.get("licence"), "task": task_name(e), "labels": labels,
                    "positive": pos, "negative_labels": [w for w in labels if w != pos], "pool": len(pool), "test": len(test),
                    "features": X.shape[1], "rows_read": len(X), "pool_positive_share_50": float(yb[pool[:50]].mean())}
            (d / "info.json").write_text(json.dumps(info, indent=1, default=str))
            tests[t] = {k: info[k] for k in ("name", "features", "rows_read", "pool", "test")}
        except Exception as ex:  # noqa: BLE001
            skipped[t] = f"test table: {type(ex).__name__}: {str(ex)[:120]}"
    manifest = {"made": now(), "per_table": per, "train_rows": len(train_lines), "dev_rows": len(dev_lines),
                "train_tables": len(kept), "test_tables": tests, "skipped": skipped, "settings_pretrain": PRE, "settings_tune": TUNE}
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (RUN / "kept.json").write_text(json.dumps(kept, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("test_tables", "skipped")}, indent=1, default=str))
    print("test tables", len(tests), "skipped", len(skipped))


# ------------------------------------------------------------------ train
def fit_set() -> None:
    """What the training reads: the built rows and the dev rows, a row within ROW_WORDS words (`cap_text`)."""
    counts = {}
    for src, dst, cap in (("train.jsonl", "train_fit.jsonl", FIT_ROWS), ("dev.jsonl", "dev_fit.jsonl", 10**9)):
        n = cut = words = 0
        with open(RUN / src) as f, open(RUN / dst, "w") as g:
            for raw in f:
                if n >= cap or not raw.strip():
                    continue
                r = json.loads(raw)
                text = cap_text(r["input"])
                cut += len(text.split()) < len(r["input"].split())   # rows that lost words
                words += len(text.split())
                r["input"] = text
                g.write(json.dumps(r) + "\n")
                n += 1
        counts[dst] = {"rows": n, "rows_cut": cut, "mean_words": round(words / max(1, n), 1)}
    doc = {"made": now(), "row_words": ROW_WORDS, "row_tokens": ROW_TOKENS, "part_words": PART_WORDS, "fit_rows": FIT_ROWS, "files": counts,
           "settings_pretrain": PRE, "settings_tune": TUNE, "ks_gliner": list(KS_GLINER), "gate": GATE}
    (RUN / "fit.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "gate"}, indent=1))


def train() -> None:
    out = RUN / "cross"
    if (out / "best" / "adapter_model.safetensors").exists():
        print("trained already")
        return
    if not (RUN / "fit.json").exists():
        raise SystemExit("run `stage2.py fit_set` first")
    n = sum(1 for _ in open(RUN / "train_fit.jsonl"))
    dev = device()
    t0 = time.monotonic()
    result = fit(S.gliner_base(), RUN / "train_fit.jsonl", out, PRE, dev=RUN / "dev_fit.jsonl",
                 eval_steps=max(1, math.ceil(n / PRE["batch_size"] / 8)))
    (RUN / "cross_run.json").write_text(json.dumps({"settings": PRE, "device": dev, "seconds": round(time.monotonic() - t0, 1),
                                                     "rows": n, "row_words": ROW_WORDS, "batches": "grouped by length", "result": result}, indent=1, default=str))
    merged(force=True)


def merged(force: bool = False, root: Path | None = None) -> str:
    """The cross-table GLiNER as a whole model (base + its LoRA), so a table's own LoRA can be trained on top of it."""
    root = root or RUN
    path = root / "cross_merged"
    if force or not (path / "config.json").exists():
        m = load(S.gliner_base(), root / "cross" / "best")
        m.save_pretrained(str(path))
        base = Path(S.gliner_base())
        for f in base.iterdir():                                    # the processor's files (tokenizer and its settings)
            if f.is_file() and not (path / f.name).exists():
                (path / f.name).write_bytes(f.read_bytes())
    return str(path)


def check() -> None:
    """After `train`, before any evaluation: stop the chain if the cross-table GLiNER collapsed (stage 1's v1 did).

    Fixed before the run: the best validation loss is at least 5 % below the first check's, and on 64 labelled pool
    rows of the first four test tables (rows the tuned arms train on; no test row) its probabilities are not constant."""
    run = json.loads((RUN / "cross_run.json").read_text())
    hist = [h["eval_loss"] for h in run["result"].get("eval_metrics_history", []) if "eval_loss" in h]
    best = run["result"].get("best_metric")
    problems = []
    if not hist:
        problems.append("no validation loss was recorded")
    elif best is None or not best <= 0.95 * hist[0]:
        problems.append(f"validation loss did not fall: first {hist[0]:.3f}, best {best}")
    model = load(merged(), dev=device())
    spreads = {}
    for t in list(json.loads((RUN / "manifest.json").read_text())["test_tables"])[:4]:
        d = RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        pool = [cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[:64]]
        spreads[t] = round(float(np.ptp(gliner_p(model, info, pool))), 4)
    if all(v < 0.01 for v in spreads.values()):
        problems.append(f"constant probabilities on pool rows: {spreads}")
    doc = {"checked": now(), "eval_losses": [round(x, 4) for x in hist], "best": best, "pool_spread": spreads,
           "problems": problems, "passed": not problems}
    (RUN / "check.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc, indent=1))
    if problems:
        raise SystemExit("collapse check failed: " + "; ".join(problems))


def adapter_of(out: Path) -> Path:
    return next(p for p in (out / "final", out / "best", out) if (p / "adapter_model.safetensors").exists())


def smoke() -> None:
    """Every step of `train` and `evaluate gliner` on a few rows, in its own folder: the real run and every test row untouched."""
    import shutil
    root = RUN / "smoke"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    took: dict[str, Any] = {"device": device()}
    for src, dst, k in (("train_fit.jsonl", "train.jsonl", 48), ("dev_fit.jsonl", "dev.jsonl", 16)):
        with open(RUN / src) as f:
            (root / dst).write_text("".join(next(f) for _ in range(k)))
    t0 = time.monotonic()
    fit(S.gliner_base(), root / "train.jsonl", root / "cross", PRE, dev=root / "dev.jsonl", eval_steps=3)
    took["train_48_rows_s"] = round(time.monotonic() - t0, 1)
    path = merged(force=True, root=root)
    t = next(iter(json.loads((RUN / "manifest.json").read_text())["test_tables"]))
    d = RUN / "tests" / t.replace("/", "__")
    info = json.loads((d / "info.json").read_text())
    pool = [cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()[:32]]   # labelled pool rows only
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:32]
    on_cpu = gliner_p(load(path), info, pool)
    t0 = time.monotonic()
    on_dev = gliner_p(load(path, dev=took["device"]), info, pool)
    took["predict_32_rows_s"] = round(time.monotonic() - t0, 1)
    took["cpu_against_device_max_difference"] = round(float(np.abs(on_cpu - on_dev).max()), 4)
    words = {1: info["positive"], 0: next(w for w in info["labels"] if w != info["positive"])}
    (root / "tune.jsonl").write_text("".join(line(pool[i], info["task"], info["labels"], words[int(y[i])]) + "\n" for i in range(16)))
    t0 = time.monotonic()
    fit(path, root / "tune.jsonl", root / "tuned", {**TUNE, "num_epochs": 1})
    took["tune_16_rows_s"] = round(time.monotonic() - t0, 1)
    p = gliner_p(load(path, adapter_of(root / "tuned"), took["device"]), info, pool[16:])
    took["tuned_probabilities_in_0_1"] = bool(((p >= 0) & (p <= 1)).all() and np.isfinite(p).all())
    took["probabilities_differ"] = bool(np.ptp(p) > 0)
    shutil.rmtree(root)
    print(json.dumps(took, indent=1))


# ------------------------------------------------------------------ evaluate
def trees_fit_predict(Xp: pd.DataFrame, yp: np.ndarray, Xt: pd.DataFrame) -> dict[str, np.ndarray]:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    both = pd.concat([Xp, Xt])
    num = [c for c in both.columns if pd.to_numeric(both[c], errors="coerce").notna().mean() >= 0.95 and both[c].notna().any()]
    cat = [c for c in both.columns if c not in num]
    for c in num:
        both[c] = pd.to_numeric(both[c], errors="coerce")
    for c in cat:
        both[c] = both[c].astype(object).where(both[c].notna(), "missing").map(str)
    Xp2, Xt2 = both.iloc[:len(Xp)], both.iloc[len(Xp):]
    onehot = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                ("n", make_pipeline(SimpleImputer(), StandardScaler()), num)])
    ordinal = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                                 ("n", SimpleImputer(), num)])
    # boosting takes at most 255 categories a column: keep the 254 most common in the labelled rows, the rest "other"
    gb_both = both.copy()
    for c in cat:
        top = set(Xp2[c].value_counts().index[:254])
        gb_both[c] = gb_both[c].where(gb_both[c].isin(top), "other")
    gb_frame = lambda f: f.assign(**{c: f[c].astype("category") for c in cat})  # noqa: E731
    out = {}
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED)
    both_cat = gb_frame(gb_both)
    m.fit(both_cat.iloc[:len(Xp)], yp)
    out["boosting"] = m.predict_proba(both_cat.iloc[len(Xp):])[:, 1]
    m = make_pipeline(onehot, LogisticRegression(max_iter=3000))
    m.fit(Xp2, yp)
    out["logistic"] = m.predict_proba(Xt2)[:, 1]
    m = make_pipeline(ordinal, RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))
    m.fit(Xp2, yp)
    out["random_forest"] = m.predict_proba(Xt2)[:, 1]
    return out


def gliner_p(model: Any, info: dict[str, Any], texts: list[str]) -> np.ndarray:
    out = model.batch_classify_text(texts, {info["task"]: info["labels"]}, batch_size=32, include_confidence=True)
    p = []
    for o in out:
        r = o[info["task"]]
        if len(info["labels"]) == 2:
            p.append(r["confidence"] if r["label"] == info["positive"] else 1.0 - r["confidence"])
        else:                                                       # a test table is binary; kept for safety
            p.append(r["confidence"] if r["label"] == info["positive"] else 0.0)
    return np.array(p)


def save(d: Path, arm: str, p: np.ndarray, extra: dict[str, Any]) -> None:
    (d / "pred").mkdir(exist_ok=True)
    (d / "pred" / f"{arm}.json").write_text(json.dumps({"p": [float(x) for x in p], **extra}))


def evaluate(part: str, ks_asked: tuple[int, ...] = ()) -> None:
    """part 'trees' (one process) or 'gliner' (another: PyTorch and LightGBM-style OpenMP in one process hung, 2026-12-04).

    `evaluate gliner 50` runs the gate's arms; `evaluate gliner 200` (and 1000) the reported ones. A table's own LoRA is
    deleted once its predictions are saved (TTC_KEEP_TUNED=1 keeps it): 150 or so adapters of 30 MB add nothing."""
    import shutil
    sp = json.loads((RUN / "split.json").read_text())
    tests = json.loads((RUN / "manifest.json").read_text())["test_tables"]
    worked = 0
    if part == "gliner":
        dev = device()
        base_model = cross_model = None
    for n, t in enumerate(tests):
        d = RUN / "tests" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        pool_y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()
        ks = [k for k in KS if k < 1000 or t in sp["k1000_tables"]]
        ks = [k for k in ks if k <= len(pool_y)]
        if part == "gliner":
            ks = [k for k in ks if k in (ks_asked or KS_GLINER)]
            want = ["base_zero", "cross_zero"] + [f"{a}_{k}" for k in ks for a in ("cross_tuned", "base_tuned")]
            if all((d / "pred" / f"{a}.json").exists() for a in want):
                continue
        if part == "trees":
            F = pd.read_parquet(d / "features.parquet")
            Xpool, Xtest = F.iloc[:info["pool"]], F.iloc[info["pool"]:]
            for k in ks:
                if (d / "pred" / f"random_forest_{k}.json").exists():
                    continue
                t0 = time.monotonic()
                for arm, p in trees_fit_predict(Xpool.iloc[:k], pool_y[:k], Xtest).items():
                    save(d, f"{arm}_{k}", p, {"seconds": round(time.monotonic() - t0, 2)})
            print(f"trees {n + 1}/{len(tests)} {t}", flush=True)
            continue
        texts = [cap_text(x) for x in pd.read_parquet(d / "texts.parquet")["text"].tolist()]
        pool_t, test_t = texts[:info["pool"]], texts[info["pool"]:]
        for arm, start in (("base_zero", S.gliner_base()), ("cross_zero", merged())):
            if not (d / "pred" / f"{arm}.json").exists():
                if arm == "base_zero":
                    base_model = base_model or load(start, dev=dev)
                else:
                    cross_model = cross_model or load(start, dev=dev)
                t0 = time.monotonic()
                save(d, arm, gliner_p(base_model if arm == "base_zero" else cross_model, info, test_t),
                     {"seconds": round(time.monotonic() - t0, 2), "device": dev})
        for k in ks:
            for arm, start in (("cross_tuned", merged()), ("base_tuned", S.gliner_base())):
                if (d / "pred" / f"{arm}_{k}.json").exists():
                    continue
                words = {1: info["positive"], 0: next(w for w in info["labels"] if w != info["positive"])}
                tune = d / f"tune_{k}.jsonl"
                tune.write_text("".join(line(pool_t[i], info["task"], info["labels"], words[int(pool_y[i])]) + "\n" for i in range(k)))
                out = RUN / "tuned" / t.replace("/", "__") / f"{arm}_{k}"
                t0 = time.monotonic()
                fit(start, tune, out, TUNE)
                fit_s = round(time.monotonic() - t0, 1)
                model = load(start, adapter_of(out), dev)
                t1 = time.monotonic()
                save(d, f"{arm}_{k}", gliner_p(model, info, test_t), {"train_seconds": fit_s, "seconds": round(time.monotonic() - t1, 2),
                                                                      "device": dev, "settings": TUNE})
                del model
                if os.environ.get("TTC_KEEP_TUNED") != "1":
                    shutil.rmtree(out, ignore_errors=True)
        print(f"gliner {n + 1}/{len(tests)} {t}", flush=True)
        # every new model left memory behind in one process: tuning rose from 20-37 s a table to 900-3,400 s from the
        # eighth table on, with 27 GB of swap (2026-12-04). TTC_TABLES_PER_PROCESS=N stops after N tables that did work;
        # run_gliner.sh restarts the command until it prints no PARTIAL, so each process starts with free memory.
        if part == "gliner":
            worked += 1
            if worked >= int(os.environ.get("TTC_TABLES_PER_PROCESS", "0") or 10**9):
                print("PARTIAL", flush=True)
                return


# ------------------------------------------------------------------ score (reads the test labels once)
def summarize(per: dict[str, dict[str, float]], accs: dict[str, dict[str, float]]) -> tuple[dict[str, Any], bool]:
    """The pinned summary and the gate's verdict from per-table AUCs and accuracies (score's numbers, nothing new)."""
    arms = sorted({a for v in per.values() for a in v})
    rng = np.random.default_rng(SEED)

    def tables_with(*names: str) -> list[str]:
        return [t for t in per if all(n in per[t] for n in names)]

    summary: dict[str, Any] = {}
    for k in KS:
        names = [a for a in arms if a.endswith(f"_{k}")]
        ts = tables_with(*names)
        if not ts:
            continue
        means = {a[: -len(f"_{k}")]: float(np.mean([per[t][a] for t in ts])) for a in names}
        best_base = max(ARMS_TREES, key=lambda a: means.get(a, -1))
        diffs = {}
        for other in ((best_base, "base_tuned") if {"cross_tuned", "base_tuned"} <= set(means) else ()):
            dv = np.array([per[t][f"cross_tuned_{k}"] - per[t][f"{other}_{k}"] for t in ts])
            boots = [float(dv[rng.integers(0, len(dv), len(dv))].mean()) for _ in range(2000)]
            diffs[f"cross_tuned_minus_{other}"] = {"mean": float(dv.mean()), "95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                                   "tables_better": int((dv > 0).sum()), "tables": len(dv)}
        acc = {a[: -len(f"_{k}")]: round(float(np.mean([accs[t][a] - accs[t]["majority"] for t in ts])), 4) for a in names}
        summary[str(k)] = {"tables": len(ts), "mean_auc": {a: round(v, 4) for a, v in sorted(means.items(), key=lambda x: -x[1])},
                           "mean_accuracy_minus_majority": acc,
                           "best_baseline": best_base, "differences": diffs}
    zt = tables_with("base_zero", "cross_zero")
    summary["zero"] = {"tables": len(zt), "mean_auc": {a: round(float(np.mean([per[t][a] for t in zt])), 4) for a in ("base_zero", "cross_zero")}}
    s50 = summary.get("50", {})
    d1 = s50.get("differences", {}).get(f"cross_tuned_minus_{s50.get('best_baseline')}", {})
    d2 = s50.get("differences", {}).get("cross_tuned_minus_base_tuned", {})
    passed = bool(d1 and d1["mean"] > 0 and d1["95"][0] > 0 and d2 and d2["mean"] > 0)
    return summary, passed


def score() -> None:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    out = RESULTS / "TTC-005_stage2.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the unseen tables' test rows were already scored once")
    sp = json.loads((RUN / "split.json").read_text())
    tests = json.loads((RUN / "manifest.json").read_text())["test_tables"]
    per: dict[str, dict[str, float]] = {}
    f1s: dict[str, dict[str, float]] = {}
    accs: dict[str, dict[str, float]] = {}
    for t in tests:
        d = RUN / "tests" / t.replace("/", "__")
        y = pd.read_parquet(d / "test_y.parquet")["y"].to_numpy()
        per[t], f1s[t], accs[t] = {}, {}, {"majority": float(max(y.mean(), 1 - y.mean()))}
        for f in sorted((d / "pred").glob("*.json")):
            p = np.array(json.loads(f.read_text())["p"])
            per[t][f.stem] = float(roc_auc_score(y, p))
            f1s[t][f.stem] = float(f1_score(y, (p >= 0.5).astype(int)))
            accs[t][f.stem] = float(accuracy_score(y, (p >= 0.5).astype(int)))
    summary, passed = summarize(per, accs)
    doc = {"id": "TTC-005", "title": "Stage 2: one GLiNER across many tables, tested on unseen tables", "scored": now(), "gate": GATE,
           "gate_passed": passed, "split": {"tables": sp["tables"], "groups": sp["groups"], "train": len(sp["train"]),
                                            "unseen": len(sp["unseen"]), "test_tables": len(tests)},
           "summary": summary, "per_table_auc": {t: {a: round(v, 4) for a, v in per[t].items()} for t in per},
           "per_table_f1_at_0.5": {t: {a: round(v, 4) for a, v in f1s[t].items()} for t in f1s},
           "per_table_accuracy_at_0.5": {t: {a: round(v, 4) for a, v in accs[t].items()} for t in accs},
           "test_tables": tests}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print("gate passed:", passed)



def rescore() -> None:
    """The corrected summary of TTC-005 (2026-12-04 20:10): score's first summary cut one letter too many from each arm's
    name ('tabicl_50' -> 'tabic'), so the best baseline was read as boosting and the gate's differences were left empty.
    This recomputes the summary from the per-table AUCs and accuracies score saved; no test label is read again, and the
    first file stays as written."""
    src = RESULTS / "TTC-005_stage2.json"
    out = RESULTS / "TTC-005_stage2_corrected.json"
    doc = json.loads(src.read_text())
    per = doc["per_table_auc"]
    accs = doc["per_table_accuracy_at_0.5"]
    summary, passed = summarize(per, accs)
    fixed = {"id": "TTC-005", "corrects": src.name, "made": now(), "why":
             "score's summary cut one letter too many from each arm's name, so the best baseline and the gate's differences "
             "were wrong or empty; recomputed from the saved per-table AUCs, no test label read again", "gate": doc["gate"],
             "gate_passed": passed, "first_file_gate_passed": doc["gate_passed"], "summary": summary}
    out.write_text(json.dumps(fixed, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print("gate passed:", passed)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(S.BUNDLE / "hf"))
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")       # an operation the Apple GPU lacks runs on the CPU
    cmd = sys.argv[1]
    {"split": split, "build": build, "fit_set": fit_set, "smoke": smoke, "train": train, "check": check,
     "evaluate": lambda: evaluate(sys.argv[2], tuple(int(k) for k in sys.argv[3:])), "score": score, "rescore": rescore,
     "merged": lambda: print(merged())}[cmd]()
