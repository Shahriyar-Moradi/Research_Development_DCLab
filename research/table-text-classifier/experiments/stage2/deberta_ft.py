"""Experiment Z-FT (EXPERIMENTS.md): DeBERTa-v3-large-zeroshot-v2.0 fine-tuned on each selection table's rows 1-50.

The same protocol as Phase B: a fresh copy of the downloaded model per table, full fine-tuning on the 50 pool rows in
the model's own NLI format, predictions for rows 51..250 saved where ``exp.scores`` reads recipe ``Z_ftdeberta_<arm>``,
so ``zeroshot.py report ftdeberta`` and the keep rule apply unchanged. No test row is read.

    deberta_ft.py prepare           # the training pairs of every table and arm, as JSONL (CPU, seconds)
    deberta_ft.py smoke             # one optimiser step on four pairs on the CPU; nothing saved
    deberta_ft.py tune N            # table N, both arms, on the Apple GPU (one process a table, as Phase B)
    run_deberta_ft.sh               # every table, after Phase B has ended
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zeroshot as Z  # noqa: E402

E, T = Z.E, Z.T
MODEL = Z.MODELS["deberta"]
SETTINGS = {"learning_rate": 1e-5, "epochs": 10, "batch": 8, "warmup": 0.1, "weight_decay": 0.01, "seed": 42, "max_length": 512,
            "method": "full fine-tuning", "precision": "fp32"}            # fixed before any result (EXPERIMENTS.md, Z-FT)
DATA = E.EXP / "_work" / "deberta_ft"
NAME = "ftdeberta"


def pairs(texts: list[str], y: np.ndarray, question: str, yes: str, no: str) -> list[dict[str, Any]]:
    """Two NLI pairs a row: the hypothesis with the row's true label is entailment (0), the other not_entailment (1)."""
    out = []
    for text, label in zip(texts, y):
        for word, is_yes in ((yes, 1), (no, 0)):
            out.append({"premise": text, "hypothesis": Z.TEMPLATE.format(question=question, label=word),
                        "label": 0 if int(label) == is_yes else 1})
    return out


def prepare(role: str = "selection") -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    n_pairs, tables = 0, 0
    for n in range(len(E.tables(role))):
        fit = Z.inputs(n, role, part="fit")
        for arm, a in fit["arms"].items():
            rows = pairs(a["texts"], fit["y"], a["question"], a["yes"], a["no"])
            f = DATA / arm / f"{fit['table'].replace('/', '__')}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
            n_pairs += len(rows)
        tables += 1
    (DATA / "settings.json").write_text(json.dumps({"model": MODEL, "settings": SETTINGS, "template": Z.TEMPLATE, "made": T.now()}, indent=1))
    print(f"{tables} tables, {n_pairs} training pairs in {DATA}")


def fine_tune(train: list[dict[str, Any]], device: str, steps: int | None = None) -> tuple[Any, Any, list[float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(SETTINGS["seed"])
    rng = np.random.default_rng(SETTINGS["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL)
    # the downloaded weights are stored in float16 and load as float16 unless told otherwise; AdamW's eps (1e-8) is 0 in
    # float16, so the first step divided by zero and every weight became NaN (found by the one-table test, 2026-12-05)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, dtype=torch.float32).to(device)
    assert all(p.dtype == torch.float32 for p in model.parameters()), "fine-tuning must run on float32 weights"
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    per_epoch = math.ceil(len(train) / SETTINGS["batch"])
    total = steps or per_epoch * SETTINGS["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(SETTINGS["warmup"] * total), total)
    losses, done = [], 0
    while done < total:
        order = rng.permutation(len(train))
        for s in range(0, len(order), SETTINGS["batch"]):
            batch = [train[i] for i in order[s:s + SETTINGS["batch"]]]
            enc = tok([b["premise"] for b in batch], [b["hypothesis"] for b in batch], truncation="only_first",
                      max_length=SETTINGS["max_length"], padding=True, return_tensors="pt").to(device)
            out = model(**enc, labels=torch.tensor([b["label"] for b in batch], device=device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(out.loss.detach().cpu()))
            if not math.isfinite(losses[-1]):
                raise FloatingPointError(f"loss is {losses[-1]} at step {done + 1}: the run stops instead of saving broken predictions")
            done += 1
            if done >= total:
                break
    model.eval()
    return tok, model, losses


def predict(tok: Any, model: Any, device: str, texts: list[str], question: str, yes: str, no: str) -> np.ndarray:
    import torch
    entail = next(int(i) for i, name in model.config.id2label.items() if str(name).lower().startswith("entail"))

    def logits(hyp: str) -> np.ndarray:
        order = np.argsort([len(x) for x in texts])
        got = np.zeros(len(texts))
        for s in range(0, len(texts), 16):
            idx = order[s:s + 16]
            enc = tok([texts[i] for i in idx], [hyp] * len(idx), truncation="only_first", max_length=SETTINGS["max_length"],
                      padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                got[idx] = model(**enc).logits[:, entail].float().cpu().numpy()
        return got

    a = logits(Z.TEMPLATE.format(question=question, label=yes))
    b = logits(Z.TEMPLATE.format(question=question, label=no))
    return 1.0 / (1.0 + np.exp(b - a))


def tune(n: int, role: str = "selection") -> None:
    import gc
    device = os.environ.get("ZS_DEVICE", "mps")
    check = Z.inputs(n, role, part="check")
    for arm, a in check["arms"].items():
        out = Z.out_file(NAME, arm, check["table"], role)
        if out.exists():
            continue
        train = [json.loads(x) for x in (DATA / arm / f"{check['table'].replace('/', '__')}.jsonl").read_text().splitlines()]
        t0 = time.monotonic()
        tok, model, losses = fine_tune(train, device)
        p = predict(tok, model, device, a["texts"], a["question"], a["yes"], a["no"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"p": [float(x) for x in p], "model": MODEL, "arm": arm, "zero_shot": False, "fine_tuned_on": "pool rows 1-50",
                                   "settings": SETTINGS, "pairs": len(train), "losses": losses, "question": a["question"], "yes": a["yes"],
                                   "no": a["no"], "template": Z.TEMPLATE, "device": device, "seconds": round(time.monotonic() - t0),
                                   "made": T.now()}))
        print(f"Z-FT deberta {arm} {n + 1} {check['table']}: {len(train)} pairs, {len(losses)} steps, loss {losses[0]:.3f} -> "
              f"{np.mean(losses[-5:]):.3f}, {time.monotonic() - t0:.0f} s", flush=True)
        del model, tok
        gc.collect()


def smoke() -> None:
    """One step on four pairs on the CPU and a prediction on two rows: the code path runs; nothing is saved."""
    fit = Z.inputs(0, "selection", part="fit")
    a = fit["arms"]["X2"]
    train = pairs(a["texts"][:2], fit["y"][:2], a["question"], a["yes"], a["no"])
    tok, model, losses = fine_tune(train, "cpu", steps=1)
    p = predict(tok, model, "cpu", a["texts"][:2], a["question"], a["yes"], a["no"])
    assert len(train) == 4 and sorted(r["label"] for r in train) == [0, 0, 1, 1] and len(losses) == 1 and p.shape == (2,)
    print("smoke ok: 4 pairs, 1 step, loss", round(losses[0], 3), "p", np.round(p, 3).tolist())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "smoke":
        smoke()
    elif cmd == "tune":
        tune(int(sys.argv[2]))
    else:
        raise SystemExit(f"unknown command {cmd}")
