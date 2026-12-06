"""Day 2 of the sprint on a Colab GPU (the owner's approval, 2026-12-06): every small retrain pre-trained, then tuned on
rows 1..k of each of the 55 selection tables and its P(yes) saved for check rows 51..250, exactly as `exp.tune_one`
does on the Mac. Standalone: it needs only gliner2 and the bundle (`exp.py colab-day2 NAME`).

    python colab_day2.py BUNDLE_DIR OUT_DIR [--only S_y5k,S_X2] [--ks 50,10] [--probe]

The bundle holds training rows (sets/), rows 1..250 of the 55 selection tables (tables.jsonl: texts as each arm writes
them, labels, the task and label words) and recipe.json; no test row. Predictions go to
OUT_DIR/runs/C_<recipe>[@k10]/selection/<table>.json in the format exp.scores reads, one file as soon as it is made, so
a cut session loses one table; a rerun skips what is there. Models are kept only while their recipe runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_bundle(b: Path) -> None:
    for name, want in json.loads((b / "manifest.json").read_text())["sha256"].items():
        if sha(b / name) != want:
            raise SystemExit(f"{name}: SHA-256 differs from the manifest; the bundle changed")


def free() -> str:
    """Drop what the last fit and predict left behind (the trainer holds its model in reference cycles), and say how
    much GPU memory this worker still holds: it must stay flat from table to table."""
    import gc
    import torch
    gc.collect()
    if not torch.cuda.is_available():
        return ""
    torch.cuda.empty_cache()
    return f" [gpu held {torch.cuda.memory_allocated() / 1e9:.1f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.1f} GB]"


def precision() -> dict[str, bool]:
    import torch
    if torch.cuda.is_available():
        bf = torch.cuda.is_bf16_supported()
        return {"bf16": bf, "fp16": not bf}
    return {"bf16": False, "fp16": False}


def group_by_length() -> None:
    """stage2.group_by_length: training batches of rows of similar length, the library's own sampler."""
    from gliner2.training import trainer as T
    from gliner2.training.sampler import LengthGroupedSampler
    from torch.utils.data import DataLoader
    if getattr(T, "_ttc_grouped", False):
        return
    original = T.ExtractorTrainer._create_dataloader

    def grouped(self: Any, dataset: Any, batch_size: int, shuffle: bool = True, is_training: bool = True) -> Any:
        loader = original(self, dataset, batch_size, shuffle=shuffle, is_training=is_training)
        if not (is_training and shuffle):
            return loader
        sampler = LengthGroupedSampler(dataset.lengths, loader.batch_size, seed=self.config.seed,
                                       window_batches=self.config.length_group_window_batches)
        return DataLoader(dataset, batch_size=loader.batch_size, sampler=sampler, num_workers=0,
                          collate_fn=loader.collate_fn, drop_last=loader.drop_last)
    for name in dir(T):
        if name.endswith("Trainer"):
            getattr(T, name)._create_dataloader = grouped
    T._ttc_grouped = True


class BatchFailed(RuntimeError):
    """The trainer skipped a batch (it logs an out-of-memory batch to failed_batches.jsonl and goes on): the model saw
    fewer rows than the recipe says, so the run is refused and redone on the next pass."""


def fit(start: str, data: Path, out: Path, settings: dict[str, Any]) -> Any:
    from gliner2.training import train_gliner2
    group_by_length()
    result = train_gliner2(start, [str(data)], output_dir=str(out), num_workers=0, pin_memory=False, report_to_wandb=False,
                           eval_strategy="no", **settings, **precision())
    failed = out / "failed_batches.jsonl"
    if failed.exists():
        n = sum(1 for _ in failed.open())
        raise BatchFailed(f"{out}: {n} batch(es) skipped by the trainer (GPU memory?); refused")
    return result


def adapter_of(out: Path) -> Path:
    return next(p for p in (out / "final", out / "best", out) if (p / "adapter_model.safetensors").exists())


def load(start: str, adapter: Path | None = None) -> Any:
    import torch
    from gliner2 import GLiNER2
    m = GLiNER2.from_pretrained(start)
    if adapter is not None:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(adapter)).merge_and_unload()
    return m.to("cuda") if torch.cuda.is_available() else m


def gliner_p(model: Any, task: str, labels: list[str], positive: str, texts: list[str]) -> list[float]:
    out = model.batch_classify_text(texts, {task: labels}, batch_size=32, include_confidence=True)
    return [float(o[task]["confidence"] if o[task]["label"] == positive else 1.0 - o[task]["confidence"]) for o in out]


def line(text: str, task: str, labels: list[str], true: str) -> str:
    return json.dumps({"input": text, "output": {"classifications": [{"task": task, "labels": labels, "true_label": [true]}]}})


def base_model(rc: dict[str, Any]) -> str:
    if os.path.isdir(rc["base"].get("path", "")):
        return rc["base"]["path"]
    from huggingface_hub import snapshot_download
    return snapshot_download(rc["base"]["repo"], revision=rc["base"]["revision"])


def pretrain(b: Path, work: Path, base: str, r: dict[str, Any], pre: dict[str, Any], rows: int) -> tuple[str, dict[str, Any]]:
    """small_retrain: base + the recipe's set and settings; a whole model to tune from (LoRA merged in, or the full copy)."""
    data = b / "sets" / f"{r['pretrain']['set']}.jsonl"
    if rows:                                                        # a dry run: the first rows only
        cut = work / "data.jsonl"
        cut.write_text("".join(data.read_text().splitlines(keepends=True)[:rows]))
        data = cut
    settings = {**pre, **r["pretrain"].get("settings", {}), "seed": r["pretrain"].get("seed", 42)}
    t0 = time.monotonic()
    result = fit(base, data, work / "cross", settings)
    model = work / "model"
    if settings.get("use_lora", True):
        load(base, adapter_of(work / "cross")).save_pretrained(str(model))
    else:
        shutil.copytree(next(work / "cross" / n for n in ("final", "best") if (work / "cross" / n).exists()), model)
    for f in Path(base).iterdir():                                  # the processor's files
        if f.is_file() and not (model / f.name).exists():
            shutil.copy2(f, model / f.name)
    shutil.rmtree(work / "cross", ignore_errors=True)
    return str(model), {"settings": settings, "seconds": round(time.monotonic() - t0, 1),
                        "result": json.loads(json.dumps(result, default=str))}


def window(k: int, n_pool_rows: int) -> tuple[int, int] | None:
    """exp.window for k <= 50: fit rows 1..k, check rows 51..min(250, pool)."""
    end = min(250, n_pool_rows)
    return (50, end) if k <= 50 and end > 50 else None


def run(b: Path, out: Path, only: list[str], ks: list[int], probe: bool, max_tables: int = 0) -> None:
    """max_tables: leave with code 3 after that many tables, so a fresh process frees what gliner2 keeps on the GPU
    (about 2 GB a table, 2026-12-06); the pre-trained model stays on disk and the next process goes on from it."""
    import torch
    check_bundle(b)
    cap = os.environ.get("DAY2_MEM_FRACTION")                       # workers sharing one GPU: each keeps to its share,
    if cap and torch.cuda.is_available():                           # so its cache cannot starve the others
        torch.cuda.set_per_process_memory_fraction(float(cap))
    rc = json.loads((b / "recipe.json").read_text())
    tables = [json.loads(x) for x in (b / "tables.jsonl").read_text().splitlines()]
    base = base_model(rc)
    todo = [r for r in rc["recipes"] if not only or r["id"] in only]
    if probe:                                                       # one recipe, 200 rows, 2 tables, k = 50: speed only
        todo, tables, ks = todo[:1], tables[:2], [50]
    tried, used = 0, False                                         # used: this process has trained on the GPU already
    for r in todo:
        rid = ("PROBE_" if probe else "C_") + r["id"]                # a probe never writes where real results go
        need = [(t, k) for t in tables for k in ks
                if not (out / "runs" / (rid if k == 50 else f"{rid}@k{k}") / "selection" / f"{t['table'].replace('/', '__')}.json").exists()]
        if not need:
            print(f"{rid}: done", flush=True)
            continue
        work = Path("/content/work" if os.path.isdir("/content") else out / "_work") / rid
        refused = work.parent / f"{rid}.refused"                    # refused in a fresh process: skip it this pass (go.sh
        if refused.exists():                                        # clears the marks, so a bigger cap retries it)
            print(f"{rid}: skipped, refused in a fresh process ({refused.read_text().strip()})", flush=True)
            continue
        ready = work / "pretrained.ok"                              # every table of a recipe is tuned from one model
        if ready.exists():
            model = str(work / "model")
            print(f"{rid}: going on from the pre-trained model of {ready.read_text()}{free()}", flush=True)
        else:
            if max_tables and used:                                 # a pre-training starts only in a fresh process: after
                print(f"{rid}: pre-training needs a fresh process; leaving", flush=True)   # tuning, gliner2 still holds
                sys.exit(3)                                         # GPU memory, and 5 refusals in a row followed (09:20 UTC)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            used = True
            try:
                model, info = pretrain(b, work, base, r, rc["pre"], 200 if probe else 0)
            except BatchFailed as e:                                # nothing written; the next pass redoes the recipe
                print(f"{rid}: REFUSED in a fresh process (the memory cap is too small for it) {e}{free()}", flush=True)
                shutil.rmtree(work, ignore_errors=True)
                refused.write_text(f"{now()} cap {cap}")
                continue
            print(f"{rid}: pre-trained in {info['seconds']} s{free()}", flush=True)
            (out / "runs" / rid).mkdir(parents=True, exist_ok=True)
            (out / "runs" / rid / "pretrain.json").write_text(json.dumps({**info, "recipe": r, "device": torch.cuda.get_device_name(0)
                                                                           if torch.cuda.is_available() else "cpu", "made": now()}, indent=1))
            ready.write_text(now())
        style = r.get("text") or "q5"
        for t, k in need:
            w = window(k, len(t["y"]))
            if w is None:
                continue
            if max_tables and tried >= max_tables:
                print(f"{rid}: {tried} tables in this process; leaving so a fresh one frees the GPU", flush=True)
                sys.exit(3)
            tried += 1
            used = True
            start, end = w
            texts = t["styles"].get(style) or t["styles"]["q5"]
            task, labels, positive = t["task"], list(t["labels"]), t["positive"]
            if r.get("arm") and r["arm"] in t.get("arms", {}):
                a = t["arms"][r["arm"]]
                task, labels, positive = a["task"], [a["labels"][x] for x in labels], a["labels"][positive]
            negative = next(x for x in labels if x != positive)
            tw = work / "tune"
            shutil.rmtree(tw, ignore_errors=True)
            tw.mkdir()
            (tw / "tune.jsonl").write_text("".join(line(texts[i], task, labels, positive if t["y"][i] else negative) + "\n" for i in range(k)))
            t0 = time.monotonic()
            settings = {**rc["tune"], "seed": 42}
            try:
                fit(model, tw / "tune.jsonl", tw / "lora", settings)
            except BatchFailed as e:                                # this table only; the next pass redoes it
                print(f"{rid} k={k} {t['table']}: REFUSED {e}{free()}", flush=True)
                continue
            m = load(model, adapter_of(tw / "lora"))
            p = gliner_p(m, task, labels, positive, texts[start:end])
            del m
            if not all(x == x for x in p):
                raise SystemExit(f"{rid} {t['table']}: NaN predictions; refuse to save")
            f = out / "runs" / (rid if k == 50 else f"{rid}@k{k}") / "selection" / f"{t['table'].replace('/', '__')}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"p": p, "k": k, "rows": [start, end], "recipe": r, "settings": settings, "colab": True,
                                     "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "made": now()}))
            print(f"{rid} k={k} {t['table']}: {time.monotonic() - t0:.0f} s{free()}", flush=True)
        left = [1 for t in tables for k in ks if window(k, len(t["y"])) and not (out / "runs" / (rid if k == 50 else f"{rid}@k{k}")
                / "selection" / f"{t['table'].replace('/', '__')}.json").exists()]
        if not left:                                                # a refused table keeps the model for the next pass
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    bundle, out = Path(a[0]), Path(a[1])
    only = a[a.index("--only") + 1].split(",") if "--only" in a else []
    ks = [int(x) for x in a[a.index("--ks") + 1].split(",")] if "--ks" in a else [50, 10]
    run(bundle, out, only, ks, "--probe" in a, int(a[a.index("--max-tables") + 1]) if "--max-tables" in a else 0)
