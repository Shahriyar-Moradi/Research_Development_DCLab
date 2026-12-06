"""The sprint's big training (Day 4), one script for Colab and the Mac: GLiNER2.5-Decide pre-trained on a bundle of
training rows with one method (LoRA, full fine-tuning, or QLoRA on CUDA). It runs beside the bundle's files:

    python colab_train.py BUNDLE_DIR probe [--method M] [--steps 50]   # speed and memory over a few steps; probe.json
    python colab_train.py BUNDLE_DIR train [--method M]                # the run; out/ holds the model and run.json
    python colab_train.py BUNDLE_DIR train --train train_part2.jsonl --base PATH --out full_part2
                                         # big1 (2026-12-06): one part of a run cut in parts, each in a fresh process,
                                         # starting from the previous part's whole model (colab_big1.sh drives it)

The bundle (`exp.py colab-bundle`) holds training rows only: train.jsonl and dev.jsonl (rows of training tables, the
same split as stage 2), recipe.json (method, settings, base model and revision) and manifest.json (SHA-256 of each
file, checked before anything runs). No row of a selection, dev or test table is in it; scores are made on the Mac.

Methods. lora: stage 2's (r 16 on the encoder, the heads learn fully). full: every weight learns (encoder_lr for the
encoder, task_lr for the heads). qlora: the encoder's linear layers held in 4 bits (bitsandbytes, NVIDIA only) under a
LoRA; untested off CUDA, so `probe --method qlora` must pass before a qlora train.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import threading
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


def versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for p in ("gliner2", "torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "-"
    return out


def check_bundle(b: Path) -> dict[str, Any]:
    man = json.loads((b / "manifest.json").read_text())
    for name, want in man["sha256"].items():
        got = sha(b / name)
        if got != want:
            raise SystemExit(f"{name}: SHA-256 {got[:12]} is not the manifest's {want[:12]}; the bundle changed")
    return man


def base_model(rc: dict[str, Any]) -> str:
    """The base model at the pinned revision (downloaded once), or a local path when the bundle names one."""
    if os.path.isdir(rc["base"].get("path", "")):
        return rc["base"]["path"]
    from huggingface_hub import snapshot_download
    return snapshot_download(rc["base"]["repo"], revision=rc["base"]["revision"])


def precision() -> dict[str, bool]:
    import torch
    if torch.cuda.is_available():
        return {"bf16": torch.cuda.is_bf16_supported(), "fp16": not torch.cuda.is_bf16_supported()}
    return {"bf16": False, "fp16": False}


def build_model(base: str, method: str) -> Any:
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(base)
    if method != "qlora":
        return model
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("qlora needs an NVIDIA GPU (bitsandbytes)")
    import bitsandbytes as bnb
    import torch.nn as nn
    swapped = 0
    for name, mod in list(model.named_modules()):                   # the encoder's linear layers only; the heads stay full
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and ".encoder." in f".{full}." and "classifier" not in full:
                q = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                      compute_dtype=torch.bfloat16, quant_type="nf4")
                q.weight = bnb.nn.Params4bit(child.weight.data.cpu(), requires_grad=False, quant_type="nf4")
                if child.bias is not None:
                    q.bias = nn.Parameter(child.bias.data, requires_grad=False)
                setattr(mod, cname, q)
                swapped += 1
    if not swapped:
        raise SystemExit("qlora: no encoder linear layer found to hold in 4 bits")
    print(f"qlora: {swapped} encoder linear layers in 4 bits (nf4)", flush=True)
    return model.cuda()


class Watch:
    """Peak GPU memory and the process's resident memory, sampled every 2 s."""

    def __init__(self) -> None:
        self.peak_gpu_gb = 0.0
        self.peak_rss_gb = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import resource

        import torch
        while not self._stop.is_set():
            if torch.cuda.is_available():
                self.peak_gpu_gb = max(self.peak_gpu_gb, torch.cuda.max_memory_allocated() / 1e9)
            elif torch.backends.mps.is_available():
                self.peak_gpu_gb = max(self.peak_gpu_gb, torch.mps.driver_allocated_memory() / 1e9)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            self.peak_rss_gb = max(self.peak_rss_gb, rss / (1e9 if sys.platform == "darwin" else 1e6))
            time.sleep(2)

    def __enter__(self) -> "Watch":
        self._t.start()
        return self

    def __exit__(self, *a: Any) -> None:
        self._stop.set()
        self._t.join(timeout=5)


def run(b: Path, mode: str, method: str | None, steps: int, train: str = "train.jsonl", base_path: str | None = None,
        out_name: str | None = None) -> dict[str, Any]:
    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig
    man = check_bundle(b)
    rc = json.loads((b / "recipe.json").read_text())
    method = method or rc["method"]
    settings = dict(rc["settings"])
    settings["use_lora"] = method in ("lora", "qlora")
    settings.update(precision())
    if train not in man["sha256"]:
        raise SystemExit(f"{train} is not in the bundle's manifest")
    out = b / "out" / (out_name or (f"probe_{method}" if mode == "probe" else method))
    if out.exists() and mode == "probe":
        shutil.rmtree(out)
    eval_kw: dict[str, Any] = {"eval_strategy": "no"}
    if mode == "probe":
        settings.update({"max_steps": steps, "save_total_limit": 1})
    else:
        settings.setdefault("save_total_limit", 2)                 # the best copy and the newest; a full copy is ~1.7 GB
    if mode == "train" and (b / "dev.jsonl").exists():
        n = sum(1 for _ in open(b / train))
        eval_kw = {"eval_strategy": "steps", "eval_steps": max(1, n // settings.get("batch_size", 8) // rc.get("checks_per_epoch", 8))}
    base = base_model(rc)
    model = build_model(base_path or base, method)
    config = TrainingConfig(output_dir=str(out), num_workers=2, pin_memory=False, report_to_wandb=False, **eval_kw, **settings)
    t0 = time.monotonic()
    with Watch() as w:
        result = GLiNER2Trainer(model=model, config=config).train(
            train_data=[str(b / train)], eval_data=[str(b / "dev.jsonl")] if eval_kw["eval_strategy"] != "no" else None)
    secs = time.monotonic() - t0
    steps_done = int(result.get("global_step") or result.get("total_steps") or steps)
    doc = {"made": now(), "mode": mode, "method": method, "bundle": man["name"], "train_file": train, "started_from": base_path or base, "bundle_sha256": man["sha256"], "recipe": rc,
           "settings_used": settings, "versions": versions(), "device": _device(), "seconds": round(secs, 1),
           "steps": steps_done, "seconds_per_step": round(secs / max(1, steps_done), 3),
           "peak_gpu_gb": round(w.peak_gpu_gb, 2), "peak_rss_gb": round(w.peak_rss_gb, 2), "result": result}
    if mode == "probe":
        n = sum(1 for _ in open(b / train))
        total = -(-n // settings.get("batch_size", 8)) * rc["settings"].get("num_epochs", 1)
        doc["projected_hours_for_train"] = round(total * doc["seconds_per_step"] / 3600, 2)
    else:
        doc["merged"] = save_whole(base, out, method)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("probe.json" if mode == "probe" else "run.json")).write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("result", "recipe", "bundle_sha256")}, indent=1, default=str), flush=True)
    return doc


def _device() -> str:
    import torch
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"                                                    # the trainer itself picks CUDA or the CPU


def save_whole(base: str, out: Path, method: str) -> dict[str, str]:
    """Whole models beside the checkpoints, for both the best copy (lowest dev loss) and the final one: the LoRA merged
    into the base (lora, qlora: into the full-precision base, so the Mac loads it without bitsandbytes), or the copy
    itself (full). Both, because dev loss comes from seen tables (L20) and a run whose dev loss rises from the start
    keeps a nearly untrained 'best' (seen in the dry run of 2026-12-06): the Mac scores both."""
    from gliner2 import GLiNER2
    made = {}
    for tag in ("best", "final"):
        src = out / tag
        if not src.exists():
            continue
        whole = out / f"whole_{tag}"
        if method == "full":
            m = GLiNER2.from_pretrained(str(src))
        else:
            from peft import PeftModel
            m = PeftModel.from_pretrained(GLiNER2.from_pretrained(base), str(src)).merge_and_unload()
        m.save_pretrained(str(whole))
        for f in Path(base).iterdir():                              # the processor's files (tokenizer and its settings)
            if f.is_file() and not (whole / f.name).exists():
                shutil.copy2(f, whole / f.name)
        made[tag] = str(whole)
    return made


if __name__ == "__main__":
    a = sys.argv[1:]
    bundle, mode = Path(a[0]), a[1]
    method = a[a.index("--method") + 1] if "--method" in a else None
    steps = int(a[a.index("--steps") + 1]) if "--steps" in a else 50
    if mode not in ("probe", "train"):
        raise SystemExit("mode is probe or train")
    opt = lambda k: a[a.index(k) + 1] if k in a else None  # noqa: E731
    run(bundle, mode, method, steps, opt("--train") or "train.jsonl", opt("--base"), opt("--out"))
