"""Tune the DCLab GLiNER table model on k rows and answer for others, in the Python that has gliner2 (the few-shot section).

Nothing of DCLab is imported here, so that Python needs only gliner2, peft and torch:

    PYTHON -I runner.py RUN_DIR

``RUN_DIR/runner/input.json``: ``{"model", "settings", "task", "labels", "positive"}``; ``train.jsonl``: the k rows as
GLiNER2 training lines; ``predict.jsonl``: ``{"row", "text"}`` per row to answer. Writes ``predictions.jsonl``
(``{"row", "p"}``: the probability of ``positive``) and ``done.json`` (device, versions, seconds). Prints ``PHASE name``
lines on stdout, which the host turns into the job's progress. The model is the published model's folder or its id.
"""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

DROP = ["adapter/*", "*.png", "*.ipynb", "training_tables.csv"]


def say(phase: str) -> None:
    print(f"PHASE {phase}", flush=True)


def end_with_parent() -> None:
    """Stop when the server that started this process is gone (killed without the chance to stop it): never train on alone."""
    import threading

    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(2.0)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def device() -> str:
    """cuda, else mps (after pointing GLiNER2's trainer at the Apple GPU in full precision), else cpu."""
    import torch

    if os.environ.get("DCLAB_FEWSHOT_DEVICE") == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if not torch.backends.mps.is_available():
        return "cpu"
    from gliner2.training import trainer as T

    def _setup_device(self):
        self.device = torch.device("mps")
        self.is_distributed = False
        self.config.fp16 = False
        self.config.bf16 = False
        self.model.to(self.device)
        self.model.float()

    for name in dir(T):
        if name.endswith("Trainer"):
            getattr(T, name)._setup_device = _setup_device
    return "mps"


def model_path(model: str) -> str:
    if Path(model).is_dir():
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, ignore_patterns=DROP)


def main(run_dir: str) -> None:
    d = Path(run_dir) / "runner"
    spec = json.loads((d / "input.json").read_text())
    started = time.monotonic()
    end_with_parent()
    say("loading")
    import gliner2
    import peft
    import torch
    from gliner2 import GLiNER2
    from gliner2.training import train_gliner2
    from peft import PeftModel

    dev = device()
    path = model_path(spec["model"])
    loaded = time.monotonic()
    say("learning")
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        train_gliner2(path, [str(d / "train.jsonl")], output_dir=f"{tmp}/lora", eval_strategy="no", num_workers=0, pin_memory=False,
                      report_to_wandb=False, **spec["settings"])
        learned = time.monotonic()
        say("predicting")
        model = PeftModel.from_pretrained(GLiNER2.from_pretrained(path), f"{tmp}/lora/final").merge_and_unload()
        if dev != "cpu":
            model = model.to(dev)
        rows = [json.loads(x) for x in (d / "predict.jsonl").read_text().splitlines() if x.strip()]
        task, labels, positive = spec["task"], spec["labels"], spec["positive"]
        with (d / "predictions.part").open("w") as fh:
            for i in range(0, len(rows), 64):
                chunk = rows[i:i + 64]
                out = model.batch_classify_text([r["text"] for r in chunk], {task: labels}, batch_size=16, include_confidence=True)
                for r, o in zip(chunk, out):
                    a = o[task]
                    p = a["confidence"] if a["label"] == positive else 1.0 - a["confidence"]
                    if p is None or not math.isfinite(p):
                        raise SystemExit(f"the model gave no number for row {r['row']}")
                    fh.write(json.dumps({"row": r["row"], "p": round(float(p), 6)}) + "\n")
                say(f"predicting {min(i + 64, len(rows))}/{len(rows)}")
    (d / "predictions.part").rename(d / "predictions.jsonl")
    done = time.monotonic()
    (d / "done.json").write_text(json.dumps({
        "device": dev, "model_path": path,
        "versions": {"gliner2": getattr(gliner2, "__version__", "?"), "peft": peft.__version__, "torch": torch.__version__},
        "seconds": {"load": round(loaded - started, 1), "learn": round(learned - loaded, 1), "predict": round(done - learned, 1)}}))
    say("done")


if __name__ == "__main__":
    main(sys.argv[1])
