"""Run paired binary-classification arms in an isolated workspace. No network transport."""
import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from gliner2 import GLiNER2
from gliner2.training import train_gliner2
from peft import PeftModel
from sklearn.metrics import average_precision_score, roc_auc_score

from dclab_rnd.models.gateway import Gateway
from dclab_rnd.models.usage import FileUsage

ROOT = Path.cwd()
DATA = ROOT / "data/downloads/gliner_attachment_pilot_v1"
LOCK = json.loads((ROOT / "training_records/training_bundle/round1/bases.lock.json").read_text())
BASE = LOCK["fastino/GLiNER2.5-Decide"]
REMOVE = {"telco": {"tenure"}, "hyperack": {"created_hour_utc", "created_weekday_utc"}}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def records(task, split, with_time, limit):
    data = [json.loads(line) for line in (DATA / f"{task}_{split}.jsonl").read_text().splitlines()]
    if limit and limit < len(data):
        ids = sorted(np.random.default_rng(420 if split == "fit" else 421).choice(len(data), limit, replace=False))
        data = [data[i] for i in ids]
    if not with_time:
        for row in data:
            fields = row["input"].split("; ")
            filtered = [v for v in fields if v.split(":", 1)[0] not in REMOVE[task]]
            assert len(fields) - len(filtered) == len(REMOVE[task])
            row["input"] = "; ".join(filtered)
    return data


class NativeTransport:
    def __init__(self, model, task, classes):
        self.model, self.task, self.classes = model, task, classes

    def complete(self, messages, tools, max_tokens, **kwargs):
        texts = json.loads(messages[-1]["content"])
        with torch.inference_mode():
            outputs = self.model.batch_classify_text(texts, {self.task: self.classes}, batch_size=8, include_confidence=True)
        results = [v[self.task] for v in outputs]
        return {"content": json.dumps(results), "tool_calls": [], "usage": {}}


def evaluate(model, data, tag, home):
    item = data[0]["output"]["classifications"][0]
    classes, task = item["labels"], item["task"]
    native = NativeTransport(model, task, classes)
    gateway = Gateway(usage=FileUsage(home / tag / "usage.jsonl"), transport=lambda tier, purpose: native)
    client = gateway.client("decision_answer", model=f"gliner-local-{tag}")
    assert client is not None
    client.request_cells = True
    scores, truth, labels = [], [], []
    start = time.monotonic()
    for pos in range(0, len(data), 16):
        batch = data[pos:pos+16]
        message = {"role": "user", "content": json.dumps([r["input"] for r in batch])}
        predictions = json.loads(client.complete([message], single_attempt=True)["content"])
        assert len(predictions) == len(batch)
        for row, prediction in zip(batch, predictions):
            label, conf = prediction["label"], prediction["confidence"]
            assert label in classes and 0 <= conf <= 1
            labels.append(label)
            truth.append(int(row["output"]["classifications"][0]["true_label"][0] == classes[1]))
            scores.append(conf if label == classes[1] else 1.0-conf)
    write(home / tag / "predictions.json", {"positive": classes[1], "truth": truth, "score": scores, "label": labels})
    return {"rows": len(data), "positive": sum(truth), "auc": roc_auc_score(truth, scores),
            "ap": average_precision_score(truth, scores), "seconds": time.monotonic()-start}



def fit_adapter(rows, output, recipe, device):
    if device == "cpu":
        return train_gliner2(BASE["path"], rows, output_dir=str(output), **recipe)

    from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

    class MetalTrainer(GLiNER2Trainer):
        def _setup_device(self):
            self.device = torch.device("mps")
            self.is_distributed = False
            self.config.fp16 = self.config.bf16 = False
            self.model.float().to(self.device)

    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal is unavailable in this process.")
    model = GLiNER2.from_pretrained(BASE["path"])
    config = TrainingConfig(output_dir=str(output), **recipe)
    return MetalTrainer(model=model, config=config).train(train_data=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_name")
    ap.add_argument("--fit-rows", type=int, default=0)
    ap.add_argument("--dev-rows", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--task", choices=sorted(REMOVE))
    ap.add_argument("--mode", choices=["without_time", "with_time"])
    args = ap.parse_args()
    assert Path(args.run_name).name == args.run_name
    home = ROOT / "agent_runs/live_tests" / args.run_name
    home.mkdir(parents=True, exist_ok=True)
    artifacts = DATA / args.run_name
    os.environ.update(DCLAB_LOG_PROMPTS="1", DCLAB_AGENT_HOME=str(home), HF_HUB_OFFLINE="1",
                      DCLAB_LLM_BASE_URL="http://127.0.0.1:11434/v1", DCLAB_INTERN_MODEL="gliner-native")
    torch.set_num_threads(4)
    recipe = dict(use_lora=True, lora_r=16, num_epochs=1, batch_size=8, encoder_lr=1e-5, task_lr=5e-4,
                  seed=42, num_workers=0, pin_memory=False, eval_strategy="no", report_to_wandb=False,
                  save_adapter_only=True, logging_steps=10)
    config = {"base_revision": BASE["revision"], "fit_limit": args.fit_rows, "dev_limit": args.dev_rows,
              "recipe": recipe, "capture_modality": "native binary classification scores, no generated rationale",
              "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob("*.jsonl"))}}
    config_path = home / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        write(config_path, config)
    for stage in ["base", "tuned"]:
        for task in ([args.task] if args.task else REMOVE):
            for mode in ([args.mode] if args.mode else ["without_time", "with_time"]):
                tag = f"{task}/{mode}/{stage}"
                report = home / tag / "metrics.json"
                if report.exists():
                    continue
                fit = records(task, "fit", mode == "with_time", args.fit_rows)
                dev = records(task, "dev", mode == "with_time", args.dev_rows)
                elapsed = 0
                if stage == "tuned":
                    target = artifacts / task / mode
                    adapter = target / "final"
                    if not (adapter / "adapter_model.safetensors").is_file():
                        start = time.monotonic()
                        fit_adapter(fit, target, recipe, args.device)
                        write(target / "training_time.json", {"seconds": time.monotonic()-start, "device": args.device})
                    timing = target / "training_time.json"
                    saved = json.loads(timing.read_text()) if timing.exists() else {"seconds": None, "device": "cpu"}
                    assert saved.get("device", "cpu") == args.device
                    elapsed = saved["seconds"]
                    model = GLiNER2.from_pretrained(BASE["path"])
                    tuned = PeftModel.from_pretrained(model, str(adapter))
                    model = tuned.merge_and_unload()
                else:
                    model = GLiNER2.from_pretrained(BASE["path"])
                result = evaluate(model, dev, tag, home)
                result.update(fit_rows=len(fit) if stage == "tuned" else 0, train_seconds=elapsed)
                result["training_device"] = args.device if stage == "tuned" else None
                write(report, result)
                print(tag, result, flush=True)
                del model
                gc.collect()


if __name__ == "__main__":
    main()
