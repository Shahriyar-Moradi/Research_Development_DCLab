"""The training bundle the M1 Max trains from (Training Round 1, T6/T7, 2026-12-01): ``make training-bundle``.

One folder, self-contained, written on this Mac (default ``training_records/training_bundle/round1``; never on the ADATA
drive, the owner 2026-12-02); copy it to the M1 Max over the network or any disk, and its ``runs/`` back before ``collect``:

- ``data/<model>/``, ``data/<model>__no_providers/`` and, for a model whose data holds an open-weights model's rows
  (Qwen), ``data/<model>__no_open_weights/``: each language model's export (``export.py``: train.jsonl,
  valid.jsonl, their meta files and MANIFEST.json); ``data/decision_llm/``: the lake's decision export
  (``python -m dclab_rnd.lake export --target decisions``); ``data/routing_gliner/``: Home's routing decisions in GLiNER2's
  format (``python -m dclab_rnd.lake answers-export``);
- ``exams/<type>.questions.jsonl``: the frozen exams' questions only (``sit.write_questions``): the expected answers stay
  on this Mac;
- ``recipes/<name>.json`` (``recipes.py``) and ``gate/training_gate_v1.json`` (the pinned thresholds and their hash);
- ``repo.bundle``: the repository at the bundled commit (``git bundle``), so the M1 Max needs no push to GitHub;
- ``requirements-train.txt``, ``scripts/`` (setup, train, serve, evaluate) and ``RUNBOOK.md``;
- ``MANIFEST.json``: every file's size and SHA-256. ``verify`` reads every file back and compares.

Every training run on the M1 Max writes ``runs/<recipe>[__no_providers|__no_open_weights]/<stamp>/`` there: ``run.json`` (the recipe and
its hash, the base and its revision, the data's manifest hash, the settings, the hardware, the wall time, the loss curve),
``train.log``, the adapter (never overwritten), and its evaluation (exam answers; the exam exchanges whole, with their
thinking, in the run's ``exam_vault/``). ``collect`` copies ``runs/`` back to ``evidence/campaigns/training_v1/runs/``
(the records) and ``agent_runs/live_tests/training_round1/`` (the exchanges), without the adapters' weights.

    python -m dclab_rnd.training bundle [--out DIR] [--limit N]
    python -m dclab_rnd.training bundle-verify --out DIR
    python -m dclab_rnd.training collect --out DIR
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import check, gate, recipes
from .export import export, sha256

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "training_records" / "training_bundle" / recipes.ROUND
LLM_TYPES = ("m4_workflow_llm", "m5_solver_llm")
DECISIONS_EXPORT = REPO / "lake" / "export" / "decisions"
GLINER_EXPORT = REPO / "training_records" / "datasets" / "gliner2" / "v1" / "routing"
EVIDENCE = REPO / "evidence" / "campaigns" / "training_v1"
LIVE = REPO / "agent_runs" / "live_tests" / "training_round1"
# what ran in the dry run of 2026-12-01 on this Mac (mlx-lm 0.32.2 loads qwen3_5); the M1 Max installs the same
REQUIREMENTS = """# Training Round 1 on the M1 Max (Apple silicon, Python 3.12). Versions that ran in the dry run of 2026-12-01.
mlx==0.32.5
mlx-lm==0.32.2
transformers==5.24.1
huggingface-hub==2.5.0
pyyaml>=6.0
gliner2==2.1.0
torch==2.14.1
"""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


SETUP = r"""#!/usr/bin/env bash
# Training Round 1: set up the M1 Max once (RUNBOOK.md, phase 3). Safe to run again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RAM=$(sysctl -n hw.memsize)
[ "$RAM" -ge 48000000000 ] || { echo "this machine has $((RAM / 1000000000)) GB: round 1 needs at least 48 GB (an M1 Max with 64 GB)"; exit 1; }
FREE_KB=$(df -k "$HERE" | awk 'NR==2 {print $4}')
[ "$FREE_KB" -ge 62914560 ] || { echo "under 60 GB free beside the bundle: the bases and adapters need about 60 GB"; exit 1; }
[ -d "$HERE/repo/.git" ] || git clone -q "$HERE/repo.bundle" "$HERE/repo"
command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[ -x "$HERE/.venv-train/bin/python" ] || uv venv -q --python 3.12 "$HERE/.venv-train"
uv pip install -q --python "$HERE/.venv-train/bin/python" -r "$HERE/requirements-train.txt" -r "$HERE/repo/requirements/base.txt"
export HF_HOME="$HERE/hf"
"$HERE/.venv-train/bin/python" "$HERE/scripts/bases.py" "$HERE"
echo "ready: $(cat "$HERE/bases.lock.json" | head -c 400)"
"""

BASES = r'''"""Download each base at the revision first resolved, check its licence, and keep the revision (bases.lock.json)."""
import json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

here = Path(sys.argv[1])
lock_path = here / "bases.lock.json"
lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
wanted = {}
for p in sorted((here / "recipes").glob("*.json")):
    base = json.loads(p.read_text()).get("base")
    if base:
        wanted[base["repo"]] = base
        if base.get("fallback"):  # a fallback a run may use is locked and licence-checked the same way
            wanted[base["fallback"]] = {**base, "repo": base["fallback"]}
api = HfApi()
for repo, base in wanted.items():
    info = api.model_info(repo)
    revision = lock.get(repo, {}).get("revision") or info.sha
    if repo in lock and info.sha != lock[repo]["revision"]:
        print(f"{repo}: the hub's head moved ({info.sha[:8]}); keeping the locked {lock[repo]['revision'][:8]}")
    path = snapshot_download(repo, revision=revision)
    licence = (getattr(info, "card_data", None) or {}).get("license") if hasattr(info, "card_data") else None
    lic_file = next((f for f in Path(path).glob("LICENSE*")), None)
    text = lic_file.read_text(errors="ignore")[:2000] if lic_file else ""
    ok = (str(licence or "").lower() == base["licence"].lower()) or ("Apache License" in text and base["licence"] == "Apache-2.0")
    if not ok:
        sys.exit(f"{repo}: its licence ({licence}) is not the recipe's ({base['licence']}): stopped")
    lock[repo] = {"revision": revision, "path": path, "licence": licence or base["licence"], "license_file": bool(lic_file)}
lock_path.write_text(json.dumps(lock, indent=1) + "\n")
'''

TRAIN_MLX = r"""#!/usr/bin/env bash
# Training Round 1: one MLX LoRA run.  scripts/train_mlx.sh RECIPE [--no-providers | --no-open-weights] [--smoke] [--base REPO] [--set KEY=VALUE ...]
# Writes runs/<recipe>[__no_providers|__no_open_weights]/<stamp>/ (run.json, train.log, adapter/); never overwrites an earlier run.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HERE/.venv-train/bin/python}"
exec "$PY" "$HERE/scripts/run_mlx.py" "$HERE" "$@"
"""

RUN_MLX = r'''"""Run one recipe with mlx_lm.lora and keep its record (called by train_mlx.sh)."""
import json, math, os, platform, re, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

here, recipe_name, *flags = Path(sys.argv[1]), sys.argv[2], *sys.argv[3:]
recipe = json.loads((here / "recipes" / f"{recipe_name}.json").read_text())
no_providers, no_open, smoke = "--no-providers" in flags, "--no-open-weights" in flags, "--smoke" in flags
if no_providers and no_open:
    sys.exit("one ablation a run: --no-providers or --no-open-weights")
suffix = "__no_providers" if no_providers else "__no_open_weights" if no_open else ""
base_repo = flags[flags.index("--base") + 1] if "--base" in flags else recipe["base"]["repo"]
lock = json.loads((here / "bases.lock.json").read_text()) if (here / "bases.lock.json").exists() else {}
if not smoke and base_repo not in lock:
    sys.exit(f"{base_repo} is not in bases.lock.json: run scripts/setup_m1max.sh (a real run needs a locked revision and a read licence)")
data_name = {"decision_llm": "decision_llm", "workflow_llm": "m4_workflow_llm", "solver_llm": "m5_solver_llm"}[recipe_name]
data = here / "data" / (data_name + (suffix if data_name != "decision_llm" else ""))
if not data.is_dir():
    sys.exit(f"{data.relative_to(here)} is not in this bundle (no open-weights rows in this model's data?)")
s = dict(recipe["settings"])
# --set KEY=VALUE (repeatable) changes one recipe setting for this run only, kept in run.json as "overrides" (2026-12-02:
# a learning rate of 1e-4 made the loss rise; 1e-5 made it fall)
overrides = {}
for i, f in enumerate(flags):
    if f == "--set":
        key, _, value = flags[i + 1].partition("=")
        if key not in s:
            sys.exit(f"--set {key}: not a setting of {recipe_name} ({', '.join(sorted(s))})")
        try:
            overrides[key] = json.loads(value)  # 1e-5, 600, true
        except ValueError:
            overrides[key] = value
s.update(overrides)
rows = sum(1 for _ in open(data / "train.jsonl", encoding="utf-8"))
# mlx-lm counts iters in micro-batches (an optimizer step every grad_accumulation of them): one epoch is rows / batch_size iters
iters = int(s.get("iters") or math.ceil(rows * float(s.get("epochs", 1)) / int(s["batch_size"])))
if smoke:
    iters, s["max_seq_length"] = 20, min(int(s["max_seq_length"]), 2048)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = here / "runs" / (recipe_name + suffix) / stamp
out.mkdir(parents=True, exist_ok=False)
config = {"model": lock.get(base_repo, {}).get("path", base_repo), "train": True, "data": str(data), "adapter_path": str(out / "adapter"),
          "fine_tune_type": "lora", "num_layers": int(s["lora_layers"]), "batch_size": int(s["batch_size"]), "iters": iters,
          "learning_rate": float(s["learning_rate"]), "max_seq_length": int(s["max_seq_length"]), "mask_prompt": bool(s.get("mask_prompt", True)),
          "grad_checkpoint": True, "seed": int(s.get("seed", 0)), "steps_per_report": 10, "steps_per_eval": max(50, iters // 20),
          "val_batches": 25, "save_every": max(100, iters // 10), "grad_accumulation_steps": int(s.get("grad_accumulation", 1)),
          "lora_parameters": {"rank": int(s["lora_rank"]), "scale": 20.0, "dropout": 0.0}}
# every example must fit max_seq_length in the base's own tokens: mlx-lm cuts a longer one, and with mask_prompt a cut
# before the answer leaves nothing to learn (loss 0/0 = nan, which then spoils the weights; seen in the 2026-12-01 dry run)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(config["model"])
fitted = out / "data"
fitted.mkdir()
fit = {}
for name in ("train", "valid"):
    kept = too_long = unreadable = 0
    with open(data / f"{name}.jsonl", encoding="utf-8") as src, open(fitted / f"{name}.jsonl", "w", encoding="utf-8") as dst:
        for line in src:
            ex = json.loads(line)
            try:
                text = tok.apply_chat_template(ex["messages"], tools=ex.get("tools") or None, tokenize=False)
                n = len(tok(text, add_special_tokens=False)["input_ids"])
            except Exception:
                unreadable += 1
                continue
            if n > config["max_seq_length"]:
                too_long += 1
                continue
            dst.write(line)
            kept += 1
    fit[name] = {"kept": kept, "too_long": too_long, "unreadable": unreadable}
if not fit["train"]["kept"] or not fit["valid"]["kept"]:
    sys.exit(f"nothing fits {config['max_seq_length']} tokens: {fit}")
config["data"] = str(fitted)
if not s.get("iters") and not smoke:
    config["iters"] = iters = int(math.ceil(fit["train"]["kept"] * float(s.get("epochs", 1)) / int(s["batch_size"])))
import yaml
(out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
manifest = json.loads((data / "MANIFEST.json").read_text())
record = {"round": "round1", "recipe": recipe_name, "recipe_hash": recipe["hash"], "base": base_repo,
          "base_revision": lock.get(base_repo, {}).get("revision"), "fallback_used": base_repo != recipe["base"]["repo"],
          "providers": not no_providers, "open_weights": not no_open, "smoke": smoke, "data": str(data.relative_to(here)),
          "data_manifest_sha256": __import__("hashlib").sha256((data / "MANIFEST.json").read_bytes()).hexdigest(),
          "train_rows": rows, "config": config, "machine": {"platform": platform.platform(), "memory_bytes": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0),
          "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()},
          "started": stamp, "manifest_examples": manifest.get("examples"), "fitted_to_context": fit, "overrides": overrides}
(out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
t0 = time.monotonic()
with open(out / "train.log", "w", encoding="utf-8") as log:
    code = subprocess.call([sys.executable, "-m", "mlx_lm", "lora", "-c", str(out / "config.yaml")], stdout=log, stderr=subprocess.STDOUT)
import resource
text = re.sub(r"\x1b\[[0-9;]*m", "", (out / "train.log").read_text(encoding="utf-8", errors="ignore"))
record["wall_seconds"] = round(time.monotonic() - t0, 1)
record["exit_code"] = code
# mlx-lm 0.32 prints a table ("  10    1.393 ▼ ..." and "  20    val 3.032 ..."); older versions "Iter 10: Train loss 1.393"
NUM = r"([0-9.]+|nan|inf)"
record["train_loss"] = [[int(i), float(v)] for i, v in re.findall(r"(?m)^\s*(\d+)\s+" + NUM + r"\s+[▲▼=]", text)] or \
    [[int(i), float(v)] for i, v in re.findall(r"Iter (\d+): Train loss " + NUM, text)]
record["val_loss"] = [[int(i), float(v)] for i, v in re.findall(r"(?m)^\s*(\d+)\s+val\s+" + NUM, text)] or \
    [[int(i), float(v)] for i, v in re.findall(r"Iter (\d+): Val loss " + NUM, text)]
if any(v != v or v in (float("inf"),) for _, v in record["train_loss"] + record["val_loss"]):
    record["failed"] = "a loss was nan or inf: the adapter is not used"
    code = code or 3
record["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9, 2)  # bytes on macOS
(out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({k: record[k] for k in ("recipe", "providers", "open_weights", "exit_code", "wall_seconds", "peak_memory_gb")}), str(out))
sys.exit(code)
'''

SERVE = r"""#!/usr/bin/env bash
# Training Round 1: serve a trained adapter on this machine for its evaluation.  scripts/serve_tuned.sh RUN_DIR [PORT]
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$1"; PORT="${2:-8080}"
BASE=$("${PY:-$HERE/.venv-train/bin/python}" -c "import json,sys; r=json.load(open('$RUN/run.json')); print(r['config']['model'])")
exec "${PY:-$HERE/.venv-train/bin/python}" -m mlx_lm server --model "$BASE" --adapter-path "$RUN/adapter" --host 127.0.0.1 --port "$PORT"
"""

EVAL_LLM = r"""#!/usr/bin/env bash
# Training Round 1: the frozen exam's questions answered by a served version.  scripts/eval_llm.sh TYPE RUN_DIR [PORT] [--limit N]
# The exchanges are kept whole with their thinking in RUN_DIR/live/exam_vault (outside every folder the store reads: sealed).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TYPE="$1"; RUN="$(cd "$2" && pwd)"; shift 2
PORT=8080
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then PORT="$1"; shift; fi
export DCLAB_TIER_TUNED_BASE_URL="http://127.0.0.1:$PORT/v1" DCLAB_TIER_TUNED_MODEL="default_model" DCLAB_TIER_TUNED_API_KEY="local"
export DCLAB_AGENT_HOME="$RUN/live" DCLAB_DATABASE_URL="" DCLAB_LOG_PROMPTS=1
cd "$HERE/repo"
exec "${PY:-$HERE/.venv-train/bin/python}" -m dclab_rnd.training exam-answer --questions "$HERE/exams/$TYPE.questions.jsonl" \
  --out "$RUN/exam_answers.jsonl" --version "$(basename "$(dirname "$RUN")")@$(basename "$RUN")" --home "$RUN/live" "$@"
"""

GLINER = r'''"""Training Round 1: GLiNER2.5-Decide fine-tuned with LoRA on Home's routing decisions (recipes/routing_gliner.json).
    .venv-train/bin/python scripts/train_routing_gliner.py BUNDLE [--smoke] [--no-providers]"""
import json, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

here, flags = Path(sys.argv[1]), sys.argv[2:]
recipe = json.loads((here / "recipes" / "routing_gliner.json").read_text())
smoke = "--smoke" in flags
data = here / "data" / "routing_gliner"
providers = "--no-providers" not in flags
held = ("silver", "written")  # Claude's readings and the written requests (Claude Code sessions): out of the ablation
keep = lambda p: providers or not any(part in held for part in p.relative_to(data).parts)  # noqa: E731
train = sorted(str(p) for p in data.rglob("train.jsonl") if keep(p))
dev = sorted(str(p) for p in data.rglob("dev.jsonl") if keep(p))
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = here / "runs" / ("routing_gliner" + ("" if providers else "__no_providers")) / stamp
out.mkdir(parents=True, exist_ok=False)
s = dict(recipe["settings"])
if smoke:
    s.update(num_epochs=1, max_train_samples=100, max_eval_samples=50, batch_size=2)  # an 8 GB machine was killed at batch 8 (2026-12-01)
lock = json.loads((here / "bases.lock.json").read_text()) if (here / "bases.lock.json").exists() else {}
base = lock.get(recipe["base"]["repo"], {}).get("path", recipe["base"]["repo"])
record = {"round": "round1", "recipe": "routing_gliner", "recipe_hash": recipe["hash"], "base": recipe["base"]["repo"],
          "base_revision": lock.get(recipe["base"]["repo"], {}).get("revision"), "smoke": smoke, "providers": providers, "train_files": train, "dev_files": dev,
          "settings": s, "machine": platform.platform(), "started": stamp}
from gliner2.training import train_gliner2
t0 = time.monotonic()
result = train_gliner2(base, train, output_dir=str(out / "model"), eval_data=dev or None, num_workers=0, pin_memory=False,
                       eval_strategy="epoch", report_to_wandb=False, **s)
record.update(wall_seconds=round(time.monotonic() - t0, 1), result=json.loads(json.dumps(result, default=str)))
(out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({"wall_seconds": record["wall_seconds"]}), out)
'''

TRAIN_GLINER = r"""#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
exec "${PY:-$HERE/.venv-train/bin/python}" "$HERE/scripts/train_routing_gliner.py" "$HERE" "$@"
"""

RUNBOOK = """# Training Round 1: the runbook

Made {made} from commit `{commit}`. Every file below is listed with its SHA-256 in `MANIFEST.json`; check it first with
`python -m dclab_rnd.training bundle-verify --out <this folder>` on the Mac that made it.

The plan in plain words: the small classifiers train on the 8 GB Mac; the language models and GLiNER train here, on the
M1 Max. Every model is trained twice, with and without the commercial models' rows (Claude's), so you can see what those
rows add. Nothing is promoted by training: a model that passes `training_gate_v1` may only **shadow** beside what serves
today, and serving stays your audited switch.

## Phase 0: bring the data back (the 8 GB Mac, the ADATA drive plugged in; it is only read)
    python -m dclab_rnd.training intake plan          # reads only: what each tar on the drive would add
    python -m dclab_rnd.training intake run --yes     # stages the missing workspaces on this Mac, runs the store, the lake, the datasets
Done when every step says ok. Stops by itself under 2 GB free on the Mac.

## Phase 1: the check (the 8 GB Mac, about 1 minute)
    make training-check
Done when it prints PASSED. A blocked set is the same raw row in train and sealed: a bug to fix before any export.

## Phase 2: the classifiers (the 8 GB Mac, 0.5 to 3 hours per type)
    python -m dclab_rnd.training export --type m3_ml_decisions --out <dir>
    python -m dclab_rnd.training train-classifiers --export <dir> --out <dir>/models
(and the same for m3_ml_decisions, m2_workflow_decisions, m6_stepwise_decisions; again with `--no-providers`). The m1
students sit the fresh sealed sets (each candidate its own seed block, generated 2026-12-01): train m1 with
`--out research/llm-fine-tuning/experiments/decisions/models_round1` (and `models_round1_np` for `--no-providers`), then
`python -m dclab_rnd.decision_gate_run --set round1 --yes` and `--set round1_np --yes`, each once.

## Phase 3: the M1 Max (this folder)
1. Once: `bash scripts/setup_m1max.sh` (checks 48 GB of memory and 60 GB free, clones the repository from `repo.bundle`,
   installs `requirements-train.txt`, downloads the bases at a locked revision and checks their licences).
2. A smoke run of each (minutes): `bash scripts/train_mlx.sh decision_llm --smoke`, then `workflow_llm --smoke`,
   `solver_llm --smoke`, and `bash scripts/train_routing_gliner.sh --smoke`.
3. The real runs, in this order (each also with `--no-providers`, except decision_llm, whose rows code made; and
   `workflow_llm` a third time with `--no-open-weights`, when `data/m4_workflow_llm__no_open_weights/` exists: about
   9,800 of its rows were written by Qwen, a weaker teacher, so round 1 measures whether they help or hurt):
   - `bash scripts/train_routing_gliner.sh` (2 to 6 hours: gliner2 2.1.0 trains on the CPU, it has no Apple GPU path)
   - `bash scripts/train_mlx.sh decision_llm` (4 to 8 hours)
   - `bash scripts/train_mlx.sh workflow_llm` (8 to 14 hours)
   - `bash scripts/train_mlx.sh solver_llm` (2 to 4 hours)
   If mlx-lm cannot load the base (qwen3_5 is multimodal), add `--base Qwen/Qwen3-4B-Instruct-2507`: the run records it.

## Phase 4: evaluation
- **The base sits the exam first**: serve the base alone (`python -m mlx_lm server --model <base path>`), then
  `bash scripts/eval_llm.sh m4_workflow_llm runs/base/<any name>`.
- **Each version**: `bash scripts/serve_tuned.sh runs/workflow_llm/<stamp>` in one terminal, then
  `bash scripts/eval_llm.sh m4_workflow_llm runs/workflow_llm/<stamp>` (and m5 for the solver).
- Bring the runs back to the 8 GB Mac: `python -m dclab_rnd.training collect --out <this folder>`.
- Score there (the expected answers never left it): `python -m dclab_rnd.training exam-score --type m4_workflow_llm
  --answers <run>/exam_answers.jsonl --version <name>`; then `make harness-eval` and `make journeys SPLIT=dev` with the
  tuned tier pointed at the M1 Max (`DCLAB_TIER_TUNED_BASE_URL=http://<m1max>:8080/v1`, `--cap-eur 0` for a free LAN).
- The decision LLM's sealed verdict, once, on its own block: `python -m dclab_rnd.decision_gate_run --set round1_llm
  --answerer tuned --yes` (it asks one dev decision first; a broken endpoint spends nothing).
- The verdict: `training_gate_v1` (`gate/training_gate_v1.json`), section by section.

## Phase 5: serving
`python -m dclab_rnd.models.tuned shadow PURPOSE`, then `plan`, and `promote` only where it measured better; `retire`
takes it back in one change. Register every version: `python -m dclab_rnd.store.versions register ...`.

## What to send back
Copy this folder's `runs/` back into the bundle on the 8 GB Mac (`training_records/training_bundle/round1/runs/`, over
the network or any disk) and run `python -m dclab_rnd.training collect --out <that folder>`: every `runs/*/*/run.json`,
`train.log`, `exam_answers.jsonl` and the exam's whole exchanges come home; the adapters stay on the M1 Max.

## Limits said plainly
- m5 has about 1,400 trainable rows: round 1's solver is a learning test, not a product.
- About 70% of m4's rows were written by Claude or Qwen: the model learns their style as much as DCLab's.
- m7_judges and m8_retrieval are not trained in round 1 (`recipes/NOT_TRAINED.json`).
"""


SCRIPTS = (("setup_m1max.sh", SETUP), ("bases.py", BASES), ("train_mlx.sh", TRAIN_MLX), ("run_mlx.py", RUN_MLX),
           ("serve_tuned.sh", SERVE), ("eval_llm.sh", EVAL_LLM), ("train_routing_gliner.py", GLINER),
           ("train_routing_gliner.sh", TRAIN_GLINER))


def build(out: Path = DEFAULT_OUT, *, limit: Optional[int] = None, layout: Any = None, records: Path = check.RECORDS,
          decisions: Path = DECISIONS_EXPORT, gliner: Path = GLINER_EXPORT, with_repo: bool = True) -> dict[str, Any]:
    from . import sit

    ok, why = check.passed(records)
    if not ok:
        raise RuntimeError(f"the training check: {why}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty: a bundle is written once (name another --out)")
    out.mkdir(parents=True, exist_ok=True)
    made: dict[str, Any] = {"round": recipes.ROUND, "made": _now(), "limit": limit, "parts": {}}
    for mt in LLM_TYPES:
        with_all = export(mt, out / "data" / mt, layout, providers=True, records=records, limit=limit)
        made["parts"][mt] = {"with": with_all.get("examples"),
                             "without": export(mt, out / "data" / f"{mt}__no_providers", layout, providers=False, records=records, limit=limit).get("examples")}
        if any(k.endswith("/open_weights_model") for k in with_all.get("by_source") or {}):
            made["parts"][mt]["without_open_weights"] = export(mt, out / "data" / f"{mt}__no_open_weights", layout, providers=True,
                                                               records=records, limit=limit, open_weights=False).get("examples")
        made["parts"][f"exam:{mt}"] = sit.write_questions(mt, out / "exams" / f"{mt}.questions.jsonl", layout)
    if decisions.is_dir():
        (out / "data" / "decision_llm").mkdir(parents=True, exist_ok=True)
        for name in ("train.jsonl", "valid.jsonl", "MANIFEST.json"):
            src = decisions / name
            if src.is_file():
                if limit and name.endswith(".jsonl"):
                    with src.open(encoding="utf-8") as fh, (out / "data" / "decision_llm" / name).open("w", encoding="utf-8") as dst:
                        for i, line in enumerate(fh):
                            if i >= limit:
                                break
                            dst.write(line)
                else:
                    shutil.copy2(src, out / "data" / "decision_llm" / name)
        made["parts"]["decision_llm"] = "copied from lake/export/decisions"
    else:
        made["parts"]["decision_llm"] = "missing: run python -m dclab_rnd.lake export --target decisions first"
    if gliner.is_dir():
        shutil.copytree(gliner, out / "data" / "routing_gliner", ignore=shutil.ignore_patterns("sealed.jsonl"))
        made["parts"]["routing_gliner"] = "copied from training_records/datasets/gliner2/v1/routing (sealed files left out)"
    else:
        made["parts"]["routing_gliner"] = "missing: run python -m dclab_rnd.lake answers-export first"
    (out / "recipes").mkdir()
    for doc in recipes.all_docs()["recipes"]:
        (out / "recipes" / f"{doc['name']}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")
    (out / "recipes" / "NOT_TRAINED.json").write_text(json.dumps(recipes.NOT_TRAINED, indent=1) + "\n", encoding="utf-8")
    (out / "gate").mkdir()
    (out / "gate" / "training_gate_v1.json").write_text(json.dumps({"version": gate.VERSION, "thresholds": gate.THRESHOLDS,
                                                                     "sha256": gate.fingerprint()}, indent=1) + "\n", encoding="utf-8")
    scripts = out / "scripts"
    scripts.mkdir()
    for name, text in SCRIPTS:
        (scripts / name).write_text(text, encoding="utf-8")
        (scripts / name).chmod(0o755)
    (out / "requirements-train.txt").write_text(REQUIREMENTS, encoding="utf-8")
    commit = _git("rev-parse", "HEAD")
    if with_repo:
        _git("bundle", "create", str(out / "repo.bundle"), "HEAD")
    made["commit"], made["dirty"] = commit, bool(_git("status", "--porcelain", "--untracked-files=no"))
    (out / "RUNBOOK.md").write_text(RUNBOOK.format(made=made["made"], commit=commit[:12]), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "MANIFEST.json")  # every file but this manifest (an export's own manifest is checked too)
    made["files"] = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    made["bytes"] = sum(f["bytes"] for f in made["files"].values())
    (out / "MANIFEST.json").write_text(json.dumps(made, indent=1, default=str) + "\n", encoding="utf-8")
    return made


def refresh_scripts(out: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Rewrite an existing bundle's scripts from this code and update their lines in its MANIFEST (data, repo and bases kept)."""
    doc = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = []
    for name, text in SCRIPTS:
        path = out / "scripts" / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            path.chmod(0o755)
            changed.append(name)
        doc["files"][f"scripts/{name}"] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    doc["bytes"] = sum(f["bytes"] for f in doc["files"].values())
    doc.setdefault("scripts_refreshed", []).append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "changed": changed})
    (out / "MANIFEST.json").write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")
    return {"changed": changed, **verify(out)}


def verify(out: Path) -> dict[str, Any]:
    """Every file of the bundle read back and compared with its manifest (and nothing in it that the manifest lacks)."""
    doc = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    missing = [k for k in doc["files"] if not (out / k).is_file()]
    differ = [k for k, v in doc["files"].items() if (out / k).is_file() and sha256(out / k) != v["sha256"]]
    extra = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p != out / "MANIFEST.json"
                   and p.relative_to(out).as_posix() not in doc["files"] and not p.relative_to(out).as_posix().startswith(("runs/", "repo/", "hf/", ".venv-train/"))
                   and p.name != "bases.lock.json")
    return {"ok": not (missing or differ or extra), "files": len(doc["files"]), "missing": missing, "differ": differ, "extra": extra}


def collect(out: Path, evidence: Path = EVIDENCE, live: Path = LIVE) -> dict[str, Any]:
    """The M1 Max's runs back on this Mac: records to evidence, exchanges to live_tests; adapters' weights left behind."""
    runs = out / "runs"
    copied = {"records": 0, "exchanges": 0}
    for run in sorted(p for p in runs.glob("*/*") if p.is_dir()) if runs.is_dir() else []:
        rel = run.relative_to(runs)
        for f in run.rglob("*"):
            if not f.is_file() or "adapter" in f.relative_to(run).parts or f.suffix in (".safetensors", ".npz", ".bin", ".pt"):
                continue
            sealed_words = "live" in f.relative_to(run).parts or f.name.startswith("exam_answers")  # answers to frozen-exam items: never committed
            target_root = live if sealed_words else evidence / "runs"
            dest = target_root / rel / f.relative_to(run)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or sha256(dest) != sha256(f):
                shutil.copy2(f, dest)
                copied["exchanges" if target_root == live else "records"] += 1
    return copied


__all__ = ["build", "verify", "collect", "DEFAULT_OUT", "REQUIREMENTS"]
