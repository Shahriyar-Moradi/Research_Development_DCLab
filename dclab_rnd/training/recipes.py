"""One recipe per model of Training Round 1 (2026-12-01): its data, base, settings, machine, evaluation and gate section.

A recipe is data, fixed before any run: the bundle (``bundle.py``) writes each one as ``recipes/<name>.json`` beside its
scripts, and a run record (``runs.py``) names the recipe and its hash. Changing a recipe after a run is a new recipe
(``round1b``), never an edit.

Machines: ``this_mac`` (Apple M1, 8 GB: the classifiers, every check and the evaluation through the gateway) and
``m1_max`` (Apple M1 Max, 64 GB, the owner's: MLX LoRA for the language models; GLiNER2 on its CPU, since gliner2 2.1.0
has no Apple GPU path). The bases are
open weights under Apache-2.0 (their model cards, read 2026-12-01; ``setup_m1max.sh`` reads each LICENSE file again and
records the exact revision it downloaded in ``bases.lock.json``: a later setup that resolves another revision stops).

    python -m dclab_rnd.training recipes        # every recipe, as JSON
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

ROUND = "round1"


@dataclass(frozen=True)
class Base:
    repo: str
    licence: str
    fallback: Optional[str] = None  # used only when the first cannot be loaded by the trainer (recorded in the run)
    why: str = ""


@dataclass(frozen=True)
class Recipe:
    name: str
    model_types: tuple[str, ...]
    what: str
    phase: int
    machine: str  # this_mac | m1_max
    export: list[str]  # the command that writes the training files (run on this Mac, before the bundle)
    train: list[str]  # the command (or bundle script) that trains
    evaluate: list[dict[str, Any]]
    expected: dict[str, Any]
    gate: str  # the section of training_gate_v1 that judges it
    base: Optional[Base] = None
    settings: dict[str, Any] = field(default_factory=dict)
    ablation: str = ("trained with every allowed row, without the commercial models' rows (--no-providers) and, when the "
                     "data has them, without the open-weights models' rows (--no-open-weights)")
    limits: tuple[str, ...] = ()

    def doc(self) -> dict[str, Any]:
        d = asdict(self)
        d["hash"] = hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "hash"}, sort_keys=True, default=str).encode()).hexdigest()
        return d


PY = "python -m dclab_rnd.training"
QWEN_4B = Base("Qwen/Qwen3.5-4B", "Apache-2.0", fallback="Qwen/Qwen3-4B-Instruct-2507",
               why="small enough to train in hours on 64 GB with room for 8K-token examples; the fallback is text-only, used if "
                   "mlx-lm cannot load qwen3_5 (a multimodal architecture)")
GLINER = Base("fastino/GLiNER2.5-Decide", "Apache-2.0", fallback="fastino/gliner2-base-v1",
              why="the open model already answering every decision in shadow (26.9): fine-tuning it on DCLab's labels is the owner's "
                  "routing plan (2026-10-29)")

RECIPES: tuple[Recipe, ...] = (
    Recipe(
        name="classifiers", model_types=("m1_students", "m3_ml_decisions", "m2_workflow_decisions", "m6_stepwise_decisions"),
        what="one small classifier per decision point (and per episode set: the next step), on the state's bands",
        phase=2, machine="this_mac",
        export=[*PY.split(), "export", "--type", "{type}", "--out", "{bundle}/data/{type}"],
        train=[*PY.split(), "train-classifiers", "--export", "{bundle}/data/{type}", "--out", "{bundle}/runs/{type}"],
        evaluate=[{"step": "dev beside the rule", "how": "the card's dev and rule_dev (table-grouped)"},
                  {"step": "the frozen exam", "how": "python -m dclab_rnd.store.exams sit (the type's exam_v1), no-forgetting against the version before"},
                  {"step": "the sealed gate, once", "how": "python -m dclab_rnd.decision_gate_run --set round1 --yes (points the fresh set has)"}],
        expected={"hours": "0.5 to 3 per type (m1 and m3 are the largest)", "memory_gb": 4, "disk_gb": 1},
        gate="classifier", settings={"families": ["logistic", "boosting"], "folds": 5, "label": "confirmed, else the rule's answer"},
        limits=("invented tables: a dev score says the planted kinds are read, not that real tables are",
                "rows are equal in weight (decision_models.train takes no weights)")),
    Recipe(
        name="routing_gliner", model_types=("m7_routing",),
        what="GLiNER2.5-Decide fine-tuned with LoRA on Home's routing decisions (the person's words, the track it went to)",
        phase=3, machine="m1_max", base=GLINER,
        export=["python", "-m", "dclab_rnd.lake", "answers-export"],
        train=["bash", "{bundle}/scripts/train_routing_gliner.sh"],
        evaluate=[{"step": "dev beside today's router", "how": "accuracy and macro recall per routing point on the export's dev files"},
                  {"step": "the frozen exam", "how": "m7_routing has no frozen exam yet: its sealed partition is read once by the gate"},
                  {"step": "the route test", "how": "make journeys SPLIT=dev with the tuned router in shadow"}],
        expected={"hours": "2 to 6 (gliner2 2.1.0 trains on the CPU: it has no Apple GPU path)", "memory_gb": 16, "disk_gb": 2},
        gate="routing",
        settings={"use_lora": True, "lora_r": 16, "num_epochs": 3, "batch_size": 8, "encoder_lr": 1e-5, "task_lr": 5e-4, "seed": 42},
        limits=("most routing labels are silver (a model's) or written requests: a high dev score can be agreement with Claude",)),
    Recipe(
        name="decision_llm", model_types=("m1_students", "m3_ml_decisions"),
        what="one small language model for every decision (26.4), asked exactly as the decision_answer purpose asks",
        phase=3, machine="m1_max", base=QWEN_4B,
        export=["python", "-m", "dclab_rnd.lake", "export", "--target", "decisions"],
        train=["bash", "{bundle}/scripts/train_mlx.sh", "decision_llm"],
        evaluate=[{"step": "dev beside the rule and the classifiers", "how": "python -m dclab_rnd.decision_model_compare --tuned --per-point 200 --write"},
                  {"step": "the sealed gate, once", "how": "python -m dclab_rnd.decision_gate_run --set round1 --answerer tuned --yes"}],
        expected={"hours": "4 to 8", "memory_gb": 24, "disk_gb": 12},
        gate="decision_llm",
        settings={"lora_rank": 16, "lora_layers": 16, "learning_rate": 1e-4, "iters": 2000, "batch_size": 4, "max_seq_length": 2048,
                  "mask_prompt": True, "seed": 0}),
    Recipe(
        name="workflow_llm", model_types=("m4_workflow_llm",),
        what="the workflow LLM: understands the problem and the data, plans, reports, with its recorded thinking",
        phase=3, machine="m1_max", base=QWEN_4B,
        export=[*PY.split(), "export", "--type", "m4_workflow_llm", "--out", "{bundle}/data/m4_workflow_llm"],
        train=["bash", "{bundle}/scripts/train_mlx.sh", "workflow_llm"],
        evaluate=[{"step": "dev loss", "how": "mlx_lm.lora --test on valid.jsonl"},
                  {"step": "the frozen exam", "how": "python -m dclab_rnd.training sit --type m4_workflow_llm (the tuned tier answers every item)"},
                  {"step": "the harness and the dev journeys", "how": "make harness-eval and make journeys SPLIT=dev with the tuned tier serving (free: the M1 Max serves)"}],
        expected={"hours": "8 to 14 (one epoch of about 14,000 examples at up to 8K tokens)", "memory_gb": 40, "disk_gb": 15},
        gate="llm",
        settings={"lora_rank": 32, "lora_layers": 24, "learning_rate": 5e-5, "epochs": 1, "batch_size": 2, "grad_accumulation": 8,
                  "max_seq_length": 8192, "mask_prompt": True, "loss_on": "every assistant turn", "reasoning": "reasoning_content kept",
                  "general_mix": "the exam's general sections are protected; no general data is mixed in round 1", "seed": 0},
        limits=("about 70% of its rows were written by Claude or Qwen (the inventory): it learns their style as much as DCLab's",)),
    Recipe(
        name="solver_llm", model_types=("m5_solver_llm",),
        what="the solver LLM: whole solving trajectories, verified code; round 1 is a learning test, not a product",
        phase=3, machine="m1_max", base=QWEN_4B,
        export=[*PY.split(), "export", "--type", "m5_solver_llm", "--out", "{bundle}/data/m5_solver_llm"],
        train=["bash", "{bundle}/scripts/train_mlx.sh", "solver_llm"],
        evaluate=[{"step": "dev loss", "how": "mlx_lm.lora --test"},
                  {"step": "the frozen exam", "how": "python -m dclab_rnd.training sit --type m5_solver_llm"},
                  {"step": "solver dev tasks", "how": "the solver_v1 campaign's dev tasks with the tuned tier, scored by code"}],
        expected={"hours": "2 to 4", "memory_gb": 40, "disk_gb": 12},
        gate="llm",
        settings={"lora_rank": 16, "lora_layers": 16, "learning_rate": 5e-5, "epochs": 2, "batch_size": 1, "grad_accumulation": 8,
                  "max_seq_length": 16384, "mask_prompt": True, "seed": 0},
        limits=("about 1,400 trainable rows: too few for a solver; a 35B-A3B base only after this shows a signal (about 2 days an epoch)",)),
)
NOT_TRAINED = {
    "m7_judges": "its rows hold a score but no answer to learn, and most repeat a sealed row word for word (the check drops them)",
    "m8_retrieval": "135 train rows: a model would only memorise them; keep collecting",
}


def by_name(name: str) -> Recipe:
    for r in RECIPES:
        if r.name == name:
            return r
    raise KeyError(name)


def all_docs() -> dict[str, Any]:
    return {"round": ROUND, "recipes": [r.doc() for r in RECIPES], "not_trained": NOT_TRAINED}


__all__ = ["Recipe", "Base", "RECIPES", "NOT_TRAINED", "ROUND", "by_name", "all_docs"]
