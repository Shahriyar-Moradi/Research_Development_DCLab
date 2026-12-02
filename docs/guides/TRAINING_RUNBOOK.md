# Training Round 1: how DCLab's own models are trained, checked and served

Written 2026-12-01 for the owner. The code is `dclab_rnd/training/` (`python -m dclab_rnd.training ...`). The bundle that the
M1 Max trains from carries its own copy of this guide (`RUNBOOK.md`), with the commit it was made from.

## The idea in five sentences

1. Every training row says where it came from and what it may be used for: its **source and rights**. Claude's rows are
   kept apart, at half weight, since the owner recorded the rights review on 2026-11-30.
2. Before any training, **one check** reads every set. It blocks a set when the same raw row is in both train and sealed.
   It drops rows that would let a model see what scores it, and counts every drop.
3. Each model has a **recipe** written before it runs: its data, its base model, its settings, its machine and its evaluation.
4. A **gate fixed before any run** (`training_gate_v1`, pinned by hash) decides whether a trained model may shadow.
5. Nothing serves because it was trained. A model that passes only **shadows**, and serving stays the owner's audited switch.

Example from today's store. The m7 judges' "code" set has 577 train rows, and almost all of them repeat a sealed row word
for word (a test passed: score 1.0). The check drops those rows, because a model trained on them would see its own exam.
Without them, nothing is left to learn, so the set is skipped, and the report says why.

## The models and where each trains

| Model | Data (train rows today) | Round 1 model | Machine |
|---|---|---|---|
| m1 students, m3 ML decisions | 232k, 168k decision rows | one classifier per decision point | this Mac (8 GB) |
| m2 workflow, m6 step-by-step | 24k, 5.2k | one classifier per point; m6 the next step of each episode | this Mac |
| m7 routing | 7.3k (most labels silver or written) | GLiNER2.5-Decide with LoRA | M1 Max |
| decision LLM | the lake's 39.7k decision examples | Qwen3.5-4B with LoRA (MLX) | M1 Max |
| m4 workflow LLM | about 14k conversations, one example per assistant turn | Qwen3.5-4B with LoRA | M1 Max |
| m5 solver LLM | about 1,400 | Qwen3.5-4B with LoRA (a learning test) | M1 Max |
| m7 judges, m8 retrieval | not trained in round 1 | none | none |

The bases are open weights under Apache-2.0. If mlx-lm cannot load Qwen3.5-4B (a multimodal architecture),
Qwen3-4B-Instruct-2507 is the fallback, and the run records which one it used.

## The phases

**Phase 0: bring the data back.** Plug in the ADATA drive. It is only read: nothing is written on it (the owner, 2026-12-02).
- `make training-intake` lists every tar without unpacking it and says what the store lacks.
- `make training-intake ARGS="run --yes"`:
  - stages only the missing workspaces, on this Mac (`training_records/dclab_training_stage/`), each file checked against its snapshot's manifest;
  - runs the store over them;
  - then runs the testers' records, this Mac's new data, the lake, the datasets and the exams' check.

**Phase 1: the check.** `make training-check` (about a minute). It is refused while a store run is rewriting the sets.
The report is `training_records/TRAINING_CHECK.md`.

**Phase 2: the classifiers, on this Mac.**
- `python -m dclab_rnd.training export --type m3_ml_decisions --out DIR`, then `train-classifiers --export DIR --out DIR/models`.
- Do the same with `--no-providers`.
- Then each point's sealed set, once. Each candidate has its own fresh seed block, generated 2026-12-01 and pinned in
  `decision_gate_run.ROUNDS`, so no candidate spends another's:
  - `round1`: the classifiers, first seed 1000;
  - `round1_np`: the classifiers without the providers' rows, first seed 1100;
  - `round1_llm`: the tuned decision LLM, first seed 1200, with `--answerer tuned`.
- A tuned run asks one dev decision first. Its exchanges go to a sealed vault in its own live folder. If more than 5% of
  its requests fail, it writes no record and spends nothing.

**Phase 3: the M1 Max.**
- `make training-bundle` writes the bundle to `training_records/training_bundle/round1/` on this Mac and reads it back
  by hash. Copy that folder to the M1 Max over the network or any disk, and its `runs/` back before `make training-collect`.
- On the M1 Max, run `bash scripts/setup_m1max.sh` once. Then do a smoke run of each recipe, then the real runs. Each
  model is trained twice, with and without the commercial models' rows.

**Phase 4: evaluation.**
- The base model sits the frozen exam first. Then each trained version sits it, through the gateway, with its thinking
  kept in the run's sealed vault.
- The sealed expected answers never leave this Mac: `exam-score` scores the answers here, and `exams.accept` applies the
  no-forgetting gate.
- Then run `make harness-eval` and the dev journeys with the tuned tier pointed at the M1 Max.
- `training_gate_v1` gives the verdict.

**Phase 5: serving.** Run `python -m dclab_rnd.models.tuned shadow PURPOSE`, then `plan`. Run `promote` only where the
model measured better. `retire` takes it back in one change.

## What was checked on 2026-12-01 (the dry run)

- The training check ran on the whole store in about 35 seconds and passed. Every set's verdict is in the report.
- An MLX LoRA run of the decision recipe (Qwen2.5-0.5B, 4-bit, 20 steps, 200 rows) trained, was served by
  `mlx_lm server`, and answered 3 frozen-exam questions through the gateway. The exchanges were kept whole in the run's
  sealed vault and only their shape in the normal log.
- A GLiNER2.5-Decide LoRA smoke run trained and saved its adapter.

## Limits said plainly

- Classifier dev scores come from invented tables. On real tables the first students dropped (0.916 to 0.748), so only
  the sealed gate and the shadow decide.
- The OpenRouter Qwen rows (about 9,800 of m4's) wait while their licence check is open. Close it in
  `owner_decisions.json` (`openrouter_qwen.licence_check.status`) and they join.
- Claude's rows train at weight 0.5, applied as a seeded draw (half of them), because MLX and GLiNER2 read no weights.
- About 70% of m4's rows were written by Claude or Qwen. Round 1 shows each model with and without Claude's rows; the
  version without them shadows unless the other is better by a whole interval.
- Anthropic's terms restrict training models that compete with its services. The owner recorded the rights review;
  this guide does not judge it.
- The hosted Qwen (OpenRouter's qwen3.8-flash) is served by Alibaba Cloud. Its open weights are under the Qwen Community
  License 1.0, not Apache-2.0. Reading those terms for training use is still open (`owner_decisions.json`).
