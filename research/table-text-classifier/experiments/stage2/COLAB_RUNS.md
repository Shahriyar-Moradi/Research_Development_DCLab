# Colab runs: everything we did on Colab, for the next training

The full record of stage 2b's work on Google Colab (2026-12-06 →), so a later training can repeat it, avoid its
mistakes and check its numbers. The how-to is in `COLAB_GUIDE.md`. The plan and every pre-registration are in
`EXPERIMENTS.md`. The trainings are T14 and T15 in `reports/training/TRAINING_LEDGER.md`, and the lessons are L35–L42
there.

## Why Colab

- **Full fine-tuning does not fit the Mac.** F0 grew to 59 GB and passed the swap rule at step 138 (ledger T13, L25).
- **Day 2's 22 small retrains take about 18 h one after another.** On the Mac's single GPU they take days.
- **Colab is available until 2026-12-09 08:00 Mac time** (the owner, 2026-12-08; first noted as the end of 2026-12-08) (Google AI Pro, compute units). The owner approved sending pool
  rows 1–250 of the 55 selection tables (2026-12-06 11:05 local). Test rows never leave the Mac.

## The machine (snapshot `day2_out/env/`, taken 2026-12-06 09:00 UTC)

| | |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB, 81,920 MiB, driver 580.82.07 (High-RAM runtime) |
| Python | 3.13.16 |
| torch | 2.14.1+cu130 (CUDA 13.0, cuDNN 92801) |
| transformers / peft / accelerate | 5.24.1 / 0.21.2 / 1.15.0 |
| gliner2 | 2.1.0 |
| bitsandbytes | not installed (QLoRA not tried) |
| torchao | **uninstalled**: 0.10.0 breaks peft 0.21.2's LoRA (L39) |
| Packages, OS, memory, disk | `env/pip_freeze.txt`, `env/os.txt`, `env/nvidia_smi.txt` |

- **GPU allocation.** G4 was refused three times and L4 was refused. Colab first fell back to a T4; the next A100 try
  succeeded.
- **Cost.** About 13.1 compute units an hour. There were 193.6 units at 07:58 UTC (about 14.8 A100 hours).
- **Spend estimate.** The A100 has run since about 07:20 UTC. That is about 2 h, so roughly 25–30 units by 09:10 UTC.
  This is an estimate: Colab's own figure (Runtime → View resources) is the source.

## What was sent (bundles, checked by SHA-256 before every run)

| Bundle | Holds | Built by | Manifest sha256 |
|---|---|---|---|
| `big0` | stage 2's 98,898 training rows (`train.jsonl`), its dev rows, `recipe.json` (method full), `colab_train.py`, notebook `stage2b_colab.ipynb` | `exp.py colab-bundle` | `c688519bbf99…` |
| `day2` | the 22 recipes' training sets (`sets/*.jsonl`, 5,000 rows each; y20k 20,000), pool rows 1–250 of the 55 selection tables (`tables.jsonl`), `colab_day2.py`, notebook `stage2b_day2.ipynb` | `exp.py colab-day2` | `f09a998b1abb…` |

- **Where the bundles live.** Mac: `training_records/training_bundle/round1/runs/table_text/stage2/exp/colab/<bundle>/`.
  Drive: `My Drive/dclab_stage2b/<bundle>/`. The two copies were compared by SHA-256 on 2026-12-06 and are identical.
- **When a runner changes**, its copy in both places is replaced and the manifest's sha256 updated. The change is
  listed in `manifest["changes"]`. `colab_day2.py` is now `b08e97eea4ed…`.

## How it was run

1. **Notebook cells 1–3** (`stage2b_day2.ipynb`, in the browser): mount Drive, install the packages, uninstall
   torchao, copy the bundle to `/content/day2`.
2. **Probe** (PROBE_S_y5k): 200 rows and 2 tables at k = 50. It ran 25 steps of pre-training in 32 s with the model
   load, and tuning took about 35 s a table. The predictions were not constant and had no NaN.
3. **big0 in the background** (the notebook's train cell): `colab_train.py train`, logged to
   `/content/big0_train.log`.
4. **Day 2 workers from Colab's terminal.**
   - Start them with `bash /content/drive/MyDrive/dclab_stage2b/go.sh [N]`. The repo copy is `colab_go.sh`.
   - Default: N = 2 workers, each capped at 28 % of the GPU (`DAY2_MEM_FRACTION`), with
     `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Recipes are dealt round-robin: worker 0 gets S_y5k, S_full, S_y5k_s43, S_num, S_clean, S_w25x200; worker 1 gets
     S_X2, S_more, S_d10, S_X0, S_balanced.
   - Each worker loops `colab_day2.py … --ks 50 --max-tables 4`. Exit code 3 means "4 tables done, start me again", to
     free the memory gliner2 holds (L36).
   - The script also copies `/content/w*.log`, `big0_train.log` and an `nvidia-smi` line to
     `day2_out/logs/` on Drive every 120 s.
5. **Watching from the Mac:** `colab_status.sh` reads that mirror. Colab's terminal takes only key events, and its
   screen is read through the page (L40).
6. **Back to the Mac:**
   - `rsync` of `day2_out/` into `…/exp/colab/day2_out/`.
   - big0's models through notebook cell 8, then from Drive to the Mac.
   - Colab's autosave failed, so the notebook's cells and outputs as run are kept in
     `exp/colab/day2_out/notebook_as_run_2026-12-06.txt`.

**Settings of every Day 2 recipe** (identical except for the recipe's one change):
- Pre-training: stage 2's settings (LoRA r 16, 1 epoch, batch 8, encoder LR 1e-5 (ignored with LoRA, L22), task LR
  1e-4, seed 42), on the recipe's set. 5,000 rows is 625 steps.
- Tuning: B1e10's (10 passes) on pool rows 1–50 of each selection table; predictions on rows 51–250.
- Precision: bf16.
- Results are named `C_<recipe>`. They are compared only with other `C_` runs, never with Mac runs.

## Timeline (UTC, 2026-12-06), with every problem

| Time | What happened | Cause | Fix | Lesson |
|---|---|---|---|---|
| 07:02 | day2 bundle built on the Mac | | | |
| ~07:15 | G4 refused (3 tries), L4 refused, fell back to a T4; a retry gave the A100 | Colab capacity | retry; check `nvidia-smi` before anything | L38 |
| ~07:25 | LoRA setup: ImportError | torchao 0.10.0 vs peft 0.21.2 | `pip uninstall -y torchao` in cell 2 of both notebooks | L39 |
| 07:33 | probe passed (32 s pre-training, 35 s a table) | | | L39 |
| ~07:35 | big0 started: 4.5 steps/s alone, 22.8 GB | | | |
| ~07:40 | 4 workers beside big0: GPU at 81 of 82 GB; the trainer logged "Recorded failing batch" and went on | gliner2 skips out-of-memory batches silently (`failed_batches.jsonl`) | stopped in about 3 min, before any result; `BatchFailed` refuses such a fit; 3 workers, then 2 capped at 28 % | L35, L37 |
| 07:58 | budget check: 193.6 units, 13.1 an hour | 22 recipes at k = 10 and 50 need about 14 h | 11 recipes at k = 50 first; the rest wait | L38 |
| 08:14–08:32 | tables after about the sixth refused under the cap | gliner2 keeps about 2 GB (one fp32 model) per tuned table; `gc` and `empty_cache` do not free it | `--max-tables 4`, process restarts, reuse of the pre-trained model (`pretrained.ok`); verified: 2.1 GB after a restart, refused tables redone | L36 |
| 08:21–08:22 | C_S_y5k and C_S_X2 pre-trained (335 s and 392 s, 625 steps) | | | |
| 08:52 | **big0 finished**: 12,361 steps in 4,579 s (0.37 s a step), peak 23.0 GB GPU, 4.7 GB RAM; last validation loss 8.97, the best | | | |
| 09:00 | environment snapshot (`env.sh`) hung after its first files (versions, GPU, pip freeze, OS) | `du -sh /content/*` also walks the mounted Drive; the terminal froze and keys typed after it queued | Ctrl-C; `env.sh` now names its folders; big0 copied by notebook cell 8 instead | L42 |
| 09:10–09:16 | big0 copied to `Drive/big0/out_full/` by `save_big0.sh`, with SHA-256s and no skipped batch; then again by notebook cell 8 | | | |
| 09:20–09:38 | Day 2 pre-trains refused one after another: w0 S_full, S_num, S_y5k_s43, S_clean, S_w25x200; w1 S_more, S_d10, S_X0, S_balanced (343 and 430 batches skipped) | GPU memory held by the process grew 7.5 → 16.3 GB: each tune and pre-train leaks about 2 GB (L36), and the cap was still 0.30 from big0's time | the workers stopped; `colab_day2.py` now pre-trains only in a fresh process (exit 3, go.sh restarts it), marks a recipe refused even there with `<id>.refused` and skips it; go.sh's cap is 0.45 now that big0 has ended, and it writes a RESTART line into each log | L36, L41 |
| 09:40 | workers restarted with the fixed runner (`running: 4`); both pre-trains started in fresh processes (w0 a full fine-tune at 100 % of 486M weights trainable, w1 LoRA) | | | |
| ~10:46 | **the runtime ended** (last write to Drive; found at 11:31): C_S_full and C_S_more whole, C_S_num 34 and C_S_d10 32 of 55 tables, 5 recipes not started | 157.5 units were left, so not the units; the built-in browser pane with the notebook had closed, and Colab Pro has no background execution (most likely; a pre-emption cannot be ruled out) | reconnect; keep the notebook's tab open for as long as a job runs; results on Drive survived, `/content` did not | L43 |
| 11:31–11:35 | reconnect gave a **T4** ("The selected GPU type was not available"); deleted after 3 minutes, A100 asked again | C_ runs are compared only on the A100 (bf16, 80 GB); a T4 would be a second machine in one comparison | wait for an A100; never accept the fallback GPU silently | L43 |
| ~09:10 | C_S_y5k 55 of 55 tables, C_S_X2 53 of 55; the workers go on to the next recipes | | | |

Two REFUSED lines in `w0.log` and `w1.log` (C_S_y5k on the 1M-row churn table, C_S_X2 on openml/44417) come from the
leak period. Both tables were redone. No refused fit was ever saved.

## big0: full fine-tuning at full size (ledger T15)

- **Settings used** (from its `run.json`):
  - all 486,444,053 weights trainable (`use_lora` false);
  - 1 epoch, batch 8, encoder LR 1e-5, task LR 1e-4, seed 42, bf16;
  - `save_total_limit` 2;
  - validation about every 1,545 steps.
- **Training loss** (one batch per step, so noisy; means of each 1,000 steps): 11.88 → 10.94 → 10.63 → 10.02 →
  9.88 → 9.69 → 9.36 → 9.23 → 9.04 → 8.98 → 8.94 → 8.57 (steps 11,000–11,440).
- **Validation loss**, best so far at each check:

  | | | | | | | | | |
  |---|---|---|---|---|---|---|---|---|
  | Time (UTC) | 07:44 | 07:57 | 08:07 | 08:15 | 08:26 | 08:35 | 08:44 | 08:52 |
  | Loss | 10.99 | 10.78 | 10.75 | 9.88 | 9.42 | 9.23 | 9.06 | 8.97 |

  Every check was a new best.
- **Compared with stage 2's LoRA run** (same rows and validation set, Mac, fp32): best 9.52 and final 9.71. A guesser
  that knows only each task's label share scores 9.64.
- **Not proof.** The loss sums over rows and labels, so it can mislead (L12). The verdict comes from tuning on the
  selection tables at k = 10, 50, 100 and 200 on the Mac, against the LoRA cross model and random forest.
- **No batch was skipped.** The log has no "Recorded failing batch" line.
- **Copies:** after the Ctrl-C stopped the stuck `du` (09:10 UTC), the queued `save_big0.sh` ran. It copied
  `whole_best` and `whole_final` (`model.safetensors` 1,945,828,140 bytes each), `run.json`, the trainer's logs and
  config, and big0's log to `My Drive/dclab_stage2b/big0/out_full/`. It wrote `SHA256SUMS` and `out_listing.txt`, and
  its `failed_batches.jsonl` search found nothing (an empty `failed_batches_found.txt`). Notebook cell 8 then copied the
  same files again (same sources, so the sums hold). On the Mac: `exp/colab/big0/out_full/`, checked against
  `SHA256SUMS`.
- **Checkpoints left on Colab, not copied:** `checkpoint-10815` and `checkpoint-12360` (the trainer keeps 2), and the
  `best` and `final` trainer folders. The whole models above hold the same weights.
- **Curves on the Mac:** `exp/colab/curves/big0_train_loss.csv` (12,362 steps with the learning rate) and
  `big0_eval_loss.csv`.

## Day 2 results so far (ledger T14; scored on the Mac, not yet)

| Run | Pre-training | Tables tuned | Note |
|---|---|---|---|
| PROBE_S_y5k | 25 steps, 32 s | 2 | speed check only |
| C_S_y5k | 625 steps, 335 s; loss 12.2 → 11.2 (mean of the last 50 steps) | 55 / 55 | yardstick |
| C_S_X2 | 625 steps, 392 s; loss 19.5 → 11.4 | 53 / 55 | context cards; longer texts start higher |
| C_S_y5k@k10 | – | 1 | from the first launch, before the cut to k = 50; kept, not used |

Pre-training curves: `exp/colab/curves/day2_pretrain_loss.csv`.

## Where everything is

| What | Drive (`My Drive/dclab_stage2b/`) | Mac (`training_records/…/stage2/exp/colab/`) | Git |
|---|---|---|---|
| bundles | `big0/`, `day2/` | `big0/`, `day2/` | no (training rows) |
| Day 2 results (`pretrain.json`, one JSON of predictions a table) | `day2_out/runs/` | `day2_out/runs/` | no |
| logs (big0, workers, GPU) | `day2_out/logs/` | `day2_out/logs/` | no |
| environment snapshot | `day2_out/env/` | `day2_out/env/` | no |
| big0 models and run.json | `big0/out_full/` | `big0/out_full/` (after the download) | no |
| loss curves | | `curves/*.csv` | no |
| runners | `day2/colab_day2.py`, `big0/colab_train.py` | same | `stage2/colab_day2.py`, `colab_train.py` |
| launch, status, snapshot, save scripts | `go.sh`, `env.sh`, `save_big0.sh` | `go.sh`, `env.sh`, `save_big0.sh` | `colab_go.sh`, `colab_status.sh`, `colab_env.sh`, `colab_save_big0.sh` |
| this record, the guide, the plan | | | `COLAB_RUNS.md`, `COLAB_GUIDE.md`, `EXPERIMENTS.md` |

`make archive` keeps the Mac's `training_records/` in its snapshots.

**A second copy of everything on Drive** (the owner, 2026-12-06): `drive_sync.sh` mirrors the records to
`My Drive/dclab_stage2b/records/`. It holds:
- `repo/`: this folder, the ledger and the dev records, committed or not.
- `stage2_run/`: the run folder with training rows, the cross LoRA, every prediction file, logs, cards and sets.
  It leaves out `tests/` (test rows never leave the Mac), whole models rebuilt from saved parts (`cross_merged`), and
  scratch.
- `live_records/`: the card-drafting exchanges and their thinking.
- `plan/`, `INDEX.md` and `SHA256SUMS`.

Rerun the script at the end of each day; it copies only what changed.

## If the runtime is lost

- **Results are safe.** Every result is on Drive the moment it is written. A rerun skips the tables that exist.
- **Restart steps:**
  - open `stage2b_day2.ipynb`;
  - run cells 1–3 (mount, install, uninstall torchao, copy the bundle);
  - in the terminal, run `bash /content/drive/MyDrive/dclab_stage2b/go.sh`.
- **Lost work:** the pre-trained models in `/content/work` are gone. A recipe whose tables are not all done
  pre-trains again: about 6 min on the A100.
- **Before closing, end the runtime** (notebook cell 8 or 9, `runtime.unassign()`). Units burn while it is connected.

## What is next

1. Bring big0's two copies to the Mac. Check `SHA256SUMS` and `failed_batches_found.txt`.
2. Score big0 (best and final): tune on the 55 selection tables at k = 50 and 10 (and 100, 200 on the 31 tables).
   Compare with the cross LoRA model, random forest and TabPFN.
3. Score the `C_` runs against C_S_y5k as they finish. Get the noise floor from C_S_y5k_s43.
4. Run k = 10 for the winners and the yardstick only.
5. Build big1 from the winners within the units left (about 120 when Day 2's 11 recipes end).
6. End the runtime.

## 2026-12-07: big1_plain on G4

- 12:05–12:40: A100 refused twice ("No backend with GPU available"); one G4 request hung 12 min in "Allocating
  runtime". At 12:47 an A100 request was answered with an L4 ("The selected GPU type was not available"); deleted
  unused. G4 connected at once at 12:48 (RTX PRO 6000 Blackwell, 96 GB).
- Lesson: Colab may silently give a weaker GPU than asked. Read the status bar and run `nvidia-smi` before any work;
  `colab_big1.sh` also refuses anything but A100/H100/G4/RTX PRO 6000.
- Probe: 0.44 s a step at batch 16, 37.7 GB peak. Training: about 3.6 steps a second, 4 parts × 10,156 steps.
- Watch from the Mac: `Drive/dclab_stage2b/big1/out_parts/` (`big1_train.log`, `gpu.txt`, `full_part$i/DONE`).
- When `=== ALL PARTS DONE` shows: run cell 7 (`runtime.unassign()`).

- 2026-12-07 ~15:23 Mac time: the G4 runtime was ended by Colab for inactivity during part 3 (a Pro idle timeout,
  although cells were running in the background with `setsid nohup`). Lesson: a run of many hours needs the tab
  active (a cell in the foreground printing, or the person present); background processes do not count as activity.
  The runtime is gone, so nothing is being paid; cell 7 is not needed.

## 2026-12-08: big1_lowlr (short retrain), waiting for a GPU

- 03:12: bundle `big1_lowlr` built and copied to Drive (`dclab_stage2b/big1_lowlr/`): big1 part 0's rows, dev rows and
  script, encoder lr 5e-6; `colab_lowlr.sh` runs it in the foreground of notebook cell 8. Rule in EXPERIMENTS.md.
- 03:14–03:25: units 125.49 (Colab ends tonight). G4 asked: an L4 was given; A100 asked: a T4; G4 again: a T4. Each
  was deleted unused (0 active sessions after). No G4 or A100 was free. Retry later; the Drive mount needs the
  owner's click on Google's permission page.
- 03:40: the owner allowed the L4 for this run ("Yes, L4 now"). Bundle changed before any run: gradient
  checkpointing on (batch 16 fits in 24 GB; same math), `colab_lowlr.sh` allows L4 and has a 50-step `probe` mode.
- 03:42: an unknown T4 session was found running (about 2.2 units an hour; most likely a Reconnect on this tab, whose
  runtime type Colab had switched to T4) and terminated. L4 asked at 03:44: a T4 was given, deleted unused. No A100,
  G4 or L4 free. Units 125.45. The runtime type is left on G4, so a Reconnect never asks for a T4.
- Lesson: after a refused GPU, Colab switches the notebook's runtime type to the GPU it gave. A later Reconnect then
  asks for that weaker GPU. Set the type back before leaving the tab.
- 04:01: the owner connected an L4 (NVIDIA L4, 23 GB, 2.73 units an hour). Drive mount timed out once (04:04), then
  mounted. Probe (50 steps, checkpointing on, batch 16): 2.69 s a step, 8.5 GB peak, projected 7.6 h (the G4's probe
  said 0.44 s, its run 0.28 s, so the run may be faster than the probe).
- 04:16: run started in notebook cell 9 (foreground): 162,498 rows (2 empty rows dropped, as in part 0), 10,156 steps,
  warmup 1,015. First reading: 2.33 s a step, about 6.5 h left. Units 124.93.
- 04:26: the owner's idea, a second Colab session that tries for a G4 or A100 every 20 minutes while the L4 trains
  (never interrupting it). Tried with a second notebook (`dclab_stage2b/stage2b_lowlr_fast.ipynb`, writing to
  `big1_lowlr_fast/`): Colab answered "Too many sessions": this plan allows one GPU session at a time. Cancelled; the
  L4 run was not touched (still running, 9.2 GB). Lesson: on this Colab plan, a second GPU runtime needs the first
  one ended; parallel tries are not possible.

### 2026-12-08 ~07:45: big1_lowlr lost at step 5,303 of 10,156 (52 %)
- Found at 10:37: the Colab tab in the browser pane had closed, the notebook showed "Connect" and Manage sessions
  listed no session. The runtime was gone; its last output was step 5,303 (3 h 29 min in, 2.32 s a step).
- Dev loss so far: 13.28, 13.26, 13.19, 13.08 (part 0 at encoder lr 1e-5: 12.81 at its first check, 11.96 best).
- Nothing reached Drive: the script copied `whole_best` only at the end, and the checkpoints lived on the runtime's
  local disk. About 3.5 h of L4 (~10 units) lost.
- Cause not known for sure: the tab closed (the pane was hidden, then closed) and the runtime was then recycled, or
  the runtime ended first. Either way the design was wrong.
- Lesson (L46): a Colab run must copy its best checkpoint to Drive at every evaluation, not only at the end.

### 2026-12-08 10:50-11:10: big1_lowlr rerun, waiting for a G4 or A100
- The owner: "Rerun on G4 only", then "A100 is fine too". colab_lowlr.sh now accepts only a G4 or an A100 and copies
  the best checkpoint to Drive (out/best_ckpt) after each improving check (L46); manifest rehashed.
- G4 asked: Colab gave a T4, then a CPU runtime; A100 asked: a T4 again. Each deleted unused (no units spent on them
  beyond a minute). Runtime type set back to A100; retry every 30 min.
- 11:15: the owner allowed the L4 again; Colab gave a T4 for an L4 too (deleted). 11:20, the owner: "leave the colab
  for now". No runtime left; retries stopped. big1_lowlr's bundle (G4, A100 or L4; Drive saver) stays ready on Drive.
