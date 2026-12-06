#!/bin/bash
# A copy of stage 2b's records on Google Drive, beside the Colab folders (the owner, 2026-12-06: "store everything we
# did in the drive also"). Rerun any time: rsync copies only what changed, then the index and its SHA-256 list are
# rewritten.
#   research/table-text-classifier/experiments/stage2/drive_sync.sh
#
# Drive layout (My Drive/dclab_stage2b/records/):
#   repo/          the code, plans, logs of experiments and reports as they are in the checkout (committed or not)
#   stage2_run/    the stage 2 run folder from training_records/: training rows, the cross LoRA, every prediction
#                  file, logs, cards, the sprint's sets; NOT tests/ (test rows never leave the Mac), NOT whole models
#                  that are rebuilt from saved parts (cross_merged, exp/small/*/model), NOT scratch (_work)
#   live_records/  the card-drafting live runs (whole exchanges and thinking; pool rows 1-50 only)
#   plan/          the sprint's plan file
#   INDEX.md, SHA256SUMS
# The Colab bundles, results and big0's models are already in dclab_stage2b/{big0,day2,day2_out}; not copied twice.
set -euo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$R"
D=$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/dclab_stage2b | head -1)
[ -d "$D" ] || { echo "Google Drive folder dclab_stage2b not found"; exit 1; }
O="$D/records"
RUN=training_records/training_bundle/round1/runs/table_text/stage2
mkdir -p "$O"/{repo,stage2_run,live_records,plan}

# 1. the repository's part (code, docs, plans, register, ledger, dev record)
rsync -a --delete --exclude __pycache__ --exclude '.DS_Store' research/table-text-classifier/ "$O/repo/research/table-text-classifier/"
rsync -a --delete reports/training/ "$O/repo/reports/training/"
mkdir -p "$O/repo/dev_trajectories"
cp research/llm-fine-tuning/experiments/dev_trajectories/records/table-text-classifier-stage*.json "$O/repo/dev_trajectories/"

# 2. the run folder, without test rows, rebuildable whole models or scratch
rsync -a --delete \
  --exclude '/tests/' --exclude '/cross_merged/' --exclude '/exp/_work/' \
  --exclude '/exp/colab/big0/' --exclude '/exp/colab/day2/' --exclude '/exp/colab/_drytest/' \
  --exclude '/exp/small/*/model/' --exclude '*.safetensors.tmp' --exclude '.DS_Store' \
  "$RUN/" "$O/stage2_run/"
# the guard: nothing from the test tables' own folder may be on Drive
if [ -e "$O/stage2_run/tests" ]; then echo "test rows found on Drive: removing and stopping"; rm -rf "$O/stage2_run/tests"; exit 1; fi

# 3. live records of the card drafting (model exchanges and thinking)
for d in agent_runs/live_tests/*-table-cards; do rsync -a "$d" "$O/live_records/"; done

# 4. the plan
cp "$HOME"/.claude/plans/users-shahriar-downloads-dclab-harness-eventual-planet.md "$O/plan/sprint_plan_2026-12-06.md" 2>/dev/null || true

# 5. index and fingerprints
cd "$O"
{
  echo "# Stage 2b records on Drive"
  echo
  echo "Copied from the Mac by \`drive_sync.sh\` on $(date -u +%FT%TZ) (git $(git -C "$R" rev-parse --short HEAD))."
  echo "Test rows are not here (stage2_run/tests is excluded). The Colab bundles, results and big0's models are in"
  echo "../big0, ../day2 and ../day2_out. Start with repo/research/table-text-classifier/experiments/stage2/COLAB_RUNS.md,"
  echo "repo/reports/training/TRAINING_LEDGER.md and repo/research/table-text-classifier/experiments/stage2/EXPERIMENTS.md."
  echo
  echo "| Folder | Size | Files |"
  echo "|---|---|---|"
  for f in repo stage2_run live_records plan; do echo "| $f | $(du -sh "$f" | cut -f1) | $(find "$f" -type f | wc -l | tr -d ' ') |"; done
} > INDEX.md
find repo stage2_run live_records plan -type f -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS
echo "records on Drive: $(wc -l < SHA256SUMS | tr -d ' ') files, $(du -sh . | cut -f1)"
