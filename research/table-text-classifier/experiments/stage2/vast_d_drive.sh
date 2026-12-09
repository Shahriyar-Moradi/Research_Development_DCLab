#!/bin/bash
# The Mac's side of D on Vast.ai (2026-12-09): rent one machine, send the bundle, test, run, copy each finished run
# home, and DESTROY the machine at the end (a stopped Vast machine still charges for its disk). Needs the vastai CLI
# with the owner's API key already set (`vastai set api-key`, typed by the owner) and the Mac's SSH key on the account.
#   vast_d_drive.sh rent OFFER_ID    # rents it (60 GB disk); the id goes to $O/instance_id
#   vast_d_drive.sh send             # the bundle and the script to /workspace/d
#   vast_d_drive.sh probe            # 50 steps: speed and memory
#   vast_d_drive.sh run              # starts both runs in the background on the machine
#   vast_d_drive.sh watch            # every 5 min: copy finished runs home; at ALL_DONE, verify and destroy
#   vast_d_drive.sh destroy          # by hand, any time
# Only training rows leave the Mac. Results land in $O/out/<run>/ (adapters, whole_best, whole_final, run.json, SHA256SUMS).
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
O=$R/training_records/training_bundle/round1/runs/table_text/stage2/exp/vast/d
C=$R/training_records/training_bundle/round1/runs/table_text/stage2/exp/colab
S=$R/research/table-text-classifier/experiments/stage2
V=${VASTAI:-$HOME/.local/bin/vastai}
RUNS=${RUNS:-D1 D2}; TAG=${TAG:-}                # D3 (2026-12-09): RUNS="D3a D3b" TAG=_d3 vast_d_drive.sh ...
ID=$(cat "$O/instance_id" 2>/dev/null || true)
ssh_args() {                                      # "ssh://root@HOST:PORT" -> host and port
  local u; u=$($V ssh-url "$ID" 2>/dev/null | tail -1); u=${u#ssh://}
  HOSTP=${u%%:*}; PORT=${u##*:}
}
rsh() { ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -p "$PORT" "$HOSTP" "$@"; }
case "${1:-}" in
  rent)
    [ -n "$ID" ] && { echo "already rented: $ID (destroy first)"; exit 1; }
    $V create instance "$2" --image "${IMAGE:-vastai/pytorch}" --disk 60 --ssh --direct --raw | python3 -c "import json,sys;d=json.load(sys.stdin);d.pop('instance_api_key',None);print(json.dumps(d))"  > "$O/rent$TAG.json" || exit 1
    python3 -c "import json;print(json.load(open('$O/rent$TAG.json'))['new_contract'])" > "$O/instance_id"
    echo "rented: $(cat "$O/instance_id")"; date -u +%FT%TZ > "$O/rented_at" ;;
  send)
    ssh_args; rsh "mkdir -p /workspace/d"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" $(for r in $RUNS; do printf "%s " "$C/$r"; done) "$S/vast_d.sh" "$HOSTP:/workspace/d/"
    rsh "cd /workspace/d && sha256sum $(for r in $RUNS; do printf "%s/* " "$r"; done)" ;;
  probe)
    ssh_args; rsh "RUNS='$RUNS' TAG=$TAG PROBE=${PROBE:-D2} bash /workspace/d/vast_d.sh probe" ;;
  run)
    ssh_args; rsh "RUNS='$RUNS' TAG=$TAG nohup bash /workspace/d/vast_d.sh > /workspace/d/nohup$TAG.out 2>&1 &"; echo started ;;
  pull)
    ssh_args; mkdir -p "$O/out"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "$HOSTP:/workspace/d/out/" "$O/out/"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "$HOSTP:/workspace/d/d$TAG.log" "$O/" ;;
  watch)
    while true; do
      "$0" pull > /dev/null 2>&1
      grep -E "=== [A-Za-z0-9]+ (START|DONE|FAILED)" "$O/d$TAG.log" 2>/dev/null | tail -1
      if [ -f "$O/out/ALL_DONE$TAG" ]; then
        ok=1
        for r in $RUNS; do
          [ -f "$O/out/$r/DONE" ] || { echo "$r: no DONE (failed?), not destroying: rerun it once (the rule)"; ok=0; continue; }
          ( cd "$O/out/$r" && shasum -a 256 -c SHA256SUMS > /dev/null ) || { echo "$r: SHA-256 mismatch, not destroying"; ok=0; }
        done
        if [ $ok = 1 ]; then "$0" destroy; exit 0; fi
      fi
      sleep 300
    done ;;
  destroy)
    [ -z "$ID" ] && { echo "nothing rented"; exit 0; }
    $V destroy instance "$ID" -y && mv "$O/instance_id" "$O/instance_id$TAG.destroyed" && date -u +%FT%TZ > "$O/destroyed_at$TAG" && echo "destroyed $ID" ;;
  *) sed -n 2,12p "$0" ;;
esac
