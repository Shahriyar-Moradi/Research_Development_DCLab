#!/bin/bash
# The Mac's side of lr3 on Vast.ai (2026-12-08): rent one machine, send the bundle, test, run, copy each finished run
# home, and DESTROY the machine at the end (a stopped Vast machine still charges for its disk). Needs the vastai CLI
# with the owner's API key already set (`vastai set api-key`, typed by the owner) and the Mac's SSH key on the account.
#   vast_lr3_drive.sh rent OFFER_ID    # rents it (60 GB disk); the id goes to $O/instance_id
#   vast_lr3_drive.sh send             # the bundle and the script to /workspace/lr3
#   vast_lr3_drive.sh probe            # 50 steps: speed and memory
#   vast_lr3_drive.sh run              # starts the three runs in the background on the machine
#   vast_lr3_drive.sh watch            # every 5 min: copy finished runs home; at ALL_DONE, verify and destroy
#   vast_lr3_drive.sh destroy          # by hand, any time
# Only training rows leave the Mac. Results land in $O/out/<run>/ (whole_best, whole_final, run.json, SHA256SUMS).
set -uo pipefail
R=$(cd "$(dirname "$0")/../../../.." && pwd)
O=$R/training_records/training_bundle/round1/runs/table_text/stage2/exp/vast/lr3
S=$R/research/table-text-classifier/experiments/stage2
V=${VASTAI:-$HOME/.local/bin/vastai}
ID=$(cat "$O/instance_id" 2>/dev/null || true)
ssh_args() {                                      # "ssh://root@HOST:PORT" -> host and port
  local u; u=$($V ssh-url "$ID" 2>/dev/null | tail -1); u=${u#ssh://}
  HOSTP=${u%%:*}; PORT=${u##*:}
}
rsh() { ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -p "$PORT" "$HOSTP" "$@"; }
case "${1:-}" in
  rent)
    [ -n "$ID" ] && { echo "already rented: $ID (destroy first)"; exit 1; }
    $V create instance "$2" --image "${IMAGE:-vastai/pytorch}" --disk 60 --ssh --direct --raw | python3 -c "import json,sys;d=json.load(sys.stdin);d.pop('instance_api_key',None);print(json.dumps(d))" > "$O/rent.json" || exit 1
    python3 -c "import json;print(json.load(open('$O/rent.json'))['new_contract'])" > "$O/instance_id"
    echo "rented: $(cat "$O/instance_id")"; date -u +%FT%TZ > "$O/rented_at" ;;
  send)
    ssh_args; rsh "mkdir -p /workspace/lr3"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "$O/common" "$O/L1" "$O/L2" "$O/B2" "$S/vast_lr3.sh" "$HOSTP:/workspace/lr3/"
    rsh "cd /workspace/lr3 && sha256sum common/*" ;;
  probe)
    ssh_args; rsh "bash /workspace/lr3/vast_lr3.sh probe" ;;
  run)
    ssh_args; rsh "nohup bash /workspace/lr3/vast_lr3.sh > /workspace/lr3/nohup.out 2>&1 &"; echo started ;;
  pull)
    ssh_args; mkdir -p "$O/out"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "$HOSTP:/workspace/lr3/out/" "$O/out/"
    rsync -a -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "$HOSTP:/workspace/lr3/lr3.log" "$O/" ;;
  watch)
    while true; do
      "$0" pull > /dev/null 2>&1
      grep -E "=== (L1|L2|B2) (START|DONE|FAILED)" "$O/lr3.log" 2>/dev/null | tail -1
      if [ -f "$O/out/ALL_DONE" ]; then
        ok=1
        for r in L1 L2 B2; do
          [ -f "$O/out/$r/DONE" ] || { echo "$r: no DONE (failed?), not destroying: rerun it once (the rule)"; ok=0; continue; }
          ( cd "$O/out/$r" && shasum -a 256 -c SHA256SUMS > /dev/null ) || { echo "$r: SHA-256 mismatch, not destroying"; ok=0; }
        done
        if [ $ok = 1 ]; then "$0" destroy; exit 0; fi
      fi
      sleep 300
    done ;;
  destroy)
    [ -z "$ID" ] && { echo "nothing rented"; exit 0; }
    $V destroy instance "$ID" -y && mv "$O/instance_id" "$O/instance_id.destroyed" && date -u +%FT%TZ > "$O/destroyed_at" && echo "destroyed $ID" ;;
  *) sed -n 2,12p "$0" ;;
esac
