"""Experiment Z, AnyJev on Qwen3.5-0.8B-Base (EXPERIMENTS.md): runs in the third-party environment, never in ours.

    <kev venv python> zeroshot_anyjev.py ANYJEV_SRC INPUTS.jsonl RUNS_DIR [--limit N] [--reverse]

AnyJev is a method, not a trained model: it reads the next-token probabilities of an open language model for each
option, once per order of the options, and corrects them with a prior from the batch (no label is used). Here it
reads the same 0.8B base model Kev-0.8B is trained on, so the pair shows trained against untrained on one base.
The package (anyjev 0.3.0, read before use) runs in-process with its defaults (level L0); nothing is trained and no
server is started. P(positive label) is saved where ``exp.scores`` reads recipe ``Z_anyjev08_<arm>``.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE, REVISION = "Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"   # the snapshot Kev-0.8B is built on
src, inputs, runs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
reverse = "--reverse" in sys.argv                                   # a second worker from the end; each skips finished tables
sys.path.insert(0, src)

from anyjev import Decider, Question  # noqa: E402
from anyjev.backends.hf import HFBackend  # noqa: E402

device = os.environ.get("ZS_DEVICE", "mps")   # on MPS a padded batch gives NaN (2026-12-06: batch 8 all NaN, batch 1 = CPU to 1e-5)
decider = Decider(HFBackend(BASE, device=device, dtype="float32", batch_size=int(os.environ.get("ZS_BATCH", "1" if device == "mps" else "8")), revision=REVISION))

done = 0
lines = inputs.read_text().splitlines()
for line in (reversed(lines) if reverse else lines):
    a = json.loads(line)
    out = runs / f"Z_anyjev08_{a['arm']}" / "selection" / a["file"]
    if out.exists() or a["yes"] == a["no"]:
        continue
    t0 = time.monotonic()
    options = sorted([a["yes"], a["no"]])                           # a fixed order; AnyJev reads every rotation anyway
    got = decider.decide_batch(a["texts"], Question.choice(a["question"], options, name="q"))
    p = [float(d.distribution[a["yes"]]) for d in got]
    if not all(x == x for x in p):                                  # NaN: never save it as a score
        raise SystemExit(f"NaN from {device} on {a['table']} {a['arm']}: refuse to save")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p": p, "model": f"anyjev 0.3.0 on {BASE}@{REVISION[:8]}", "arm": a["arm"], "zero_shot": True,
                               "question": a["question"], "yes": a["yes"], "no": a["no"], "level": got[0].level,
                               "call": "Decider defaults (L0, batch prior), choice with the two labels", "device": device,
                               "first_text": a["texts"][0], "made": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    print(f"Z anyjev08 {a['arm']} {a['table']}: {len(p)} rows, {time.monotonic() - t0:.0f} s, level {got[0].level}", flush=True)
    done += 1
    if limit and done >= limit:
        break
