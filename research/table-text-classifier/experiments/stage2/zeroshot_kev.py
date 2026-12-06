"""Experiment Z, Kev-0.8B (EXPERIMENTS.md): runs in Kev's own environment, never in ours.

    <kev venv python> zeroshot_kev.py KEV_REPO INPUTS.jsonl RUNS_DIR [--limit N]

Reads the inputs ``zeroshot.py dump`` wrote, asks Kev one typed ``choice`` question a row (the row text as the state,
the table's question as the instructions, the two label texts as the options) and saves P(positive label) where
``exp.scores`` reads recipe ``Z_kev08_<arm>``. Kev's code is third-party: loaded in-process on MLX, pinned to a
revision, no server, nothing trained. Only the standard library, numpy and Kev are imported here.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = "jaredpalmer/kev-0.8b@9a45d25e"       # Kev 1.0, the revision its model card reports
repo, inputs, runs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
sys.path.insert(0, repo)

from kev.api import SystemOneRequest, to_record  # noqa: E402
from kev.checkpoint import Checkpoint, LoadOptions  # noqa: E402
from kev.model import admit  # noqa: E402

tok, model = Checkpoint(RUN).load("mps", LoadOptions(backend="mlx"))


def p_yes(text: str, question: str, yes: str, no: str) -> float:
    options = sorted([yes, no])                                     # a fixed order that does not depend on which is positive
    req = SystemOneRequest(state=text, questions={"q": {"type": "choice", "instructions": question, "criteria": {o: None for o in options}}})
    rec, _ = to_record(req)
    probs = model.probs(admit(model, tok, rec, truncate=True))[0]
    return float(probs[options.index(yes)])


done = 0
for line in inputs.read_text().splitlines():
    a = json.loads(line)
    out = runs / f"Z_kev08_{a['arm']}" / "selection" / a["file"]
    if out.exists():
        continue
    if a["yes"] == a["no"]:
        continue
    t0 = time.monotonic()
    p = [p_yes(x, a["question"], a["yes"], a["no"]) for x in a["texts"]]
    if not all(x == x for x in p):                                  # NaN: never save it as a score
        raise SystemExit(f"NaN on {a['table']} {a['arm']}: refuse to save")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p": p, "model": RUN, "arm": a["arm"], "zero_shot": True, "question": a["question"], "yes": a["yes"],
                               "no": a["no"], "call": "choice, options in sorted order, state = the row text", "first_text": a["texts"][0],
                               "made": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    print(f"Z kev08 {a['arm']} {a['table']}: {len(p)} rows, {time.monotonic() - t0:.0f} s", flush=True)
    done += 1
    if limit and done >= limit:
        break
