"""Track 1 of the plan of 2026-12-08 (a model we can sell): the choices of steps B, C and E, made on the 23 dev tables
by rules written in EXPERIMENTS.md before any dev-table run. Tuning itself is `run_exp.sh dev RECIPE ...`.

    track1.py dev-baselines            # forest, logistic, boosting on the dev tables (CPU)
    track1.py table ROLE RID [RID ...] # mean ROC-AUC of saved runs on a role's tables
    track1.py compare ROLE A B         # the keep rule for B against A on a role
    track1.py pick-copy                # step B: the copy that goes on; writes the three C recipes for it
    track1.py pick-tune                # step C: the setting that goes to the selection tables, or NONE (last line)
    track1.py blend                    # step E: w on dev, then hyb_rf@k50 on the selection tables against the forest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402

CHOICE = E.EXP / "track1_choice.json"
COPIES = ("big1_best", "big1_p2final", "lr3_L1", "lr3_L1f")       # G1, G2, L1 best, L1 final
CANDIDATE = "big1_p2final"                                          # G2: kept unless another copy is more than 0.005 ahead
C_SETTINGS = {"C_e10_lr1": {"num_epochs": 10, "task_lr": 0.0001}, "C_e20_lr1": {"num_epochs": 20, "task_lr": 0.0001},
              "C_e5_lr3": {"num_epochs": 5, "task_lr": 0.0003}}
WEIGHTS = (0.2, 0.35, 0.5, 0.65, 0.8)
FOREST = "random_forest@k50"


def mean_auc(rid: str, role: str) -> tuple[float, int]:
    s = E.scores(rid, role)
    return float(s["roc_auc"].mean()), len(s)


def full(rid: str, role: str) -> bool:
    """Every table of the role has a saved prediction: an unfinished run is never judged."""
    return all((E.EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json").exists() for t, _, _ in E.tables(role))


def compare(role: str, a: str, b: str) -> bool:
    A, B = E.scores(a, role), E.scores(b, role)
    common = A.index.intersection(B.index)
    g = (B.loc[common, "roc_auc"] - A.loc[common, "roc_auc"]).to_numpy()
    r = np.random.default_rng(0)
    bs = [g[r.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    keep = bool(g.mean() >= 0.01 and (g > 0).sum() > len(g) / 2 and lo > 0)
    print(f"{b} vs {a} on {len(g)} {role} tables: {A.loc[common, 'roc_auc'].mean():.4f} -> {B.loc[common, 'roc_auc'].mean():.4f}"
          f"  gain {g.mean():+.4f} (95 % {lo:+.4f} to {hi:+.4f}), better on {(g > 0).sum()}/{len(g)} -> {'KEEP' if keep else 'drop'}")
    return keep


def pick_copy() -> str:
    got = {c: mean_auc(c, "dev")[0] for c in COPIES if full(c, "dev")}
    if CANDIDATE not in got:
        raise SystemExit(f"{CANDIDATE} has no full dev run: nothing is chosen")
    top = max(got, key=got.get)
    chosen = top if got[top] - got[CANDIDATE] > 0.005 else CANDIDATE
    start = E.recipe(chosen)["start"]
    for rid, tune in C_SETTINGS.items():
        f = E.RECIPES / f"{rid}.json"
        if not (E.EXP / "runs" / rid).exists():
            f.write_text(json.dumps({"id": rid, "start": start, "tune": tune,
                                     "what": f"step C (plan of 2026-12-08): {chosen}'s copy tuned with {tune['num_epochs']} passes at task lr {tune['task_lr']}",
                                     "note": f"start chosen by track1.pick_copy ({E.T.now()}): dev ROC-AUC {json.dumps({k: round(v, 4) for k, v in got.items()})}"}, indent=1))
    ref = mean_auc("BC3", "dev")[0] if full("BC3", "dev") else None
    CHOICE.write_text(json.dumps({"copy": chosen, "start": start, "dev_auc": got, "bc3_dev_auc": ref, "made": E.T.now()}, indent=1))
    print(f"dev ROC-AUC: {', '.join(f'{k} {v:.4f}' for k, v in got.items())}; BC3 (reference) {ref if ref is None else round(ref, 4)}")
    print(f"copy chosen: {chosen} ({start})")
    return chosen


def pick_tune() -> str:
    ch = json.loads(CHOICE.read_text())
    base = ch["dev_auc"][ch["copy"]]
    got = {r: mean_auc(r, "dev")[0] for r in C_SETTINGS if full(r, "dev")}
    print(f"dev ROC-AUC: BC3's settings {base:.4f}; {', '.join(f'{k} {v:.4f}' for k, v in got.items())}")
    best = max(got, key=got.get) if got else None
    go = best if best and got[best] - base >= 0.005 else "NONE"
    ch.update({"c_dev_auc": got, "c_to_selection": go})
    CHOICE.write_text(json.dumps(ch, indent=1))
    print(go)
    return go


def _blend(role: str, gliner: str, w: float, save: str | None = None) -> float:
    from scipy.stats import rankdata
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    aucs = []
    for t, d, info in E.tables(role):
        fa, fb = (E.EXP / "runs" / r / role / f"{t.replace('/', '__')}.json" for r in (FOREST, gliner))
        a, b = (np.array(json.loads(f.read_text())["p"]) for f in (fa, fb))
        blend = w * rankdata(a) / len(a) + (1 - w) * rankdata(b) / len(b)
        if save:
            E._put(save, t, blend, role, gliner=gliner, w=w)
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[E.FIT:E.FIT + len(a)]
        if len(set(y)) == 2:
            aucs.append(roc_auc_score(y, blend))
    return float(np.mean(aucs))


def blend() -> None:
    ch = json.loads(CHOICE.read_text())
    out = {}
    for name, gliner in (("hyb_rf@k50", ch["copy"]), ("hyb_rf_bc3@k50", "BC3")):
        if not (full(gliner, "dev") and full(FOREST, "dev")):
            print(f"{name}: no full dev run of {gliner} or the forest; skipped")
            continue
        dev = {w: _blend("dev", gliner, w) for w in WEIGHTS}
        w = max(WEIGHTS, key=lambda x: (round(dev[x], 4), -abs(x - 0.5)))       # a tie to 0.5
        _blend("selection", gliner, w, save=name)
        out[name] = {"gliner": gliner, "w": w, "dev": dev}
        print(f"{name}: forest weight {w} chosen on dev ({', '.join(f'{k}: {v:.4f}' for k, v in dev.items())})")
        compare("selection", FOREST, name)
    ch["blend"] = out
    CHOICE.write_text(json.dumps(ch, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["dev-baselines"]:
        E.baselines("dev")
    elif a[:1] == ["table"]:
        for r in a[2:]:
            print(r, "%.4f on %d tables" % mean_auc(r, a[1]) if (E.EXP / "runs" / r / a[1]).exists() else "no run")
    elif a[:1] == ["compare"]:
        compare(a[1], a[2], a[3])
    elif a[:1] == ["pick-copy"]:
        pick_copy()
    elif a[:1] == ["pick-tune"]:
        pick_tune()
    elif a[:1] == ["blend"]:
        blend()
    else:
        print(__doc__)
