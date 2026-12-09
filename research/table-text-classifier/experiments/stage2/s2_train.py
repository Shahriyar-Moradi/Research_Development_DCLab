"""S2 (2026-12-09; the rule is in EXPERIMENTS.md "S2", fixed before any run): train the comparer (H1, a projection
1024 -> 256 with class centres and a learned scale) in practice exams over the training tables' frozen vectors.
Self-contained (torch, numpy, pandas), so it runs on Colab beside the vectors:

    python s2_train.py BUNDLE VECTORS OUT                   # seeds 0, 1, 2 on every table, then the curve (200, 400 tables)
    python s2_train.py BUNDLE VECTORS OUT --only s0_all      # one run
    python s2_train.py BUNDLE VECTORS OUT --steps 200        # a quick test

Each run writes OUT/<run>.pt (projection, scale, bias, the vectors' spread, the tables it trained on) and <run>.json
(held-out loss by step). Only training tables are read; 10 % of them are held out for early stopping.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

KS = (10, 20, 50, 100, 150)
QUERY, EPISODES, STEPS, DIM, LR = 64, 16, 20000, 256, 1e-3
EVAL_EVERY, PATIENCE, HELD = 500, 6, 0.10
RUNS = {"s0_all": (0, None), "s1_all": (1, None), "s2_all": (2, None), "s0_t400": (0, 400), "s0_t200": (0, 200)}


def load(bundle: Path, vectors: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """table -> (vectors [n, 1024], class ids [n]) in the rows' order."""
    rows = pd.read_parquet(bundle / "rows.parquet")
    out = {}
    for t, g in rows.groupby("table", sort=True):
        z = np.load(vectors / f"{t.replace('/', '__')}.npz")
        g = g.sort_values("order")
        if not np.array_equal(z["order"], g["order"].to_numpy()):
            raise RuntimeError(f"{t}: vectors and rows are in different orders")
        y = pd.factorize(g["true"])[0]
        out[t] = (z["mean"].astype(np.float32), y.astype(np.int64))
    return out


def tasks(data: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[tuple[str, int]]:
    """(table, positive class) pairs with at least 4 rows on each side."""
    out = []
    for t, (_v, y) in data.items():
        for c in np.unique(y):
            if 4 <= (y == c).sum() <= len(y) - 4:
                out.append((t, int(c)))
                if len(np.unique(y)) == 2:
                    break                                           # yes/no: one task, not the same one twice
    return out


class Head:
    def __init__(self, torch, dim_in: int, seed: int, device: str):
        torch.manual_seed(seed)
        self.W = torch.nn.Linear(dim_in, DIM, bias=False).to(device)
        self.s = torch.nn.Parameter(torch.tensor(10.0, device=device))
        self.b = torch.nn.Parameter(torch.tensor(0.0, device=device))
        self.params = list(self.W.parameters()) + [self.s, self.b]

    def logits(self, torch, S, ys, Q):
        """S [B, k, d] labelled rows (already centred and scaled), ys [B, k] in {0, 1}, Q [B, q, d] -> [B, q]."""
        F = torch.nn.functional
        zs, zq = F.normalize(self.W(S), dim=-1), F.normalize(self.W(Q), dim=-1)
        w1 = ys.unsqueeze(-1).float()
        c1 = F.normalize((zs * w1).sum(1) / w1.sum(1).clamp(min=1), dim=-1)
        c0 = F.normalize((zs * (1 - w1)).sum(1) / (1 - w1).sum(1).clamp(min=1), dim=-1)
        return self.s * ((zq * c1.unsqueeze(1)).sum(-1) - (zq * c0.unsqueeze(1)).sum(-1)) + self.b


def draw(rng, data, pool, k, spread):
    """One batch of EPISODES exams with k labelled rows each: (S, ys, Q, yq) as numpy, centred on S's mean."""
    S, YS, Q, YQ = [], [], [], []
    while len(S) < EPISODES:
        t, c = pool[rng.integers(len(pool))]
        v, y = data[t]
        yb = (y == c).astype(np.int64)
        q = min(QUERY, len(y) - k)
        if q < 8:
            continue
        for _ in range(20):
            idx = rng.permutation(len(y))
            s, qq = idx[:k], idx[k:k + q]
            if 2 <= yb[s].sum() <= k - 2:
                break
        else:
            continue
        mu = v[s].mean(0, keepdims=True)
        S.append((v[s] - mu) / spread)
        Q.append((v[qq] - mu) / spread)
        YS.append(yb[s])
        YQ.append(yb[qq])
    q = min(len(x) for x in Q)                                      # one size in a batch (k = 150 leaves 50 rows)
    return np.stack(S), np.stack(YS), np.stack([x[:q] for x in Q]), np.stack([x[:q] for x in YQ])


def run(data, name: str, seed: int, n_tables: int | None, out: Path, steps: int, device: str) -> None:
    import torch
    F = torch.nn.functional
    names = sorted(data)
    r = np.random.default_rng(0)                                    # the held-out tables are the same for every run
    held = set(r.choice(names, size=int(len(names) * HELD), replace=False))
    train = [t for t in names if t not in held]
    if n_tables:
        train = sorted(np.random.default_rng(0).choice(train, size=n_tables, replace=False))
    spread = np.concatenate([data[t][0] for t in train]).std(0, keepdims=True).astype(np.float32) + 1e-6
    pool_tr, pool_ho = tasks({t: data[t] for t in train}), tasks({t: data[t] for t in held})
    er = np.random.default_rng(12345)                               # a fixed held-out exam set
    ho = [draw(er, data, pool_ho, KS[i % len(KS)], spread) for i in range(40)]
    rng = np.random.default_rng(seed)
    h = Head(torch, data[train[0]][0].shape[1], seed, device)
    opt = torch.optim.Adam(h.params, lr=LR)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731

    def held_loss() -> float:
        with torch.no_grad():
            return float(np.mean([F.binary_cross_entropy_with_logits(h.logits(torch, T(S), T(ys, torch.long), T(Q)), T(yq)).item()
                                  for S, ys, Q, yq in ho]))
    log, best, bad, t0 = [], float("inf"), 0, time.time()
    best_state = None
    for step in range(1, steps + 1):
        S, ys, Q, yq = draw(rng, data, pool_tr, KS[rng.integers(len(KS))], spread)
        loss = F.binary_cross_entropy_with_logits(h.logits(torch, T(S), T(ys, torch.long), T(Q)), T(yq))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == steps:
            hl = held_loss()
            log.append({"step": step, "held_loss": round(hl, 5), "seconds": round(time.time() - t0, 1)})
            print(f"{name} step {step} held-out loss {hl:.4f} ({time.time() - t0:.0f} s)", flush=True)
            if hl < best - 1e-4:
                best, bad = hl, 0
                best_state = {"W": h.W.weight.detach().cpu().clone(), "s": float(h.s), "b": float(h.b), "step": step}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    torch.save({**best_state, "spread": torch.as_tensor(spread), "train_tables": train, "held_tables": sorted(held),
                "settings": {"ks": KS, "query": QUERY, "episodes": EPISODES, "steps": steps, "dim": DIM, "lr": LR, "seed": seed}}, out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({"run": name, "seed": seed, "tables": len(train), "tasks": len(pool_tr),
                                                  "best_step": best_state["step"], "best_held_loss": best, "log": log, "device": device}, indent=1))


def main(a: list[str]) -> None:
    import torch
    bundle, vectors, out = Path(a[0]), Path(a[1]), Path(a[2])
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load(bundle, vectors)
    print(f"{len(data)} tables, {sum(len(v[1]) for v in data.values())} rows, device {device}", flush=True)
    only = opt("--only", "")
    for name, (seed, n) in RUNS.items():
        if (only and name not in only.split(",")) or (out / f"{name}.pt").exists():
            continue
        run(data, name, seed, n, out, int(opt("--steps", str(STEPS))), device)
    files = sorted(out.glob("*.pt"))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
