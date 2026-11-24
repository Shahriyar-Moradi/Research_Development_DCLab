"""Invented orders tables with one planted decline cause per table (Home intelligence T2).

Each generated table has ~1,500 customers over 24 months (one row per order) and one planted
cause in window B (the last 90 calendar days). The pack folder written by ``save`` holds only
``orders.csv`` and ``columns.json`` (never the cause); the key folder holds ``key.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CAUSES: tuple[str, ...] = (
    "order_value",
    "repeat_purchases",
    "stockouts",
    "margin",
    "seasonal_only",
    "no_change",
    "data_gap",
)
CATEGORIES: tuple[str, ...] = ("apparel", "electronics", "home", "beauty", "sports")
START_DATE = "2024-07-01"
END_DATE = "2026-06-30"
WINDOW_DAYS = 90
N_CUSTOMERS = 1500
N_EARLY_CUSTOMERS = 1000
N_MID_CUSTOMERS = 500
PLANTED_COHORTS: tuple[str, ...] = ("2025-07", "2025-08", "2025-09", "2025-10")
BASE_DAILY_RATE = 4.5 / 90.0  # ~4.5 orders per customer per 90-day window
BASE_VALUE = 80.0
BASE_COST_RATIO = 0.60
BASELINE_OOS_RATE = 0.01

COLUMN_INFO: dict[str, str] = {
    "order_id": "Unique order identifier.",
    "customer_id": "Customer account identifier.",
    "order_date": "Calendar date the order was placed (YYYY-MM-DD).",
    "order_value": "Net monetary value of the order.",
    "cost": "Direct fulfillment and goods cost of the order.",
    "category": "Product category of the order.",
    "discount_pct": "Percentage price discount applied to the order.",
    "out_of_stock": "True when the customer encountered an unavailable item that day.",
}


@dataclass(frozen=True)
class Replica:
    """Generated orders table, its ground-truth key (tests only), and column metadata (no cause)."""

    orders: pd.DataFrame
    key: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


def generate(cause: str, seed: int = 0) -> Replica:
    """Generate a 24-month orders table with one planted cause in the last 90 days."""
    if cause not in CAUSES:
        raise ValueError(f"unknown cause {cause!r}; expected one of {CAUSES}")

    rng = np.random.default_rng(seed)
    all_days = pd.date_range(START_DATE, END_DATE, freq="D")
    n_days = len(all_days)
    b_start_idx = n_days - WINDOW_DAYS  # last 90 calendar days inclusive

    # Assign customer first-order day indices:
    # - 1,000 customers start in months 1..6 (2024-07..2024-12), stationary across A_prev, B_prev, A, B
    # - 500 customers start in months 13..16 (2025-07..2025-10, 8..11 months before END_DATE), stationary across A, B
    early_mask = (all_days >= "2024-07-01") & (all_days <= "2024-12-31")
    early_pool = np.flatnonzero(early_mask)
    mid_mask = (all_days >= "2025-07-01") & (all_days <= "2025-10-31")
    mid_pool = np.flatnonzero(mid_mask)

    first_day_idx = np.concatenate([
        rng.choice(early_pool, size=N_EARLY_CUSTOMERS, replace=True),
        rng.choice(mid_pool, size=N_MID_CUSTOMERS, replace=True),
    ])
    is_planted_cohort = np.zeros(N_CUSTOMERS, dtype=bool)
    is_planted_cohort[N_EARLY_CUSTOMERS:] = True

    # Build day-level rate multiplier matrix (seasonal_only reduces Apr, May, Jun by 20% in both years)
    day_mult = np.ones(n_days, dtype=float)
    if cause == "seasonal_only":
        seasonal_months = all_days.month.isin([4, 5, 6])
        day_mult[seasonal_months] = 0.80

    # Sample order counts per (customer, day) after first_day_idx, plus 1 guaranteed order on first_day_idx
    cust_ids_list: list[np.ndarray] = []
    day_idx_list: list[np.ndarray] = []

    # Guaranteed first orders
    cust_ids_list.append(np.arange(N_CUSTOMERS, dtype=np.int32))
    day_idx_list.append(first_day_idx.astype(np.int32))

    # Subsequent orders sampled per day across active customers
    for d in range(n_days):
        active = np.flatnonzero(first_day_idx < d)
        if active.size == 0:
            continue
        rates = np.full(active.size, BASE_DAILY_RATE * day_mult[d], dtype=float)
        if cause == "repeat_purchases" and d >= b_start_idx:
            rates[is_planted_cohort[active]] *= 0.40
        counts = rng.poisson(rates)
        nz = np.flatnonzero(counts > 0)
        if nz.size == 0:
            continue
        chosen_custs = np.repeat(active[nz], counts[nz]).astype(np.int32)
        chosen_days = np.full(chosen_custs.size, d, dtype=np.int32)
        cust_ids_list.append(chosen_custs)
        day_idx_list.append(chosen_days)

    cust_idx = np.concatenate(cust_ids_list)
    day_idx = np.concatenate(day_idx_list)

    # Sort chronologically by day then customer for clean reproducible ordering
    order_sort = np.lexsort((cust_idx, day_idx))
    cust_idx = cust_idx[order_sort]
    day_idx = day_idx[order_sort]
    n_rows = len(cust_idx)

    in_b = day_idx >= b_start_idx

    # Categories (5 equal categories)
    cat_idx = rng.integers(0, len(CATEGORIES), size=n_rows)
    categories = np.array(CATEGORIES)[cat_idx]

    # Monetary values, costs, discounts, stockout flag
    values = np.round(BASE_VALUE * rng.lognormal(0.0, 0.12, size=n_rows), 2)
    costs = np.round(values * BASE_COST_RATIO * rng.uniform(0.95, 1.05, size=n_rows), 2)
    discounts = np.round(rng.choice([0.0, 5.0, 10.0, 15.0], size=n_rows, p=[0.65, 0.15, 0.15, 0.05]), 1)
    oos = rng.random(n_rows) < BASELINE_OOS_RATE

    planted_category: str | None = None
    keep_mask = np.ones(n_rows, dtype=bool)

    if cause == "order_value":
        values = np.where(in_b, np.round(values * 0.80, 2), values)
    elif cause == "margin":
        costs = np.where(in_b, np.round(costs * 1.25, 2), costs)
    elif cause == "stockouts":
        planted_category = str(CATEGORIES[int(rng.integers(0, len(CATEGORIES)))])
        b_days = np.arange(b_start_idx, n_days)
        oos_day_count = int(round(0.35 * len(b_days)))
        oos_days = set(int(x) for x in rng.choice(b_days, size=oos_day_count, replace=False))
        in_oos_day = np.isin(day_idx, list(oos_days))
        affected = in_b & (categories == planted_category) & in_oos_day
        oos = np.where(affected, True, oos)
        drop = affected & (rng.random(n_rows) < 0.70)
        keep_mask = ~drop
    elif cause == "data_gap":
        gap_start = b_start_idx + 20
        gap_end = gap_start + 20  # 20 consecutive calendar days removed
        keep_mask = ~((day_idx >= gap_start) & (day_idx < gap_end))

    cust_idx = cust_idx[keep_mask]
    day_idx = day_idx[keep_mask]
    categories = categories[keep_mask]
    values = values[keep_mask]
    costs = costs[keep_mask]
    discounts = discounts[keep_mask]
    oos = oos[keep_mask]

    n_final = len(cust_idx)
    day_strings = all_days.strftime("%Y-%m-%d").to_numpy()
    orders = pd.DataFrame({
        "order_id": [f"ORD-{i:06d}" for i in range(1, n_final + 1)],
        "customer_id": [f"CUST-{c + 1:04d}" for c in cust_idx],
        "order_date": day_strings[day_idx],
        "order_value": values.astype(float),
        "cost": costs.astype(float),
        "category": categories.astype(str),
        "discount_pct": discounts.astype(float),
        "out_of_stock": oos.astype(bool),
    })

    key: dict[str, Any] = {"cause": cause, "window_days": WINDOW_DAYS, "seed": seed}
    if planted_category is not None:
        key["planted_category"] = planted_category
    if cause == "repeat_purchases":
        key["planted_cohorts"] = list(PLANTED_COHORTS)

    info: dict[str, Any] = {
        "table": "orders",
        "columns": dict(COLUMN_INFO),
    }
    return Replica(orders=orders, key=key, info=info)


def save(replica: Replica, pack_dir: Path, key_dir: Path) -> dict[str, Path]:
    """Write ``orders.csv`` and ``columns.json`` into ``pack_dir``, and ``key.json`` into ``key_dir``."""
    p_dir = Path(pack_dir)
    k_dir = Path(key_dir)
    if p_dir.resolve() == k_dir.resolve():
        raise ValueError("pack_dir and key_dir must be different folders")
    p_dir.mkdir(parents=True, exist_ok=True)
    k_dir.mkdir(parents=True, exist_ok=True)
    orders_path = p_dir / "orders.csv"
    columns_path = p_dir / "columns.json"
    key_path = k_dir / "key.json"
    replica.orders.to_csv(orders_path, index=False)
    columns_path.write_text(json.dumps(replica.info, indent=2) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(replica.key, indent=2) + "\n", encoding="utf-8")
    return {"orders": orders_path, "columns": columns_path, "key": key_path}


__all__ = ["CAUSES", "CATEGORIES", "Replica", "generate", "save"]
