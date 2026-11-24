"""Development cases for the Home Intelligence comparison (Task T7).

28 cases: all 7 planted causes from ``dclab_core.replicas.orders_decline`` across seeds 1 to 4.
Case ids and opening messages never name the planted cause.
"""

from __future__ import annotations

from typing import Any

from dclab_core.replicas import orders_decline as OD

COLUMNS: dict[str, Any] = {
    "date_column": "order_date",
    "value_column": "order_value",
    "customer_column": "customer_id",
    "by_columns": ("category",),
    "flag_columns": ("out_of_stock",),
    "cost_column": "cost",
}

TABLE_VIEW: list[dict[str, Any]] = [
    {"name": "order_id", "kind": "text", "noticed": ["identifier"]},
    {"name": "customer_id", "kind": "text", "noticed": ["identifier"]},
    {"name": "order_date", "kind": "date", "noticed": []},
    {"name": "order_value", "kind": "numeric", "noticed": []},
    {"name": "cost", "kind": "numeric", "noticed": []},
    {"name": "category", "kind": "category", "noticed": []},
    {"name": "discount_pct", "kind": "numeric", "noticed": []},
    {"name": "out_of_stock", "kind": "numeric", "noticed": []},
]

OPENING_MARGIN = "My profit is down though sales look fine. Can you find out why?"
OPENING_SALES = "My sales went down in the last three months and I think I am losing customers. Can you find out what happened?"


def opening_for(cause: str) -> str:
    return OPENING_MARGIN if cause == "margin" else OPENING_SALES


def dev_cases(seeds: tuple[int, ...] = (1, 2, 3, 4)) -> list[dict[str, Any]]:
    """Build the 28 dev cases (4 seeds x 7 causes), ordered by seed first so a cut run covers every cause."""
    out: list[dict[str, Any]] = []
    idx = 0
    for seed in seeds:
        for cause in OD.CAUSES:
            idx += 1
            rep = OD.generate(cause, seed=seed)
            out.append({
                "id": f"HI-{idx:02d}",
                "cause": cause,
                "seed": seed,
                "frame": rep.orders,
                "columns": dict(COLUMNS),
                "table_view": [dict(c) for c in TABLE_VIEW],
                "opening": opening_for(cause),
            })
    return out


__all__ = ["COLUMNS", "TABLE_VIEW", "OPENING_MARGIN", "OPENING_SALES", "opening_for", "dev_cases"]
