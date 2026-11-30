"""Deterministic KPI and decline analyses over an orders table (Home intelligence T1).

Pure pandas/numpy functions that turn an orders table into evidence items: each function returns
``{"name", "text", "data"}``, where ``text`` is 1 or 2 plain sentences containing rounded figures
from ``data`` (money rounded to whole units, shares and percent changes rounded to one decimal).
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from dclab_core import change
from dclab_core.change import FLOOR, Window


def _dates(frame: pd.DataFrame, date_column: str) -> pd.Series:
    if date_column not in frame.columns:
        raise ValueError(f"no column {date_column!r}")
    when = pd.to_datetime(frame[date_column], errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(when):
        when = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if pd.api.types.is_datetime64_any_dtype(when) and getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    return when


def _slice(frame: pd.DataFrame, date_column: str, w: Window) -> pd.DataFrame:
    when = _dates(frame, date_column)
    end = pd.Timestamp(w.end) + pd.Timedelta(days=1)
    return frame[(when >= pd.Timestamp(w.start)) & (when < end)]


def _pct(a: float, b: float) -> Optional[float]:
    if a == 0:
        return None
    return (b - a) / a * 100.0


def _log_ratio(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return float(math.log(b / a))


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{round(value, 1):+.1f}%"


def _fmt_money(value: float) -> str:
    return f"{int(round(value))}"


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0.0
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def windows(frame: pd.DataFrame, date_column: str, days: int = 90) -> tuple[Window, Window]:
    """Return ``(a, b)`` windows: B is the last ``days`` calendar days, A is the ``days`` days before B."""
    if days < 1:
        raise ValueError("days must be at least 1")
    when = _dates(frame, date_column).dropna()
    if when.empty:
        raise ValueError(f"no valid dates in {date_column!r}")
    end_b = when.max().normalize()
    start_b = end_b - pd.Timedelta(days=days - 1)
    end_a = start_b - pd.Timedelta(days=1)
    start_a = end_a - pd.Timedelta(days=days - 1)
    a = Window(start=start_a.strftime("%Y-%m-%d"), end=end_a.strftime("%Y-%m-%d"), label="A")
    b = Window(start=start_b.strftime("%Y-%m-%d"), end=end_b.strftime("%Y-%m-%d"), label="B")
    return a, b


def periods(a: Window, b: Window) -> dict[str, Any]:
    """State the two compared calendar windows with their inclusive start/end dates and day counts."""
    days_a = int((pd.Timestamp(a.end) - pd.Timestamp(a.start)).days) + 1
    days_b = int((pd.Timestamp(b.end) - pd.Timestamp(b.start)).days) + 1
    data = {
        "a_start": a.start,
        "a_end": a.end,
        "days_a": days_a,
        "b_start": b.start,
        "b_end": b.end,
        "days_b": days_b,
    }
    text = (
        f"Compared periods: earlier {a.start} to {a.end} ({days_a} days), "
        f"later {b.start} to {b.end} ({days_b} days)."
    )
    return {"name": "periods", "text": text, "data": data}


def _has_customer(series: pd.Series) -> pd.Series:
    non_null = series.notna()
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        return non_null & (series.astype(str).str.strip() != "")
    return non_null


def revenue_chain(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    customer_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Decompose revenue change from A to B into buyers, orders per buyer, and average order value."""
    for col in (date_column, value_column, customer_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")
    ra_raw = _slice(frame, date_column, a)
    rb_raw = _slice(frame, date_column, b)
    va_num = pd.to_numeric(ra_raw[value_column], errors="coerce")
    vb_num = pd.to_numeric(rb_raw[value_column], errors="coerce")
    ra_all = ra_raw[va_num.notna()].copy()
    rb_all = rb_raw[vb_num.notna()].copy()
    ra_all["_val"] = va_num[ra_all.index].astype(float)
    rb_all["_val"] = vb_num[rb_all.index].astype(float)

    cust_mask_a = _has_customer(ra_all[customer_column])
    cust_mask_b = _has_customer(rb_all[customer_column])
    ra_cust, ra_guest = ra_all[cust_mask_a], ra_all[~cust_mask_a]
    rb_cust, rb_guest = rb_all[cust_mask_b], rb_all[~cust_mask_b]

    total_rev_a = float(ra_all["_val"].sum())
    total_rev_b = float(rb_all["_val"].sum())
    guest_rows_a, guest_rows_b = int(len(ra_guest)), int(len(rb_guest))
    guest_rows_total = guest_rows_a + guest_rows_b
    guest_rev_a = float(ra_guest["_val"].sum())
    guest_rev_b = float(rb_guest["_val"].sum())

    def stats(df: pd.DataFrame) -> tuple[float, int, int, float, float]:
        rev = float(df["_val"].sum())
        orders = int(len(df))
        buyers = int(df[customer_column].nunique())
        opb = float(orders / buyers) if buyers > 0 else 0.0
        aov = float(rev / orders) if orders > 0 else 0.0
        return rev, orders, buyers, opb, aov

    cust_rev_a, orders_a, buyers_a, opb_a, aov_a = stats(ra_cust)
    cust_rev_b, orders_b, buyers_b, opb_b, aov_b = stats(rb_cust)

    rev_pct = _pct(total_rev_a, total_rev_b)
    buyers_pct = _pct(float(buyers_a), float(buyers_b))
    opb_pct = _pct(opb_a, opb_b)
    aov_pct = _pct(aov_a, aov_b)

    log_rev = _log_ratio(cust_rev_a, cust_rev_b)
    log_buyers = _log_ratio(float(buyers_a), float(buyers_b))
    log_opb = _log_ratio(opb_a, opb_b)
    log_aov = _log_ratio(aov_a, aov_b)

    driver = "none"
    if rev_pct is not None and abs(rev_pct) >= 3.0:
        if abs(guest_rev_b - guest_rev_a) > abs(cust_rev_b - cust_rev_a):
            driver = "orders_without_customer"
        elif log_rev != 0.0:
            sign = 1.0 if log_rev > 0 else -1.0
            candidates = [
                ("buyers", log_buyers),
                ("orders_per_buyer", log_opb),
                ("order_value", log_aov),
            ]
            same_sign = [(k, v) for k, v in candidates if v * sign > 0]
            if same_sign:
                driver = max(same_sign, key=lambda kv: abs(kv[1]))[0]

    rev_pct_rounded = None if rev_pct is None else round(rev_pct, 1)
    data = {
        "revenue_a": float(round(total_rev_a, 2)),
        "revenue_b": float(round(total_rev_b, 2)),
        "revenue_pct": rev_pct_rounded,
        "revenue_change_pct": rev_pct_rounded,
        "orders_a": orders_a,
        "orders_b": orders_b,
        "buyers_a": buyers_a,
        "buyers_b": buyers_b,
        "buyers_pct": None if buyers_pct is None else round(buyers_pct, 1),
        "orders_per_buyer_a": round(opb_a, 3),
        "orders_per_buyer_b": round(opb_b, 3),
        "orders_per_buyer_pct": None if opb_pct is None else round(opb_pct, 1),
        "order_value_a": round(aov_a, 2),
        "order_value_b": round(aov_b, 2),
        "order_value_pct": None if aov_pct is None else round(aov_pct, 1),
        "without_customer": {
            "rows_a": guest_rows_a,
            "rows_b": guest_rows_b,
            "rows_total": guest_rows_total,
            "revenue_a": float(round(guest_rev_a, 2)),
            "revenue_b": float(round(guest_rev_b, 2)),
        },
        "log_revenue": round(log_rev, 8),
        "log_buyers": round(log_buyers, 8),
        "log_orders_per_buyer": round(log_opb, 8),
        "log_order_value": round(log_aov, 8),
        "main_driver": driver,
    }
    driver_label = driver.replace("_", " ")
    text = (
        f"Revenue changed {_fmt_pct(rev_pct)} (from {_fmt_money(total_rev_a)} to {_fmt_money(total_rev_b)}). "
        f"Buyers changed {_fmt_pct(buyers_pct)}, orders per buyer {_fmt_pct(opb_pct)}, "
        f"and average order value {_fmt_pct(aov_pct)}; main driver: {driver_label}."
    )
    if guest_rows_total > 0:
        text += f" {guest_rows_total} orders have no customer id; buyers and orders per buyer use the rest."
    return {"name": "revenue_chain", "text": text, "data": data}


_DRIVER = re.compile(r"; main driver: [^.]*\.")


def _without_driver(text: str) -> str:
    """The revenue chain's words without its "main driver" clause (G5: a data gap is not a cause, so none is named)."""
    return _DRIVER.sub(".", text)


def repeat_rate(
    frame: pd.DataFrame,
    *,
    date_column: str,
    customer_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Share of buyers with two or more orders inside window A and inside window B."""
    for col in (date_column, customer_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")

    def count(w: Window) -> tuple[int, int, float]:
        sub = _slice(frame, date_column, w)
        sub = sub[sub[customer_column].notna()]
        counts = sub.groupby(customer_column).size()
        buyers = int(len(counts))
        repeats = int((counts >= 2).sum())
        rate = float(repeats / buyers * 100.0) if buyers > 0 else 0.0
        return repeats, buyers, rate

    rep_a, buy_a, rate_a = count(a)
    rep_b, buy_b, rate_b = count(b)
    diff_pp = rate_b - rate_a
    data = {
        "repeat_buyers_a": rep_a,
        "buyers_a": buy_a,
        "rate_a_pct": round(rate_a, 1),
        "repeat_buyers_b": rep_b,
        "buyers_b": buy_b,
        "rate_b_pct": round(rate_b, 1),
        "change_pp": round(diff_pp, 1),
    }
    text = (
        f"Repeat buyer share moved from {data['rate_a_pct']:.1f}% ({rep_a} of {buy_a}) "
        f"to {data['rate_b_pct']:.1f}% ({rep_b} of {buy_b}), a {data['change_pp']:+.1f} percentage-point change."
    )
    return {"name": "repeat_rate", "text": text, "data": data}


def cohort_retention(
    frame: pd.DataFrame,
    *,
    date_column: str,
    customer_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Retention from A to B by first-order cohort month (filtering cohorts with at least FLOOR buyers in A)."""
    for col in (date_column, customer_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")

    when = _dates(frame, date_column)
    valid = frame[when.notna() & frame[customer_column].notna()].copy()
    valid["_when"] = when[valid.index]

    first_order = valid.groupby(customer_column)["_when"].min().dt.to_period("M").astype(str)
    ra = _slice(frame, date_column, a)
    rb = _slice(frame, date_column, b)
    buyers_a = set(ra[customer_column].dropna().unique())
    buyers_b = set(rb[customer_column].dropna().unique())

    overall_active = len(buyers_a)
    overall_kept = len(buyers_a & buyers_b)
    overall_pct = float(overall_kept / overall_active * 100.0) if overall_active > 0 else 0.0

    by_cohort: dict[str, list[Any]] = {}
    for cust in buyers_a:
        coh = str(first_order.get(cust, ""))
        if coh:
            by_cohort.setdefault(coh, []).append(cust)

    cohorts = []
    for coh in sorted(by_cohort):
        members = by_cohort[coh]
        active = len(members)
        if active < FLOOR:
            continue
        kept = sum(1 for c in members if c in buyers_b)
        pct = float(kept / active * 100.0)
        cohorts.append({
            "cohort": coh,
            "active_a": active,
            "kept": kept,
            "kept_pct": round(pct, 1),
        })

    lowest = min(cohorts, key=lambda c: (c["kept_pct"], c["cohort"])) if cohorts else None
    data: dict[str, Any] = {
        "overall_active_a": overall_active,
        "overall_kept": overall_kept,
        "overall_kept_pct": round(overall_pct, 1),
        "lowest_cohort": lowest["cohort"] if lowest else None,
        "lowest_active_a": lowest["active_a"] if lowest else None,
        "lowest_kept": lowest["kept"] if lowest else None,
        "lowest_kept_pct": lowest["kept_pct"] if lowest else None,
        "cohorts": cohorts,
    }
    if lowest is not None:
        text = (
            f"Overall retention from A to B was {data['overall_kept_pct']:.1f}% "
            f"({overall_kept} of {overall_active} buyers). "
            f"Lowest retained cohort was {lowest['cohort']} at {lowest['kept_pct']:.1f}% "
            f"({lowest['kept']} of {lowest['active_a']})."
        )
    else:
        text = (
            f"Overall retention from A to B was {data['overall_kept_pct']:.1f}% "
            f"({overall_kept} of {overall_active} buyers); no single cohort met the minimum size."
        )
    return {"name": "cohort_retention", "text": text, "data": data}


def by_segment(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    by: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Compare value by segment using ``change.compare`` and report the top segments by absolute change."""
    normalized = frame.copy()
    normalized[date_column] = _dates(frame, date_column)
    res = change.compare(normalized, date_column=date_column, a=a, b=b, by=by, measure=value_column)
    ranked = sorted(res.segments, key=lambda s: -abs(s.change))[:3]
    top = [
        {
            "segment": s.segment,
            "value_a": round(float(s.value_a), 2),
            "value_b": round(float(s.value_b), 2),
            "change": round(float(s.change), 2),
            "pct_change": None if _pct(s.value_a, s.value_b) is None else round(float(_pct(s.value_a, s.value_b)), 1),
            "volume": round(float(s.volume), 2),
            "mix": round(float(s.mix), 2),
            "rate": round(float(s.rate), 2),
        }
        for s in ranked
    ]
    data = {
        "by": by,
        "total_a": round(float(res.total_a), 2),
        "total_b": round(float(res.total_b), 2),
        "change": round(float(res.change), 2),
        "top": top,
        "names": [s["segment"] for s in top if s["segment"] != change.OTHER],
    }
    if top:
        parts = [f"{s['segment']} {int(round(s['change'])):+d} ({_fmt_money(s['value_a'])} to {_fmt_money(s['value_b'])})" for s in top]
        text = f"Largest changes by {by}: " + "; ".join(parts) + "."
    else:
        text = f"No segment changes could be reported for {by}."
    return {"name": f"by_segment:{by}", "text": text, "data": data}


def flag_share(
    frame: pd.DataFrame,
    *,
    date_column: str,
    flag_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Share of rows where ``flag_column`` is true, in window A and window B."""
    for col in (date_column, flag_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")

    def share(w: Window) -> tuple[int, int, float]:
        sub = _slice(frame, date_column, w)
        s = sub[flag_column]
        valid = s[s.notna()]
        total = int(len(valid))
        trues = int(_as_bool(valid).sum()) if total > 0 else 0
        pct = float(trues / total * 100.0) if total > 0 else 0.0
        return trues, total, pct

    true_a, rows_a, share_a = share(a)
    true_b, rows_b, share_b = share(b)
    diff_pp = share_b - share_a
    data = {
        "flag_column": flag_column,
        "true_a": true_a,
        "rows_a": rows_a,
        "share_a_pct": round(share_a, 1),
        "true_b": true_b,
        "rows_b": rows_b,
        "share_b_pct": round(share_b, 1),
        "change_pp": round(diff_pp, 1),
    }
    text = (
        f"Share of rows with {flag_column} true moved from {data['share_a_pct']:.1f}% "
        f"to {data['share_b_pct']:.1f}% ({data['change_pp']:+.1f} percentage points)."
    )
    return {"name": f"flag_share:{flag_column}", "text": text, "data": data}


def margin(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    cost_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Revenue, cost, and margin (revenue minus cost) for windows A and B, with percent changes."""
    for col in (date_column, value_column, cost_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")

    def sums(w: Window) -> tuple[float, float, float]:
        sub = _slice(frame, date_column, w)
        sub = sub[sub[value_column].notna() & sub[cost_column].notna()]
        rev = float(pd.to_numeric(sub[value_column], errors="coerce").fillna(0.0).sum())
        cost = float(pd.to_numeric(sub[cost_column], errors="coerce").fillna(0.0).sum())
        return rev, cost, rev - cost

    rev_a, cost_a, marg_a = sums(a)
    rev_b, cost_b, marg_b = sums(b)
    rev_pct = _pct(rev_a, rev_b)
    cost_pct = _pct(cost_a, cost_b)
    marg_pct = _pct(marg_a, marg_b)
    data = {
        "revenue_a": round(rev_a, 2),
        "revenue_b": round(rev_b, 2),
        "revenue_pct": None if rev_pct is None else round(rev_pct, 1),
        "cost_a": round(cost_a, 2),
        "cost_b": round(cost_b, 2),
        "cost_pct": None if cost_pct is None else round(cost_pct, 1),
        "margin_a": round(marg_a, 2),
        "margin_b": round(marg_b, 2),
        "margin_pct": None if marg_pct is None else round(marg_pct, 1),
    }
    text = (
        f"Margin changed {_fmt_pct(marg_pct)} (from {_fmt_money(marg_a)} to {_fmt_money(marg_b)}), "
        f"with revenue {_fmt_pct(rev_pct)} and cost {_fmt_pct(cost_pct)}."
    )
    return {"name": "margin", "text": text, "data": data}


def coverage(frame: pd.DataFrame, *, date_column: str, a: Window, b: Window) -> dict[str, Any]:
    """Calendar days with zero rows in A and B, plus the longest consecutive run of empty days in B."""
    if date_column not in frame.columns:
        raise ValueError(f"no column {date_column!r}")

    def day_set(w: Window) -> set[pd.Timestamp]:
        sub = _slice(frame, date_column, w)
        if sub.empty:
            return set()
        return set(_dates(sub, date_column).dropna().dt.normalize().unique())

    days_a = pd.date_range(a.start, a.end, freq="D")
    days_b = pd.date_range(b.start, b.end, freq="D")
    present_a = day_set(a)
    present_b = day_set(b)

    empty_a = int(sum(1 for d in days_a if d not in present_a))
    empty_b = 0
    longest_b = 0
    run_b = 0
    for d in days_b:
        if d not in present_b:
            empty_b += 1
            run_b += 1
            if run_b > longest_b:
                longest_b = run_b
        else:
            run_b = 0

    data = {
        "empty_days_a": empty_a,
        "empty_days_b": empty_b,
        "longest_empty_run_b": longest_b,
        "total_days_a": int(len(days_a)),
        "total_days_b": int(len(days_b)),
    }
    text = (
        f"Window A had {empty_a} empty days and window B had {empty_b} empty days, "
        f"with a longest consecutive gap of {longest_b} days in B."
    )
    return {"name": "coverage", "text": text, "data": data}


def year_ago(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    a: Window,
    b: Window,
) -> dict[str, Any]:
    """Same A-to-B revenue change one year earlier; ``available=False`` when data does not reach back far enough."""
    for col in (date_column, value_column):
        if col not in frame.columns:
            raise ValueError(f"no column {col!r}")

    when = _dates(frame, date_column).dropna()
    if when.empty:
        return {
            "name": "year_ago",
            "text": "Year-ago comparison is not available because no valid dates exist.",
            "data": {"available": False},
        }
    a_prev_start = pd.Timestamp(a.start) - pd.DateOffset(years=1)
    a_prev_end = pd.Timestamp(a.end) - pd.DateOffset(years=1)
    b_prev_start = pd.Timestamp(b.start) - pd.DateOffset(years=1)
    b_prev_end = pd.Timestamp(b.end) - pd.DateOffset(years=1)

    if when.min().normalize() > a_prev_start.normalize():
        return {
            "name": "year_ago",
            "text": "Year-ago comparison is not available because the data does not reach back a full year before window A.",
            "data": {"available": False},
        }

    w_a_prev = Window(start=a_prev_start.strftime("%Y-%m-%d"), end=a_prev_end.strftime("%Y-%m-%d"), label="A_prev")
    w_b_prev = Window(start=b_prev_start.strftime("%Y-%m-%d"), end=b_prev_end.strftime("%Y-%m-%d"), label="B_prev")
    ra_prev = _slice(frame, date_column, w_a_prev)
    rb_prev = _slice(frame, date_column, w_b_prev)
    if ra_prev.empty or rb_prev.empty:
        return {
            "name": "year_ago",
            "text": "Year-ago comparison is not available because a prior-year window has no rows.",
            "data": {"available": False},
        }

    rev_a_prev = float(pd.to_numeric(ra_prev[value_column], errors="coerce").fillna(0.0).sum())
    rev_b_prev = float(pd.to_numeric(rb_prev[value_column], errors="coerce").fillna(0.0).sum())
    pct_prev = _pct(rev_a_prev, rev_b_prev)

    ra_cur = _slice(frame, date_column, a)
    rb_cur = _slice(frame, date_column, b)
    rev_a_cur = float(pd.to_numeric(ra_cur[value_column], errors="coerce").fillna(0.0).sum())
    rev_b_cur = float(pd.to_numeric(rb_cur[value_column], errors="coerce").fillna(0.0).sum())
    pct_cur = _pct(rev_a_cur, rev_b_cur)

    data = {
        "available": True,
        "revenue_a_prev": round(rev_a_prev, 2),
        "revenue_b_prev": round(rev_b_prev, 2),
        "revenue_pct_prev": None if pct_prev is None else round(pct_prev, 1),
        "revenue_pct_current": None if pct_cur is None else round(pct_cur, 1),
    }
    text = (
        f"In the same periods a year earlier, revenue changed {_fmt_pct(pct_prev)} "
        f"(from {_fmt_money(rev_a_prev)} to {_fmt_money(rev_b_prev)}), "
        f"compared with {_fmt_pct(pct_cur)} this year."
    )
    return {"name": "year_ago", "text": text, "data": data}


def run_all(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    customer_column: Optional[str] = None,
    by_columns: Sequence[str] = (),
    flag_columns: Sequence[str] = (),
    cost_column: Optional[str] = None,
    days: int = 90,
) -> list[dict[str, Any]]:
    """Run every applicable KPI analysis in fixed order and return evidence items ``E1``, ``E2``, ..."""
    for required in (date_column, value_column):
        if required not in frame.columns:
            raise ValueError(f"no column {required!r}")
    if len(frame) < 2 * FLOOR:
        return []

    a, b = windows(frame, date_column, days=days)
    per = periods(a, b)

    ra_valid = _slice(frame, date_column, a)
    rb_valid = _slice(frame, date_column, b)
    rows_a = int(pd.to_numeric(ra_valid[value_column], errors="coerce").notna().sum())
    rows_b = int(pd.to_numeric(rb_valid[value_column], errors="coerce").notna().sum())
    if rows_a < FLOOR or rows_b < FLOOR:
        too_few = {
            "name": "too_few_rows",
            "text": f"Too few orders to compare: {rows_a} in the earlier period and {rows_b} in the later one.",
            "data": {"rows_a": rows_a, "rows_b": rows_b, "floor": FLOOR},
        }
        return [
            {"id": "E1", "name": per["name"], "text": per["text"], "data": per["data"]},
            {"id": "E2", "name": too_few["name"], "text": too_few["text"], "data": too_few["data"]},
        ]

    cols = set(frame.columns)
    cov = coverage(frame, date_column=date_column, a=a, b=b)
    gap_run = int(cov["data"].get("longest_empty_run_b") or 0)
    raw: list[dict[str, Any]] = [per]

    if customer_column and customer_column in cols:
        rc = revenue_chain(frame, date_column=date_column, value_column=value_column,
                           customer_column=customer_column, a=a, b=b)
        if gap_run >= 7:
            rc["data"]["caution"] = "data_gap"
            rc["data"]["longest_empty_run_b"] = gap_run
            # G5: the caution first, and no driver named (a gap is not a cause); data["main_driver"] stays for a reader
            rc["text"] = (
                f"Caution: the later period has {gap_run} days in a row with no orders, so the change may be missing "
                f"data, not a real drop. {_without_driver(rc['text'])}"
            ).strip()
        raw.append(rc)
        raw.append(repeat_rate(frame, date_column=date_column, customer_column=customer_column, a=a, b=b))
        raw.append(cohort_retention(frame, date_column=date_column, customer_column=customer_column, a=a, b=b))

    for by in by_columns:
        if by and by in cols and by != date_column:
            try:
                raw.append(by_segment(frame, date_column=date_column, value_column=value_column, by=by, a=a, b=b))
            except ValueError:
                continue

    for flag in flag_columns:
        if flag and flag in cols:
            raw.append(flag_share(frame, date_column=date_column, flag_column=flag, a=a, b=b))

    if cost_column and cost_column in cols:
        raw.append(margin(frame, date_column=date_column, value_column=value_column, cost_column=cost_column, a=a, b=b))

    raw.append(cov)
    raw.append(year_ago(frame, date_column=date_column, value_column=value_column, a=a, b=b))

    return [
        {"id": f"E{idx}", "name": item["name"], "text": item["text"], "data": item["data"]}
        for idx, item in enumerate(raw, start=1)
    ]
