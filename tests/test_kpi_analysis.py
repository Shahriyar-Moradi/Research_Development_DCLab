"""Tests for dclab_core.kpi_analysis (Home intelligence task T1)."""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core import kpi_analysis as K  # noqa: E402
from dclab_core.change import FLOOR  # noqa: E402

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _two_window_frame(
    *,
    buyers_a: int = 20,
    buyers_b: int = 20,
    orders_per_buyer_a: int = 2,
    orders_per_buyer_b: int = 2,
    value_a: float = 100.0,
    value_b: float = 100.0,
    cost_a: float = 50.0,
    cost_b: float = 50.0,
    start_a: str = "2026-01-02",
    start_b: str = "2026-04-02",
) -> pd.DataFrame:
    """Build a small deterministic orders frame across two exact 90-day windows ending 2026-06-30."""
    rows = []
    oid = 1
    d_a = pd.Timestamp(start_a)
    d_b = pd.Timestamp(start_b)
    for i in range(buyers_a):
        for j in range(orders_per_buyer_a):
            offset = 89 if (i == buyers_a - 1 and j == orders_per_buyer_a - 1) else (i * 3 + j) % 88
            rows.append({
                "order_id": f"A{oid}",
                "customer_id": f"C{i}",
                "order_date": (d_a + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                "order_value": value_a,
                "cost": cost_a,
                "category": "alpha" if i % 2 == 0 else "beta",
                "out_of_stock": False,
            })
            oid += 1
    for i in range(buyers_b):
        for j in range(orders_per_buyer_b):
            offset = 89 if (i == buyers_b - 1 and j == orders_per_buyer_b - 1) else (i * 3 + j) % 88
            rows.append({
                "order_id": f"B{oid}",
                "customer_id": f"C{i}",
                "order_date": (d_b + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                "order_value": value_b,
                "cost": cost_b,
                "category": "alpha" if i % 2 == 0 else "beta",
                "out_of_stock": (i % 4 == 0),
            })
            oid += 1
    return pd.DataFrame(rows)


def _collect_data_tokens(obj) -> tuple[set[float], str]:
    """Collect all numeric values (and string representations) recursively from a data dict."""
    nums: set[float] = set()
    strings: list[str] = []

    def walk(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            if not math.isnan(v) and not math.isinf(v):
                nums.add(float(v))
                nums.add(round(float(v), 0))
                nums.add(round(float(v), 1))
                nums.add(round(float(v), 2))
        elif isinstance(v, str):
            strings.append(v)
        elif isinstance(v, dict):
            for val in v.values():
                walk(val)
        elif isinstance(v, (list, tuple)):
            for item in v:
                walk(item)

    walk(obj)
    return nums, " ".join(strings)


class KpiAnalysisTests(unittest.TestCase):
    def test_revenue_chain_names_order_value_when_only_the_value_fell(self):
        frame = _two_window_frame(value_a=100.0, value_b=80.0)
        a, b = K.windows(frame, "order_date", days=90)
        res = K.revenue_chain(frame, date_column="order_date", value_column="order_value",
                              customer_column="customer_id", a=a, b=b)
        self.assertEqual(res["name"], "revenue_chain")
        self.assertEqual(res["data"]["main_driver"], "order_value")
        self.assertAlmostEqual(res["data"]["revenue_pct"], -20.0, places=1)
        self.assertAlmostEqual(res["data"]["order_value_pct"], -20.0, places=1)
        self.assertAlmostEqual(res["data"]["buyers_pct"], 0.0, places=1)

    def test_revenue_chain_names_buyers_when_only_buyers_fell(self):
        frame = _two_window_frame(buyers_a=20, buyers_b=14, orders_per_buyer_a=2, orders_per_buyer_b=2)
        a, b = K.windows(frame, "order_date", days=90)
        res = K.revenue_chain(frame, date_column="order_date", value_column="order_value",
                              customer_column="customer_id", a=a, b=b)
        self.assertEqual(res["data"]["main_driver"], "buyers")
        self.assertAlmostEqual(res["data"]["buyers_pct"], -30.0, places=1)
        self.assertAlmostEqual(res["data"]["revenue_pct"], -30.0, places=1)

    def test_revenue_chain_says_none_when_revenue_moved_under_three_percent(self):
        frame = _two_window_frame(value_a=100.0, value_b=98.5)
        a, b = K.windows(frame, "order_date", days=90)
        res = K.revenue_chain(frame, date_column="order_date", value_column="order_value",
                              customer_column="customer_id", a=a, b=b)
        self.assertEqual(res["data"]["main_driver"], "none")
        self.assertLess(abs(res["data"]["revenue_pct"]), 3.0)

    def test_the_three_log_changes_add_up_to_the_revenue_log_change(self):
        frame = _two_window_frame(buyers_a=20, buyers_b=16, orders_per_buyer_a=2, orders_per_buyer_b=3,
                                  value_a=100.0, value_b=85.0)
        a, b = K.windows(frame, "order_date", days=90)
        res = K.revenue_chain(frame, date_column="order_date", value_column="order_value",
                              customer_column="customer_id", a=a, b=b)
        d = res["data"]
        total = d["log_buyers"] + d["log_orders_per_buyer"] + d["log_order_value"]
        self.assertAlmostEqual(total, d["log_revenue"], places=6)

    def test_repeat_rate_counts_buyers_with_two_or_more_orders(self):
        rows = []
        # Window B ends 2026-06-30 (2026-04-02 .. 2026-06-30), so A is 2026-01-02 .. 2026-04-01.
        # Window A: 10 buyers, 4 with 2 orders, 6 with 1 order -> 40.0%
        for i in range(10):
            rows.append({"customer_id": f"A{i}", "order_date": "2026-01-10", "order_value": 50.0})
            if i < 4:
                rows.append({"customer_id": f"A{i}", "order_date": "2026-02-10", "order_value": 50.0})
        # Window B: 10 buyers, 7 with 2 orders, 3 with 1 order -> 70.0%
        for i in range(10):
            rows.append({"customer_id": f"B{i}", "order_date": "2026-04-10", "order_value": 50.0})
            if i < 7:
                rows.append({"customer_id": f"B{i}", "order_date": "2026-06-30", "order_value": 50.0})
        frame = pd.DataFrame(rows)
        a, b = K.windows(frame, "order_date", days=90)
        res = K.repeat_rate(frame, date_column="order_date", customer_column="customer_id", a=a, b=b)
        self.assertEqual(res["data"]["repeat_buyers_a"], 4)
        self.assertEqual(res["data"]["buyers_a"], 10)
        self.assertAlmostEqual(res["data"]["rate_a_pct"], 40.0, places=1)
        self.assertEqual(res["data"]["repeat_buyers_b"], 7)
        self.assertAlmostEqual(res["data"]["rate_b_pct"], 70.0, places=1)

    def test_coverage_finds_a_gap_of_empty_days(self):
        # Window B ends 2026-06-30 (90 days: 2026-04-02 .. 2026-06-30).
        # Put rows on every day except a 22-day gap from 2026-05-01 to 2026-05-22.
        dates = pd.date_range("2026-01-01", "2026-06-30", freq="D")
        gap = set(pd.date_range("2026-05-01", "2026-05-22", freq="D"))
        kept = [d for d in dates if d not in gap]
        frame = pd.DataFrame({
            "order_date": [d.strftime("%Y-%m-%d") for d in kept],
            "order_value": [100.0] * len(kept),
        })
        a, b = K.windows(frame, "order_date", days=90)
        res = K.coverage(frame, date_column="order_date", a=a, b=b)
        self.assertEqual(res["data"]["empty_days_a"], 0)
        self.assertEqual(res["data"]["empty_days_b"], 22)
        self.assertEqual(res["data"]["longest_empty_run_b"], 22)

    def test_year_ago_is_not_available_on_short_data(self):
        frame = _two_window_frame()  # only ~6 months
        a, b = K.windows(frame, "order_date", days=90)
        res = K.year_ago(frame, date_column="order_date", value_column="order_value", a=a, b=b)
        self.assertFalse(res["data"]["available"])

    def test_run_all_gives_ids_in_order_and_skips_what_has_no_column(self):
        frame = _two_window_frame(value_a=100.0, value_b=80.0, cost_a=40.0, cost_b=55.0)
        # Missing optional columns are silently skipped
        items = K.run_all(
            frame,
            date_column="order_date",
            value_column="order_value",
            customer_column="customer_id",
            by_columns=("category", "nonexistent_segment"),
            flag_columns=("out_of_stock", "nonexistent_flag"),
            cost_column="cost",
            days=90,
        )
        self.assertEqual([e["id"] for e in items], [f"E{i}" for i in range(1, len(items) + 1)])
        names = [e["name"] for e in items]
        self.assertEqual(names, [
            "periods",
            "revenue_chain",
            "repeat_rate",
            "cohort_retention",
            "by_segment:category",
            "flag_share:out_of_stock",
            "margin",
            "coverage",
            "year_ago",
        ])

        # Without optional columns, periods, coverage, and year_ago run
        minimal = K.run_all(frame[["order_date", "order_value"]], date_column="order_date", value_column="order_value")
        self.assertEqual([e["id"] for e in minimal], ["E1", "E2", "E3"])
        self.assertEqual([e["name"] for e in minimal], ["periods", "coverage", "year_ago"])

        # Tiny frame under 2 * FLOOR returns []
        tiny = frame.head(2 * FLOOR - 1)
        self.assertEqual(K.run_all(tiny, date_column="order_date", value_column="order_value"), [])

        # Missing required columns raises ValueError
        with self.assertRaises(ValueError):
            K.run_all(frame, date_column="missing_date", value_column="order_value")
        with self.assertRaises(ValueError):
            K.run_all(frame, date_column="order_date", value_column="missing_val")

    def test_every_number_in_a_text_is_in_its_data(self):
        frame = _two_window_frame(buyers_a=20, buyers_b=15, value_a=100.0, value_b=80.0, cost_a=40.0, cost_b=50.0)
        # Add a year-earlier copy so year_ago is available too
        older = frame.copy()
        older["order_date"] = (pd.to_datetime(older["order_date"]) - pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
        full = pd.concat([older, frame], ignore_index=True)

        items = K.run_all(
            full,
            date_column="order_date",
            value_column="order_value",
            customer_column="customer_id",
            by_columns=("category",),
            flag_columns=("out_of_stock",),
            cost_column="cost",
            days=90,
        )
        self.assertGreaterEqual(len(items), 8)
        for item in items:
            with self.subTest(evidence=item["name"]):
                nums, text_fields = _collect_data_tokens(item["data"])
                # Remove known string identifiers from text (e.g., cohort YYYY-MM present verbatim in data)
                cleaned = item["text"]
                for token in text_fields.split():
                    if token:
                        cleaned = cleaned.replace(token, " ")
                found = NUM_RE.findall(cleaned)
                for raw in found:
                    val = float(raw)
                    matched = any(abs(val - d) <= 1e-6 or abs(abs(val) - abs(d)) <= 1e-6 for d in nums)
                    self.assertTrue(
                        matched,
                        f"Number {raw!r} in text {item['text']!r} not found in data {item['data']!r}",
                    )

    def test_the_first_evidence_states_both_periods_with_their_dates(self):
        frame = _two_window_frame()
        items = K.run_all(
            frame,
            date_column="order_date",
            value_column="order_value",
            customer_column="customer_id",
            days=90,
        )
        first = items[0]
        self.assertEqual(first["id"], "E1")
        self.assertEqual(first["name"], "periods")
        self.assertIn("2026-01-02", first["text"])
        self.assertIn("2026-04-01", first["text"])
        self.assertIn("2026-04-02", first["text"])
        self.assertIn("2026-06-30", first["text"])

    def test_one_order_in_a_period_gives_too_few_rows_and_no_percentages(self):
        rows = [
            {"order_id": f"A{i}", "customer_id": f"C{i}", "order_date": "2026-02-01", "order_value": 100.0}
            for i in range(20)
        ]
        rows.append({"order_id": "B1", "customer_id": "C0", "order_date": "2026-06-30", "order_value": 3773.0})
        frame = pd.DataFrame(rows)
        items = K.run_all(
            frame,
            date_column="order_date",
            value_column="order_value",
            customer_column="customer_id",
            days=90,
        )
        self.assertEqual([e["name"] for e in items], ["periods", "too_few_rows"])
        self.assertNotIn("%", items[1]["text"])
        self.assertEqual(items[1]["data"]["rows_b"], 1)

    def test_a_stray_future_date_gives_too_few_rows(self):
        frame = _two_window_frame()
        stray = pd.DataFrame([{
            "order_id": "Z1",
            "customer_id": "C0",
            "order_date": "2099-01-15",
            "order_value": 100.0,
            "cost": 50.0,
            "category": "alpha",
            "out_of_stock": False,
        }])
        combined = pd.concat([frame, stray], ignore_index=True)
        items = K.run_all(
            combined,
            date_column="order_date",
            value_column="order_value",
            customer_column="customer_id",
            days=90,
        )
        self.assertEqual([e["name"] for e in items], ["periods", "too_few_rows"])
        self.assertEqual(items[1]["data"]["rows_a"], 0)
        self.assertEqual(items[1]["data"]["rows_b"], 1)

    def test_guest_orders_that_stop_are_named_as_the_driver(self):
        frame = _two_window_frame(buyers_a=20, buyers_b=20, orders_per_buyer_a=2, orders_per_buyer_b=2, value_a=100.0, value_b=100.0)
        # Add 20 guest orders in window A (~33% of A rows / revenue) and 0 guest orders in window B
        guest_rows = [
            {
                "order_id": f"G{i}",
                "customer_id": None,
                "order_date": (pd.Timestamp("2026-01-10") + pd.Timedelta(days=i * 3)).strftime("%Y-%m-%d"),
                "order_value": 100.0,
                "cost": 50.0,
                "category": "alpha",
                "out_of_stock": False,
            }
            for i in range(20)
        ]
        full = pd.concat([frame, pd.DataFrame(guest_rows)], ignore_index=True)
        a, b = K.windows(full, "order_date", days=90)
        res = K.revenue_chain(full, date_column="order_date", value_column="order_value", customer_column="customer_id", a=a, b=b)
        self.assertEqual(res["data"]["main_driver"], "orders_without_customer")
        self.assertEqual(res["data"]["without_customer"]["rows_a"], 20)
        self.assertEqual(res["data"]["without_customer"]["rows_b"], 0)
        self.assertIn("no customer id", res["text"])

    def test_total_revenue_counts_orders_without_a_customer(self):
        frame = _two_window_frame(buyers_a=10, buyers_b=10, orders_per_buyer_a=2, orders_per_buyer_b=2, value_a=100.0, value_b=100.0)
        # Customer revenue is 2000 in A and 2000 in B. Add 1000 guest revenue in A -> total A=3000, B=2000 (-33.3%).
        guest_rows = [
            {
                "order_id": f"G{i}",
                "customer_id": None,
                "order_date": "2026-02-01",
                "order_value": 100.0,
                "cost": 50.0,
                "category": "alpha",
                "out_of_stock": False,
            }
            for i in range(10)
        ]
        full = pd.concat([frame, pd.DataFrame(guest_rows)], ignore_index=True)
        a, b = K.windows(full, "order_date", days=90)
        res = K.revenue_chain(full, date_column="order_date", value_column="order_value", customer_column="customer_id", a=a, b=b)
        self.assertAlmostEqual(res["data"]["revenue_a"], 3000.0, places=2)
        self.assertAlmostEqual(res["data"]["revenue_b"], 2000.0, places=2)
        self.assertAlmostEqual(res["data"]["revenue_change_pct"], -33.3, places=1)
        self.assertIn("-33.3%", res["text"])



class DataGapTextTests(unittest.TestCase):
    def test_a_data_gap_text_leads_with_the_caution_and_names_no_driver(self):
        """G5: the text said "main driver: orders per buyer. Caution: ... missing data", a cause first and the gap after."""
        from dclab_core.replicas import orders_decline as OD

        rep = OD.generate("data_gap", seed=1)
        out = K.run_all(rep.orders, date_column="order_date", value_column="order_value", customer_column="customer_id")
        [rc] = [e for e in out if e["name"] == "revenue_chain"]
        self.assertEqual(rc["data"]["caution"], "data_gap")
        self.assertTrue(rc["text"].startswith("Caution: the later period has "), rc["text"])
        self.assertNotIn("main driver", rc["text"])
        self.assertIn("Revenue changed", rc["text"])
        self.assertIn(rc["data"]["main_driver"], ("none", "buyers", "orders_per_buyer", "order_value", "orders_without_customer"))

if __name__ == "__main__":
    unittest.main()
