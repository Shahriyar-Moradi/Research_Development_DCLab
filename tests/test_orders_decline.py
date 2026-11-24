"""Tests for dclab_core.replicas.orders_decline (Home intelligence task T2)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dclab_core import kpi_analysis as K  # noqa: E402
from dclab_core.replicas import orders_decline as OD  # noqa: E402


def _evidence_by_name(items: list[dict]) -> dict[str, dict]:
    return {item["name"]: item for item in items}


def _run(replica: OD.Replica) -> dict[str, dict]:
    items = K.run_all(
        replica.orders,
        date_column="order_date",
        value_column="order_value",
        customer_column="customer_id",
        by_columns=("category",),
        flag_columns=("out_of_stock",),
        cost_column="cost",
        days=90,
    )
    return _evidence_by_name(items)


class OrdersDeclineTests(unittest.TestCase):
    def test_order_value_cause(self):
        rep = OD.generate("order_value", seed=1)
        ev = _run(rep)
        self.assertEqual(ev["revenue_chain"]["data"]["main_driver"], "order_value")

    def test_repeat_purchases_cause(self):
        rep = OD.generate("repeat_purchases", seed=1)
        ev = _run(rep)
        self.assertEqual(ev["revenue_chain"]["data"]["main_driver"], "orders_per_buyer")
        lowest = ev["cohort_retention"]["data"]["lowest_cohort"]
        self.assertIn(lowest, rep.key["planted_cohorts"])

    def test_stockouts_cause(self):
        rep = OD.generate("stockouts", seed=1)
        ev = _run(rep)
        fs = ev["flag_share:out_of_stock"]["data"]
        self.assertGreater(fs["share_b_pct"], fs["share_a_pct"])
        seg = ev["by_segment:category"]["data"]
        self.assertEqual(seg["top"][0]["segment"], rep.key["planted_category"])

    def test_margin_cause(self):
        rep = OD.generate("margin", seed=1)
        ev = _run(rep)
        self.assertEqual(ev["revenue_chain"]["data"]["main_driver"], "none")
        self.assertLess(ev["margin"]["data"]["margin_pct"], -10.0)

    def test_seasonal_only_cause(self):
        rep = OD.generate("seasonal_only", seed=1)
        ev = _run(rep)
        ya = ev["year_ago"]["data"]
        self.assertTrue(ya["available"])
        self.assertLessEqual(abs(ya["revenue_pct_prev"] - ya["revenue_pct_current"]), 5.0)

    def test_no_change_cause(self):
        rep = OD.generate("no_change", seed=1)
        ev = _run(rep)
        self.assertEqual(ev["revenue_chain"]["data"]["main_driver"], "none")

    def test_data_gap_cause(self):
        rep = OD.generate("data_gap", seed=1)
        ev = _run(rep)
        self.assertGreaterEqual(ev["coverage"]["data"]["longest_empty_run_b"], 20)
        self.assertEqual(ev["revenue_chain"]["data"].get("caution"), "data_gap")
        self.assertIn("Caution:", ev["revenue_chain"]["text"])

    def test_the_same_seed_gives_the_same_table(self):
        r1 = OD.generate("order_value", seed=7)
        r2 = OD.generate("order_value", seed=7)
        self.assertTrue(r1.orders.equals(r2.orders))
        self.assertEqual(r1.key, r2.key)

    def test_the_pack_folder_never_holds_the_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            columns_payloads: list[str] = []
            for cause in OD.CAUSES:
                rep = OD.generate(cause, seed=2)
                pack_dir = root / f"pack_{cause}"
                key_dir = root / f"key_{cause}"
                with self.assertRaises(ValueError):
                    OD.save(rep, pack_dir, pack_dir)
                OD.save(rep, pack_dir, key_dir)
                self.assertTrue((pack_dir / "orders.csv").is_file())
                self.assertTrue((pack_dir / "columns.json").is_file())
                self.assertTrue((key_dir / "key.json").is_file())
                saved_key = json.loads((key_dir / "key.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_key["cause"], cause)
                col_text = (pack_dir / "columns.json").read_text(encoding="utf-8")
                columns_payloads.append(col_text)
                self.assertNotIn("cause", col_text.lower())
                self.assertNotIn("planted", col_text.lower())
                # For every cause whose name is not itself one of the table's schema columns,
                # verify no file in pack_dir contains the cause's name.
                if cause not in set(rep.orders.columns):
                    for path in pack_dir.rglob("*"):
                        if path.is_file():
                            self.assertNotIn(cause.lower(), path.read_text(encoding="utf-8").lower())
            # columns.json must be identical regardless of which cause was planted.
            self.assertEqual(len(set(columns_payloads)), 1)


if __name__ == "__main__":
    unittest.main()
