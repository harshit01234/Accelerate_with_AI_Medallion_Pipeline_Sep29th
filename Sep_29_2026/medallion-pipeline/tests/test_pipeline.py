"""Tests for Silver cleaning and Gold aggregation."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from core import pipeline


class PipelineTests(unittest.TestCase):
    def test_run_concurrently_runs_items_on_distinct_workers(self):
        barrier = threading.Barrier(2)
        worker_threads = set()
        thread_lock = threading.Lock()

        def worker(value):
            with thread_lock:
                worker_threads.add(threading.get_ident())
            barrier.wait(timeout=5)
            return value * 2

        results = pipeline.run_concurrently([1, 2], worker, max_workers=2)

        self.assertEqual(results, [2, 4])
        self.assertEqual(len(worker_threads), 2)

    def test_silver_cleans_deduplicates_and_gold_aggregates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            landing = root / "landing"
            bronze = root / "bronze"
            silver = root / "silver"
            gold = root / "gold"
            pending_root = root / "pending"
            pending_bronze = pending_root / "bronze"
            pending_silver = pending_root / "silver"
            for directory in (
                landing,
                bronze,
                silver,
                gold,
                pending_root,
                pending_bronze,
                pending_silver,
            ):
                directory.mkdir()
            source_path = landing / "orders.csv"
            source_path.write_text(
                "Order ID, Category , Net Sales, Order Date\n"
                "o1, Electronics ,10.50,2024-01-01\n"
                "o1, Electronics,10.50,2024-01-01\n"
                "o2,elec.,-2.00,01/02/2024\n"
                ",Home & Kitchen,5.00,2024-01-03\n"
                "o3,Electronics,100.00,2024-04-01\n",
                encoding="utf-8",
            )
            audit_events = []

            class RecordingAuditLogger:
                def __init__(self, run_id):
                    self.run_id = run_id

                def log(self, layer, action, **details):
                    audit_events.append((layer, action, details))

            with (
                patch.object(pipeline, "LANDING_DIR", landing),
                patch.object(pipeline, "BRONZE_DIR", bronze),
                patch.object(pipeline, "SILVER_DIR", silver),
                patch.object(pipeline, "GOLD_DIR", gold),
                patch.object(pipeline, "PENDING_BRONZE_DIR", pending_bronze),
                patch.object(pipeline, "PENDING_SILVER_DIR", pending_silver),
                patch.object(pipeline, "AuditLogger", RecordingAuditLogger),
            ):
                bronze_result = pipeline.create_bronze_stage(source_path)
                bronze_state = bronze_result["state"]
                self.assertEqual(len(list(bronze.glob("*.parquet"))), 0)
                self.assertEqual(len(list(pending_bronze.glob("*.parquet"))), 1)
                silver_result = pipeline.approve_bronze_and_create_silver(
                    bronze_state.run_id,
                    bronze_state.bronze_output_paths[0],
                    source_path,
                    approved_by="tester",
                )
                silver_state = silver_result["state"]
                self.assertEqual(len(list(bronze.glob("*.parquet"))), 1)
                self.assertEqual(len(list(pending_bronze.glob("*.parquet"))), 0)
                self.assertEqual(len(list(silver.glob("*.parquet"))), 0)
                self.assertEqual(len(list(pending_silver.glob("*.parquet"))), 1)
                with self.assertRaisesRegex(ValueError, "not present in Silver"):
                    pipeline.approve_silver_and_create_gold(
                        bronze_state.run_id,
                        silver_state.silver_output_paths[0],
                        source_path,
                        group_by=["missing_column"],
                        measures=["net_sales"],
                        aggregation="sum",
                        approved_by="tester",
                    )
                self.assertEqual(len(list(silver.glob("*.parquet"))), 0)
                self.assertEqual(len(list(pending_silver.glob("*.parquet"))), 1)
                gold_result = pipeline.approve_silver_and_create_gold(
                    bronze_state.run_id,
                    silver_state.silver_output_paths[0],
                    source_path,
                    group_by=["category"],
                    measures=["net_sales"],
                    aggregation="sum",
                    date_column="order_date",
                    year=2024,
                    quarter=1,
                    approved_by="tester",
                )
                self.assertEqual(len(list(silver.glob("*.parquet"))), 1)
                self.assertEqual(len(list(pending_silver.glob("*.parquet"))), 0)

            state = gold_result["state"]
            metrics = {
                **bronze_result["metrics"],
                **silver_result["metrics"],
                **gold_result["metrics"],
            }
            bronze_frame = pd.read_parquet(state.bronze_output_paths[0])
            silver_frame = pd.read_parquet(state.silver_output_paths[0])
            gold_frame = pd.read_parquet(state.gold_output_paths[0]).set_index("category")

            self.assertEqual(bronze_frame.iloc[0, 1], " Electronics ")
            self.assertEqual(metrics["duplicates_removed"], 1)
            self.assertEqual(metrics["silver_rows"], 4)
            self.assertEqual(metrics["gold_input_rows"], 3)
            self.assertEqual(str(silver_frame.loc[0, "order_date"].date()), "2024-01-01")
            self.assertEqual(gold_frame.loc["Electronics", "net_sales_sum"], 8.5)
            self.assertEqual(gold_frame.loc["Electronics", "record_count"], 2)
            self.assertEqual(state.status, "completed")
            self.assertTrue(state.hitl_approved)
            self.assertEqual(
                [(layer, action) for layer, action, _ in audit_events],
                [
                    ("bronze", "stage_started"),
                    ("bronze", "stage_completed"),
                    ("bronze", "approval_requested"),
                    ("bronze", "approval_granted"),
                    ("silver", "stage_started"),
                    ("silver", "stage_completed"),
                    ("silver", "approval_requested"),
                    ("silver", "approval_granted"),
                    ("gold", "stage_started"),
                    ("gold", "stage_failed"),
                    ("silver", "approval_granted"),
                    ("gold", "stage_started"),
                    ("gold", "stage_completed"),
                ],
            )


if __name__ == "__main__":
    unittest.main()