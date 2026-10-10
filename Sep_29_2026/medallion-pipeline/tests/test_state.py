"""Pipeline state defaults, validation, and serialization checks."""

import unittest

from pydantic import ValidationError

from core.state import PipelineState


class PipelineStateTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(PipelineState().model_dump(), {
            "run_id": "",
            "status": "initialized",
            "uploaded_files": [],
            "business_intent": "",
            "profile_path": "",
            "sttm_bronze_path": "",
            "sttm_silver_path": "",
            "sttm_gold_path": "",
            "hitl_approved": False,
            "bronze_output_paths": [],
            "silver_output_paths": [],
            "gold_output_paths": [],
            "report_path": "",
            "error": None,
        })

    def test_file_lists_are_independent_between_runs(self):
        first = PipelineState()
        second = PipelineState()
        for name in (
            "uploaded_files", "bronze_output_paths",
            "silver_output_paths", "gold_output_paths",
        ):
            with self.subTest(field=name):
                getattr(first, name).append("example-file")
                self.assertEqual(getattr(second, name), [])

    def test_populated_state_json_round_trip(self):
        values = {
            "run_id": "run-123",
            "status": "completed",
            "uploaded_files": ["data/landing/sales.csv"],
            "business_intent": "Which product sold the most?",
            "profile_path": "data/profiles/sales.json",
            "sttm_bronze_path": "data/sttm/bronze.json",
            "sttm_silver_path": "data/sttm/silver.json",
            "sttm_gold_path": "data/sttm/gold.json",
            "hitl_approved": True,
            "bronze_output_paths": ["data/bronze_layer/sales.parquet"],
            "silver_output_paths": ["data/silver_layer/sales.parquet"],
            "gold_output_paths": ["data/gold_layer/sales.parquet"],
            "report_path": "reports/sales.html",
            "error": None,
        }
        state = PipelineState(**values)
        self.assertEqual(state.model_dump(), values)
        self.assertEqual(PipelineState.model_validate_json(state.model_dump_json()), state)
        self.assertEqual(PipelineState(error="Invalid CSV").error, "Invalid CSV")

    def test_invalid_field_types_are_rejected(self):
        for values in (
            {"uploaded_files": "sales.csv"},
            {"bronze_output_paths": [123]},
            {"hitl_approved": "not-a-boolean"},
            {"error": []},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValidationError):
                    PipelineState(**values)

    def test_every_field_has_a_description(self):
        for name, field in PipelineState.model_fields.items():
            with self.subTest(field=name):
                self.assertTrue(field.description)