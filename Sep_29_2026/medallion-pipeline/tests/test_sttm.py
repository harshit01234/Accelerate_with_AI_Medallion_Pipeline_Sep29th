"""STTM structured-output failure handling tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agents import sttm


class STTMTests(unittest.TestCase):
    def test_malformed_tool_arguments_fall_back_to_repository_rules(self):
        silver_rules = {
            "canonical_values": {"category": {"elec.": "Electronics"}},
            "deduplication": {"key_candidates": ["order_id"], "keep": "first"},
        }
        gold_rules = {
            "default_group_by": ["category"],
            "default_measures": ["sales"],
            "default_aggregation": "sum",
        }
        model = Mock()
        model.invoke.side_effect = RuntimeError(
            "Failed to parse tool call arguments as JSON"
        )
        llm = Mock()
        llm.with_structured_output.return_value = model
        trace = Mock()
        trace.set_input.return_value = trace
        trace.set_output.return_value = trace

        with tempfile.TemporaryDirectory() as temporary_directory:
            with (
                patch.object(sttm, "STTM_DIR", Path(temporary_directory)),
                patch.object(sttm, "load_rules", return_value=(silver_rules, gold_rules)),
                patch.object(sttm, "get_llm", return_value=llm),
                patch.object(sttm, "AuditLogger"),
                patch.object(sttm, "AgentTrace", return_value=trace),
            ):
                result = sttm.run(
                    {
                        "file_name": "sales.csv",
                        "row_count": 10,
                        "columns": {
                            "category": {
                                "unique_count": 2,
                                "null_pct": 0,
                                "sample_values": ["Electronics", "elec."],
                            }
                        },
                    },
                    "Summarize sales by category",
                    run_id="test-run",
                )
                self.assertTrue(Path(result["silver_rules_path"]).is_file())
                self.assertTrue(Path(result["gold_rules_path"]).is_file())

        self.assertEqual(model.invoke.call_count, sttm.MAX_PLAN_ATTEMPTS)
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["silver_rules"]["canonical_values"], silver_rules["canonical_values"])
        self.assertEqual(result["gold_rules"]["default_measures"], ["sales"])


if __name__ == "__main__":
    unittest.main()
