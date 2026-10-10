"""Agent trace checks using real message objects and temporary output files."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.observability import AgentTrace


class AgentTraceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.traces_dir = Path(temporary.name)
        directory_patch = patch("core.observability.TRACES_DIR", self.traces_dir)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)

    def test_initial_state_and_chaining(self):
        trace = AgentTrace("bronze", "12345678-rest")
        self.assertEqual(trace.agent_name, "bronze")
        self.assertEqual(trace.run_id, "12345678-rest")
        self.assertEqual(trace.trace["status"], "running")
        self.assertEqual(trace.trace["input"], {})
        self.assertEqual(trace.trace["output"], {})
        self.assertEqual(trace.trace["plan"], "")
        self.assertEqual(trace.trace["tool_calls"], [])
        self.assertEqual(trace.trace["reasoning_steps"], [])
        self.assertIsNone(trace.trace["duration_seconds"])
        timestamp = datetime.fromisoformat(trace.trace["started_at"])
        self.assertEqual(timestamp.utcoffset(), timezone.utc.utcoffset(timestamp))
        self.assertIs(trace.set_input(file="sales.csv"), trace)
        self.assertIs(trace.set_plan("Inspect the columns."), trace)
        self.assertIs(trace.set_output(rows=5), trace)
        self.assertEqual(trace.trace["input"], {"file": "sales.csv"})
        self.assertEqual(trace.trace["plan"], "Inspect the columns.")
        self.assertEqual(trace.trace["output"], {"rows": 5})

    def test_extracts_ordered_messages_and_tool_calls(self):
        trace = AgentTrace("bronze", "run-id")
        tool_call = {"name": "inspect", "args": {"file": "sales.csv"}, "id": "call-1"}
        request = AIMessage(content="", tool_calls=[tool_call])
        messages = [
            SystemMessage(content="Instructions"),
            HumanMessage(content="Inspect sales."),
            request,
            ToolMessage(content='{"rows": 5}', tool_call_id="call-1", name="inspect"),
            AIMessage(content="I will validate the rows."),
            AIMessage(content="Validation finished."),
        ]
        self.assertIs(trace.extract_from_messages(messages), trace)
        self.assertEqual(trace.trace["tool_calls"], request.tool_calls)
        self.assertEqual(trace.trace["plan"], "I will validate the rows.")
        steps = trace.trace["reasoning_steps"]
        self.assertEqual(
            [step["type"] for step in steps],
            ["task_input", "tool_result", "ai_reasoning", "ai_reasoning"],
        )
        self.assertEqual(steps[0]["content"], "Inspect sales.")
        self.assertEqual(steps[1]["tool_call_id"], "call-1")
        self.assertEqual(steps[1]["content"], '{"rows": 5}')

    def test_plan_uses_text_blocks_and_preserves_explicit_plan(self):
        messages = [
            AIMessage(content="  "),
            AIMessage(content=[{"type": "tool_use", "id": "call-1", "name": "inspect", "input": {}}]),
            AIMessage(content=[{"type": "text", "text": "Inspect data."}, "Validate rows."]),
            AIMessage(content="Finished."),
        ]
        trace = AgentTrace("silver", "run-id").extract_from_messages(messages)
        self.assertEqual(trace.trace["plan"], "Inspect data.\nValidate rows.")
        explicit = AgentTrace("silver", "run-id").set_plan("User-defined plan.")
        explicit.extract_from_messages(messages)
        self.assertEqual(explicit.trace["plan"], "User-defined plan.")

    def test_complete_writes_json_duration_and_summary(self):
        with patch("core.observability.time.time", side_effect=[100.0, 102.5]):
            trace = AgentTrace("gold", "12345678-rest").set_output(rows=5)
            summary = StringIO()
            with redirect_stdout(summary):
                trace.complete()
        trace_file = self.traces_dir / "trace_gold_12345678.json"
        saved = json.loads(trace_file.read_text(encoding="utf-8"))
        self.assertEqual(saved, trace.trace)
        self.assertEqual(saved["duration_seconds"], 2.5)
        self.assertEqual(saved["status"], "success")
        self.assertEqual(saved["output"], {"rows": 5})
        self.assertEqual(len(summary.getvalue().splitlines()), 1)
        self.assertIn("gold", summary.getvalue())
        self.assertIn("success", summary.getvalue())

    def test_fail_persists_error_and_partial_trace(self):
        trace = AgentTrace("silver", "failed-run").set_input(file="sales.csv")
        with redirect_stdout(StringIO()):
            trace.fail(ValueError("Invalid data"))
        saved = json.loads(
            (self.traces_dir / "trace_silver_failed-r.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["error"], "Invalid data")
        self.assertEqual(saved["input"], {"file": "sales.csv"})
        self.assertIsInstance(saved["duration_seconds"], float)