"""Offline tests of Supervisor tools, verification, and configuration."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd
from langchain_core.messages import AIMessage

from agents import supervisor


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.trace_dir = Path(temporary.name)
        directory_patch = patch("core.observability.TRACES_DIR", self.trace_dir)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)

    def test_missing_key_is_rejected(self):
        with patch.object(supervisor, "GROQ_API_KEY", ""):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                supervisor.create_groq_model()

    def test_gpt_oss_model_excludes_reasoning(self):
        with (
            patch.object(supervisor, "GROQ_API_KEY", "test-key"),
            patch.object(supervisor, "GROQ_MODEL", "openai/gpt-oss-20b"),
            patch.object(supervisor, "ChatGroq") as model_class,
        ):
            supervisor.create_groq_model()
        self.assertEqual(model_class.call_args.kwargs["reasoning_format"], "hidden")

    def test_provider_error_reports_status_without_raw_secret(self):
        error = RuntimeError("secret-provider-response")
        error.status_code = 404
        description = supervisor._failure_description(error)
        self.assertIn("HTTP 404", description)
        self.assertIn("model is unavailable", description)
        self.assertNotIn("secret-provider-response", description)

    def test_agent_tools_execute_once_and_verify(self):
        source = pd.DataFrame({"value": [1, 2]})
        transform = Mock(return_value=(source.copy(), {"rows": 2}))
        verify = Mock()

        def fake_agent(**arguments):
            tools = {item.name: item for item in arguments["tools"]}

            def invoke(*args, **kwargs):
                schema = tools["inspect_schema"].invoke({"goal": "Inspect column types"})
                self.assertNotIn("data", schema)
                tools["apply_approved_transformation"].invoke({"goal": "Preserve raw values"})
                tools["apply_approved_transformation"].invoke({"goal": "Confirm raw preservation"})
                return {"messages": [AIMessage(content="Verified transformation completed.")]}

            return Mock(invoke=invoke)

        with (
            patch.object(supervisor, "create_groq_model", return_value=Mock()),
            patch.object(supervisor, "create_agent", side_effect=fake_agent),
        ):
            output, metrics = supervisor.supervise_phase(
                "bronze", "test-run", source, transform, verify, "Preserve source"
            )
        pd.testing.assert_frame_equal(output, source)
        self.assertEqual(metrics, {"rows": 2})
        transform.assert_called_once()
        verify.assert_called_once()
        saved_trace = json.loads(next(self.trace_dir.glob("*.json")).read_text())
        self.assertEqual(saved_trace["status"], "success")

    def test_no_tool_call_cannot_claim_success(self):
        fake_agent = Mock()
        fake_agent.invoke.return_value = {"messages": [AIMessage(content="Done") ]}
        with (
            patch.object(supervisor, "create_groq_model", return_value=Mock()),
            patch.object(supervisor, "create_agent", return_value=fake_agent),
        ):
            with self.assertRaisesRegex(RuntimeError, "Groq supervisor failed"):
                supervisor.supervise_phase(
                    "gold", "test-run", pd.DataFrame({"value": [1]}), Mock(), Mock(), "Aggregate"
                )
        saved_trace = json.loads(next(self.trace_dir.glob("*.json")).read_text())
        self.assertEqual(saved_trace["status"], "failed")

    def test_failed_verification_cannot_return_output(self):
        source = pd.DataFrame({"value": [1]})

        def fake_agent(**arguments):
            transform_tool = next(
                item for item in arguments["tools"]
                if item.name == "apply_approved_transformation"
            )

            def invoke(*args, **kwargs):
                result = transform_tool.invoke({"goal": "Apply approved rules"})
                self.assertIn("error", result)
                return {"messages": [AIMessage(content="Transformation failed.")]}

            return Mock(invoke=invoke)

        with (
            patch.object(supervisor, "create_groq_model", return_value=Mock()),
            patch.object(supervisor, "create_agent", side_effect=fake_agent),
        ):
            with self.assertRaisesRegex(RuntimeError, "Groq supervisor failed"):
                supervisor.supervise_phase(
                    "silver", "test-run", source,
                    Mock(return_value=(source.copy(), {})),
                    Mock(side_effect=ValueError("Invalid output")), "Clean"
                )