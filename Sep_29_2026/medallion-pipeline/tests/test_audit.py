"""Audit logger checks using temporary log files."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import uuid

from core.audit import AuditLogger


class AuditLoggerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.audit_dir = Path(temporary.name)
        directory_patch = patch("core.audit.AUDIT_DIR", self.audit_dir)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)

    def test_generated_run_ids_are_unique_uuid4_values(self):
        first = AuditLogger()
        second = AuditLogger()
        self.assertEqual(uuid.UUID(first.run_id).version, 4)
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual(first.log_file, self.audit_dir / f"{first.run_id}.jsonl")

    def test_missing_and_empty_logs(self):
        logger = AuditLogger("missing-run")
        self.assertEqual(logger.run_id, "missing-run")
        self.assertEqual(logger.log_file, self.audit_dir / "missing-run.jsonl")
        self.assertEqual(logger.get_logs(), [])
        self.assertFalse(logger.log_file.exists())
        logger.log_file.touch()
        self.assertEqual(logger.get_logs(), [])

    def test_append_and_read_json_lines(self):
        logger = AuditLogger("test-run")
        before = datetime.now(timezone.utc)
        logger.log("bronze", "ingest", rows=3, details={"columns": ["name"]})
        logger.log("silver", "clean", message="first line\nsecond line: caf\u00e9")
        after = datetime.now(timezone.utc)

        entries = logger.get_logs()
        self.assertEqual(len(entries), 2)
        lines = logger.log_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual([json.loads(line) for line in lines], entries)
        self.assertEqual(entries[0]["agent"], "bronze")
        self.assertEqual(entries[0]["action"], "ingest")
        self.assertEqual(entries[0]["rows"], 3)
        self.assertEqual(entries[0]["details"], {"columns": ["name"]})
        self.assertEqual(entries[1]["message"], "first line\nsecond line: caf\u00e9")
        for entry in entries:
            self.assertEqual(entry["run_id"], "test-run")
            timestamp = datetime.fromisoformat(entry["timestamp"])
            self.assertEqual(timestamp.utcoffset(), timezone.utc.utcoffset(timestamp))
            self.assertLessEqual(before, timestamp)
            self.assertLessEqual(timestamp, after)

        resumed = AuditLogger("test-run")
        resumed.log("gold", "aggregate")
        self.assertEqual(len(logger.get_logs()), 3)
        self.assertEqual(AuditLogger("other-run").get_logs(), [])

    def test_extra_fields_cannot_replace_audit_metadata(self):
        logger = AuditLogger("real-run")
        logger.log("agent", "action", run_id="other-run", timestamp="invalid")
        entry = logger.get_logs()[0]
        self.assertEqual(entry["run_id"], "real-run")
        self.assertIsNotNone(datetime.fromisoformat(entry["timestamp"]).tzinfo)