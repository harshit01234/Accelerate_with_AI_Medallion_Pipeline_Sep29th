"""Append and retrieve per-run audit events in JSONL format."""

from datetime import datetime, timezone
import json
import uuid

from core.config import AUDIT_DIR


class AuditLogger:
    def __init__(self, run_id: str | None = None):
        self.run_id = str(uuid.uuid4()) if run_id is None else run_id
        self.log_file = AUDIT_DIR / f"{self.run_id}.jsonl"

    def log(self, agent: str, action: str, **kwargs) -> None:
        entry = {
            **kwargs,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "agent": agent,
            "action": action,
        }
        line = json.dumps(entry)
        with self.log_file.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")

    def get_logs(self) -> list[dict]:
        if not self.log_file.exists():
            return []
        with self.log_file.open("r", encoding="utf-8") as log_file:
            return [json.loads(line) for line in log_file]