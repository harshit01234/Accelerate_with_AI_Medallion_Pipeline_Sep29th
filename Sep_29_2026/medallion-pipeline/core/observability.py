"""Capture agent messages, stated plans, and tool activity as JSON traces."""

from datetime import datetime, timezone
import json
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from core.config import DATA_DIR


TRACES_DIR = DATA_DIR / "traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)


def _message_text(content: str | list) -> str:
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts).strip()


class AgentTrace:
    def __init__(self, agent_name: str, run_id: str):
        self.agent_name = agent_name
        self.run_id = run_id
        self.start_time = time.time()
        self.trace = {
            "agent": agent_name,
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "input": {},
            "plan": "",
            "tool_calls": [],
            "reasoning_steps": [],
            "output": {},
            "duration_seconds": None,
            "status": "running",
        }

    def set_input(self, **kwargs) -> "AgentTrace":
        self.trace["input"] = kwargs
        return self

    def set_plan(self, plan_str: str) -> "AgentTrace":
        self.trace["plan"] = plan_str
        return self

    def set_output(self, **kwargs) -> "AgentTrace":
        self.trace["output"] = kwargs
        return self

    def extract_from_messages(self, messages) -> "AgentTrace":
        for message in messages:
            if isinstance(message, HumanMessage):
                self.trace["reasoning_steps"].append({
                    "type": "task_input", "content": message.content,
                })
            elif isinstance(message, AIMessage):
                self.trace["tool_calls"].extend(message.tool_calls)
                if message.content:
                    self.trace["reasoning_steps"].append({
                        "type": "ai_reasoning", "content": message.content,
                    })
                text = _message_text(message.content)
                if not self.trace["plan"].strip() and text:
                    self.trace["plan"] = text
            elif isinstance(message, ToolMessage):
                self.trace["reasoning_steps"].append({
                    "type": "tool_result",
                    "tool_call_id": message.tool_call_id,
                    "name": message.name,
                    "content": message.content,
                })
        return self

    def complete(self, status: str = "success") -> None:
        self.trace["duration_seconds"] = time.time() - self.start_time
        self.trace["status"] = status
        trace_file = TRACES_DIR / f"trace_{self.agent_name}_{self.run_id[:8]}.json"
        trace_file.write_text(
            json.dumps(self.trace, indent=2, default=str), encoding="utf-8"
        )
        print(
            f"Agent {self.agent_name!r} run {self.run_id[:8]!r}: {status!r} "
            f"in {self.trace['duration_seconds']:.2f}s"
        )

    def fail(self, error) -> None:
        self.trace["error"] = str(error)
        self.complete(status="failed")