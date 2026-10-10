"""Bronze Agent — executes the Bronze STTM rule (raw preservation) for a Landing CSV."""

from pathlib import Path
from typing import Any

from core.observability import AgentTrace
from core.pipeline import create_bronze_stage

AGENT_NAME = "bronze"


def run(csv_path: str | Path, use_llm: bool = False) -> dict[str, Any]:
    csv_path = Path(csv_path)
    trace = AgentTrace(AGENT_NAME, "pending").set_input(csv_path=str(csv_path))
    try:
        result = create_bronze_stage(csv_path, use_llm=use_llm)
        state = result["state"]
        trace.run_id = state.run_id
        trace.trace["run_id"] = state.run_id
        trace.set_output(
            bronze_paths=state.bronze_output_paths, metrics=result["metrics"]
        ).complete()
        return result
    except Exception as error:
        trace.fail(error)
        raise
