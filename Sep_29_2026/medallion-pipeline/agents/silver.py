"""Silver Agent — executes the approved Silver STTM rules against a Bronze artifact."""

from pathlib import Path
from typing import Any

from core.observability import AgentTrace
from core.pipeline import approve_bronze_and_create_silver

AGENT_NAME = "silver"


def run(
    run_id: str,
    bronze_path: str | Path,
    source_file: str | Path,
    approved_by: str,
    silver_rules: dict[str, Any] | None = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    trace = AgentTrace(AGENT_NAME, run_id).set_input(
        bronze_path=str(bronze_path), approved_by=approved_by,
        custom_rules=silver_rules is not None,
    )
    try:
        result = approve_bronze_and_create_silver(
            run_id, bronze_path, source_file, approved_by=approved_by,
            use_llm=use_llm, silver_rules_override=silver_rules,
        )
        trace.set_output(silver_path=result["silver_path"], metrics=result["metrics"]).complete()
        return result
    except Exception as error:
        trace.fail(error)
        raise
