"""Gold Agent — executes the approved Gold STTM rules against a Silver artifact."""

from pathlib import Path
from typing import Any

from core.observability import AgentTrace
from core.pipeline import approve_silver_and_create_gold

AGENT_NAME = "gold"


def run(
    run_id: str,
    silver_path: str | Path,
    source_file: str | Path,
    approved_by: str,
    group_by: list[str],
    measures: list[str],
    aggregation: str,
    gold_rules: dict[str, Any] | None = None,
    date_column: str | None = None,
    year: int | None = None,
    quarter: int | None = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    trace = AgentTrace(AGENT_NAME, run_id).set_input(
        silver_path=str(silver_path), approved_by=approved_by, group_by=group_by,
        measures=measures, aggregation=aggregation,
    )
    try:
        result = approve_silver_and_create_gold(
            run_id, silver_path, source_file, group_by, measures, aggregation,
            date_column=date_column, year=year, quarter=quarter,
            approved_by=approved_by, use_llm=use_llm, gold_rules_override=gold_rules,
        )
        trace.set_output(gold_path=result["gold_path"], metrics=result["metrics"]).complete()
        return result
    except Exception as error:
        trace.fail(error)
        raise
