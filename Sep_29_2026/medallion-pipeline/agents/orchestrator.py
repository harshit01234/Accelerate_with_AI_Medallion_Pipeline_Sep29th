"""Orchestrator Agent — runs Profiler -> STTM -> Bronze -> Silver -> Gold -> Reporter.

Human approval gates sit before Silver and before Gold. Pass a callable
`approve(stage, details) -> bool` to make them interactive; the default
auto-approves, which is only appropriate for scripted or test runs.
"""

import uuid
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from agents import bronze, gold, profiler, reporter, silver, sttm
from core.audit import AuditLogger
from core.observability import AgentTrace

AGENT_NAME = "orchestrator"
ApprovalGate = Callable[[str, dict[str, Any]], bool]


class ApprovalDenied(RuntimeError):
    pass


def _auto_approve(stage: str, details: dict[str, Any]) -> bool:
    return True


def _choose_gold_config(silver_frame: pd.DataFrame, gold_rules: dict[str, Any]) -> dict[str, Any]:
    numeric = [c for c in silver_frame.columns if pd.api.types.is_numeric_dtype(silver_frame[c])]
    dates = [c for c in silver_frame.columns if pd.api.types.is_datetime64_any_dtype(silver_frame[c])]
    dimensions = [c for c in silver_frame.columns if c not in numeric and c not in dates]

    group_by = [c for c in gold_rules["default_group_by"] if c in dimensions]
    if not group_by:
        group_by = [c for c in dimensions if not c.endswith(("_id", "_code"))][:1]
    measures = [c for c in gold_rules["default_measures"] if c in numeric]
    if not measures:
        measures = numeric[:3]
    aggregation = gold_rules["default_aggregation"]
    if aggregation not in gold_rules["supported_aggregations"]:
        aggregation = "sum"
    return {"group_by": group_by, "measures": measures, "aggregation": aggregation}


def run(
    csv_path: str | Path,
    business_intent: str,
    approver: str,
    approve: ApprovalGate = _auto_approve,
) -> dict[str, Any]:
    if not approver.strip():
        raise ValueError("An approver name is required.")
    csv_path = Path(csv_path).resolve(strict=True)
    workflow_id = uuid.uuid4().hex[:10]
    trace = AgentTrace(AGENT_NAME, workflow_id).set_input(
        csv_path=str(csv_path), business_intent=business_intent, approver=approver
    )
    steps: list[str] = []

    try:
        profile_result = profiler.run(csv_path, business_intent, run_id=workflow_id)
        steps.append("profiler")
        sttm_result = sttm.run(profile_result["profile"], business_intent, run_id=workflow_id)
        steps.append("sttm")

        bronze_result = bronze.run(csv_path)
        steps.append("bronze")
        run_id = bronze_result["state"].run_id
        audit = AuditLogger(run_id)
        audit.log(AGENT_NAME, "workflow_linked", workflow_id=workflow_id,
                  profile_path=profile_result["profile_path"],
                  silver_rules_path=sttm_result["silver_rules_path"],
                  gold_rules_path=sttm_result["gold_rules_path"])

        if not approve("silver", {"run_id": run_id, "plan": sttm_result["plan"],
                                  "bronze": bronze_result["metrics"]}):
            audit.log(AGENT_NAME, "approval_denied", stage="silver")
            raise ApprovalDenied("Silver stage was not approved.")
        silver_result = silver.run(
            run_id, bronze_result["state"].bronze_output_paths[0], csv_path,
            approved_by=approver, silver_rules=sttm_result["silver_rules"],
        )
        steps.append("silver")

        gold_config = _choose_gold_config(
            pd.read_parquet(silver_result["silver_path"]), sttm_result["gold_rules"]
        )
        if not approve("gold", {"run_id": run_id, "silver": silver_result["metrics"],
                                "gold_config": gold_config}):
            audit.log(AGENT_NAME, "approval_denied", stage="gold")
            raise ApprovalDenied("Gold stage was not approved.")
        gold_result = gold.run(
            run_id, silver_result["silver_path"], csv_path, approved_by=approver,
            gold_rules=sttm_result["gold_rules"], **gold_config,
        )
        steps.append("gold")

        report_result = reporter.run(
            gold_result["gold_path"], business_intent, run_id,
            metrics={**bronze_result["metrics"], **silver_result["metrics"],
                     **gold_result["metrics"]},
        )
        steps.append("reporter")

        state = gold_result["state"]
        state.business_intent = business_intent
        state.profile_path = profile_result["profile_path"]
        state.sttm_silver_path = sttm_result["silver_rules_path"]
        state.sttm_gold_path = sttm_result["gold_rules_path"]
        state.report_path = report_result["report_path"]

        trace.set_output(run_id=run_id, steps=steps, report_path=report_result["report_path"]).complete()
        return {"run_id": run_id, "workflow_id": workflow_id, "state": state,
                "report_path": report_result["report_path"], "steps": steps}

    except Exception as error:
        trace.set_output(steps_completed=steps)
        trace.fail(error)
        raise
