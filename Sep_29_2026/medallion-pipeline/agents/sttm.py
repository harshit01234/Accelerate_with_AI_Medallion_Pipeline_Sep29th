"""STTM Agent — turns a data profile and business intent into Silver and Gold mapping rules."""

import json
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import get_llm
from core.audit import AuditLogger
from core.config import STTM_DIR
from core.observability import AgentTrace
from core.pipeline import load_rules

AGENT_NAME = "sttm"
SUPPORTED_AGGREGATIONS = ("sum", "mean", "min", "max", "count")
MAX_PLAN_ATTEMPTS = 3

_SYSTEM_PROMPT = (
    "You are a data engineering expert designing Source-to-Target Mappings for a "
    "Bronze/Silver/Gold medallion pipeline. Given a data profile and a business question, "
    "produce a structured plan. "
    "canonical_values: only for columns whose values are genuinely messy (abbreviations, typos, "
    "inconsistent casing); use lower_snake_case column names and only raw values shown in the profile. "
    "Return at most 10 mappings per column; do not enumerate casing-only duplicates or repeat keys. "
    "Clean forms should use Title Case (e.g. 'Electronics', 'Premium'). "
    "dedup_key_candidates: lower_snake_case columns that uniquely identify a record. "
    "gold_group_by: categorical dimension columns relevant to the business question. "
    "gold_measures: numeric columns to aggregate. "
    "gold_aggregation: one of sum, mean, min, max, count. "
    "Use only column names that exist in the profile (converted to lower_snake_case)."
)


class STTMPlan(BaseModel):
    canonical_values: dict[str, dict[str, str]] = Field(default_factory=dict)
    dedup_key_candidates: list[str] = Field(default_factory=list)
    gold_group_by: list[str] = Field(default_factory=list)
    gold_measures: list[str] = Field(default_factory=list)
    gold_aggregation: str = "sum"
    reasoning: str = ""


def run(
    profile: dict[str, Any],
    business_intent: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Generate run-specific Silver/Gold rules; returns rule dicts and saved file paths."""
    run_id = run_id or uuid.uuid4().hex[:10]
    audit = AuditLogger(run_id)
    trace = AgentTrace(AGENT_NAME, run_id).set_input(
        file_name=profile.get("file_name"), business_intent=business_intent
    )
    audit.log(AGENT_NAME, "started")

    try:
        base_silver, base_gold = load_rules()

        column_summary = "\n".join(
            f"  {col}: unique={info['unique_count']}, null={info['null_pct']}%, "
            f"samples={info['sample_values'][:8]}"
            for col, info in profile["columns"].items()
        )
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"File: {profile['file_name']} | Rows: {profile['row_count']}\n"
                f"Business question: {business_intent}\n"
                f"Profile summary: {profile.get('llm_summary', '')}\n\n"
                f"Columns:\n{column_summary}"
            )),
        ]
        structured_llm = get_llm(temperature=0.0).with_structured_output(STTMPlan)
        plan = None
        for attempt in range(MAX_PLAN_ATTEMPTS):
            attempt_messages = messages
            if attempt:
                attempt_messages = [
                    *messages,
                    HumanMessage(content=(
                        "Retry with a concise valid mapping. Use no more than 10 canonical "
                        "value pairs per column, and return empty mappings when uncertain."
                    )),
                ]
            try:
                candidate = structured_llm.invoke(attempt_messages)
            except Exception:
                continue
            if isinstance(candidate, STTMPlan):
                plan = candidate
                break

        fallback_used = plan is None
        if not isinstance(plan, STTMPlan):
            plan = STTMPlan(
                canonical_values=base_silver.get("canonical_values", {}),
                dedup_key_candidates=base_silver["deduplication"]["key_candidates"],
                gold_group_by=base_gold["default_group_by"],
                gold_measures=base_gold["default_measures"],
                gold_aggregation=base_gold["default_aggregation"],
                reasoning=(
                    "The model did not return valid structured output; repository default "
                    "rules were used."
                ),
            )

        aggregation = plan.gold_aggregation if plan.gold_aggregation in SUPPORTED_AGGREGATIONS else "sum"

        silver_rules = {
            **base_silver,
            "canonical_values": plan.canonical_values,
            "deduplication": {
                **base_silver["deduplication"],
                "key_candidates": plan.dedup_key_candidates
                or base_silver["deduplication"]["key_candidates"],
            },
        }
        gold_rules = {
            **base_gold,
            "default_group_by": plan.gold_group_by,
            "default_measures": plan.gold_measures,
            "default_aggregation": aggregation,
        }

        silver_path = STTM_DIR / f"silver_rules_{run_id}.json"
        gold_path = STTM_DIR / f"gold_rules_{run_id}.json"
        silver_path.write_text(json.dumps(silver_rules, indent=2), encoding="utf-8")
        gold_path.write_text(json.dumps(gold_rules, indent=2), encoding="utf-8")

        audit.log(
            AGENT_NAME, "completed",
            silver_rules_path=str(silver_path), gold_rules_path=str(gold_path),
            reasoning=plan.reasoning, fallback_used=fallback_used,
        )
        trace.set_output(
            silver_rules_path=str(silver_path), gold_rules_path=str(gold_path),
            plan=plan.model_dump(), fallback_used=fallback_used,
        ).complete()

        return {
            "silver_rules": silver_rules,
            "gold_rules": gold_rules,
            "silver_rules_path": str(silver_path),
            "gold_rules_path": str(gold_path),
            "plan": plan.model_dump(),
            "fallback_used": fallback_used,
            "run_id": run_id,
        }

    except Exception as error:
        audit.log(AGENT_NAME, "failed", error=str(error))
        trace.fail(error)
        raise
