"""Data Profiler Agent — profiles a CSV file and produces a machine-readable JSON report."""

import json
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm import get_llm
from core.audit import AuditLogger
from core.config import PROFILES_DIR
from core.observability import AgentTrace

AGENT_NAME = "data_profiler"

_SYSTEM_PROMPT = (
    "You are a senior data quality analyst. Given a CSV column summary and a business question, "
    "write a concise data profile: identify each column's role (ID, date, category, numeric measure), "
    "flag quality concerns (high nulls, inconsistent values, mixed types), and note which columns "
    "are likely dimensions vs measures for analytics. "
    "Reply in 4-6 sentences, plain text, no bullet points or markdown."
)


def _profile_column(series: pd.Series, total_rows: int) -> dict[str, Any]:
    null_count = int(series.isna().sum())
    non_null = series.dropna()
    return {
        "dtype_pandas": str(series.dtype),
        "null_count": null_count,
        "null_pct": round(null_count / total_rows * 100, 2) if total_rows else 0.0,
        "unique_count": int(series.nunique(dropna=True)),
        "sample_values": non_null.astype(str).unique()[:10].tolist(),
    }


def _compute_profile(csv_path: Path) -> dict[str, Any]:
    df = pd.read_csv(csv_path, dtype="string", keep_default_na=False, na_filter=False)
    df = df.replace("", pd.NA)
    total = len(df)
    return {
        "file_name": csv_path.name,
        "row_count": total,
        "column_count": len(df.columns),
        "columns": {col: _profile_column(df[col], total) for col in df.columns},
    }


def run(
    csv_path: str | Path,
    business_intent: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Profile a landing CSV and return the profile dict plus its saved JSON path."""
    csv_path = Path(csv_path)
    run_id = run_id or uuid.uuid4().hex[:10]
    audit = AuditLogger(run_id)
    trace = AgentTrace(AGENT_NAME, run_id).set_input(
        csv_path=str(csv_path), business_intent=business_intent
    )
    audit.log(AGENT_NAME, "started", csv_path=str(csv_path))

    try:
        profile = _compute_profile(csv_path)

        column_summary = "\n".join(
            f"  {col}: unique={info['unique_count']}, null={info['null_pct']}%, "
            f"samples={info['sample_values'][:5]}"
            for col, info in profile["columns"].items()
        )
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"File: {profile['file_name']} | Rows: {profile['row_count']} "
                f"| Columns: {profile['column_count']}\n"
                f"Business question: {business_intent}\n\n"
                f"Column summary:\n{column_summary}"
            )),
        ]
        response = get_llm(temperature=0.0).invoke(messages)
        llm_summary = response.content if isinstance(response.content, str) else str(response.content)

        profile["llm_summary"] = llm_summary
        profile["business_intent"] = business_intent
        profile["run_id"] = run_id

        profile_path = PROFILES_DIR / f"profile_{csv_path.stem}_{run_id}.json"
        profile_path.write_text(json.dumps(profile, indent=2, default=str), encoding="utf-8")

        audit.log(AGENT_NAME, "completed", profile_path=str(profile_path))
        trace.set_output(profile_path=str(profile_path), llm_summary=llm_summary).complete()

        return {"profile": profile, "profile_path": str(profile_path), "run_id": run_id}

    except Exception as error:
        audit.log(AGENT_NAME, "failed", error=str(error))
        trace.fail(error)
        raise
