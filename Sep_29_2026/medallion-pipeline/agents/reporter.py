"""Reporter Agent — turns the Gold layer into a human-readable HTML report."""

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm import get_llm
from core.audit import AuditLogger
from core.config import REPORTS_DIR
from core.observability import AgentTrace

AGENT_NAME = "reporter"
TOP_ROWS = 20

_SYSTEM_PROMPT = (
    "You are a retail business analyst. Given aggregated Gold-layer data and a business question, "
    "write an executive summary: 3-5 short paragraphs covering the headline answer, notable "
    "patterns or outliers, data caveats (e.g. returns appearing as negative values), and one "
    "recommended next step. Only state facts supported by the numbers given. Plain text, no markdown."
)


def run(
    gold_path: str | Path,
    business_intent: str,
    run_id: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gold_path = Path(gold_path)
    audit = AuditLogger(run_id)
    trace = AgentTrace(AGENT_NAME, run_id).set_input(
        gold_path=str(gold_path), business_intent=business_intent
    )
    audit.log(AGENT_NAME, "started", gold_path=str(gold_path))

    try:
        gold = pd.read_parquet(gold_path)
        top = gold.head(TOP_ROWS)
        response = get_llm(temperature=0.2).invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Business question: {business_intent}\n"
                f"Gold rows: {len(gold)}\nPipeline metrics: {metrics or {}}\n\n"
                f"Top rows:\n{top.to_string(index=False)}"
            )),
        ])
        narrative = response.content if isinstance(response.content, str) else str(response.content)

        report_path = REPORTS_DIR / f"report_{run_id}.html"
        report_path.write_text(_render(business_intent, narrative, top, len(gold), metrics or {}, run_id),
                               encoding="utf-8")

        audit.log(AGENT_NAME, "completed", report_path=str(report_path))
        trace.set_output(report_path=str(report_path), narrative=narrative).complete()
        return {"report_path": str(report_path), "narrative": narrative, "run_id": run_id}

    except Exception as error:
        audit.log(AGENT_NAME, "failed", error=str(error))
        trace.fail(error)
        raise


def _render(intent: str, narrative: str, top: pd.DataFrame, total_rows: int,
            metrics: dict[str, Any], run_id: str) -> str:
    paragraphs = "".join(f"<p>{html.escape(p)}</p>" for p in narrative.split("\n\n") if p.strip())
    metric_items = "".join(
        f"<li><b>{html.escape(str(k).replace('_', ' '))}:</b> {html.escape(str(v))}</li>"
        for k, v in metrics.items() if not isinstance(v, (dict, list))
    )
    table = top.to_html(index=False, border=0, escape=True, classes="data")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Retail Sales Report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#182522}}
h1{{margin-bottom:.2rem}} .meta{{color:#5b6c64;font-size:.9rem}}
table.data{{border-collapse:collapse;width:100%;font-size:.9rem}}
table.data th,table.data td{{padding:6px 10px;border-bottom:1px solid #dce2dc;text-align:right}}
table.data th:first-child,table.data td:first-child{{text-align:left}}
</style></head><body>
<h1>Retail Sales Report</h1>
<p class="meta">Run {html.escape(run_id)} &middot; {generated}</p>
<h2>Business question</h2><p>{html.escape(intent)}</p>
<h2>Summary</h2>{paragraphs}
<h2>Gold results (top {len(top)} of {total_rows})</h2>{table}
<h2>Pipeline metrics</h2><ul>{metric_items}</ul>
</body></html>"""
