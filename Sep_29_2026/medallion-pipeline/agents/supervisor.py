"""Bounded Groq phase supervisor with verified, local transformation tools."""

from typing import Callable

import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from core.config import GROQ_API_KEY, GROQ_MODEL
from core.observability import AgentTrace


def _failure_description(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    error_type = type(error).__name__
    hints = {
        400: "Groq rejected the request or tool call. Check model tool support and request settings.",
        401: "Groq rejected authentication. Check GROQ_API_KEY and restart Streamlit.",
        403: "Groq denied access. Check account permissions.",
        404: "Groq model is unavailable. Set GROQ_MODEL to an accessible model and restart Streamlit.",
        429: "Groq rate or token limit reached. Retry later or reduce batch concurrency.",
    }
    hint = hints.get(status, "Check network connectivity, model settings, and the verified tool result.")
    status_text = f", HTTP {status}" if isinstance(status, int) else ""
    return f"{error_type}{status_text}: {hint}"


def create_groq_model():
    if not GROQ_API_KEY.strip():
        raise ValueError("Set GROQ_API_KEY in the project's .env before enabling Groq agents.")
    model_options = {}
    if GROQ_MODEL.startswith("openai/gpt-oss-"):
        model_options["reasoning_format"] = "hidden"
    return ChatGroq(
        **{
            "model": GROQ_MODEL,
            "api_key": GROQ_API_KEY,
            "temperature": 0,
            "timeout": 60,
            "max_retries": 2,
        },
        **model_options,
    )


def supervise_phase(
    phase: str,
    run_id: str,
    frame: pd.DataFrame,
    transform: Callable[[], tuple[pd.DataFrame, dict]],
    verify: Callable[[pd.DataFrame], None],
    task: str,
) -> tuple[pd.DataFrame, dict]:
    trace = AgentTrace(f"{phase}_supervisor", run_id)
    trace.set_input(phase=phase, rows=len(frame), columns=list(frame.columns), task=task)
    scratchpad = {}

    @tool
    def inspect_schema(goal: str) -> dict:
        """Return the row count and column types of the phase input, without any row data."""
        return {
            "goal": goal,
            "rows": len(frame),
            "schema": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        }

    @tool
    def apply_approved_transformation(goal: str) -> dict:
        """Run the approved fixed transformation rules once and verify the result."""
        if not goal.strip():
            return {"error": "A nonempty goal is required."}
        if "output" in scratchpad:
            return {"status": "already_verified", "rows": len(scratchpad["output"])}
        try:
            output, metrics = transform()
            verify(output)
            scratchpad.update(output=output, metrics=metrics)
            trace.set_plan(goal)
            return {"status": "verified", "rows": len(output), "columns": list(output.columns)}
        except Exception:
            return {"error": "Local transformation or verification failed. Stop and report failure."}

    try:
        agent = create_agent(
            model=create_groq_model(),
            tools=[inspect_schema, apply_approved_transformation],
            system_prompt=(
                "You supervise one medallion phase. Inspect the schema, then call "
                "apply_approved_transformation with a concise goal. Report only verified results. "
                "Tools contain approved fixed rules; do not invent transformations or claim "
                "execution without a tool result. Never request raw rows, credentials, or "
                "filesystem access. A failed transformation must stop the phase."
            ),
        )
        result = agent.invoke(
            {"messages": [{"role": "user", "content": f"Phase: {phase}. Task: {task}"}]},
            config={"recursion_limit": 12},
        )
        trace.extract_from_messages(result["messages"])
        if "output" not in scratchpad:
            raise RuntimeError("Supervisor did not produce a verified transformation result.")
        trace.set_output(
            rows=len(scratchpad["output"]), columns=list(scratchpad["output"].columns)
        )
        trace.complete()
        return scratchpad["output"], scratchpad["metrics"]
    except Exception as error:
        description = _failure_description(error)
        trace.fail("Groq supervisor failed; no phase output was committed. " + description)
        raise RuntimeError(
            f"Groq supervisor failed. {description} See Traces for the phase status."
        ) from None
