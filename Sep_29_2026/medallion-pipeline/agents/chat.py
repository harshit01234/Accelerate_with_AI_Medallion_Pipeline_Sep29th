"""Chat agent — the LLM writes read-only SQL over Silver tables, runs it, and explains the result."""

import re
from pathlib import Path

import duckdb
import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from agents.llm import get_llm

MAX_RESULT_ROWS = 50
MAX_TOOL_STEPS = 6
HISTORY_TURNS = 6
SAMPLE_VALUES = 12
RUN_ID_SUFFIX = re.compile(r"_[0-9a-f]{10}$")

_SYSTEM_PROMPT = (
    "You are a retail data analyst inside a medallion pipeline dashboard. You answer questions "
    "by querying the tables listed below with the run_sql tool (DuckDB SQL, SELECT only). "
    "Always compute answers with run_sql; never say the data is missing if a query over these "
    "tables can produce it. Text columns may contain inconsistent casing or spelling, so "
    "normalize with LOWER(TRIM(col)) when grouping or filtering and say so if variants exist. "
    "Rows with negative quantity or total_amount are returns; mention how you treated them. "
    "If a query errors, fix it and retry. Finish with a short plain-text answer that quotes the "
    "exact figures from the query results. total_amount-style columns are currency, not units."
)


def table_name(path: Path, taken: set[str]) -> str:
    base = RUN_ID_SUFFIX.sub("", path.stem)
    name = base if base not in taken else path.stem
    taken.add(name)
    return name


def load_tables(paths: list[Path]) -> dict[str, pd.DataFrame]:
    taken: set[str] = set()
    return {table_name(path, taken): pd.read_parquet(path) for path in paths}


def describe_tables(tables: dict[str, pd.DataFrame]) -> str:
    sections = []
    for name, frame in tables.items():
        lines = [f"TABLE {name} ({len(frame)} rows)"]
        for column, dtype in frame.dtypes.items():
            line = f"  {column} {dtype}"
            if not pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_datetime64_any_dtype(dtype):
                values = frame[column].dropna().astype(str).unique()[:SAMPLE_VALUES]
                line += f" e.g. {list(values)}"
            lines.append(line)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    for name, frame in tables.items():
        connection.register(name, frame)
    connection.execute("SET enable_external_access = false")
    connection.execute("SET lock_configuration = true")
    return connection


def run_query(connection: duckdb.DuckDBPyConnection, sql: str) -> str:
    statement = sql.strip().rstrip(";").strip()
    if ";" in statement or not re.match(r"(?is)^(select|with)\b", statement):
        return "error: only a single SELECT statement is allowed."
    try:
        result = connection.execute(statement).fetchdf()
    except Exception as error:
        return f"error: {str(error).splitlines()[0]}"
    note = f"\n(showing first {MAX_RESULT_ROWS} of {len(result)} rows)" if len(result) > MAX_RESULT_ROWS else ""
    return result.head(MAX_RESULT_ROWS).to_string(index=False) + note


@tool
def run_sql(query: str) -> str:
    """Run one read-only DuckDB SELECT query over the listed tables and return the result rows."""
    raise NotImplementedError("Executed by the chat loop, which owns the connection.")


def answer(question: str, history: list[dict], tables: dict[str, pd.DataFrame]) -> tuple[str, list[str]]:
    """Return (answer text, SQL queries that were run)."""
    connection = _connect(tables)
    messages = [SystemMessage(content=f"{_SYSTEM_PROMPT}\n\nTABLES:\n{describe_tables(tables)}")]
    for turn in history[-HISTORY_TURNS * 2:]:
        message_class = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(message_class(content=turn["content"]))
    messages.append(HumanMessage(content=question))

    llm = get_llm(temperature=0.0).bind_tools([run_sql])
    queries: list[str] = []
    for _ in range(MAX_TOOL_STEPS):
        response = llm.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return _text(response), queries
        for call in response.tool_calls:
            sql = str(call["args"].get("query", ""))
            queries.append(sql)
            messages.append(ToolMessage(content=run_query(connection, sql), tool_call_id=call["id"]))
    return "I could not finish the analysis within the allowed number of query steps.", queries


def _text(response: AIMessage) -> str:
    if isinstance(response.content, str):
        return response.content.strip()
    return "\n".join(
        block.get("text", "") for block in response.content if isinstance(block, dict)
    ).strip()
