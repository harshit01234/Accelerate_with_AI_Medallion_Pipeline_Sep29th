"""Streamlit dashboard for inspecting medallion pipeline artifacts."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agents import profiler, sttm
from core.config import AUDIT_DIR, BRONZE_DIR, DATA_DIR, GOLD_DIR, GROQ_API_KEY, GROQ_MODEL, LANDING_DIR, SILVER_DIR
from core.pipeline import (
    approve_bronze_and_create_silver,
    approve_silver_and_create_gold,
    create_bronze_stage,
    load_rules,
    run_concurrently,
)


APP_TITLE = "Medallion Pipeline"
NO_DATE_FILTER = "No date filter"
ASK_DATA_VIEW = "Ask the data"

st.set_page_config(page_title=APP_TITLE, page_icon="◈", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f4f5f1; color: #182522; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #e8ece6; }
    .block-container { max-width: 1440px; padding-top: 2.2rem; }
    h1, h2, h3 { color: #182522; letter-spacing: 0; }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #dce2dc;
        border-radius: 6px; padding: 16px 18px;
    }
    div[data-testid="stMetricLabel"] { color: #5b6c64; }
    .eyebrow { color: #39735c; text-transform: uppercase; font-size: 0.76rem;
        font-weight: 700; letter-spacing: 0.08em; }
    .pipeline-note { color: #5b6c64; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


LAYERS = {
    "Landing": LANDING_DIR,
    "Bronze": BRONZE_DIR,
    "Silver": SILVER_DIR,
    "Gold": GOLD_DIR,
}
PENDING_LAYERS = {
    "Pending Bronze": DATA_DIR / "pending" / "bronze",
    "Pending Silver": DATA_DIR / "pending" / "silver",
}
TRACE_DIR = DATA_DIR / "traces"


def layer_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.is_file()),
        key=lambda path: path.name.lower(),
    )


def save_upload(upload) -> Path:
    filename = Path(upload.name).name
    destination = LANDING_DIR / filename
    suffix = 1
    while destination.exists():
        destination = LANDING_DIR / f"{Path(filename).stem}-{suffix}{Path(filename).suffix}"
        suffix += 1
    destination.write_bytes(upload.getbuffer())
    return destination


def load_trace(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"agent": "Unknown", "status": "unreadable", "run_id": path.stem}


def load_audit_events(path: Path) -> list[dict]:
    events = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return []
    return events


st.sidebar.markdown('<p class="eyebrow">Workspace</p>', unsafe_allow_html=True)
st.sidebar.title(APP_TITLE)
st.sidebar.caption("Data operations console")
uploaded_file = st.sidebar.file_uploader("Add source CSV", type=["csv"])
if (
    uploaded_file is not None
    and st.session_state.get("last_uploaded_file") != uploaded_file.file_id
):
    saved_path = save_upload(uploaded_file)
    st.session_state["last_uploaded_file"] = uploaded_file.file_id
    st.sidebar.success(f"Added {saved_path.name} to Landing")

view = st.sidebar.radio(
    "View", ["Overview", "Run pipeline", ASK_DATA_VIEW, "Data", "Rules", "Traces", "Audit"],
    label_visibility="collapsed",
)

st.markdown('<p class="eyebrow">Data operations</p>', unsafe_allow_html=True)
st.title(APP_TITLE)
st.markdown(
    '<p class="pipeline-note">Inspect staged data and agent activity across the pipeline.</p>',
    unsafe_allow_html=True,
)

counts = {name: len(layer_files(path)) for name, path in LAYERS.items()}
pending_counts = {name: len(layer_files(path)) for name, path in PENDING_LAYERS.items()}
trace_paths = sorted(TRACE_DIR.glob("trace_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
traces = [(path, load_trace(path)) for path in trace_paths]

if view == "Overview":
    metric_columns = st.columns(5)
    for column, (name, count) in zip(metric_columns[:4], counts.items()):
        column.metric(name, count, "files")
    metric_columns[4].metric("Agent traces", len(traces), "runs")

    st.subheader("Pipeline layers")
    layer_columns = st.columns(4)
    for column, (name, directory) in zip(layer_columns, LAYERS.items()):
        with column:
            st.markdown(f"**{name}**")
            st.caption(str(directory.relative_to(DATA_DIR.parent)))
            files = layer_files(directory)
            if files:
                for path in files[:5]:
                    st.write(path.name)
                if len(files) > 5:
                    st.caption(f"And {len(files) - 5} more")
            else:
                st.caption("No files yet")

    st.caption(
        f"Pending approvals: {pending_counts['Pending Bronze']} Bronze preview file(s), "
        f"{pending_counts['Pending Silver']} Silver preview file(s)."
    )

    st.info(
        "Select Run pipeline to process all Landing CSVs together, with approval gates "
        "before Silver and Gold."
    )

elif view == "Run pipeline":
    st.subheader("Batch pipeline")
    source_files = layer_files(LANDING_DIR)
    if not source_files:
        st.info("Add a CSV with the sidebar uploader before starting a run.")
    else:
        active_batch = st.session_state.get("approval_pipeline_batch")
        if not active_batch or active_batch["stage"] in {"completed", "rejected"}:
            execution_mode = st.radio(
                "Execution mode", ["Groq Supervisor", "Deterministic"], horizontal=True
            )
            use_llm = execution_mode == "Groq Supervisor"
            if use_llm:
                st.caption(f"Model: {GROQ_MODEL}. Schema and task settings are sent to Groq; data rows stay local.")
                if not GROQ_API_KEY.strip():
                    st.warning("GROQ_API_KEY is missing. Add it to the project .env and restart Streamlit.")

            business_intent = st.text_area(
                "Business intent",
                placeholder="Example: Which product categories drove the highest net sales this quarter?",
                help="Required when STTM rule generation is enabled.",
            )
            enable_sttm = st.toggle(
                "Generate STTM rules from intent",
                value=True,
                help="Uses the profiler + STTM agents in the dashboard flow before approvals.",
            )
            if enable_sttm and not business_intent.strip():
                st.caption("Add business intent to generate run-specific Silver/Gold rules.")

            selected_source_files = st.multiselect(
                "Landing CSVs to process",
                source_files,
                default=source_files,
                format_func=lambda path: path.name,
            )
            st.caption(
                f"{len(selected_source_files)} file(s) selected; up to {2 if use_llm else 4} "
                "files run concurrently at each stage."
            )
            if st.button(
                "Create Bronze for selected files",
                type="primary",
                disabled=(
                    not selected_source_files
                    or (use_llm and not GROQ_API_KEY.strip())
                    or (enable_sttm and not business_intent.strip())
                ),
            ):
                try:
                    def prepare_run(source_file: Path) -> dict:
                        bronze_result = create_bronze_stage(source_file, use_llm=use_llm)
                        run_state = bronze_result["state"].model_dump()
                        run_payload = {
                            "source_file": str(source_file),
                            "state": run_state,
                            "metrics": bronze_result["metrics"],
                            "business_intent": business_intent.strip(),
                            "sttm_enabled": enable_sttm,
                            "silver_rules": None,
                            "gold_rules": None,
                            "sttm_plan": None,
                            "sttm_fallback": False,
                        }
                        if enable_sttm:
                            profile_result = profiler.run(
                                source_file,
                                business_intent.strip(),
                                run_id=run_state["run_id"],
                            )
                            sttm_result = sttm.run(
                                profile_result["profile"],
                                business_intent.strip(),
                                run_id=run_state["run_id"],
                            )
                            run_payload["state"]["profile_path"] = profile_result["profile_path"]
                            run_payload["state"]["sttm_silver_path"] = sttm_result["silver_rules_path"]
                            run_payload["state"]["sttm_gold_path"] = sttm_result["gold_rules_path"]
                            run_payload["silver_rules"] = sttm_result["silver_rules"]
                            run_payload["gold_rules"] = sttm_result["gold_rules"]
                            run_payload["sttm_plan"] = sttm_result["plan"]
                            run_payload["sttm_fallback"] = sttm_result["fallback_used"]
                        return run_payload

                    results = run_concurrently(
                        selected_source_files,
                        prepare_run,
                        max_workers=2 if use_llm else 4,
                    )
                    st.session_state["approval_pipeline_batch"] = {
                        "stage": "bronze_approval",
                        "use_llm": use_llm,
                        "sttm_enabled": enable_sttm,
                        "business_intent": business_intent.strip(),
                        "runs": results,
                    }
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not create the Bronze batch: {error}")

        active_batch = st.session_state.get("approval_pipeline_batch")
        if active_batch and active_batch["stage"] not in {"completed", "rejected"}:
            runs = active_batch["runs"]
            st.caption(
                f"{len(runs)} file(s) in this batch · One approval advances the batch to the next layer."
            )

            if active_batch["stage"] == "bronze_approval":
                st.subheader("Bronze review")
                st.caption("Raw source values are preserved; review each snapshot before Silver cleaning.")
                fallback_files = [
                    Path(run["source_file"]).name for run in runs
                    if run.get("sttm_fallback")
                ]
                if fallback_files:
                    st.warning(
                        "STTM structured output failed for "
                        f"{', '.join(fallback_files)}. Repository default mapping rules are shown."
                    )
                bronze_rows = []
                for run in runs:
                    state = run["state"]
                    metrics = run["metrics"]
                    bronze_path = Path(state["bronze_output_paths"][0])
                    bronze_rows.append(
                        {
                            "File": Path(run["source_file"]).name,
                            "Run ID": state["run_id"],
                            "Rows": metrics["bronze_rows"],
                            "Columns": metrics["bronze_columns"],
                        }
                    )
                    with st.expander(Path(run["source_file"]).name):
                        st.dataframe(
                            pd.read_parquet(bronze_path).head(100),
                            use_container_width=True,
                            hide_index=True,
                        )
                st.dataframe(pd.DataFrame(bronze_rows), use_container_width=True, hide_index=True)
                if active_batch.get("sttm_enabled"):
                    with st.expander("Generated STTM plans", expanded=False):
                        for run in runs:
                            st.markdown(f"**{Path(run['source_file']).name}**")
                            st.json(run.get("sttm_plan") or {"note": "No STTM plan for this file."})
                approver = st.text_input(
                    "Bronze batch approver", value="", placeholder="Name or reviewer ID",
                    key=f"bronze_approver_{runs[0]['state']['run_id']}",
                )
                review_note = st.text_area(
                    "Bronze review note",
                    placeholder="Optional note for revision or rejection.",
                    key=f"bronze_review_note_{runs[0]['state']['run_id']}",
                )
                if not approver.strip():
                    st.caption("Enter an approver name to enable approval.")
                action_columns = st.columns(3)
                if action_columns[0].button(
                    f"Approve Bronze and create Silver for {len(runs)} file(s)",
                    type="primary",
                    disabled=not approver.strip(),
                ):
                    try:
                        results = run_concurrently(
                            runs,
                            lambda run: approve_bronze_and_create_silver(
                                run["state"]["run_id"],
                                run["state"]["bronze_output_paths"][0],
                                run["source_file"],
                                approved_by=approver.strip(),
                                use_llm=active_batch.get("use_llm", False),
                                silver_rules_override=run.get("silver_rules"),
                            ),
                            max_workers=2 if active_batch.get("use_llm") else 4,
                        )
                        for run, result in zip(runs, results):
                            run["state"].update(result["state"].model_dump())
                            run["metrics"].update(result["metrics"])
                        active_batch["stage"] = "silver_approval"
                        st.session_state["approval_pipeline_batch"] = active_batch
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not create the Silver batch: {error}")
                if action_columns[1].button("Revise Bronze batch"):
                    if not review_note.strip():
                        st.warning("Add a revision note before requesting revisions.")
                    else:
                        st.session_state["approval_pipeline_batch"] = {
                            "stage": "rejected",
                            "reason": f"Bronze revision requested: {review_note.strip()}",
                            "runs": runs,
                        }
                        st.rerun()
                if action_columns[2].button("Reject Bronze batch"):
                    st.session_state["approval_pipeline_batch"] = {
                        "stage": "rejected",
                        "reason": (
                            review_note.strip()
                            or "Bronze batch rejected by reviewer."
                        ),
                        "runs": runs,
                    }
                    st.rerun()

            elif active_batch["stage"] == "silver_approval":
                st.subheader("Silver review")
                st.caption("Review each cleaned, deduplicated file and its Gold mapping before approving the batch.")
                gold_configs = {}
                silver_rules_snapshots = []
                for run in runs:
                    state = run["state"]
                    silver_path = Path(state["silver_output_paths"][0])
                    if not silver_path.is_file():
                        promoted_path = SILVER_DIR / silver_path.name
                        if promoted_path.is_file():
                            silver_path = promoted_path
                            state["silver_output_paths"] = [str(promoted_path)]
                        else:
                            st.error(
                                f"Silver preview is missing for {Path(run['source_file']).name}. "
                                "Restart this batch to regenerate its preview."
                            )
                            st.stop()
                    silver_frame = pd.read_parquet(silver_path)
                    silver_rules = run.get("silver_rules") or load_rules()[0]
                    gold_rules = run.get("gold_rules") or load_rules()[1]
                    silver_rules_snapshots.append((Path(run["source_file"]).name, silver_rules))
                    numeric_columns = [
                        column for column in silver_frame.columns
                        if pd.api.types.is_numeric_dtype(silver_frame[column])
                    ]
                    date_columns = [
                        column for column in silver_frame.columns
                        if pd.api.types.is_datetime64_any_dtype(silver_frame[column])
                    ]
                    dimension_columns = [
                        column for column in silver_frame.columns
                        if column not in numeric_columns and column not in date_columns
                    ]
                    default_groups = [
                        column for column in gold_rules["default_group_by"]
                        if column in dimension_columns
                    ]
                    if not default_groups and dimension_columns:
                        default_groups = [
                            column for column in dimension_columns
                            if not column.endswith(("_id", "_code"))
                        ][:1]
                    default_measures = [
                        column for column in gold_rules["default_measures"]
                        if column in numeric_columns
                    ]
                    if not default_measures and numeric_columns:
                        default_measures = numeric_columns[:3]

                    with st.expander(f"{Path(run['source_file']).name} · Silver and Gold mapping", expanded=True):
                        quality_columns = st.columns(4)
                        quality_columns[0].metric("Input rows", run["metrics"]["input_rows"])
                        quality_columns[1].metric("Empty rows removed", run["metrics"]["empty_rows_removed"])
                        quality_columns[2].metric("Duplicates removed", run["metrics"]["duplicates_removed"])
                        quality_columns[3].metric("Silver rows", run["metrics"]["silver_rows"])
                        st.dataframe(silver_frame.head(100), use_container_width=True, hide_index=True)
                        group_by = st.multiselect(
                            "Gold dimensions (group by)", dimension_columns, default=default_groups,
                            key=f"gold_groups_{state['run_id']}",
                        )
                        measures = st.multiselect(
                            "Gold numeric measures", numeric_columns, default=default_measures,
                            help="Leave empty to produce record counts only.",
                            key=f"gold_measures_{state['run_id']}",
                        )
                        default_aggregation = gold_rules.get("default_aggregation", "sum")
                        if default_aggregation not in gold_rules["supported_aggregations"]:
                            default_aggregation = gold_rules["supported_aggregations"][0]
                        aggregation = st.selectbox(
                            "Aggregation", gold_rules["supported_aggregations"],
                            index=gold_rules["supported_aggregations"].index(default_aggregation),
                            key=f"gold_aggregation_{state['run_id']}",
                        )
                        selected_date_column = st.selectbox(
                            "Date column", [NO_DATE_FILTER, *date_columns],
                            key=f"gold_date_{state['run_id']}",
                        )
                        selected_year = None
                        selected_quarter = None
                        if selected_date_column != NO_DATE_FILTER:
                            available_years = sorted(
                                int(year)
                                for year in silver_frame[selected_date_column].dropna().dt.year.unique()
                            )
                            year_options = ["All years", *available_years]
                            chosen_year = st.selectbox(
                                "Year", year_options, key=f"gold_year_{state['run_id']}"
                            )
                            if chosen_year != "All years":
                                selected_year = chosen_year
                            quarter_options = ["All quarters", "Q1", "Q2", "Q3", "Q4"]
                            chosen_quarter = st.selectbox(
                                "Quarter", quarter_options, key=f"gold_quarter_{state['run_id']}"
                            )
                            if chosen_quarter != "All quarters":
                                selected_quarter = int(chosen_quarter[1])
                        gold_configs[state["run_id"]] = {
                            "group_by": group_by,
                            "measures": measures,
                            "aggregation": aggregation,
                            "date_column": (
                                selected_date_column
                                if selected_date_column != NO_DATE_FILTER
                                else None
                            ),
                            "year": selected_year,
                            "quarter": selected_quarter,
                        }

                with st.expander("Silver cleaning rules", expanded=False):
                    for file_name, rules in silver_rules_snapshots:
                        st.markdown(f"**{file_name}**")
                        st.json(rules)

                approver = st.text_input(
                    "Silver batch approver", value="", placeholder="Name or reviewer ID",
                    key=f"silver_approver_{runs[0]['state']['run_id']}",
                )
                review_note = st.text_area(
                    "Silver review note",
                    placeholder="Optional note for revision or rejection.",
                    key=f"silver_review_note_{runs[0]['state']['run_id']}",
                )
                if not approver.strip():
                    st.caption("Enter an approver name to enable approval.")
                action_columns = st.columns(3)
                if action_columns[0].button(
                    f"Approve Silver and create Gold for {len(runs)} file(s)",
                    type="primary",
                    disabled=not approver.strip(),
                ):
                    try:
                        results = run_concurrently(
                            runs,
                            lambda run: approve_silver_and_create_gold(
                                run["state"]["run_id"],
                                run["state"]["silver_output_paths"][0],
                                run["source_file"],
                                **gold_configs[run["state"]["run_id"]],
                                approved_by=approver.strip(),
                                use_llm=active_batch.get("use_llm", False),
                                gold_rules_override=run.get("gold_rules"),
                            ),
                            max_workers=2 if active_batch.get("use_llm") else 4,
                        )
                        for run, result in zip(runs, results):
                            run["state"].update(result["state"].model_dump())
                            run["metrics"].update(result["metrics"])
                        active_batch["stage"] = "completed"
                        st.session_state["approval_pipeline_batch"] = active_batch
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not create the Gold batch: {error}")
                if action_columns[1].button("Revise Silver batch"):
                    if not review_note.strip():
                        st.warning("Add a revision note before requesting revisions.")
                    else:
                        try:
                            revised_runs = []
                            for run in runs:
                                if not run.get("sttm_enabled"):
                                    revised_runs.append(run)
                                    continue
                                revised_intent = (
                                    f"{run.get('business_intent', active_batch.get('business_intent', ''))}\n"
                                    f"Revision request: {review_note.strip()}"
                                ).strip()
                                profile_result = profiler.run(
                                    run["source_file"],
                                    revised_intent,
                                    run_id=run["state"]["run_id"],
                                )
                                sttm_result = sttm.run(
                                    profile_result["profile"],
                                    revised_intent,
                                    run_id=run["state"]["run_id"],
                                )
                                silver_result = approve_bronze_and_create_silver(
                                    run["state"]["run_id"],
                                    run["state"]["bronze_output_paths"][0],
                                    run["source_file"],
                                    approved_by=approver.strip() or "dashboard_reviewer",
                                    use_llm=active_batch.get("use_llm", False),
                                    silver_rules_override=sttm_result["silver_rules"],
                                )
                                run["business_intent"] = revised_intent
                                run["state"].update(silver_result["state"].model_dump())
                                run["state"]["profile_path"] = profile_result["profile_path"]
                                run["state"]["sttm_silver_path"] = sttm_result["silver_rules_path"]
                                run["state"]["sttm_gold_path"] = sttm_result["gold_rules_path"]
                                run["metrics"].update(silver_result["metrics"])
                                run["silver_rules"] = sttm_result["silver_rules"]
                                run["gold_rules"] = sttm_result["gold_rules"]
                                run["sttm_plan"] = sttm_result["plan"]
                                run["sttm_fallback"] = sttm_result["fallback_used"]
                                revised_runs.append(run)
                            active_batch["runs"] = revised_runs
                            st.session_state["approval_pipeline_batch"] = active_batch
                            st.success("Silver previews regenerated with revised STTM guidance.")
                            st.rerun()
                        except Exception as error:
                            st.error(f"Could not revise the Silver batch: {error}")
                if action_columns[2].button("Reject Silver batch"):
                    st.session_state["approval_pipeline_batch"] = {
                        "stage": "rejected",
                        "reason": (
                            review_note.strip()
                            or "Silver batch rejected by reviewer."
                        ),
                        "runs": runs,
                    }
                    st.rerun()

        active_batch = st.session_state.get("approval_pipeline_batch")
        if active_batch and active_batch["stage"] == "completed":
            runs = active_batch["runs"]
            st.success(f"All {len(runs)} file(s) completed after both approvals.")
            st.subheader("Gold outputs")
            for run in runs:
                state = run["state"]
                metrics = run["metrics"]
                gold_preview = pd.read_parquet(state["gold_output_paths"][0])
                with st.expander(Path(run["source_file"]).name, expanded=True):
                    if not gold_preview.empty and metrics["gold_group_by"] and metrics["gold_measures"]:
                        leading_dimension = metrics["gold_group_by"][0]
                        leading_measure = metrics["gold_measures"][0]
                        aggregate_column = f"{leading_measure}_{metrics['gold_aggregation']}"
                        period_label = " ".join(
                            part for part in (
                                str(metrics["gold_year"]) if metrics["gold_year"] else "",
                                f"Q{metrics['gold_quarter']}" if metrics["gold_quarter"] else "",
                            ) if part
                        )
                        period_text = f" in {period_label}" if period_label else ""
                        st.success(
                            f"Highest {leading_dimension}{period_text}: "
                            f"{gold_preview.iloc[0][leading_dimension]} "
                            f"({gold_preview.iloc[0][aggregate_column]:,.2f} {metrics['gold_aggregation']} of {leading_measure})."
                        )
                    st.dataframe(gold_preview, use_container_width=True, hide_index=True)
                    st.caption(f"Run ID: {state['run_id']}")
                    st.code(
                        "\n".join(
                            state["bronze_output_paths"]
                            + state["silver_output_paths"]
                            + state["gold_output_paths"]
                        ),
                        language=None,
                    )
            if st.button("Start another run"):
                del st.session_state["approval_pipeline_batch"]
                st.rerun()
        elif active_batch and active_batch["stage"] == "rejected":
            st.warning(active_batch.get("reason", "This batch was rejected."))
            if st.button("Start a new batch"):
                del st.session_state["approval_pipeline_batch"]
                st.rerun()

elif view == ASK_DATA_VIEW:
    from agents.chat import RUN_ID_SUFFIX, answer, load_tables

    st.subheader(ASK_DATA_VIEW)
    st.caption(
        "The model writes and runs read-only SQL over the Silver tables you select, then explains "
        "the result. It sees column names, a few sample values per text column, and up to 50 "
        "result rows per query."
    )
    silver_files = layer_files(SILVER_DIR)
    if not silver_files:
        st.info("Run the pipeline to Silver first, then come back to ask questions.")
    else:
        newest_by_dataset = {}
        for path in sorted(silver_files, key=lambda item: item.stat().st_mtime):
            newest_by_dataset[RUN_ID_SUFFIX.sub("", path.stem)] = path
        selected_silver = st.multiselect(
            "Silver tables to analyze", silver_files, default=list(newest_by_dataset.values()),
            format_func=lambda path: path.name,
            help="Defaults to the newest run of each dataset.",
        )
        history = st.session_state.setdefault("chat_history", [])
        for turn in history:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                if turn.get("queries"):
                    with st.expander("SQL used"):
                        for query in turn["queries"]:
                            st.code(query, language="sql")
        if history and st.button("Clear conversation"):
            st.session_state["chat_history"] = []
            st.rerun()

        question = st.chat_input("Ask anything, e.g. which product has the highest sales?")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            queries = []
            with st.chat_message("assistant"):
                if not selected_silver:
                    reply = "Select at least one Silver table first."
                else:
                    try:
                        with st.spinner("Analyzing..."):
                            reply, queries = answer(question, history, load_tables(selected_silver))
                    except ValueError as error:
                        reply = str(error)
                    except Exception as error:
                        reply = (
                            f"Could not reach the LLM ({type(error).__name__}). "
                            "Check the API key and LLM_PROVIDER in .env, then restart Streamlit."
                        )
                st.markdown(reply)
                if queries:
                    with st.expander("SQL used"):
                        for query in queries:
                            st.code(query, language="sql")
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": reply, "queries": queries})

elif view == "Data":
    selected_layer = st.selectbox("Layer", list(LAYERS))
    files = layer_files(LAYERS[selected_layer])
    if not files:
        st.info(f"No files in {selected_layer} yet. Add a CSV using the sidebar uploader.")
    else:
        selected_file = st.selectbox("File", files, format_func=lambda path: path.name)
        st.caption(f"{selected_file.stat().st_size:,} bytes")
        try:
            if selected_file.suffix.lower() == ".csv":
                frame = pd.read_csv(selected_file)
            elif selected_file.suffix.lower() in {".parquet", ".pq"}:
                frame = pd.read_parquet(selected_file)
            else:
                st.warning("Preview supports CSV and Parquet files.")
                frame = None
            if frame is not None:
                st.dataframe(frame.head(500), use_container_width=True, hide_index=True)
                st.caption(f"Showing up to 500 of {len(frame):,} rows · {len(frame.columns)} columns")
        except Exception as error:
            st.error(f"Could not preview this file: {error}")

elif view == "Rules":
    st.subheader("Mapping rules")
    silver_rules, gold_rules = load_rules()
    rules_column, detail_column = st.columns(2)
    with rules_column:
        st.markdown("**Silver**")
        st.caption("Standardize fields and values, handle missing data, infer types, and deduplicate.")
        st.json(silver_rules)
    with detail_column:
        st.markdown("**Gold**")
        st.caption("Aggregate Silver measures at a user-selected dimensional grain.")
        st.json(gold_rules)

elif view == "Traces":
    st.subheader("Agent traces")
    if not traces:
        st.info("No traces have been recorded yet.")
    else:
        trace_rows = [
            {
                "Agent": trace.get("agent", "Unknown"),
                "Run ID": trace.get("run_id", path.stem),
                "Status": trace.get("status", "unknown"),
                "Started": trace.get("started_at", ""),
                "Duration (s)": trace.get("duration_seconds"),
            }
            for path, trace in traces
        ]
        st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)
        selected_trace = st.selectbox(
            "Inspect trace", traces, format_func=lambda item: item[0].name
        )
        st.json(selected_trace[1])

else:
    st.subheader("Layer audit logs")
    audit_files = sorted(
        AUDIT_DIR.glob("*.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    if not audit_files:
        st.info("No audit events have been recorded yet.")
    else:
        selected_audit = st.selectbox(
            "Pipeline run", audit_files, format_func=lambda path: path.stem
        )
        audit_events = load_audit_events(selected_audit)
        if audit_events:
            audit_rows = []
            for event in audit_events:
                details = []
                for key in ("source_file", "bronze_path", "silver_path", "output_path"):
                    if event.get(key):
                        details.append(f"{key.replace('_', ' ')}: {Path(event[key]).name}")
                if "rows" in event:
                    details.append(f"{event['rows']} rows")
                if "columns" in event:
                    details.append(f"{event['columns']} columns")
                metrics = event.get("metrics", {})
                for key in (
                    "duplicates_removed", "empty_rows_removed", "silver_rows",
                    "gold_input_rows", "gold_rows",
                ):
                    if key in metrics:
                        details.append(f"{key.replace('_', ' ')}: {metrics[key]}")
                audit_rows.append(
                    {
                        "Time (UTC)": event.get("timestamp", ""),
                        "Layer": str(event.get("agent", "")).title(),
                        "Event": str(event.get("action", "")).replace("_", " ").title(),
                        "Approver": event.get("approved_by", ""),
                        "Summary": " · ".join(details),
                    }
                )
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
            with st.expander("Full event details"):
                selected_event = st.selectbox(
                    "Audit event",
                    options=list(range(len(audit_events))),
                    format_func=lambda index: (
                        f"{audit_events[index].get('agent', 'unknown').title()} · "
                        f"{audit_events[index].get('action', 'event').replace('_', ' ')} · "
                        f"{audit_events[index].get('timestamp', '')}"
                    ),
                )
                st.json(audit_events[selected_event])
            st.download_button(
                "Download audit log",
                selected_audit.read_bytes(),
                file_name=selected_audit.name,
                mime="application/x-ndjson",
            )
        else:
            st.warning("This audit log is empty or malformed.")
