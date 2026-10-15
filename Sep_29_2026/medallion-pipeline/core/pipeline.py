"""Deterministic CSV-to-medallion pipeline driven by versioned STTM rules."""

import json
import re
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar

import pandas as pd
from pandas.api.types import is_numeric_dtype

from core.audit import AuditLogger
from core.config import (
    BRONZE_DIR,
    GOLD_DIR,
    LANDING_DIR,
    PENDING_BRONZE_DIR,
    PENDING_SILVER_DIR,
    SILVER_DIR,
    STTM_DIR,
)
from core.state import PipelineState


SILVER_RULES_PATH = STTM_DIR / "silver_rules.json"
GOLD_RULES_PATH = STTM_DIR / "gold_rules.json"
BRONZE_PRESERVATION_RULE = "Raw CSV values preserved as Parquet"
T = TypeVar("T")
R = TypeVar("R")


def run_concurrently(
    items: list[T], worker: Callable[[T], R], max_workers: int = 4
) -> list[R]:
    if not items:
        return []
    worker_count = min(max_workers, len(items))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(worker, items))


def load_rules() -> tuple[dict[str, Any], dict[str, Any]]:
    with SILVER_RULES_PATH.open(encoding="utf-8") as rules_file:
        silver_rules = json.load(rules_file)
    with GOLD_RULES_PATH.open(encoding="utf-8") as rules_file:
        gold_rules = json.load(rules_file)
    return silver_rules, gold_rules


def normalize_column_names(columns) -> tuple[list[str], dict[str, str]]:
    normalized = []
    source_names = {}
    for index, source_name in enumerate(columns, start=1):
        ascii_name = unicodedata.normalize("NFKD", str(source_name))
        ascii_name = ascii_name.encode("ascii", "ignore").decode("ascii")
        name = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_name.strip()).strip("_").lower()
        name = name or f"column_{index}"
        normalized.append(name)
        source_names[name] = str(source_name)
    collisions = sorted({name for name in normalized if normalized.count(name) > 1})
    if collisions:
        raise ValueError(f"Column names collide after normalization: {', '.join(collisions)}")
    return normalized, source_names


def _normalize_strings(frame: pd.DataFrame, rules: dict[str, Any]) -> None:
    missing_values = {
        str(value).strip().casefold() for value in rules["strings"]["missing_values"]
    }
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        values = frame[column].astype("string").str.strip()
        frame[column] = values.mask(values.str.casefold().isin(missing_values), pd.NA)


def _apply_canonical_values(frame: pd.DataFrame, rules: dict[str, Any]) -> None:
    for column, value_map in rules.get("canonical_values", {}).items():
        if column not in frame.columns:
            continue
        canonical = {str(key).strip().casefold(): value for key, value in value_map.items()}
        frame[column] = frame[column].map(
            lambda value, lookup=canonical: lookup.get(value.casefold(), value)
            if isinstance(value, str)
            else value
        )


def _parse_date_columns(frame: pd.DataFrame, rules: dict[str, Any]) -> None:
    date_rules = rules["dates"]
    suffixes = tuple(date_rules["column_suffixes"])
    for column in frame.columns:
        if not column.endswith(suffixes):
            continue
        original = frame[column]
        non_null_count = int(original.notna().sum())
        if not non_null_count:
            continue
        parsed = pd.to_datetime(original, format="mixed", errors="coerce")
        parse_ratio = parsed.notna().sum() / non_null_count
        if parse_ratio >= date_rules["minimum_parse_ratio"]:
            frame[column] = parsed


def _infer_numeric_columns(frame: pd.DataFrame, rules: dict[str, Any]) -> None:
    numeric_rules = rules["numeric"]
    identifier_suffixes = tuple(numeric_rules["identifier_suffixes"])
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        if column.endswith(identifier_suffixes):
            continue
        values = frame[column].astype("string")
        non_null_count = int(values.notna().sum())
        if not non_null_count:
            continue
        numeric_text = values.str.replace(
            numeric_rules["thousands_separator"], "", regex=False
        )
        numeric = pd.to_numeric(numeric_text, errors="coerce")
        parse_ratio = numeric.notna().sum() / non_null_count
        if parse_ratio >= numeric_rules["minimum_parse_ratio"]:
            frame[column] = numeric


def _deduplicate(
    frame: pd.DataFrame, rules: dict[str, Any]
) -> tuple[pd.DataFrame, int, int]:
    empty_rows_removed = 0
    if rules.get("remove_fully_empty_rows", True):
        empty_rows_removed = int(frame.isna().all(axis=1).sum())
        frame = frame.dropna(how="all")

    deduplication = rules["deduplication"]
    keys = [key for key in deduplication["key_candidates"] if key in frame.columns]
    if keys:
        has_complete_key = frame[keys].notna().all(axis=1)
        duplicate_mask = frame.duplicated(subset=keys, keep=deduplication["keep"])
        duplicate_mask &= has_complete_key
    elif deduplication["fallback"] == "exact_rows":
        duplicate_mask = frame.duplicated(keep=deduplication["keep"])
    else:
        duplicate_mask = pd.Series(False, index=frame.index)
    duplicates_removed = int(duplicate_mask.sum())
    return frame.loc[~duplicate_mask].reset_index(drop=True), empty_rows_removed, duplicates_removed


def clean_silver(
    source_frame: pd.DataFrame, rules: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = source_frame.copy()
    normalized_columns, source_names = normalize_column_names(frame.columns)
    frame.columns = normalized_columns
    _normalize_strings(frame, rules)
    _apply_canonical_values(frame, rules)
    _parse_date_columns(frame, rules)
    _infer_numeric_columns(frame, rules)
    frame, empty_rows_removed, duplicates_removed = _deduplicate(frame, rules)

    metrics = {
        "input_rows": len(source_frame),
        "empty_rows_removed": empty_rows_removed,
        "duplicates_removed": duplicates_removed,
        "silver_rows": len(frame),
        "null_cells": int(frame.isna().sum().sum()),
        "source_columns": source_names,
        "silver_columns": list(frame.columns),
    }
    return frame, metrics


def build_gold(
    silver_frame: pd.DataFrame,
    group_by: list[str],
    measures: list[str],
    aggregation: str,
    supported_aggregations: list[str],
) -> pd.DataFrame:
    if aggregation not in supported_aggregations:
        raise ValueError(f"Unsupported Gold aggregation: {aggregation}")
    invalid_groups = sorted(set(group_by) - set(silver_frame.columns))
    invalid_measures = sorted(set(measures) - set(silver_frame.columns))
    if invalid_groups or invalid_measures:
        invalid = invalid_groups + invalid_measures
        raise ValueError(f"Selected Gold columns are not present in Silver: {', '.join(invalid)}")
    non_numeric = [column for column in measures if not is_numeric_dtype(silver_frame[column])]
    if non_numeric:
        raise ValueError(f"Gold measures must be numeric: {', '.join(non_numeric)}")

    if group_by:
        grouped = silver_frame.groupby(group_by, dropna=False, sort=True)
        record_counts = grouped.size().rename("record_count")
        if measures:
            result = grouped[measures].agg(aggregation)
            result.columns = [f"{column}_{aggregation}" for column in result.columns]
            result["record_count"] = record_counts
            return result.reset_index()
        return record_counts.reset_index()

    result = {"record_count": len(silver_frame)}
    for column in measures:
        result[f"{column}_{aggregation}"] = getattr(silver_frame[column], aggregation)()
    return pd.DataFrame([result])


def filter_gold_period(
    silver_frame: pd.DataFrame,
    date_column: str | None,
    year: int | None,
    quarter: int | None,
) -> pd.DataFrame:
    if year is None and quarter is None:
        return silver_frame.copy()
    if not date_column or date_column not in silver_frame.columns:
        raise ValueError("Choose a valid date column to filter the Gold period.")
    if quarter is not None and quarter not in {1, 2, 3, 4}:
        raise ValueError("Quarter must be between 1 and 4.")

    dates = silver_frame[date_column]
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = pd.to_datetime(dates, format="mixed", errors="coerce")
    period_mask = dates.notna()
    if year is not None:
        period_mask &= dates.dt.year == year
    if quarter is not None:
        period_mask &= dates.dt.quarter == quarter
    return silver_frame.loc[period_mask].copy()


def _write_stage_output(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, index=False)


def _validate_stage_path(path: str | Path, layer_directory: Path) -> Path:
    resolved_path = Path(path).resolve(strict=True)
    if resolved_path.parent != layer_directory.resolve() or resolved_path.suffix != ".parquet":
        raise ValueError(f"Choose a Parquet artifact directly from {layer_directory.name}.")
    return resolved_path


def _validate_stage_path_any(path: str | Path, allowed_directories: list[Path]) -> Path:
    resolved_path = Path(path).resolve(strict=True)
    allowed_parents = {directory.resolve() for directory in allowed_directories}
    if resolved_path.parent not in allowed_parents or resolved_path.suffix != ".parquet":
        allowed = ", ".join(directory.name for directory in allowed_directories)
        raise ValueError(f"Choose a Parquet artifact directly from one of: {allowed}.")
    return resolved_path


def _promote_pending_artifact(path: Path, target_directory: Path) -> Path:
    if path.parent == target_directory.resolve():
        return path
    target_path = target_directory / path.name
    path.replace(target_path)
    return target_path


def _execute_phase(phase, run_id, frame, transform, use_llm, task):
    def verify(output):
        if not isinstance(output, pd.DataFrame) or not output.columns.is_unique:
            raise ValueError("Phase output must be a DataFrame with unique columns.")
        if phase == "bronze" and not output.equals(frame):
            raise ValueError("Bronze must preserve source values.")
        if phase == "silver" and len(output) > len(frame):
            raise ValueError("Silver cleaning must not add rows.")

    if use_llm:
        from agents.supervisor import supervise_phase

        return supervise_phase(phase, run_id, frame, transform, verify, task)
    output, metrics = transform()
    verify(output)
    return output, metrics


def create_bronze_stage(source_file: str | Path, use_llm: bool = False) -> dict[str, Any]:
    source_path = Path(source_file).resolve(strict=True)
    landing_path = LANDING_DIR.resolve()
    if source_path.parent != landing_path or source_path.suffix.lower() != ".csv":
        raise ValueError("Choose a CSV file directly from the pipeline Landing folder.")

    run_id = uuid.uuid4().hex[:10]
    audit = AuditLogger(run_id)
    output_path = PENDING_BRONZE_DIR / f"{source_path.stem}_{run_id}.parquet"
    audit.log("bronze", "stage_started", source_file=source_path.name)

    try:
        raw_frame = pd.read_csv(source_path, dtype="string", keep_default_na=False, na_filter=False)
        bronze_frame, _ = _execute_phase(
            "bronze", run_id, raw_frame, lambda: (raw_frame.copy(), {}), use_llm,
            "Preserve all raw CSV values and columns without cleaning.",
        )
        state = PipelineState(
            run_id=run_id,
            status="awaiting_bronze_approval",
            uploaded_files=[str(source_path)],
            business_intent="",
            sttm_bronze_path=BRONZE_PRESERVATION_RULE,
            sttm_silver_path=str(SILVER_RULES_PATH),
            sttm_gold_path=str(GOLD_RULES_PATH),
            bronze_output_paths=[str(output_path)],
        )
        _write_stage_output(bronze_frame, output_path)
        audit.log(
            "bronze", "stage_completed", output_path=str(output_path), pending_approval=True,
            rows=len(raw_frame), columns=len(raw_frame.columns),
        )
        audit.log("bronze", "approval_requested")
        return {
            "state": state,
            "metrics": {"bronze_rows": len(raw_frame), "bronze_columns": len(raw_frame.columns)},
        }
    except Exception as error:
        audit.log("bronze", "stage_failed", error=str(error))
        raise


def approve_bronze_and_create_silver(
    run_id: str,
    bronze_path: str | Path,
    source_file: str | Path,
    approved_by: str = "dashboard_user",
    use_llm: bool = False,
    silver_rules_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bronze_file = _validate_stage_path_any(bronze_path, [PENDING_BRONZE_DIR, BRONZE_DIR])
    source_path = Path(source_file).resolve(strict=True)
    audit = AuditLogger(run_id)
    audit.log("bronze", "approval_granted", approved_by=approved_by)
    bronze_file = _promote_pending_artifact(bronze_file, BRONZE_DIR.resolve())
    audit.log("silver", "stage_started", bronze_path=str(bronze_file))

    try:
        silver_rules = silver_rules_override if silver_rules_override is not None else load_rules()[0]
        bronze_frame = pd.read_parquet(bronze_file)
        silver_frame, metrics = _execute_phase(
            "silver", run_id, bronze_frame,
            lambda: clean_silver(bronze_frame, silver_rules), use_llm,
            "Apply the configured Silver normalization, type conversion and deduplication rules.",
        )
        silver_path = PENDING_SILVER_DIR / bronze_file.name
        _write_stage_output(silver_frame, silver_path)
        audit.log(
            "silver", "stage_completed", output_path=str(silver_path),
            metrics=metrics, pending_approval=True,
        )
        audit.log("silver", "approval_requested")
        state = PipelineState(
            run_id=run_id,
            status="awaiting_silver_approval",
            uploaded_files=[str(source_path)],
            sttm_bronze_path=BRONZE_PRESERVATION_RULE,
            sttm_silver_path=str(SILVER_RULES_PATH),
            sttm_gold_path=str(GOLD_RULES_PATH),
            bronze_output_paths=[str(bronze_file)],
            silver_output_paths=[str(silver_path)],
        )
        return {
            "state": state,
            "metrics": metrics,
            "silver_path": str(silver_path),
        }
    except Exception as error:
        audit.log("silver", "stage_failed", error=str(error))
        raise


def approve_silver_and_create_gold(
    run_id: str,
    silver_path: str | Path,
    source_file: str | Path,
    group_by: list[str],
    measures: list[str],
    aggregation: str,
    date_column: str | None = None,
    year: int | None = None,
    quarter: int | None = None,
    approved_by: str = "dashboard_user",
    use_llm: bool = False,
    gold_rules_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    silver_file = _validate_stage_path_any(silver_path, [PENDING_SILVER_DIR, SILVER_DIR])
    source_path = Path(source_file).resolve(strict=True)
    audit = AuditLogger(run_id)
    audit.log("silver", "approval_granted", approved_by=approved_by)
    audit.log("gold", "stage_started", silver_path=str(silver_file))

    try:
        gold_rules = gold_rules_override if gold_rules_override is not None else load_rules()[1]
        silver_frame = pd.read_parquet(silver_file)
        gold_input = filter_gold_period(silver_frame, date_column, year, quarter)
        gold_frame, _ = _execute_phase(
            "gold", run_id, gold_input,
            lambda: (build_gold(
                gold_input, group_by, measures, aggregation,
                gold_rules["supported_aggregations"],
            ), {}),
            use_llm,
            f"Aggregate by {group_by}, measures {measures}, function {aggregation}, "
            f"year {year}, quarter {quarter}. Respect the human-approved configuration.",
        )
        sort_column = f"{measures[0]}_{aggregation}" if measures else "record_count"
        gold_frame = gold_frame.sort_values(
            sort_column, ascending=False, kind="stable"
        ).reset_index(drop=True)
        gold_path = GOLD_DIR / silver_file.name
        _write_stage_output(gold_frame, gold_path)
        silver_file = _promote_pending_artifact(silver_file, SILVER_DIR.resolve())
        result_metrics = {
            "gold_input_rows": len(gold_input),
            "gold_rows": len(gold_frame),
            "gold_group_by": group_by,
            "gold_measures": measures,
            "gold_aggregation": aggregation,
            "gold_date_column": date_column,
            "gold_year": year,
            "gold_quarter": quarter,
        }
        audit.log(
            "gold", "stage_completed", output_path=str(gold_path),
            metrics=result_metrics,
        )
        state = PipelineState(
            run_id=run_id,
            status="completed",
            uploaded_files=[str(source_path)],
            business_intent=f"Aggregate {', '.join(measures) or 'record counts'} by {', '.join(group_by) or 'all rows'}",
            sttm_bronze_path=BRONZE_PRESERVATION_RULE,
            sttm_silver_path=str(SILVER_RULES_PATH),
            sttm_gold_path=str(GOLD_RULES_PATH),
            hitl_approved=True,
            bronze_output_paths=[str(BRONZE_DIR / silver_file.name)],
            silver_output_paths=[str(silver_file)],
            gold_output_paths=[str(gold_path)],
        )
        return {"state": state, "metrics": result_metrics, "gold_path": str(gold_path)}
    except Exception as error:
        audit.log("gold", "stage_failed", error=str(error))
        raise