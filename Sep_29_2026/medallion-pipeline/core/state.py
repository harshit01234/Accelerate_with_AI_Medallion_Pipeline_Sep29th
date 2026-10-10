"""Shared state for a pipeline run from ingestion through reporting."""

from typing import Optional

from pydantic import BaseModel, Field


class PipelineState(BaseModel):
    run_id: str = Field(default="", description="Unique identifier for the pipeline run.")
    status: str = Field(default="initialized", description="Current pipeline status.")

    uploaded_files: list[str] = Field(
        default_factory=list, description="Paths to uploaded CSV files."
    )
    business_intent: str = Field(
        default="", description="The user's business question in plain English."
    )

    profile_path: str = Field(default="", description="Path to the data profile JSON.")

    sttm_bronze_path: str = Field(
        default="", description="Path to Bronze layer source-to-target mapping rules."
    )
    sttm_silver_path: str = Field(
        default="", description="Path to Silver layer source-to-target mapping rules."
    )
    sttm_gold_path: str = Field(
        default="", description="Path to Gold layer source-to-target mapping rules."
    )
    hitl_approved: bool = Field(
        default=False, description="Whether a human has approved the transformation rules."
    )

    bronze_output_paths: list[str] = Field(
        default_factory=list, description="Paths to Bronze layer Parquet files."
    )
    silver_output_paths: list[str] = Field(
        default_factory=list, description="Paths to Silver layer Parquet files."
    )
    gold_output_paths: list[str] = Field(
        default_factory=list, description="Paths to Gold layer Parquet files."
    )

    report_path: str = Field(default="", description="Path to the final HTML report.")
    error: Optional[str] = Field(
        default=None, description="Error message if the pipeline fails, otherwise None."
    )