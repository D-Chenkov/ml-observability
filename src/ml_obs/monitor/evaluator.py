"""Evidently AI statistical drift, missing-value, and delayed-label performance evaluator."""

from __future__ import annotations

import json
import os
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.metrics import ColumnDriftMetric, DatasetMissingValuesMetric
from evidently.legacy.pipeline.column_mapping import ColumnMapping
from evidently.legacy.report import Report
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ml_obs.data.generator import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = FEATURE_COLUMNS + ["churn_probability"]
    out = df[cols].copy()
    for col in NUMERICAL_FEATURES + ["churn_probability"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("object")
    return out


def _prune_old_reports(reports_dir: Path, max_retained: int) -> None:
    html_files = sorted(
        reports_dir.glob("drift_report_*.html"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in html_files[max_retained:]:
        with suppress(OSError):
            stale.unlink(missing_ok=True)


def evaluate_window(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model_version: int,
    drift_share_threshold: float = 0.5,
    min_labeled_rows: int = 30,
    reports_dir: str | Path | None = None,
    max_retained_reports: int = 20,
    save_html: bool = True,
) -> dict[str, Any]:
    """Run Evidently AI data drift + prediction drift + missingness + performance evaluation."""
    ref_prepared = _prepare_frame(reference_df)
    cur_prepared = _prepare_frame(current_df)

    # Use explicit statistical distance metrics that scale reliably to large production windows:
    # Wasserstein distance (normed) for numericals, Jensen-Shannon divergence for categoricals.
    column_mapping = ColumnMapping(
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        prediction="churn_probability",
    )

    report = Report(
        metrics=[
            DataDriftPreset(
                columns=FEATURE_COLUMNS,
                drift_share=drift_share_threshold,
                num_stattest="wasserstein",
                num_stattest_threshold=0.15,
                cat_stattest="jensenshannon",
                cat_stattest_threshold=0.10,
            ),
            ColumnDriftMetric(
                column_name="churn_probability",
                stattest="wasserstein",
                stattest_threshold=0.15,
            ),
            DatasetMissingValuesMetric(),
        ]
    )
    report.run(
        reference_data=ref_prepared,
        current_data=cur_prepared,
        column_mapping=column_mapping,
    )
    report_dict = report.as_dict()

    # Parse blocks defensively by metric name (never rely on hardcoded list positions)
    dataset_drift = False
    drifted_columns = 0
    total_columns = len(FEATURE_COLUMNS)
    actual_drift_share = 0.0
    features_summary: dict[str, dict[str, Any]] = {}
    pred_drift_score = 0.0
    pred_drift_detected = False

    for block in report_dict.get("metrics", []):
        metric_name = block.get("metric", "")
        res = block.get("result", {})

        if metric_name == "DatasetDriftMetric":
            dataset_drift = bool(res.get("dataset_drift", False))
            drifted_columns = int(res.get("number_of_drifted_columns", 0))
            total_columns = int(res.get("number_of_columns", len(FEATURE_COLUMNS)))
            if "share_of_drifted_columns" in res:
                actual_drift_share = float(res["share_of_drifted_columns"])
            else:
                actual_drift_share = (
                    float(drifted_columns) / float(total_columns) if total_columns > 0 else 0.0
                )

        elif metric_name == "DataDriftTable":
            drift_by_cols = res.get("drift_by_columns", {})
            for col_name in FEATURE_COLUMNS:
                col_data = drift_by_cols.get(col_name)
                if not col_data:
                    continue
                features_summary[col_name] = {
                    "column_type": str(col_data.get("column_type", "unknown")),
                    "stattest": str(col_data.get("stattest_name", "unknown")),
                    "drift_score": float(col_data.get("drift_score", 0.0)),
                    "drift_detected": bool(col_data.get("drift_detected", False)),
                }

        elif metric_name == "ColumnDriftMetric" and res.get("column_name") == "churn_probability":
            pred_drift_score = float(res.get("drift_score", 0.0))
            pred_drift_detected = bool(res.get("drift_detected", False))

    # Exact missingness ratios across monitored input features
    feat_frame = cur_prepared[FEATURE_COLUMNS]
    missing_values_share = float(feat_frame.isna().to_numpy().mean()) if len(feat_frame) > 0 else 0.0
    feature_missing_share = {
        col: float(feat_frame[col].isna().mean()) for col in FEATURE_COLUMNS
    }

    mean_predicted_churn_rate = float(cur_prepared["churn_probability"].mean())

    # Delayed ground-truth classification performance (when labels have arrived via /feedback)
    f1_val: float | None = None
    pr_auc_val: float | None = None
    roc_auc_val: float | None = None
    labeled_count = 0

    if "actual_label" in current_df.columns:
        labeled_slice = current_df.dropna(subset=["actual_label"]).copy()
        labeled_count = int(len(labeled_slice))
        if labeled_count >= min_labeled_rows:
            y_true = labeled_slice["actual_label"].astype(int).to_numpy()
            y_pred = labeled_slice["prediction"].astype(int).to_numpy()
            y_prob = labeled_slice["churn_probability"].astype(float).to_numpy()

            f1_val = float(f1_score(y_true, y_pred, zero_division=0))
            if len(np.unique(y_true)) == 2:
                pr_auc_val = float(average_precision_score(y_true, y_prob))
                roc_auc_val = float(roc_auc_score(y_true, y_prob))

    report_html_path: str | None = None
    if reports_dir is not None:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        if save_html:
            html_file = out_dir / f"drift_report_v{model_version}_{ts}.html"
            report.save_html(str(html_file))
            report_html_path = html_file.name
            _prune_old_reports(out_dir, max_retained=max_retained_reports)

    summary = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "model_version": int(model_version),
        "window_size": int(len(current_df)),
        "labeled_window_size": labeled_count,
        "dataset_drift": dataset_drift,
        "drift_share": round(actual_drift_share, 6),
        "drift_share_threshold": float(drift_share_threshold),
        "drifted_columns": drifted_columns,
        "total_columns": total_columns,
        "prediction_drift_score": round(pred_drift_score, 6),
        "prediction_drift_detected": pred_drift_detected,
        "mean_predicted_churn_rate": round(mean_predicted_churn_rate, 6),
        "missing_values_share": round(missing_values_share, 6),
        "feature_missing_share": {k: round(v, 6) for k, v in feature_missing_share.items()},
        "f1_score": round(f1_val, 6) if f1_val is not None else None,
        "pr_auc": round(pr_auc_val, 6) if pr_auc_val is not None else None,
        "roc_auc": round(roc_auc_val, 6) if roc_auc_val is not None else None,
        "features": features_summary,
        "report_html_path": report_html_path,
    }

    if reports_dir is not None:
        json_file = Path(reports_dir) / "latest_drift_summary.json"
        with open(json_file, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        os.chmod(json_file, 0o644) if os.name != "nt" else None

    return summary
