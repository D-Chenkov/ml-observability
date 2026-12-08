"""Self-contained CI/CD drift evaluation and gated retraining runner for GitHub Actions."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

from ml_obs.config import Settings
from ml_obs.data.generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_churn_batch
from ml_obs.db.store import TelemetryStore
from ml_obs.ml.registry import ModelRegistryClient
from ml_obs.ml.trainer import bootstrap_baseline, retrain_challenger
from ml_obs.monitor.evaluator import evaluate_window


def main() -> int:
    parser = argparse.ArgumentParser(description="CI/CD Evidently drift check + MLflow gated retrain.")
    parser.add_argument("--drift-factor", type=float, default=0.85)
    parser.add_argument("--missing-rate", type=float, default=0.12)
    parser.add_argument("--concept-shift", type=float, default=1.0)
    parser.add_argument("--reports-dir", default="./reports")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ci_mlobs_") as tmp:
        tmp_path = Path(tmp)
        db_url = f"sqlite:///{(tmp_path / 'telemetry.db').as_posix()}"
        mlflow_uri = (tmp_path / "mlruns").as_uri()

        settings = Settings(
            telemetry_db_url=db_url,
            mlflow_tracking_uri=mlflow_uri,
            reports_dir=str(reports_dir),
            retrain_min_labeled_rows=100,
        )
        store = TelemetryStore(db_url)
        try:
            registry = ModelRegistryClient(
                tracking_uri=mlflow_uri,
                experiment_name=settings.mlflow_experiment_name,
                model_name=settings.mlflow_model_name,
            )

            # 1. Bootstrap baseline v1 champion
            boot = bootstrap_baseline(
                settings=settings, store=store, registry=registry, n_samples=2000
            )
            champion = registry.load_champion_model()
            ref_df, ref_version = store.load_reference_dataset()

            # 2. Score incoming batch with configurable drift injection
            regime = "drifted" if args.drift_factor > 0 else "baseline"
            batch_df = generate_churn_batch(
                n_samples=420,
                seed=202,
                regime=regime,
                drift_factor=args.drift_factor,
                missing_rate=args.missing_rate,
                concept_shift=args.concept_shift,
                include_target=True,
            )
            probs = champion.model.predict_proba(batch_df[FEATURE_COLUMNS])[:, 1]
            preds = (probs >= 0.5).astype(int)

            records = []
            for idx, row in enumerate(batch_df.to_dict(orient="records")):
                rec = {col: row[col] for col in FEATURE_COLUMNS}
                rec.update(
                    {
                        "request_id": str(uuid.uuid4()),
                        "prediction": int(preds[idx]),
                        "churn_probability": float(probs[idx]),
                        "model_version": champion.version,
                        "actual_label": int(row[TARGET_COLUMN]),
                        "batch_tag": "ci_eval",
                    }
                )
                records.append(rec)
            store.log_predictions(records)

            current_df = store.fetch_recent_predictions(limit=420, model_version=champion.version)
            drift_summary = evaluate_window(
                reference_df=ref_df,
                current_df=current_df,
                model_version=ref_version,
                drift_share_threshold=settings.drift_share_threshold,
                reports_dir=reports_dir,
                save_html=True,
            )

            # 3. Conditionally trigger MLflow Champion-vs-Challenger retraining gate
            retrain_summary: dict | None = None
            if drift_summary["dataset_drift"] or (
                drift_summary["f1_score"] is not None
                and drift_summary["f1_score"] < settings.min_f1_floor
            ):
                res = retrain_challenger(
                    settings=settings,
                    store=store,
                    trigger_source="github_actions",
                    trigger_reason=(
                        f"CI drift breach: drift_share={drift_summary['drift_share']:.2%}, "
                        f"f1={drift_summary['f1_score']}"
                    ),
                    registry=registry,
                )
                retrain_summary = {
                    "promoted": res.promoted,
                    "gate_reason": res.gate_reason,
                    "champion_version": res.champion_version,
                    "challenger_version": res.challenger_version,
                    "champion_f1": res.champion_metrics.get("f1"),
                    "challenger_f1": res.challenger_metrics.get("f1"),
                    "champion_pr_auc": res.champion_metrics.get("pr_auc"),
                    "challenger_pr_auc": res.challenger_metrics.get("pr_auc"),
                }

            output = {
                "bootstrap_champion_version": boot["champion_version"],
                "drift_evaluation": drift_summary,
                "retraining": retrain_summary,
            }
            print(json.dumps(output, indent=2))

            # Write GitHub Actions Step Summary when running in CI
            step_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
            if step_summary_path:
                lines = [
                    "## Evidently AI Drift Check & Automated Retraining Report",
                    "",
                    "| Metric | Value |",
                    "|---|---|",
                    f"| Dataset Drift Detected | `{drift_summary['dataset_drift']}` |",
                    f"| Drift Share | `{drift_summary['drift_share']:.1%}` ({drift_summary['drifted_columns']}/{drift_summary['total_columns']} features) |",
                    f"| Prediction Drift Score | `{drift_summary['prediction_drift_score']:.4f}` |",
                    f"| Missing Values Share | `{drift_summary['missing_values_share']:.2%}` |",
                    f"| Live Window F1 Score | `{drift_summary['f1_score']}` |",
                    "",
                ]
                if retrain_summary:
                    lines += [
                        "### Champion-vs-Challenger Promotion Gate",
                        "",
                        f"- **Verdict:** `{'PROMOTED' if retrain_summary['promoted'] else 'REJECTED'}`",
                        f"- **Champion (v{retrain_summary['champion_version']}) Holdout F1:** `{retrain_summary['champion_f1']:.4f}` (PR-AUC: `{retrain_summary['champion_pr_auc']:.4f}`)",
                        f"- **Challenger (v{retrain_summary['challenger_version']}) Holdout F1:** `{retrain_summary['challenger_f1']:.4f}` (PR-AUC: `{retrain_summary['challenger_pr_auc']:.4f}`)",
                        f"- **Gate Reason:** {retrain_summary['gate_reason']}",
                    ]
                else:
                    lines.append("No drift threshold breached — retraining skipped.")

                with open(step_summary_path, "a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
        finally:
            store.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
