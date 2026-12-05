"""Compare each production week against the reference data with Evidently.

For every week it:
  1. adds the model's predictions,
  2. runs an Evidently Report (data summary + data drift + regression quality),
  3. saves the full interactive report to reports/<week>.html,
  4. turns the report into a short summary and an OK / ALERT decision.

Usage:
  python -m src.monitor                    # all weeks, prints a table
  python -m src.monitor --batch week_1 --gate
      # one week; exit code 1 on ALERT (what a cron job or CI step would use)
"""
import argparse
import json
import sys

import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset, DataSummaryPreset, RegressionPreset

from src.config import (
    BASELINE_PATH, COLUMN_DRIFT_THRESHOLD, DRIFT_METHOD, DRIFT_SHARE_LIMIT,
    FEATURES, MAE_INCREASE_LIMIT, MODEL_PATH, PREDICTION, REPORT_DIR, TARGET,
)
from src.simulate import load_batch
from src.train import add_predictions

WEEKS = ["week_1", "week_2", "week_3"]


def to_evidently(df: pd.DataFrame) -> Dataset:
    """Wrap a DataFrame so Evidently knows which column is which."""
    definition = DataDefinition(
        numerical_columns=FEATURES + [TARGET, PREDICTION],
        regression=[Regression(target=TARGET, prediction=PREDICTION)],
    )
    return Dataset.from_pandas(df, data_definition=definition)


def build_report() -> Report:
    return Report([
        DataSummaryPreset(),
        DataDriftPreset(
            columns=FEATURES,
            num_method=DRIFT_METHOD,
            num_threshold=COLUMN_DRIFT_THRESHOLD,
        ),
        RegressionPreset(),
    ])


def run_report(reference: pd.DataFrame, current: pd.DataFrame, timestamp=None) -> Snapshot:
    # Evidently's argument order is (current, reference).
    return build_report().run(to_evidently(current), to_evidently(reference), timestamp=timestamp)


def summarize(snapshot: Snapshot, reference_mae: float) -> dict:
    """Pull the few numbers we care about out of Evidently's full result."""
    drift_share, current_mae = None, None
    drift_scores = {}
    for metric in snapshot.dict()["metrics"]:
        name, value = metric["metric_name"], metric["value"]
        if name.startswith("DriftedColumnsCount"):
            drift_share = float(value["share"])
        elif name.startswith("ValueDrift"):
            drift_scores[metric["config"]["column"]] = float(value)
        elif name.startswith("MAE("):
            current_mae = float(value["mean"])

    drifted = sorted(c for c, score in drift_scores.items() if score >= COLUMN_DRIFT_THRESHOLD)
    mae_change = (current_mae - reference_mae) / reference_mae
    return {
        "drift_share": round(drift_share, 3),
        "drifted_columns": drifted,
        "drift_scores": {c: round(s, 3) for c, s in drift_scores.items()},
        "reference_mae": round(reference_mae, 3),
        "current_mae": round(current_mae, 3),
        "mae_change": round(mae_change, 3),
    }


def decide(summary: dict) -> tuple[str, list[str]]:
    """Turn the summary into OK / ALERT plus human-readable reasons."""
    reasons = []
    if summary["drift_share"] >= DRIFT_SHARE_LIMIT:
        reasons.append(
            f"data drift: {len(summary['drifted_columns'])} of {len(FEATURES)} features "
            f"drifted ({', '.join(summary['drifted_columns'])})"
        )
    if summary["mae_change"] > MAE_INCREASE_LIMIT:
        reasons.append(f"model got worse: MAE up {summary['mae_change']:.0%} vs launch week")
    return ("ALERT" if reasons else "OK"), reasons


def check_week(week: str, model, reference: pd.DataFrame, reference_mae: float) -> dict:
    current = add_predictions(model, load_batch(week))
    snapshot = run_report(reference, current)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_DIR / f"{week}.html"))

    summary = summarize(snapshot, reference_mae)
    status, reasons = decide(summary)
    result = {"week": week, "rows": len(current), "status": status, "reasons": reasons, **summary}
    (REPORT_DIR / f"{week}_summary.json").write_text(json.dumps(result, indent=2))
    return result


def print_table(results: list[dict]) -> None:
    print(f"\n{'week':<8}{'rows':>6}{'drift share':>13}{'MAE':>8}{'vs launch':>11}   status")
    print("-" * 60)
    for r in results:
        print(f"{r['week']:<8}{r['rows']:>6}{r['drift_share']:>13.0%}{r['current_mae']:>8.3f}"
              f"{r['mae_change']:>+11.0%}   {r['status']}")
        for reason in r["reasons"]:
            print(f"{'':8}-> {reason}")
    print(f"\nLaunch-week MAE: {results[0]['reference_mae']:.3f}. HTML reports in {REPORT_DIR}/")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--batch", choices=WEEKS, help="check one week only")
    parser.add_argument("--gate", action="store_true", help="exit with code 1 if any week is ALERT")
    args = parser.parse_args(argv)

    model = joblib.load(MODEL_PATH)
    reference = add_predictions(model, load_batch("reference"))
    reference_mae = json.loads(BASELINE_PATH.read_text())["reference_mae"]

    weeks = [args.batch] if args.batch else WEEKS
    results = [check_week(w, model, reference, reference_mae) for w in weeks]
    print_table(results)

    if args.gate and any(r["status"] == "ALERT" for r in results):
        print("\nGate FAILED: investigate before trusting this model on this data.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
