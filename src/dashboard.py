"""Store every week's report in a local Evidently workspace so the Evidently
UI can show the metrics as a monitoring dashboard over time.

  python -m src.dashboard     # fills ./workspace
  ./ui.sh                     # opens the UI at http://127.0.0.1:8001
"""
import json
from datetime import datetime

import joblib
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel, text_panel
from evidently.ui.workspace import Workspace

from src.config import BASELINE_PATH, FEATURES, MODEL_PATH, WORKSPACE_DIR
from src.monitor import WEEKS, run_report
from src.simulate import load_batch
from src.train import add_predictions

PROJECT_NAME = "California Housing - model monitoring"
# Pretend dates so the dashboard has a time axis.
DATES = {
    "reference": datetime(2026, 11, 2),
    "week_1": datetime(2026, 11, 9),
    "week_2": datetime(2026, 11, 16),
    "week_3": datetime(2026, 11, 23),
}


def metric(name: str) -> str:
    return f"evidently:metric_v2:{name}"


def add_panels(project) -> None:
    project.dashboard.add_panel(text_panel(
        title="California Housing price model",
        description="Each point is one week of production data compared with launch week.",
    ))
    project.dashboard.add_panel(counter_panel(
        title="Rows checked (all weeks)", size="half", aggregation="sum",
        values=[PanelMetric(legend="rows", metric=metric("RowCount"))],
    ))
    project.dashboard.add_panel(counter_panel(
        title="Share of drifted features (latest week)", size="half", aggregation="last",
        values=[PanelMetric(legend="share", metric=metric("DriftedColumnsCount"),
                            metric_labels={"value_type": "share"})],
    ))
    project.dashboard.add_panel(line_plot_panel(
        title="Share of drifted features", size="half",
        values=[PanelMetric(legend="share", metric=metric("DriftedColumnsCount"),
                            metric_labels={"value_type": "share"})],
    ))
    project.dashboard.add_panel(line_plot_panel(
        title="Model error (MAE)", size="half",
        values=[PanelMetric(legend="MAE", metric=metric("MAE"),
                            metric_labels={"value_type": "mean"})],
    ))
    project.dashboard.add_panel(line_plot_panel(
        title="Drift score per feature (Wasserstein distance)",
        values=[PanelMetric(legend=col, metric=metric("ValueDrift"), metric_labels={"column": col})
                for col in FEATURES],
    ))
    project.save()


def build_workspace() -> str:
    ws = Workspace(str(WORKSPACE_DIR))
    for old in ws.search_project(PROJECT_NAME):  # start fresh on every run
        ws.delete_project(old.id)

    project = ws.create_project(PROJECT_NAME, description="Evidently lab 6: drift + performance monitoring")
    add_panels(project)

    model = joblib.load(MODEL_PATH)
    reference = add_predictions(model, load_batch("reference"))
    for week in ["reference"] + WEEKS:
        current = reference if week == "reference" else add_predictions(model, load_batch(week))
        snapshot = run_report(reference, current, timestamp=DATES[week])
        ws.add_run(project.id, snapshot, name=week)
        print(f"added {week} ({DATES[week]:%Y-%m-%d})")
    print(f"\nWorkspace ready in {WORKSPACE_DIR}. Run ./ui.sh to view it.")
    return str(project.id)


if __name__ == "__main__":
    json.loads(BASELINE_PATH.read_text())  # fail early if train.py was not run
    build_workspace()
