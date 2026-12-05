import warnings

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src import monitor, simulate
from src.config import FEATURES, PREDICTION, TARGET
from src.train import add_predictions

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def batches():
    return simulate.make_batches(simulate.load_data())


@pytest.fixture(scope="session")
def model(batches):
    # Smaller forest than train.py so the tests stay fast.
    m = RandomForestRegressor(n_estimators=30, max_depth=12, random_state=0, n_jobs=-1)
    return m.fit(batches["train"][FEATURES], batches["train"][TARGET])


@pytest.fixture(scope="session")
def reference(model, batches):
    return add_predictions(model, batches["reference"])


@pytest.fixture(scope="session")
def reference_mae(reference):
    return mean_absolute_error(reference[TARGET], reference[PREDICTION])


@pytest.fixture(scope="session")
def summaries(model, batches, reference, reference_mae):
    """Evidently summary for each simulated week (computed once)."""
    out = {}
    for week in monitor.WEEKS:
        current = add_predictions(model, batches[week])
        out[week] = monitor.summarize(monitor.run_report(reference, current), reference_mae)
    return out


@pytest.fixture
def project_on_disk(tmp_path, monkeypatch, batches, model, reference_mae):
    """Write batches/model/baseline into tmp_path and point the code at it."""
    batch_dir = tmp_path / "batches"
    monkeypatch.setattr(simulate, "BATCH_DIR", batch_dir)
    simulate.save_batches(batches)

    model_path, baseline_path = tmp_path / "model.joblib", tmp_path / "baseline.json"
    joblib.dump(model, model_path)
    baseline_path.write_text(pd.Series({"reference_mae": reference_mae}).to_json())

    monkeypatch.setattr(monitor, "MODEL_PATH", model_path)
    monkeypatch.setattr(monitor, "BASELINE_PATH", baseline_path)
    monkeypatch.setattr(monitor, "REPORT_DIR", tmp_path / "reports")
    return tmp_path
