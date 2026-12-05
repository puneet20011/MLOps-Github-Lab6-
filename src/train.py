"""Train the model on the train split and record its launch-week MAE.

That launch MAE (on the reference set, which the model never saw) is the
baseline that monitor.py compares every later week against.
"""
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.config import BASELINE_PATH, FEATURES, MODEL_PATH, PREDICTION, SEED, TARGET
from src.simulate import load_batch


def train_model(train: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1)
    model.fit(train[FEATURES], train[TARGET])
    return model


def add_predictions(model, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[PREDICTION] = model.predict(out[FEATURES])
    return out


def main() -> None:
    model = train_model(load_batch("train"))
    reference = add_predictions(model, load_batch("reference"))
    baseline_mae = mean_absolute_error(reference[TARGET], reference[PREDICTION])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    BASELINE_PATH.write_text(json.dumps({"reference_mae": baseline_mae}, indent=2))
    print(f"Model saved to {MODEL_PATH}")
    print(f"Launch-week (reference) MAE: {baseline_mae:.3f}  (x $100k)")


if __name__ == "__main__":
    main()
