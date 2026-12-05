"""Split the housing data into a training set, a reference set, and three
"production weeks", each telling a different monitoring story.

  train     -> the model learns from this
  reference -> data from launch week; everything new is compared against it
  week_1    -> normal traffic (should look like the reference)
  week_2    -> upstream bug: income now arrives in a different unit (x1.5)
  week_3    -> business expands: only Northern California districts arrive
"""
import pandas as pd

from src.config import BATCH_DIR, DATA_CSV, SEED

BATCH_SIZE = 2000


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_CSV)


def make_batches(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    train = df.sample(frac=0.4, random_state=seed)
    rest = df.drop(train.index)

    reference = rest.sample(n=3000, random_state=seed)
    rest = rest.drop(reference.index)

    week_1 = rest.sample(n=BATCH_SIZE, random_state=seed)
    rest = rest.drop(week_1.index)

    week_2 = rest.sample(n=BATCH_SIZE, random_state=seed)
    rest = rest.drop(week_2.index)
    week_2 = week_2.copy()
    week_2["MedInc"] = week_2["MedInc"] * 1.5  # the "unit bug"

    north = rest[rest["Latitude"] >= 38.0]
    week_3 = north.sample(n=min(BATCH_SIZE, len(north)), random_state=seed)

    return {
        "train": train,
        "reference": reference,
        "week_1": week_1,
        "week_2": week_2,
        "week_3": week_3,
    }


def save_batches(batches: dict[str, pd.DataFrame]) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in batches.items():
        frame.to_csv(BATCH_DIR / f"{name}.csv", index=False)


def load_batch(name: str) -> pd.DataFrame:
    return pd.read_csv(BATCH_DIR / f"{name}.csv")


if __name__ == "__main__":
    batches = make_batches(load_data())
    save_batches(batches)
    for name, frame in batches.items():
        print(f"{name:<10} {len(frame):>5} rows")
    print(f"Saved to {BATCH_DIR}")
