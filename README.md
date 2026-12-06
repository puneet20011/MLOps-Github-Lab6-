# MLOps Lab 6: Model Monitoring with Evidently AI 

Based on [`Labs/Data_Labs/Data_Monitoring/Evidently_AI`](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI) from the course repo.

The original lab runs one `DataDriftPreset` report on the Adult dataset in a notebook and sends it to Evidently Cloud. This version turns that into a small, **fully local** monitoring pipeline for a house-price model:

- three simulated "production weeks", each with a different problem,
- one Evidently report per week (data summary + data drift + model quality),
- an **OK / ALERT gate** that a cron job or CI step can act on (exit code 1 on ALERT),
- a **monitoring dashboard** in the self-hosted Evidently UI that shows metrics over time,
- 13 pytest tests and a GitHub Actions workflow.

## The idea in one paragraph

A model is trained on data from the past. After it goes live, the incoming data can change. This is called **data drift**. When it happens, predictions can quietly get worse. Monitoring means regularly comparing **new data** with a **reference** (data from launch week, when we knew the model worked) and raising an alert when they differ too much. Evidently runs the statistics for that comparison: for each column it measures how far apart the two distributions are (here: Wasserstein distance) and calls the column "drifted" if that distance is above a threshold.

## The story: four weeks of a house-price model

Dataset: California Housing (20,640 districts, 8 features, target = median house value in $100k).

| batch | what happens | rows |
|---|---|---|
| `train` | the model learns from this | 8,256 |
| `reference` | launch week, the baseline everything is compared with | 3,000 |
| `week_1` | normal traffic, nothing changed | 2,000 |
| `week_2` | **upstream bug**: income now arrives in a different unit (`MedInc × 1.5`) | 2,000 |
| `week_3` | **business expands**: only Northern California districts (latitude ≥ 38) | 842 |

## Results

```
week      rows  drift share     MAE  vs launch   status
------------------------------------------------------------
week_1    2000           0%   0.348        -2%   OK
week_2    2000          12%   0.865      +143%   ALERT
        -> model got worse: MAE up 143% vs launch week
week_3     842         100%   0.297       -17%   ALERT
        -> data drift: 8 of 8 features drifted (AveBedrms, AveOccup, AveRooms, HouseAge, Latitude, Longitude, MedInc, Population)

Launch-week MAE: 0.356.
```

**What this shows:**

1. **Week 1:** same kind of data, same error. No alert, as expected.
2. **Week 2:** only **1 of 8** features drifted, so a "share of drifted columns" rule alone would have missed it. But it was the most important feature (income), and the error more than doubled. **A small amount of drift can still break a model.** This is why the gate checks drift *and* model error.
3. **Week 3:** **every** feature drifted, yet the error actually went *down*, because Northern California districts happen to be easy for this model. **Drift does not always mean the model is broken.** It is a warning to look, not proof of failure.

In real life the true prices (labels) often arrive weeks later, so the error can't be measured right away. Drift is then the **early warning**, and the error check confirms it once labels arrive.

### Alert rules (`src/config.py`)

| rule | threshold | meaning |
|---|---|---|
| column drift | Wasserstein distance ≥ 0.1 | one feature's distribution moved |
| drift alert | ≥ 25 % of features drifted (2 of 8) | the data as a whole looks different |
| performance alert | MAE > 20 % worse than launch week | the model is making bigger mistakes |

## Screenshots

Monitoring dashboard (self-hosted Evidently UI, `./ui.sh`): drift share, MAE and per-feature drift over the four weeks.

![dashboard](screenshots/dashboard.png)

Week 2 HTML report: the `MedInc` histogram (red = this week, grey = reference) has visibly shifted right.

![week 2 report](screenshots/week2_report.png)

## Project layout

```
src/
  config.py      paths, column names, thresholds (one place to tweak)
  simulate.py    split data into train / reference / week_1..3
  train.py       train RandomForest, save model + launch-week MAE baseline
  monitor.py     Evidently reports, summary, OK/ALERT decision, --gate exit code
  dashboard.py   store all weeks in a local Evidently workspace + dashboard panels
tests/           13 pytest tests (batches, drift detection, alert rules, gate)
reports/         <week>.html (full interactive report) + <week>_summary.json
run_all.sh       run the whole pipeline
ui.sh            open the Evidently UI on http://127.0.0.1:8001
.github/workflows/monitoring.yml   CI: tests + pipeline + gate checks
```

## How to run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./run_all.sh                     # simulate -> train -> monitor -> dashboard
open reports/week_2.html         # full Evidently report for one week
./ui.sh                          # dashboard at http://127.0.0.1:8001

python -m src.monitor --batch week_2 --gate; echo $?   # 1 = ALERT (blocks a pipeline)
pytest -v                        # 13 tests
```

## CI (GitHub Actions)

On every push the workflow:
1. runs the 13 tests,
2. builds the batches, trains the model, and produces the reports for all weeks,
3. runs the gate on `week_1` (must pass) and on `week_2` (must **fail**), so the alert logic itself is checked,
4. uploads the HTML reports as a build artifact (`evidently-reports`).

## Differences from the original lab

| original notebook | this lab |
|---|---|
| Adult (census) dataset, split by education | California Housing with three realistic failure stories |
| data drift only | data summary + data drift + **model quality (MAE)** |
| report shown in the notebook | HTML + JSON per week, and a pass/fail gate with exit codes |
| Evidently **Cloud** (needs an account and an API token) | self-hosted **local** Evidently UI, no account or token needed |
| no tests | 13 pytest tests + CI |

## Gotchas found along the way

- **Evidently 0.7.x does not work with pandas 3** (`ImportError: infer_dtype_from_object`), so pandas is pinned to 2.3.3.
- `report.run(current, reference)`: **current comes first**. It's easy to swap them by mistake.
- By default Evidently picks a different statistical test depending on data size (p-value tests for small samples, distance tests for large ones), which flips the meaning of "above threshold". Setting `num_method="wasserstein"` keeps the rule the same for every week (`score ≥ 0.1` = drift).
- With `include_tests=True`, Evidently auto-generates many tests (e.g. "max value within ±10 %") that fail on ordinary random samples, which makes the output noisy. This lab uses its own two clear rules instead.
- Evidently UI default port 8000 is often taken, so `ui.sh` uses 8001.
