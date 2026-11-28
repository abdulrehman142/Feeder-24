# FEEDER-24

Leakage-safe trip prediction, uninterrupted-demand forecasting and pickup-aware load-shedding optimization. All development used the supplied competition archive; no external data or leaderboard scores were used.

## Results

Candidates were selected on September 2025, January 2026, March 2026 and May 2026. Cutoffs were calibrated on the first three blocks and evaluated on May. June was previously inspected during baseline work: it is an **audit set**, not a fresh untouched holdout, and was excluded from the new model selection.

| June audit metric | Original baseline | Selected ensemble |
|---|---:|---:|
| Trip ROC-AUC | 0.79074 | **0.79646** |
| Trip F1 | 0.33995 | **0.35388** |
| Demand RMSE (MW) | 0.50287 | **0.48073** |
| Demand R² | 0.92922 | **0.93531** |

Demand scores cover 20,180 clean observed hours, not latent demand during outages. Trip scores cover 4,800 blocks, including 468 positives. Pooled development demand RMSE improved from 0.35166 to 0.33829 MW. Local results cannot establish the hidden leaderboard optimum.

The selected classifier blends 75% original CatBoost with 25% richer-feature LightGBM, using a 0.10 cutoff. The forecaster blends 50% richer CatBoost with 50% residual LightGBM. Four single models per task and fixed cross-family blends were compared. Configuration and ranking tables are in `params.yaml` and `artifacts/optimized/leaderboard_*.csv`.

## Use the Desktop project

This project lives in `~/Desktop/Feeder-24`, with the local environment installed.

- Double-click `run.command` to run genuine inference on `data/test` and regenerate all three CSVs and the report.
- Open `submissions/control_room.html`, or start `dashboard.command` and visit http://127.0.0.1:8765/submissions/control_room.html.
- Start `mlflow.command` and visit http://127.0.0.1:5001 to compare experiments. Both servers may already be running in the development session; stop the existing instance before starting another on the same port.
- Run `./run.command /absolute/path/to/new/test/folder` to process a new folder with the same schema. No manual retraining or copied predictions are used.

The finalized outputs contain 2,400 trip rows and 14,400 rows each for demand and shedding. No critical feeder is deliberately shed.

## After cloning

Python 3.12 is the tested runtime. The project is tested on macOS ARM64. LightGBM may require a platform OpenMP runtime on other systems.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python restore_data.py
python restore_champion.py
python mvp.py --data data --folder data/test --models artifacts/optimized/models.pkl --output submissions
```

`dataset/FEEDER-24_data.zip` contains the supplied CSVs and requires no external download. `release/` contains the checked champion models, comparison tables, reserve selection and generated outputs for a quick start. The original baseline remains in `artifacts/models.pkl` and `artifacts/metrics.json`; current results and model selection are under `artifacts/optimized/`. Raw data, caches, the local environment and the MLflow database are excluded from Git. The model snapshot in `release/` is independent of DVC's ignored working outputs.

## Reproduce and compare

```sh
source .venv/bin/activate
./dvc.command repro
./dvc.command metrics show
./dvc.command params diff
./dvc.command exp show
```

`dvc.yaml` defines prepare → compare → margin → predict → check. `data.dvc` hashes the supplied data; `dvc.lock` records the executed dependencies, parameters and outputs. DVC caches remain inside this project. No external DVC storage remote is configured; the bundled archive and executable pipeline allow rebuilding locally.

For a new tracked experiment:

```sh
./dvc.command exp run -n my-comparison
./dvc.command exp show
```

Edit `params.yaml` first to change candidates, blend weights or the reserve grid. Do not select parameters using test scores or repeatedly promote changes based on June. Updated data/configuration runs create fresh MLflow records. Original training/comparison took 829 seconds; runtime depends on hardware and matrix size. Time-limited MILP incumbents can vary slightly between runs.

MLflow recorded 65 original runs: fold fits, candidate selection, June audit, the full comparison and reserve scenarios. Runs include parameters, metrics, phase/provenance tags and importance artifacts; selected models and comparison files are logged as artifacts. A portable result snapshot is `artifacts/optimized/mlflow_runs.csv`. After cloning, optionally run `python import_tracking.py` to display those recorded metrics in a fresh MLflow database, explicitly tagged as historical imports. This does not retrain models.

MLflow follows its [local database workflow](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/). DVC stages follow the [pipeline specification](https://doc.dvc.org/user-guide/pipelines/defining-pipelines).

## Data and feature contract

Meters are converted UTC → PKT. Duplicate feeder/timestamp keys are aggregated by median. A fixed scale-separation rule divides loads above 100 by 1,000: 35,797 rows on seven feeders. Training has 2,273 duplicate keys, 4,742 missing active readings and 4,271 unlogged zero-load hours; test has 495 duplicate keys. Trip labels exactly match logged trip starts. Inactive, outage-overlapping, restoration-buffer, nonpositive and voltage-invalid readings are excluded as demand targets, leaving 360,886 clean observations.

Every dynamic feature is frozen at midnight and uses at most seven historical days. Each test window is processed independently. Features include same-hour lags, voltage stress, trip/restoration recency, completed-trip duration, load trends and station trip history. Future meter/trip mutation and seven-day-history equivalence tests pass. A boundary guard prevents logs ending before a window from contaminating its restoration mask.

Complaints are excluded because archival training counts cannot be established as available at midnight. Target-day weather is an allowed input; training observed weather remains a better-information proxy for test forecasts. Structural-change candidates are reported without inventing feeder reassignment history.

## Reserve and replay limitations

A finite-state MILP models 24-hour schedules, capped restoration pickup, critical protection, breaker overload and soft six-hour daily/two-hour consecutive penalties. Each station/day has a two-second solve budget with a greedy fallback.

The 3% reserve minimizes mean cost across 360 bootstrap scenarios with synthetic supply ratios 70%, 85% and 100%. Error samples come from 2,567 complete station-hours in the first three development blocks; forecast trajectories come from two May days. Six reserves (0%, 3%, 5%, 8%, 10%, 15%) were compared. Mean scenario cost is 1,256.32 at 3%, versus 1,300.04 at 8%; the cluster-bootstrap interval for the difference includes zero. This is weak scenario evidence, not an observed Task C improvement. Missing latent demand and historical supply prevent true cost validation. Complete-observation errors are also selection-biased, and the scenarios do not capture every temporal dependence.

Daily/run limits are interpreted as deliberate shedding; breaker interruptions do not advance the pickup streak. Confirm the treatment of breaker interruptions against an official scorer if supplied. The replay tests validate this documented interpretation, not an unavailable official implementation.

## Checks and source

```sh
python test_rules.py
python test_advanced.py
python check_outputs.py --report artifacts/submission_checks.json
```

`test_rules.py` includes six rule/optimization tests and exhaustive enumeration on a small instance. `test_advanced.py` requires prepared features and verifies causality/window equivalence. `test_report.cjs` optionally checks report logic with Node.js. The dashboard was visually inspected with the chart and station/date filters verified. See `MODEL_CARD.md`, `metrics_dvc.json`, the audit JSON files and comparison tables for measured findings.

![Visually reviewed control-room chart](artifacts/dashboard_review.png)
