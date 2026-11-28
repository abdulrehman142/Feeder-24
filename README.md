# FEEDER — Grid intelligence

A React + TypeScript control room backed by FastAPI, trained demand/trip models, and a pickup-aware dispatch optimizer. The project lives in `~/Desktop/Feeder-24`.

## Open the app

Double-click **Start.command**, then open **http://127.0.0.1:8000**. The backend serves the built React application and API together.

The opening view uses the supplied 300-frame sequence, tied to scroll progress. Browser-ready WebP derivatives load progressively with bounded decoded-frame and pending-request caches. Reduced-motion preferences receive a static frame. Original PNGs remain in `frontend/frames/` locally and are excluded from Git.

The application provides:

- Station/day views, demand forecasts and feeder-level six-hour trip probabilities.
- Pickup-aware dispatch scenarios with adjustable reserve and saving as a new run.
- Dataset ZIP upload, asynchronous saved-model inference, progress and persistent run history.
- CSV exports with correct competition IDs and schemas.
- A Model Lab that links to the **final comparison in MLflow**, without presenting historical comparison scores in the app.

## Final comparison and selected models

Open the Model Lab, then **Open final comparison**. The filtered MLflow experiment is **FEEDER24 — Final comparison — Official metrics**. It contains fresh out-of-time evaluations and final summary rows, using ROC-AUC/F1 for classification and RMSE/R² for regression. Historical research and synthetic stress experiments are separate.

Selected final pipelines:

- **Task A:** 75% of the original boosted ensemble plus 25% CatBoost with historical six-hour block conditions.
- **Task B:** CatBoost, residual LightGBM and XGBoost blended per feeder with a weather-matched ridge forecast.
- **Task C:** 24-hour compact MILP followed by nominal/reserve replay refinement, with restoration pickup, critical protection and soft outage penalties; 3% reserve selected in development-derived diagnostic scenarios.

Linear/logistic baselines, XGBoost, LightGBM and CatBoost were compared. Random Forest and TabPFN were deferred after scope was narrowed. No unexecuted model is assigned a score.

The broad backtest covers six full target months (181 days), with 28,588 trip blocks and 137,312 usable demand observations. Every scored month follows its training cutoff. First-fold cutoffs use an inner historical calibration period; later cutoffs use earlier out-of-time predictions. Some periods had previously been inspected: this is a broad rolling backtest, not a new untouched holdout. Selected pipelines are then refit on all historical training data.

The supplied 15 test windows are **unlabeled**. All 2,400 trip rows and 14,400 demand/dispatch rows were inferred and checked, but true test scores cannot be computed. True latent outage demand and historical station supply are unavailable, so an official Total Replay Cost is not invented. The Task C final MLflow record explicitly marks that score unavailable. Synthetic replay costs remain in their separate QA experiment.

## Final submission copies

The current good set is frozen in:

- Loose Desktop exports can lag a promotion. Check `reports/final_audit.json` before using them.
- Project working results: `outputs/reference/`.
- Frozen release: `releases/final_submission/`.
- ZIP: `releases/FEEDER24_submissions.zip`.

The project copies have identical recorded hashes. `releases/final_submission/manifest.json` links the files to the pinned model artifact stored alongside it. Later research reruns do not replace the active release. `python scripts/freeze_exports.py --desktop` validates/synchronizes that set; it refuses to silently replace frozen files with different predictions. No public leaderboard feedback was used for tuning. Submitting a new model requires an explicit reviewed promotion, not automatic replacement during experiments.

## Project layout

```text
Feeder-24/
├── Start.command                 # One app launcher
├── frontend/                     # React, styles, scroll sequence
│   ├── src/
│   ├── public/sequence/           # Browser-ready frames
│   └── frames/                    # Local original frames; ignored
├── backend/                      # FastAPI endpoints and local job/run storage
├── src/feeder24/                  # Features, models, evaluations and optimizer
├── scripts/                      # Launch, restore, export and stress tools
├── tests/                        # API, rule, time-boundary and schema tests
├── data/                         # Supplied CSVs, tracked by DVC
├── dataset/                      # Original-data archive for local restoration
├── artifacts/                    # Model artifacts and recorded evaluations
├── reports/                      # QA results and provenance
├── outputs/reference/            # Current validated CSVs
├── releases/                     # Model snapshots and final exports
├── logs/                         # Local logs; ignored
├── runtime/                      # Uploads, saved plans/runs and SQLite; ignored
├── params.yaml
├── dvc.yaml
└── requirements-lock.txt
```

## Setup after cloning

Python 3.12 and Node.js 22 are tested. No external datasets are fetched.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python scripts/restore_data.py
python scripts/restore_champion.py
npm ci --prefix frontend --cache frontend/.npm-cache
npm run build --prefix frontend
python scripts/start_app.py
```

`releases/current/` contains the selected model snapshot and checked reference outputs for a quick start. The local virtual environment, caches, database, logs and original 768 MB PNG sequence are not committed. The optimized sequence is included so the frontend builds without the original PNGs.

For frontend development, run `npm run dev --prefix frontend` with FastAPI on port 8000; Vite proxies `/api`. The generated app is not a hosted cloud deployment and has no connection to physical switchgear.

## Reproduce and track

```sh
source .venv/bin/activate
scripts/dvc.command repro
scripts/dvc.command status
scripts/dvc.command exp show
```

The active DVC pipeline is prepare → evaluate → audited_forecasts / margin → predict → check. Fresh DVC predictions go to `outputs/latest/`; the frozen reference/Desktop release is protected from research reruns. `data.dvc` and `dvc.lock` record input/output hashes and parameters. No external DVC storage remote is required: supplied inputs are restored from `dataset/FEEDER-24_data.zip`. MLflow runs are local in `mlflow.db`; use `scripts/mlflow.command` to start its UI on port 5001. Saved final metrics can be restored into a fresh local MLflow database after cloning with `python scripts/import_tracking.py`; imported records are explicitly labeled historical, not new fits.

## Robustness and tests

```sh
python -m unittest discover -s tests
python tests/test_advanced.py
python scripts/smoke_test_app.py       # Requires the live app
python scripts/stress_test.py
```

Synthetic QA uses six raw-data scenarios: clean data, missing readings, mixed time formats, scale/duplicate corruption, extreme forecast weather and zero supply. A separate 100,000-row perturbed feature batch checks finite probabilities and nonnegative demand. These are diagnostic tests, not training data or hidden-score estimates. ZIP traversal rejection, margin ranges, missing runs, saved-plan exports and exhaustive small-case optimizer checks are also tested.

Timestamp parsing supports naive UTC/Z meters and naive/offset PKT local logs, mixed ISO/day-first dates and clock values with/without seconds. Window bounds are checked before dense feature allocation. Forecast input tables are read/grouped once instead of repeatedly rereading the entire dataset per window. Point-in-time mutation and seven-day-history equivalence checks pass. Historical complaints remain excluded.

Known limits: observed training weather is a proxy for forecast weather; clean demand targets are non-randomly observed; synthetic scenarios do not establish generalization; optimizer incumbents can vary under their time limits. Daily/run penalties are interpreted as deliberate shedding, pending an official scorer's clarification. No finite test suite can guarantee absence of overfitting, underfitting or all unknown evaluator failures.

## Team T25 — final audit

The React app uses a horizontal Home/Forecast/Trip risk/Dispatch/Models/Data navigation, the supplied frame sequence, and a saved dark/light theme. Model comparisons remain in MLflow.

The replay optimizer uses a compact MILP verified against exhaustive schedules. Run `.venv/bin/python scripts/audit_dispatch.py` for the development-only comparison, and `.venv/bin/python scripts/upgrade_dispatch.py` to generate a candidate from the saved model forecasts. Promotion is explicit with `--promote --desktop`, preserves A/B, archives the previous release, and requires both development and all-window forecast checks. Diagnostic cost is not the official Total Replay Cost. The competition evaluates 15 windows: 5 public and 10 private.
