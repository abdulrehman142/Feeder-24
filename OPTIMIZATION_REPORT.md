# FEEDER-24 optimization audit

## Team 25 follow-up and current release

The screenshots show 44.57 → 44.64/55 over two public submissions. Task A stayed at 11.95/15, B stayed at 13.18/15 and C rose from 19.44 to 19.51/25. There is no official score for the updated files below. All model selection used historical validation.

All supplied CSVs matched the source archive byte for byte. Preprocessing now rejects future outage starts and off-grid forecast-weather timestamps. An open-ended trip no longer crashes interval handling. The upgraded causality check independently compares the matched-load and six-hour block features after mutating future records and truncating history. Model inference, desktop uploads and release exports share the same feature computations.

| Validation metric | Previous | Current |
|---|---:|---:|
| Rolling trip ROC-AUC | 0.75384 | 0.75630 |
| Rolling trip F1 | 0.25773 | 0.26033 |
| Rolling trip Brier score | 0.04325 | 0.04307 |
| Rolling demand RMSE, MW | 0.35635 | 0.35149 |
| Rolling demand MAE, MW | 0.21790 | 0.21387 |
| Rolling peak-decile demand RMSE, MW | 0.60096 | 0.59616 |
| May trip ROC-AUC / F1 | 0.79778 / 0.32248 | 0.80088 / 0.33026 |
| May demand RMSE, MW | 0.41536 | 0.40675 |

Historical six-hour block features improved pooled trip ranking and reduced probability error. Threshold-only and linear recalibration gave mixed results. Trip precision is 19.32% and recall is 39.89%. For demand, fixed ridge blending helped three of six folds and worsened May. Learning the blend separately per feeder improved all five folds with previous out-of-fold predictions available. In the first fold the new method retains the base forecast. The May check uses only prior data for fitting and weighting. It is a development confirmation on previously studied dates. Full fold results are in the trip-block and analog comparison tables under `reports/`.

A new hourly subset search lowered cost on development and June-residual simulations. Its guarded version raised cost from 1,166.10 to 1,232.26 over 198 complete historical station-hours. It remains an offline experiment. With the established dispatch algorithm and time-varying synthetic supply, replacing the demand forecasts instead lowered observed-hour cost from 1,233.91 to 1,151.88. The comparator costs differ between runs because the solver is time-limited. Under the prior forecast the prior and final test-window plans cost 12,459.08 and 12,256.77. Under the new forecast the same plans cost 13,014.65 and 12,030.89. These are paired forecast replays and cannot establish leaderboard gains.

The final 15-window run took 125.87 seconds. It generated all required rows in official order and scheduled 1,908 feeder-hours off with zero deliberate critical shedding. No leaderboard entry was submitted. The released checkpoint, API reference outputs, model card and submission ZIP are synchronized in the Desktop project. **All three loose parent-Desktop CSVs are stale.** Use the files in `releases/final_submission/` or `releases/FEEDER24_submissions.zip`. The prior snapshot is backed up under `history/audit_backup/team25_followup/`.

The final suite passed 31 tests, including shuffled uploads through the real API job and export path. Seven synthetic raw-data scenarios and 100,000 perturbed predictions passed. Independently fitting all selected members from raw historical data reproduced 10,000 sampled predictions per task with maximum absolute difference zero. The complete solution archive and three-file submission archive were verified separately.

Reproduce the model extension after the original rolling evaluation with `scripts/evaluate_trip_blocks.py`, `scripts/evaluate_analog.py` and `scripts/fit_audited_models.py --out artifacts/audited_models`, using the project Python. DVC includes the additional stage. The pre-existing lock records the previous full research run. Run `scripts/evaluate_observed_dispatch.py --forecast-blend` for the paired observed-hour check. The material below documents the previous audit and its then-current release.


## Prior audit and release decision

Retain the trip and demand ensembles and the 0.145 trip cutoff. Change dispatch to improve the cost of the time-limited solver's plan. The primary selection evidence comes from paired, historical residual simulations. The competition test windows have no labels.

## Initial project and data

The Desktop checkout contains the FastAPI application, React dashboard, training scripts, versioned models, frozen exports and raw data. Training notebooks are absent. Training builds an hourly grid from PKT-normalized readings, aggregates duplicate keys by median, repairs a 1,000× unit shift, and masks inactive, low-voltage, nonpositive, outage and restoration hours before fitting demand. The cached training audit counts 456,963 readings, 2,273 duplicate keys and 35,797 scale corrections. Missing numerical features use the same model-specific transformation in training and inference. Historical complaints have a distribution shift and are excluded. Forecast models read the supplied window at runtime. The reference dashboard displays saved model outputs and the upload workflow runs fresh inference.

The active model combines lagged same-hour demand over seven days, historical outage, voltage and trip indicators, feeder metadata, PKT calendar and target weather. Trip features aggregate over six-hour blocks. The richer feature set adds trend, recency and station history. Training weather is observed. Evaluation can therefore understate the effect of weather forecast errors.

## Forward validation

All feeders share a time cutoff. Six expanding-history fits score full months in August, October and December 2025 and February, April and June 2026. Recomputed diagnostics use stored forward predictions for all ten component configurations and both ensembles. The first threshold uses earlier inner validation and subsequent folds use earlier predictions. The release cutoff uses the full historical out-of-fold predictions. These dates contributed to earlier development. No leaderboard scores entered selection.

| Task and metric | Incoming release | Audited release |
|---|---:|---:|
| Trip ROC-AUC | 0.75384 | 0.75384 |
| Trip F1 | 0.25773 | 0.25773 |
| Demand RMSE in MW | 0.35635 | 0.35635 |
| Demand R² | 0.95293 | 0.95293 |
| Development residual simulation mean cost | 663.53 | 655.73 |
| Separate-date residual simulation mean cost | 603.22 | 597.98 |

**Trip errors.** Trips occurred in 5.00% of 28,588 blocks. There were 571 true positives, 2,431 false positives, 858 false negatives and 24,728 true negatives. Precision was 19.02%, recall 39.96%, average precision 0.2235 and Brier score 0.04325. In the highest probability decile, mean risk was 20.69% and the observed rate was 19.55%. Morning blocks 0 and 1 had recall below 29%. Ramadan recall was 16.36% on 55 events. The archived square-root class-weight experiment reduced May F1 from 0.3225 to 0.3094 relative to rich CatBoost. A recent-month-only cutoff raised mean monthly F1 but lowered pooled F1 from 0.2668 to 0.2652 over the five comparable forward folds and detected 45 fewer trips. Neither result supports changing the release.

**Demand errors.** On 137,312 clean observations, MAE was 0.21790 MW. Forecast minus actual averaged −0.01850 MW. Its 5th, 50th and 95th percentiles were −0.512, −0.010 and +0.446 MW. Feeder RMSE divided by mean load ranged from 7.9% for F27 to 23.4% for F40. In the highest observed demand decile, RMSE reached 0.601 MW and bias was −0.157 MW. The lowest decile had +0.037 MW bias. The largest decile of changes from yesterday's same hour had RMSE 0.660 MW. A bias correction fitted on past errors worsened RMSE in every subsequent fold. Holiday RMSE was 0.427 MW versus 0.354 MW on other days. Extreme-weather synthetic tests also exposed substantial degradation. Outage hours lack reliable counterfactual demand.

The model table, full precision–recall curve, reliability bins, forward candidate comparisons, and feeder, station, time, calendar, temperature and missing-history slices are in `reports/rolling/`. Load and temperature bins describe evaluation subsets retrospectively and are never used for fitting.

## Replay and optimization

The replay charges demand times priority for each unserved feeder-hour. When served demand exceeds station supply, all feeders incur that charge for the hour. Restoration adds 12% per preceding deliberately shed hour, capped at three, for the overload check. A critical shed instruction is ignored and costs 30. Each deliberate hour beyond six daily or two consecutively costs 15. The supplied rules explicitly permit paying these two penalties. The implementation counts deliberate shedding for these limits. The organizer has not supplied a reference scorer to resolve whether breaker outages should also count.

The original compact MILP uses a 3% reserve and a two-second station solve budget. Wall-clock cutoffs can return different feasible plans. A fresh run of the incoming solver reproduced A and B exactly but raised forecast replay cost from 12,847.61 to 13,144.83. The new policy examines single feeder-hour changes, excludes critical feeders and accepts moves decreasing average replay loss under nominal and 3%-higher station draw. It stops at a local optimum or after 24 moves. Pickup, stationwide loss and both outage penalties enter each comparison.

Development compared the same solver incumbent before and after refinement on May 8 and 22. Confirmation used May 13 and 27 after the policy had been specified. Each pair covers five stations, three supply ratios and 24 earlier-residual draws per station and ratio. Mean cost fell 1.18% and 0.87%, respectively. Confirmation mean breaker hours rose slightly from 4.653 to 4.672. Simulations share station-hour errors across feeders and cannot reproduce all demand correlations. The previously reported 19.2% compared the *older* dispatch releases on test-window **forecast** replay. These percentages have different denominators.

## Software, stress and reproducibility

Fixed row-order preservation and strengthened release checks to require ID sequence equality. The CLI now resolves the shipped model and its default reserve. Meter readings with minute jitter are assigned to their local hour before duplicate aggregation. All supplied historical and test meter timestamps were already hourly. Future observed weather carrying a source label is rejected. The API creates an executor per application lifetime so a restarted app can schedule work. An integration regression uploads shuffled rows, runs the desktop job, exports all three CSVs and compares A/B by ID with the release.

The seven raw scenarios cover clean data, missing readings, mixed date formats, duplicate and rescaled meters, extreme weather, zero supply, and a mid-history meter change with timestamp jitter and unusual voltage. The released model also passed 100,000 perturbed-feature predictions. Synthetic trip labels are weakly coupled to the features and give no estimate of competition F1. A separate mutation test altered future meter and trip records, then truncated history to seven days and checked equality of target features. The release supports new dates for known feeders; its upload contract requires known feeder metadata.

Reproduce the diagnostic tables with `.venv/bin/python scripts/rolling_diagnostics.py`. Use `scripts/evaluate_refinement.py` with and without `--confirmation` for paired replay. `scripts/verify_refit.py` reconstructs features from raw historical data, refits the selected ensemble members and compares their predictions to the frozen model. Run the API and rules suite with `.venv/bin/python -m unittest discover -s tests` and the standalone causality test with `.venv/bin/python tests/test_advanced.py`. Historical training runs and dispatch reports remain available as dated evidence. Pre-change files are archived in `history/audit_backup/`.

## Final execution and synchronization

A clean full-history refit used 75,480 trip blocks and 355,601 demand hours. The maximum absolute difference from the pinned ensembles was zero on 10,000 sampled rows per task. A fresh inference process read raw test inputs, loaded the released checkpoint, generated the three files into an empty directory and finished in 104.38 seconds. The software suite passed 28 tests including an actual API upload, job and export round trip. The future-mutation and truncated-history checks passed separately.

All 15 windows match the official input sequence. A has 2,400 rows and B/C each have 14,400. All schemas, IDs, ranges, binary flags and finite values passed. Demand ranges from 0.107 to 8.764 MW. There are 75 predictions above nameplate capacity, with maximum ratio 1.120. Capacity is a plausibility diagnostic and was not used to clip latent demand. Before this audit the reference C export was out of order; matching by ID finds 300 changed decisions.

The final forecast-based plan costs 12,459.08 against 12,847.61 for the incoming release, a 3.02% decrease. Components are 11,799.08 priority-weighted unserved load, 600 in daily penalties, 60 in run penalties and zero critical penalties. There are 1,878 deliberate shed hours and 26 forecast station overload hours. The solver has a wall-clock limit, so identical model inputs can yield different feasible schedules on later runs.

The project and application share `~/Desktop/Feeder-24`. The API reads `outputs/reference` and jobs snapshot `releases/final_submission/models.pkl`. Project release, reference, current restore copy and submission ZIP use the same CSVs. The three loose exports in the parent Desktop directory were readable but outside the writable checkout. A and B match. **The loose Desktop C export is stale.** From the checkout, run `.venv/bin/python scripts/freeze_exports.py --desktop` and then `.venv/bin/python scripts/final_audit.py` to copy and verify it. Relaunch an already-open dashboard backend to pick up the updated in-memory interactive simulation code. Verification exercised a fresh application lifespan; the already-running desktop process was not restarted. The DVC lock describes the preceding research pipeline run. A full retraining of every historical challenger was not repeated.
