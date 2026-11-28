# FEEDER-24 model card

Team T25 • audited forecasting release • 28 November 2026

## Data and prediction cutoff

Only supplied data enters training. UTC meter timestamps become Pakistan local hours. Duplicate readings are aggregated by median and the identifiable 1,000× scale regime is repaired. Targets exclude inactive, voltage-invalid, nonpositive, outage and restoration-buffer observations. A trip with an unknown restoration stays open until the end of the observed window. The predictor uses seven preceding days, feeder metadata, the calendar and target-day weather forecasts. Archival complaint counts are excluded. Historical weather used for fitting is observed.

## Models and validation

**Trip classification.** The existing CatBoost/LightGBM ensemble supplies 75% of the final probability. A depth-5 CatBoost classifier with 500 iterations supplies 25%. It adds forecast-weather extrema within the target block and prior same-block voltage, load and coverage over one and seven days. The inner ensemble consists of 75% depth-6 CatBoost with 500 iterations and 25% LightGBM with 700 trees and 23 leaves. The final trip threshold is **0.145**.

**Demand.** The base forecast combines 37.5% depth-7 CatBoost (700 trees), 37.5% residual LightGBM (900 trees, 31 leaves) and 25% depth-6 XGBoost (650 trees). Each feeder/hour also has a capacity-normalized ridge model (alpha 0.3, minimum 20 observations). Its seven-day same-hour baseline weights historical loads by temperature distance and matching weekend/holiday status. Per-feeder ridge weights minimize prior out-of-fold squared error, shrink by n/(n+500), and are bounded between zero and 0.5. Unseen groups use the available base forecast or historical baseline.

**Backtest.** Six expanding-history monthly folds cover 181 days, 28,588 trip blocks and 137,312 usable demand hours. Calibration, thresholds and feeder blend weights use earlier dates only. The first fold uses the original inner calibration cutoff and zero ridge weight. Previous development used some of these dates. An additional May comparison fits only through April and is separate from the six-fold aggregate.

| Six-fold metric | Previous release | Current release |
|---|---:|---:|
| Trip ROC-AUC | 0.75384 | 0.75630 |
| Trip F1 | 0.25773 | 0.26033 |
| Demand RMSE (MW) | 0.35635 | 0.35149 |
| Demand MAE (MW) | 0.21790 | 0.21387 |
| Demand R² | 0.95293 | 0.95420 |

**Dispatch.** A time-limited compact MILP with 3% reserve and local replay refinement uses the new demand forecasts. It prices priority-weighted unserved load, station breaker openings, restoration pickup, and daily and consecutive deliberate-shedding penalties. It protects critical feeders. A more aggressive switching policy was rejected after historical tests. On 198 complete station-hours with observed clean demand and artificial supply, the released policy with updated forecasts cost 1,151.88 versus 1,233.91 with prior forecasts. Sparse coverage and synthetic supply limit interpretation.

**Execution.** The model bundle is 10,897,196 bytes. Fresh inference across 15 windows took 125.87 seconds. The release contains 2,400 trip rows and 14,400 demand and dispatch rows each. A time-limited dispatch rerun may produce a different feasible plan. True outage demand and private scores are unavailable. Rare trips, forecast weather error, and structural changes remain material weaknesses. The last user-supplied public screenshot records 44.64/55 for a prior submission. This release has no verified official score.
