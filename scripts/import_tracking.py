"""Restore the recorded frozen final comparison into a fresh local MLflow database.
Imports are labeled; this is not a fresh training run.
"""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def main():
 import mlflow
 mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db'))
 mlflow.set_experiment('FEEDER24 — Final comparison — Official metrics')
 result=json.loads((ROOT/'releases/final_submission/results.json').read_text())
 experiment=mlflow.get_experiment_by_name('FEEDER24 — Final comparison — Official metrics')
 client=mlflow.MlflowClient()
 existing=client.search_runs([experiment.experiment_id],filter_string="tags.release = 'final-2026-11-28'",max_results=100)
 if not existing:
  for row in result['comparisons']:
   with mlflow.start_run(run_name=f"FINAL · Task {row['task'].upper()} · {row['family']}") as run:
    mlflow.set_tags({'release':'final-2026-11-28','phase':'final_comparison','historical_import':'true','source_run_id':row['run_id'],'selected_final_model':str(result['winners'][row['task']]['name']==row['name']).lower()})
    mlflow.log_params({'task':row['task'].upper(),'model':row['family'],'evaluation':'recorded six-month rolling backtest','scored_rows':row['n'],'target_days':row['days']})
    mlflow.log_metrics({k:row[k] for k in ['roc_auc','f1','rmse_mw','r2'] if k in row})
  with mlflow.start_run(run_name='FINAL · Task C · Pickup-aware dispatch optimizer'):
   mlflow.set_tags({'release':'final-2026-11-28','phase':'final_comparison','historical_import':'true','selected_final_model':'true','official_score_available':'false'})
   mlflow.log_params({'task':'C','official_metric':'Total Replay Cost','measurement_status':'unavailable: no supplied latent demand labels/official replay scorer','optimizer':result.get('dispatch_formulation','pickup-aware finite-state MILP'),'reserve_percent':3})
 (ROOT/'runtime').mkdir(exist_ok=True)
 (ROOT/'runtime/mlflow_view.json').write_text(json.dumps({'experiment_id':experiment.experiment_id}))
 print('Recorded final comparison ready in MLflow. Imported records retain provenance labels.')
if __name__=='__main__':main()
