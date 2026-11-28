"""Update final MLflow selection with audited compact dispatch; retain old provenance."""
from pathlib import Path
import json,shutil
import mlflow
ROOT=Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db'))
mlflow.set_experiment('FEEDER24 — Final comparison — Official metrics')
client=mlflow.MlflowClient();experiment=mlflow.get_experiment_by_name('FEEDER24 — Final comparison — Official metrics')
existing=client.search_runs([experiment.experiment_id],filter_string="tags.dispatch_revision = 'compact-v2'",max_results=1)
if existing:run_id=existing[0].info.run_id
else:
    audit=json.loads((ROOT/'reports/dispatch_upgrade.json').read_text())
    for run in client.search_runs([experiment.experiment_id],filter_string="tags.release = 'final-2026-11-28'",max_results=100):
        if run.data.params.get('task')=='C':
            client.set_tag(run.info.run_id,'release','submitted-v1');client.set_tag(run.info.run_id,'selected_final_model','false')
    with mlflow.start_run(run_name='FINAL · Task C · Compact pickup-aware MILP') as run:
        run_id=run.info.run_id
        mlflow.set_tags({'release':'final-2026-11-28','phase':'final_comparison','selected_final_model':'true','official_score_available':'false','dispatch_revision':'compact-v2','team':'T25'})
        mlflow.log_params({'task':'C','official_metric':'Total Replay Cost','measurement_status':'unavailable: supplied test demand is unlabeled','optimizer':'compact pickup-aware MILP','reserve_percent':3,'test_windows':15,'selection':'development synthetic-supply / past-residual scenarios only'})
        dev=audit['development_scenario_cost'];totals=audit['all_window_forecast_totals']
        mlflow.log_metrics({'diagnostic_synthetic_replay_cost_previous':dev['original'],'diagnostic_synthetic_replay_cost_compact':dev['compact'],'forecast_replay_cost_previous':totals['cost']['previous'],'forecast_replay_cost_compact':totals['cost']['compact'],'forecast_overload_hours_previous':totals['overload_hours']['previous'],'forecast_overload_hours_compact':totals['overload_hours']['compact'],'critical_shed':0})
        for name in ['dispatch_upgrade.json','dispatch_formulation_audit.csv','dispatch_residual_audit.csv','all_window_dispatch_audit.csv','final_audit.json']:mlflow.log_artifact(str(ROOT/'reports'/name),'final_audit')
for path in [ROOT/'releases/final_submission/results.json',ROOT/'releases/current/artifacts/final_evaluation/results.json']:
    value=json.loads(path.read_text());value['dispatch_run_id']=run_id;value['dispatch_formulation']='compact_milp';path.write_text(json.dumps(value,indent=2))
for path in [ROOT/'outputs/reference/model_info.json',ROOT/'releases/final_submission/model_info.json',ROOT/'releases/current/outputs/reference/model_info.json']:
    value=json.loads(path.read_text());value['dispatch']['run_id']=run_id;path.write_text(json.dumps(value,indent=2))
print('Final audited dispatch recorded:',run_id)
