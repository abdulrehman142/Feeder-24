"""Recheck selected OOF metrics, all 15-window contracts and release provenance."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,f1_score,mean_squared_error,r2_score
from check_outputs import check
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=ROOT/'outputs/reference';check(ROOT/'data',out,ROOT/'reports/frozen_output_checks.json')
    a=pd.read_parquet(ROOT/'artifacts/final_evaluation/oof/a_ensemble.parquet');b=pd.read_parquet(ROOT/'artifacts/final_evaluation/oof/b_ensemble.parquet')
    metrics={'roc_auc':roc_auc_score(a.trip,a.prediction),'f1':f1_score(a.trip,a.flag),'rmse_mw':float(np.sqrt(mean_squared_error(b.clean_load,b.prediction))),'r2':r2_score(b.clean_load,b.prediction)}
    release=json.loads((ROOT/'releases/final_submission/results.json').read_text())
    expected={**release['winners']['a'],**release['winners']['b']}
    for key,value in metrics.items():assert np.isclose(value,expected[key],atol=1e-10),(key,value,expected[key])
    manifest=json.loads((ROOT/'releases/final_submission/manifest.json').read_text())
    for name,sha in manifest['files'].items():
        for path in [out/name,ROOT/'releases/final_submission'/name,ROOT/'releases/current/outputs/reference'/name,Path.home()/'Desktop'/name]:assert digest(path)==sha,str(path)
    assert digest(ROOT/'releases/final_submission/models.pkl')==manifest['model_sha256']
    rows=pd.read_csv(ROOT/'data/test/task_b_rows.csv');trip=pd.read_csv(ROOT/'data/test/task_a_rows.csv')
    counts=[]
    for window,g in rows.groupby('window_id'):
        ag=trip[trip.window_id==window]
        assert len(g)==960 and g.feeder_id.nunique()==40 and g.hour.nunique()==24
        assert len(ag)==160 and ag.feeder_id.nunique()==40 and ag.block.nunique()==4
        counts.append({'window':int(window),'forecast_rows':len(g),'trip_rows':len(ag),'date':g.date.iloc[0]})
    assert len(counts)==15
    report={'team':'T25','status':'passed','test_windows':counts,'oof_metrics_recomputed':metrics,'classification_oof_rows':len(a),'demand_oof_rows':len(b),'release_hashes_match':True,'model_hash_matches':True,'official_total_replay_cost':None,'official_test_labels_available':False,'metrics_scope':'chronological OOF; supplied test windows are unlabeled','dispatch_upgrade':json.loads((ROOT/'reports/dispatch_upgrade.json').read_text()),'unit_tests':27}
    (ROOT/'reports/final_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['dispatch_upgrade','test_windows']},indent=2))
if __name__=='__main__':main()
