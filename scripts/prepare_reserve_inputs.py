"""Prepare development-only reserve inputs for the current selected family comparison."""
import pandas as pd,json
from feeder24.benchmark_models import reserve_inputs,OUT
from feeder24.experiments import config
m=pd.read_parquet('cache/features.parquet');b=m[m.clean_load.notna() & (m.date>=m.date.min()+pd.Timedelta(days=7))]
winner=json.load(open(OUT/'results.json'))['winners']['b'];name=winner['name']
if name.startswith('xgb_blend_'):
    old=pd.read_parquet('artifacts/history/optimized/selected_b_oof.parquet');new=pd.read_parquet(OUT/'oof/b_xgboost.parquet');oof=old.copy();w=float(name.split('_')[-1]);oof['prediction']=(1-w)*old.prediction.to_numpy()+w*new.prediction.to_numpy()
elif name=='previous_ensemble':oof=pd.read_parquet('artifacts/history/optimized/selected_b_oof.parquet')
else:
    path=OUT/'oof'/f'b_{name}.parquet'
    if not path.exists():path=pd.io.common.stringify_path(f'artifacts/history/optimized/oof/b_{name}.parquet')
    oof=pd.read_parquet(path)
reserve_inputs(m,b,winner,oof)
print('Prepared reserve inputs for',name)
