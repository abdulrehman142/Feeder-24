import argparse,json,time
import numpy as np
import pandas as pd
from feeder24.advanced_features import prepare,a_frame
from feeder24.final_evaluation import SPECS,ENSEMBLES,SEED
from feeder24.experiment_models import Member,Ensemble
from feeder24.serialization import load_artifact
from feeder24.pipeline import read
from pathlib import Path
start=time.monotonic()
m,_=prepare(Path('data'),Path('data/train'))
parser=argparse.ArgumentParser()
parser.add_argument('--model',default='releases/final_submission/models.pkl')
pinned=load_artifact(parser.parse_args().model)
from feeder24.advanced_features import block_features,RICH_FEATURES
from feeder24.analog_demand import enrich_matches,feeder_weights,AnalogDemand,FeederBlend
if pinned.get('analog_history'):m=enrich_matches(m)
result={}
for task in 'ab':
    a=a_frame(m,read('data/train/task_a_labels.csv')) if task=='a' else m[m.clean_load.notna()]
    a=a[a.date>=m.date.min()+pd.Timedelta(days=7)].reset_index(drop=True)
    names,weights=ENSEMBLES[task]
    specs={s['name']:s for s in SPECS[task]}
    members=[Member(task,{**specs[n],'seed':SEED}).fit(a) for n in names]
    fitted=Ensemble(members,weights)
    if task=='a' and pinned.get('block_history'):
        blocks,extras=block_features(m)
        a=a.merge(blocks,on=['feeder_id','date','block'],validate='one_to_one')
        extra=Member('a',dict(name='block_history',backend='cat',iterations=500,depth=5,rich=True))
        extra.features=RICH_FEATURES+extras
        fitted=Ensemble([fitted,extra.fit(a)],[.75,.25])
    if task=='b' and pinned.get('analog_history'):
        calibration=pd.read_parquet('runtime/analog_oof.parquet')
        fitted=FeederBlend(fitted,AnalogDemand().fit(a),feeder_weights(calibration))
    sample=a.sample(min(len(a),10000),random_state=SEED)
    diff=np.max(np.abs(fitted.predict(sample)-pinned[task].predict(sample)))
    result[task]={'fit_rows':len(a),'compared':len(sample),'max_absolute_difference':float(diff)}
    assert diff < 1e-9, result[task]
    print(task,result[task],flush=True)
result['seconds']=time.monotonic()-start
Path('reports/refit_check.json').write_text(json.dumps(result,indent=2))
