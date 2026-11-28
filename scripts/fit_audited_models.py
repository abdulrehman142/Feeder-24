"""Extend the existing ensembles using forward predictions and all historical fit rows."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,f1_score,root_mean_squared_error,r2_score
from feeder24.advanced_features import block_features,a_frame,RICH_FEATURES
from feeder24.analog_demand import AnalogDemand,FeederBlend,enrich_matches,feeder_weights
from feeder24.experiment_models import Member,Ensemble
from feeder24.experiments import best_threshold
from feeder24.serialization import load_artifact

def main(base_path,out):
    Path('runtime').mkdir(exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'oof').mkdir(exist_ok=True)
    model=load_artifact(base_path)
    # Repeated fits unwrap the previous extension and start with the original ensemble.
    if model.get('block_history'):model['a']=model['a'].members[0]
    if model.get('analog_history'):model['b']=model['b'].base
    frame=enrich_matches(pd.read_parquet('cache/features.parquet'))
    keep=frame.date>=frame.date.min()+pd.Timedelta(days=7)
    blocks,extra=block_features(frame)
    train=a_frame(frame,pd.read_csv('data/train/task_a_labels.csv')).merge(blocks,on=['feeder_id','date','block'],validate='one_to_one')
    train=train[train.date>=frame.date.min()+pd.Timedelta(days=7)]
    m=Member('a',dict(name='block_history',backend='cat',iterations=500,depth=5,rich=True))
    m.features=RICH_FEATURES+extra
    model['a']=Ensemble([model['a'],m.fit(train)],[.75,.25])
    a=pd.read_parquet('runtime/trip_blocks_oof.parquet')
    a['prediction']=a.pop('candidate')
    a['flag']=a.pop('candidate_flag').astype(int)
    for fold,g in a.groupby('fold'):
        past=a[a.date<pd.Timestamp(fold)]
        if len(past):a.loc[g.index,'threshold']=best_threshold(past.trip,past.prediction)
    model['threshold']=best_threshold(a.trip,a.prediction)
    b=pd.read_parquet('runtime/analog_oof.parquet')
    model['b']=FeederBlend(model['b'],AnalogDemand().fit(frame[keep&frame.clean_load.notna()]),feeder_weights(b))
    parts=[]
    for fold,g in b.groupby('fold'):
        w=feeder_weights(b[b.date<pd.Timestamp(fold)])
        g=g.copy()
        g['prediction']+=4*g.feeder_id.map(w).fillna(0)*(g.candidate-g.prediction)
        parts.append(g.drop(columns='candidate'))
    b=pd.concat(parts,ignore_index=True)
    a.to_parquet(out/'oof/a_block_blend.parquet',index=False)
    b.to_parquet(out/'oof/b_feeder_blend.parquet',index=False)
    winners=dict(a=dict(task='a',name='block_blend',family='Boosted ensemble with block history',n=len(a),days=a.date.nunique(),roc_auc=roc_auc_score(a.trip,a.prediction),f1=f1_score(a.trip,a.flag)),
                 b=dict(task='b',name='feeder_blend',family='Feeder-specific boosted and ridge blend',n=len(b),days=b.date.nunique(),rmse_mw=root_mean_squared_error(b.clean_load,b.prediction),r2=r2_score(b.clean_load,b.prediction)))
    model.update(block_history=True,analog_history=True,selection=winners,official_selection=winners)
    with (out/'models.pkl').open('wb') as f:pickle.dump(model,f)
    (out/'audited_selection.json').write_text(json.dumps(dict(winners=winners,threshold=model['threshold']),indent=2))
    print(winners,model['threshold'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=Path('artifacts/final_evaluation/models.pkl'))
    p.add_argument('--out',type=Path,default=Path('runtime/audited_models'))
    args=p.parse_args()
    main(args.base,args.out)
