"""Compare an enriched trip classifier with the frozen six-fold release."""
import numpy as np
import pandas as pd
from feeder24.experiment_models import Member
from feeder24.advanced_features import a_frame,RICH_FEATURES
from feeder24.experiments import best_threshold
from sklearn.metrics import roc_auc_score,f1_score,brier_score_loss

from feeder24.advanced_features import block_features

def main():
    from pathlib import Path
    Path('runtime').mkdir(exist_ok=True)
    m=pd.read_parquet('cache/features.parquet')
    keys=['feeder_id','date','block']
    extra,names=block_features(m)
    d=a_frame(m,pd.read_csv('data/train/task_a_labels.csv')).merge(extra,on=keys,validate='one_to_one')
    d=d[d.date>=m.date.min()+pd.Timedelta(days=7)]
    ref=pd.read_parquet('artifacts/final_evaluation/oof/a_ensemble.parquet')
    parts=[]
    for fold,g in ref.groupby('fold'):
        t=pd.Timestamp(fold)
        tr=d[d.date<t]
        v=g.merge(d,on=keys+['trip'],validate='one_to_one')
        member=Member('a',dict(name='block_history',backend='cat',iterations=500,depth=5,rich=True))
        member.features=RICH_FEATURES+names
        member.fit(tr)
        g=g.copy()
        g['candidate']=.75*g.prediction+.25*member.predict(v)
        # First fold inherits the incumbent earlier training-period operating cutoff.
        cutoff=g.threshold.iloc[0] if not parts else best_threshold(pd.concat(parts).trip,pd.concat(parts).candidate)
        g['candidate_flag']=g.candidate>=cutoff
        parts.append(g)
    rows=pd.concat(parts,ignore_index=True)
    rows.to_parquet('runtime/trip_blocks_oof.parquet',index=False)
    summary=[]
    for fold,g in [('pooled',rows),*rows.groupby('fold')]:
        for name,flags in [('prediction','flag'),('candidate','candidate_flag')]:
            summary.append(dict(fold=fold,method=name,auc=roc_auc_score(g.trip,g[name]),
                f1=f1_score(g.trip,g[flags]),brier=brier_score_loss(g.trip,g[name])))
    out=pd.DataFrame(summary)
    out.to_csv('reports/trip_blocks_comparison.csv',index=False)
    print(out.to_string(index=False))

if __name__=='__main__':
    main()
