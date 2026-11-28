"""Reproduce audit, including label consistency and train/test complaint shift."""
from pathlib import Path
import argparse,json
import pandas as pd
from .pipeline import clean,read

def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    m,stats=clean(root,root/'train');a=read(root/'train/task_a_labels.csv');tr=read(root/'train/trip_log.csv')
    tr['date']=pd.to_datetime(tr.trip_time).dt.strftime('%Y-%m-%d');tr['block']=pd.to_datetime(tr.trip_time).dt.hour//6
    starts=tr.groupby(['feeder_id','date','block']).size().rename('n').reset_index();chk=a.merge(starts,on=['feeder_id','date','block'],how='left')
    stats['label_log_disagreements']=int(chk.trip.ne(chk.n.fillna(0).gt(0).astype(int)).sum())
    stats['positive_rate']=float(a.trip.mean());stats['complaints_by_label']=a.groupby('trip').complaints_24h.agg(['mean','median','max']).to_dict('index')
    stats['active_feeders_by_day']=m[m.active].groupby('date').feeder_id.nunique().value_counts().to_dict()
    stats['schema']={str(p.relative_to(root)):{'rows':len(read(p)),'columns':list(read(p).columns)} for p in root.rglob('*.csv')}
    test=read(root/'test/task_a_rows.csv');stats['test_complaints_mean']=float(test.complaints_24h.mean())
    test_stats={}
    for w in test.window_id.unique():
        _,s=clean(root,root/'test',w);test_stats[str(w)]=s
    stats['test_windows']=test_stats
    # Report structural breaks as candidates, without fitting arbitrary corrections.
    daily=m.groupby(['feeder_id','date']).clean_load.median().unstack(0)
    ratio=daily.rolling(14,min_periods=10).median()/daily.shift(14).rolling(14,min_periods=10).median()
    long=ratio.stack().dropna().rename('median_ratio').reset_index()
    pd.concat([long.nsmallest(20,'median_ratio'),long.nlargest(20,'median_ratio')]).to_csv(out/'level_shift_candidates.csv',index=False)
    (out/'audit.json').write_text(json.dumps(stats,indent=2));print(json.dumps({k:v for k,v in stats.items() if k not in ['schema','test_windows']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='artifacts');a=p.parse_args();run(a.data,a.output)
