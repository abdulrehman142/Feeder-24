"""Strict submission schema, IDs, ranges, and critical protection checks."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

def check(root,out,report=None):
    root=Path(root);out=Path(out);meta=pd.read_csv(root/'feeders.csv');ra=pd.read_csv(root/'test/task_a_rows.csv');rb=pd.read_csv(root/'test/task_b_rows.csv')
    specs={'a':(['row_id','trip_prob','trip_flag'],ra),'b':(['row_id','demand_mw'],rb),'c':(['row_id','shed'],rb)}
    result={}
    for k,(cols,rows) in specs.items():
        d=pd.read_csv(out/f'submission_{k}.csv')
        assert list(d)==cols and len(d)==len(rows) and d.row_id.is_unique
        assert set(d.row_id)==set(rows.row_id) and np.isfinite(d).all().all()
        if k=='a':assert d.trip_prob.between(0,1).all() and d.trip_flag.isin([0,1]).all()
        if k=='b':assert (d.demand_mw>=0).all()
        if k=='c':
            assert d.shed.isin([0,1]).all()
            z=rb.merge(d,on='row_id').merge(meta,on='feeder_id');assert not ((z.critical==1)&(z.shed==1)).any()
            result['shed_feeder_hours']=int(d.shed.sum());result['critical_shedding']=0
        result[k]={'rows':len(d),'valid':True}
    (Path(report) if report else out/'submission_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='outputs/reference');p.add_argument('--report');a=p.parse_args();check(a.data,a.output,a.report)
