"""Score a prespecified 25% matched-history ridge blend on saved rolling forecast keys."""
from pathlib import Path
import pandas as pd
import numpy as np
from feeder24.analog_demand import enrich_matches,AnalogDemand,feeder_weights
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

def main():
    from pathlib import Path
    Path('runtime').mkdir(exist_ok=True)
    frame=enrich_matches(pd.read_parquet('cache/features.parquet'))
    eligible=frame.clean_load.notna() & (frame.date>=frame.date.min()+pd.Timedelta(days=7))
    reference=pd.read_parquet('artifacts/final_evaluation/oof/b_ensemble.parquet')
    output=[]
    for fold,valid in reference.groupby('fold'):
        start=pd.Timestamp(fold)
        model=AnalogDemand().fit(frame[eligible & (frame.date<start)])
        keys=['feeder_id','date','hour']
        evaluation=valid[keys+['prediction']].merge(frame,on=keys,validate='one_to_one')
        eval_forecast=.75*evaluation.prediction+.25*model.predict(evaluation)
        z=valid.copy()
        z['candidate']=eval_forecast.to_numpy()
        output.append(z)
    rows=pd.concat(output,ignore_index=True)
    weights=feeder_weights(rows[rows.date<'2026-05-01'])
    may=pd.read_parquet('artifacts/final_evaluation/may_full_forecasts.parquet')
    may=may[['date','hour','feeder_id','prediction']].merge(frame,validate='one_to_one')
    may_model=AnalogDemand().fit(frame[eligible & (frame.date<'2026-05-01')])
    may['candidate']=.75*may.prediction+.25*may_model.predict(may)
    may.to_parquet('runtime/analog_may.parquet',index=False)
    may=may.dropna(subset=['clean_load']).copy()
    may['feeder_blend']=may.prediction+4*may.feeder_id.map(weights).fillna(0)*(may.candidate-may.prediction)
    for fold,g in rows.groupby('fold'):
        w=feeder_weights(rows[rows.date<pd.Timestamp(fold)])
        rows.loc[g.index,'feeder_blend']=g.prediction+4*g.feeder_id.map(w).fillna(0)*(g.candidate-g.prediction)
    rows.to_parquet('runtime/analog_oof.parquet',index=False)
    summary=[]
    for fold,g in [('pooled',rows),*rows.groupby('fold'),('May confirmation',may)]:
        peak=g.clean_load>=g.clean_load.quantile(.9)
        for method in ['prediction','candidate','feeder_blend']:
            summary.append(dict(fold=fold,method=method,rmse=root_mean_squared_error(g.clean_load,g[method]),
                mae=mean_absolute_error(g.clean_load,g[method]),r2=r2_score(g.clean_load,g[method]),
                peak_rmse=root_mean_squared_error(g.clean_load[peak],g[method][peak])))
    out=pd.DataFrame(summary)
    out.to_csv('reports/analog_comparison.csv',index=False)
    print(out.to_string(index=False))

if __name__=='__main__':
    main()
