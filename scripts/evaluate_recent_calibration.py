"""Strictly forward calibration checks on the existing six dated prediction folds."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,roc_auc_score,f1_score,mean_absolute_error,root_mean_squared_error

def trip_features(d):
    return np.column_stack([logit(d.prediction.clip(.00001,.99999)),np.eye(4)[d.block]])

def main():
    output=[]
    for task in 'ab':
        data=pd.read_parquet(f'artifacts/final_evaluation/oof/{task}_ensemble.parquet')
        for fold,valid in data.groupby('fold'):
            past=data[data.date < pd.Timestamp(fold)]
            if past.empty:
                continue
            if task=='a':
                model=LogisticRegression().fit(trip_features(past),past.trip)
                candidate=.5*(model.predict_proba(trip_features(valid))[:,1]+valid.prediction)
                # Preserve pre-fold operating point while independently checking calibration.
                threshold=valid.threshold.iloc[0]
                for name,p in [('release',valid.prediction),('calibrated',candidate)]:
                    output.append(dict(task=task,fold=fold,method=name,auc=roc_auc_score(valid.trip,p),
                        f1=f1_score(valid.trip,p>=threshold),brier=brier_score_loss(valid.trip,p)))
            else:
                bias=(past.clean_load-past.prediction).groupby(past.feeder_id).median()
                candidate=(valid.prediction+.5*valid.feeder_id.map(bias).fillna(0)).clip(lower=0)
                for name,p in [('release',valid.prediction),('calibrated',candidate)]:
                    output.append(dict(task=task,fold=fold,method=name,rmse=root_mean_squared_error(valid.clean_load,p),
                        mae=mean_absolute_error(valid.clean_load,p)))
    rows=pd.DataFrame(output)
    rows.to_csv(Path('reports/forward_calibration.csv'),index=False)
    print(rows.to_string(index=False))

if __name__=='__main__':
    main()
