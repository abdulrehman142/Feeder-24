"""Evaluate saved forward predictions; all candidate corrections use earlier folds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as sk

OUT = Path("reports/rolling")
OOF = Path("artifacts/final_evaluation/oof")


def scores(d, task):
    p = d.prediction
    if task == "a":
        y = d.trip
        tn, fp, fn, tp = sk.confusion_matrix(y, d.flag, labels=[0, 1]).ravel()
        return dict(n=len(d), prevalence=y.mean(), mean_probability=p.mean(),
                    auc=sk.roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
                    ap=sk.average_precision_score(y, p) if y.any() else np.nan,
                    f1=sk.f1_score(y, d.flag, zero_division=0),
                    precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                    tn=tn, fp=fp, fn=fn, tp=tp, brier=sk.brier_score_loss(y,p))
    err = p - d.clean_load
    return dict(n=len(d), mean_mw=d.clean_load.mean(), rmse=np.sqrt((err**2).mean()),
                relative_rmse=np.sqrt((err**2).mean())/d.clean_load.mean(),
                mae=err.abs().mean(), bias=err.mean(), r2=sk.r2_score(d.clean_load,p),
                p05=err.quantile(.05), median=err.median(), p95=err.quantile(.95))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, experiments = [], []
    features = pd.read_parquet("cache/features.parquet", columns=[
        "feeder_id","date","hour","temp_c","ramadan","is_holiday","day_missing","lag_1d"])
    features["block"] = features.hour // 6
    import json
    winners=json.loads(Path("releases/final_submission/results.json").read_text())["winners"]
    sources=list(OOF.glob("*.parquet"))+list(Path("artifacts/audited_models/oof").glob("*.parquet"))
    for path in sorted(sources):
        task, model = path.stem.split("_", 1)
        d = pd.read_parquet(path)
        assert (d.date >= pd.to_datetime(d.fold)).all()
        rows.append(dict(task=task, model=model, **scores(d,task)))
        if model != winners[task]["name"]:
            continue
        if task == "a":
            d = d.merge(pd.read_csv("data/feeders.csv")[["feeder_id","grid_station"]],validate="many_to_one")
            cov = features.groupby(["feeder_id","date","block"],as_index=False).mean(numeric_only=True).drop(columns="hour")
            prec, rec, thresholds = sk.precision_recall_curve(d.trip,d.prediction)
            pd.DataFrame(dict(precision=prec,recall=rec,threshold=np.r_[thresholds,np.nan])).to_csv(OUT/"pr_curve.csv",index=False)
            bins = pd.qcut(d.prediction,10,duplicates="drop")
            d.groupby(bins,observed=True).agg(n=("trip","size"),probability=("prediction","mean"),rate=("trip","mean")).to_csv(OUT/"calibration.csv")
        else:
            cov = features.drop(columns="block")
        d = d.merge(cov,validate="one_to_one")
        d["weekend"] = d.date.dt.day_of_week >= 5
        d["temperature"] = pd.qcut(d.temp_c,4,duplicates="drop")
        d["missing_history"] = d.day_missing > 0
        dims = ["feeder_id","grid_station","fold","weekend","ramadan","is_holiday","temperature","missing_history"]
        if task == "b":
            d["load_band"] = pd.qcut(d.clean_load,[0,.1,.9,1])
            d["change"] = pd.qcut((d.clean_load-d.lag_1d).abs(),[0,.9,1])
            dims += ["date","hour","load_band","change"]
        else:
            dims.append("block")
        groups = [dict(dimension=dim, value=k, **scores(g,task)) for dim in dims for k,g in d.groupby(dim,observed=True)]
        pd.DataFrame(groups).to_csv(OUT/f"{task}_slices.csv",index=False)
        for fold,g in d.groupby("fold"):
            past = d[d.date < pd.Timestamp(fold)]
            if past.empty:
                continue
            if task == "b":
                correction = (past.prediction-past.clean_load).mean()
                alt = g.assign(prediction=(g.prediction-correction).clip(lower=0))
            else:
                # Stabilize the decision cutoff using the previous validation month.
                recent = past[past.fold == past.fold.max()]
                choices = np.arange(.05,.251,.005)
                cutoff = max(choices,key=lambda t: sk.f1_score(recent.trip,recent.prediction>=t))
                alt = g.assign(flag=(g.prediction>=cutoff).astype(int))
            for method, data in [("existing",g),("candidate",alt)]:
                experiments.append(dict(task=task,fold=fold,method=method,**scores(data,task)))
    pd.DataFrame(rows).to_csv(OUT/"models.csv",index=False)
    pd.DataFrame(experiments).to_csv(OUT/"forward_candidates.csv",index=False)


if __name__ == "__main__":
    main()
