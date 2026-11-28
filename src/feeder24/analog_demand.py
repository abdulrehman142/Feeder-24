"""A ridge demand forecast per feeder/hour with a seven-day weather-matched load."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def enrich_matches(frame):
    d=frame.sort_values(['feeder_id','time']).copy()
    group=d.groupby('feeder_id',sort=False)
    temp=d.temp_c.to_numpy()
    weekend=(d.weekday>=5)|(d.is_holiday==1)
    numerator=np.zeros(len(d))
    denominator=np.zeros(len(d))
    for lag in range(1,8):
        past_temp=group.temp_c.shift(24*lag).to_numpy()
        same_type=weekend.eq(weekend.groupby(d.feeder_id).shift(24*lag))
        weight=np.exp(-np.abs(temp-past_temp)/5.)*np.where(same_type,1.,.25)
        load=d[f'lag_{lag}d'].to_numpy()
        usable=np.isfinite(load)&np.isfinite(weight)
        numerator[usable]+=weight[usable]*load[usable]
        denominator[usable]+=weight[usable]
    d['matched_load']=np.divide(numerator,denominator,out=d.baseline.to_numpy(copy=True),where=denominator>0)
    return d

def design(d):
    temp=d.temp_c.fillna(25).to_numpy()
    cap=d.capacity_mw.to_numpy()
    return np.column_stack([(temp-25)/10,np.maximum(temp-24,0)/10,np.maximum(16-temp,0)/10,
        d.humidity.fillna(50)/100,d.rain_mm.fillna(0).clip(0,40)/10,
        d.weekday>=5,d.is_holiday.fillna(0),d.ramadan.fillna(0),
        d.doy_sin,d.doy_cos,d.day_mean.fillna(d.baseline)/cap,
        d.matched_load/cap,d.baseline/cap,d.lag_1d.fillna(d.baseline)/cap,
        d.lag_7d.fillna(d.baseline)/cap])

class AnalogDemand:
    def fit(self,d):
        self.fits={}
        for key,g in d.groupby(['feeder_id','hour']):
            if len(g)>=20:
                self.fits[key]=Ridge(alpha=.3).fit(design(g),g.clean_load/g.capacity_mw)
        return self

    def predict(self,d):
        result=d.baseline.to_numpy(copy=True)
        for key,indices in d.groupby(['feeder_id','hour']).indices.items():
            if key in self.fits:
                g=d.iloc[indices]
                result[indices]=self.fits[key].predict(design(g))*g.capacity_mw
        return np.maximum(0,result)

def feeder_weights(history):
    """Estimate blend weights on earlier forecast errors with 500-row shrinkage."""
    delta=4*(history.candidate-history.prediction)
    by=history.feeder_id
    numerator=((history.clean_load-history.prediction)*delta).groupby(by).sum()
    denominator=(delta**2).groupby(by).sum().replace(0,np.nan)
    n=history.groupby('feeder_id').size()
    return (numerator/denominator*n/(n+500)).clip(0,.5).fillna(0)

class FeederBlend:
    def __init__(self,base,analog,weights):
        self.base=base
        self.analog=analog
        self.weights=weights

    def predict(self,d):
        base=self.base.predict(d)
        return base+d.feeder_id.map(self.weights).fillna(0).to_numpy()*(self.analog.predict(d)-base)
