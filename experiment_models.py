"""Serializable model members and convex ensembles used by training and live inference."""
import numpy as np
import pandas as pd
from pipeline import X,CAT,FEATURES,SEED
from advanced_features import RICH_FEATURES

class Member:
    def __init__(self,task,config):
        self.task=task;self.config=config;self.features=RICH_FEATURES if config.get('rich',True) else FEATURES
        self.categories={};self.estimator=None
    def transform(self,d):
        x=X(d,self.features)
        if self.config['backend']=='lgb':
            for c in CAT:x[c]=pd.Categorical(x[c],categories=self.categories[c])
        return x
    def fit(self,d):
        c=self.config;y=d.trip if self.task=='a' else d.clean_load-(d.baseline if c.get('residual') else 0)
        scale=float(np.sqrt((1-y.mean())/max(y.mean(),1e-6))) if self.task=='a' and c.get('weight')=='sqrt' else 1.
        if c['backend']=='cat':
            from catboost import CatBoostClassifier,CatBoostRegressor
            kw=dict(iterations=c['iterations'],depth=c.get('depth',6),learning_rate=.06 if c['name']=='cat_original' else .045,l2_leaf_reg=6,random_seed=c.get('seed',SEED),thread_count=4,verbose=False,allow_writing_files=False,cat_features=CAT)
            if self.task=='a':self.estimator=CatBoostClassifier(**kw,class_weights=[1.,scale])
            else:self.estimator=CatBoostRegressor(**kw)
        else:
            from lightgbm import LGBMClassifier,LGBMRegressor
            for col in CAT:self.categories[col]=sorted(X(d,self.features)[col].unique().tolist())
            kw=dict(n_estimators=c['iterations'],learning_rate=.035,num_leaves=c.get('leaves',31),max_depth=-1,min_child_samples=80,reg_lambda=8.,colsample_bytree=.9,subsample=1.,random_state=c.get('seed',SEED),n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
            self.estimator=LGBMClassifier(**kw,scale_pos_weight=scale) if self.task=='a' else LGBMRegressor(**kw)
        self.estimator.fit(self.transform(d),y)
        return self
    def predict(self,d):
        if self.task=='a':return self.estimator.predict_proba(self.transform(d))[:,1]
        p=self.estimator.predict(self.transform(d))
        if self.config.get('residual'):p=p+d.baseline.to_numpy()
        return np.maximum(0,p)
    def importance(self):
        return dict(zip(self.features,map(float,self.estimator.feature_importances_)))

class Ensemble:
    def __init__(self,members,weights):self.members=members;self.weights=weights
    def predict(self,d):return sum(w*m.predict(d) for m,w in zip(self.members,self.weights))
    def predict_proba(self,d):
        p=self.predict(d);return np.column_stack([1-p,p])
