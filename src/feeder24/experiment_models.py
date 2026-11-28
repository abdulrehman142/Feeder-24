"""Serializable model members and convex ensembles used by training and live inference."""
import numpy as np
import pandas as pd
from .pipeline import X,CAT,FEATURES,SEED
from .advanced_features import RICH_FEATURES

class Member:
    def __init__(self,task,config):
        self.task=task;self.config=config;self.features=RICH_FEATURES if config.get('rich',True) else FEATURES
        self.categories={};self.estimator=None
    def transform(self,d):
        x=X(d,self.features)
        if self.config['backend'] in ['lgb','xgb']:
            for c in CAT:x[c]=pd.Categorical(x[c],categories=self.categories[c])
        if self.config['backend'] in ['linear','rf']:
            for c in x.columns.difference(CAT):x[c]=x[c].replace(-999,np.nan)
        return x
    def fit(self,d):
        c=self.config;y=d.trip if self.task=='a' else d.clean_load-(d.baseline if c.get('residual') else 0)
        scale=float(np.sqrt((1-y.mean())/max(y.mean(),1e-6))) if self.task=='a' and c.get('weight')=='sqrt' else 1.
        if c['backend']=='cat':
            from catboost import CatBoostClassifier,CatBoostRegressor
            kw=dict(iterations=c['iterations'],depth=c.get('depth',6),learning_rate=.06 if c['name']=='cat_original' else .045,l2_leaf_reg=6,random_seed=c.get('seed',SEED),thread_count=4,verbose=False,allow_writing_files=False,cat_features=CAT)
            if self.task=='a':self.estimator=CatBoostClassifier(**kw,class_weights=[1.,scale])
            else:self.estimator=CatBoostRegressor(**kw)
        elif c['backend']=='lgb':
            from lightgbm import LGBMClassifier,LGBMRegressor
            for col in CAT:self.categories[col]=sorted(X(d,self.features)[col].unique().tolist())
            kw=dict(n_estimators=c['iterations'],learning_rate=.035,num_leaves=c.get('leaves',31),max_depth=-1,min_child_samples=80,reg_lambda=8.,colsample_bytree=.9,subsample=1.,random_state=c.get('seed',SEED),n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
            self.estimator=LGBMClassifier(**kw,scale_pos_weight=scale) if self.task=='a' else LGBMRegressor(**kw)
        elif c['backend']=='xgb':
            from xgboost import XGBClassifier,XGBRegressor
            for col in CAT:self.categories[col]=sorted(X(d,self.features)[col].unique().tolist())
            kw=dict(n_estimators=c.get('iterations',650),max_depth=c.get('depth',6),learning_rate=.04,min_child_weight=20,reg_lambda=8,subsample=.9,colsample_bytree=.85,tree_method='hist',enable_categorical=True,n_jobs=4,random_state=c.get('seed',SEED))
            self.estimator=XGBClassifier(**kw,eval_metric='logloss') if self.task=='a' else XGBRegressor(**kw)
        elif c['backend'] in ['linear','rf']:
            from sklearn.compose import ColumnTransformer
            from sklearn.pipeline import make_pipeline
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import OneHotEncoder,StandardScaler
            numeric=[f for f in self.features if f not in CAT]
            processors=[SimpleImputer(strategy='median',add_indicator=True)]
            if c['backend']=='linear':processors.append(StandardScaler())
            prep=ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore'),CAT),('numeric',make_pipeline(*processors),numeric)])
            if c['backend']=='linear':
                from sklearn.linear_model import LogisticRegression,LinearRegression
                estimator=LogisticRegression(max_iter=1500,C=1.,random_state=c.get('seed',SEED)) if self.task=='a' else LinearRegression()
            else:
                from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
                kw=dict(n_estimators=c.get('iterations',120),max_depth=c.get('depth',14),min_samples_leaf=10,max_features=.65,max_samples=.7,bootstrap=True,n_jobs=4,random_state=c.get('seed',SEED))
                estimator=RandomForestClassifier(**kw) if self.task=='a' else RandomForestRegressor(**kw)
            self.estimator=make_pipeline(prep,estimator)
        else:raise ValueError('Unknown backend '+str(c['backend']))
        self.estimator.fit(self.transform(d),y)
        return self
    def predict(self,d):
        if self.task=='a':return self.estimator.predict_proba(self.transform(d))[:,1]
        p=self.estimator.predict(self.transform(d))
        if self.config.get('residual'):p=p+d.baseline.to_numpy()
        return np.maximum(0,p)
    def importance(self):
        if hasattr(self.estimator,'feature_importances_'):
            return dict(zip(self.features,map(float,self.estimator.feature_importances_)))
        if hasattr(self.estimator,'steps'):
            last=self.estimator.steps[-1][1]
            names=self.estimator.steps[0][1].get_feature_names_out()
            values=getattr(last,'feature_importances_',None)
            if values is None:values=np.abs(last.coef_).reshape(-1)
            return dict(zip(names,map(float,values)))
        return {}

class Ensemble:
    def __init__(self,members,weights):self.members=members;self.weights=weights
    def predict(self,d):return sum(w*m.predict(d) for m,w in zip(self.members,self.weights))
    def predict_proba(self,d):
        p=self.predict(d);return np.column_stack([1-p,p])
