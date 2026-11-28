"""Import recorded result snapshots into a fresh local MLflow database.
These are explicitly tagged historical imports, never new training runs.
"""
import math
import pandas as pd
from experiments import tracking
mlflow=tracking()
source=pd.read_csv('artifacts/optimized/mlflow_runs.csv')
with mlflow.start_run(run_name='imported-recorded-comparisons'):
    mlflow.set_tag('historical_import','true')
    for _,row in source.iterrows():
        with mlflow.start_run(run_name='recorded-'+str(row.get('tags.mlflow.runName',row.run_id)),nested=True):
            mlflow.set_tags({'historical_import':'true','source_run_id':str(row.run_id)})
            for col,value in row.items():
                if pd.isna(value):continue
                if col.startswith('metrics.') and math.isfinite(float(value)):mlflow.log_metric(col[8:],float(value))
                if col.startswith('params.'):mlflow.log_param(col[7:],str(value))
print('Imported historical results with explicit provenance labels.')
