"""Restore checked release models/reports after cloning, without retraining."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parents[1]
for name in ['artifacts']:
    shutil.copytree(root/'releases/current'/name,root/name,dirs_exist_ok=True)
out=root/'outputs/reference'
out.mkdir(parents=True,exist_ok=True)
for pattern in ['submission_*.csv','model_info.json','inference_audit.json','submission_checks.json']:
    for source in (root/'releases/final_submission').glob(pattern):
        shutil.copy2(source,out/source.name)
print('Restored release champion models, reserve, report and CSVs.')
