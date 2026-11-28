"""Restore checked release models/reports after cloning, without retraining."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
for name in ['artifacts','submissions']:
    shutil.copytree(root/'release'/name,root/name,dirs_exist_ok=True)
print('Restored release champion models, reserve, report and CSVs.')
