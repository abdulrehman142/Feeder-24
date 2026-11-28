"""Restore checked release models/reports after cloning, without retraining."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parents[1]
for name in ['artifacts','outputs']:
    shutil.copytree(root/'releases/current'/name,root/name,dirs_exist_ok=True)
print('Restored release champion models, reserve, report and CSVs.')
