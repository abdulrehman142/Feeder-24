"""Validate and synchronize the frozen final submission set without silent replacement."""
from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
from check_outputs import check
ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--desktop',action='store_true');args=p.parse_args()
 source=ROOT/'outputs/reference';model=ROOT/'releases/final_submission/models.pkl';dest=ROOT/'releases/final_submission';dest.mkdir(parents=True,exist_ok=True)
 check(ROOT/'data',source,ROOT/'reports/frozen_output_checks.json')
 info=json.loads((source/'model_info.json').read_text());assert info['sha256']==digest(model),'Forecasts do not match the selected final model artifact.'
 files={f'submission_{t}.csv':digest(source/f'submission_{t}.csv') for t in ['a','b','c']}
 manifest=dest/'manifest.json'
 if manifest.exists():
  old=json.loads(manifest.read_text())
  if old.get('files')!=files:raise SystemExit('The frozen set differs. Review the new model/plan and explicitly promote it before replacing final copies.')
 for name,value in files.items():
  targets=[dest/name,ROOT/'releases/current/outputs/reference'/name]
  if args.desktop:targets.append(Path.home()/'Desktop'/name)
  for target in targets:
   target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists() or digest(target)!=value:shutil.copy2(source/name,target)
   assert digest(target)==value
 manifest.write_text(json.dumps({'status':'frozen_current_best_offline_selection','model_sha256':digest(model),'models':info.get('selection',json.loads((ROOT/'artifacts/final_evaluation/results.json').read_text())['winners']),'margin':info['margin'],'leaderboard_tuned':False,'files':files,**({'dispatch':info['dispatch'],'previous_submission':'releases/submitted_v1'} if 'dispatch' in info else {})},indent=2))
 with zipfile.ZipFile(ROOT/'releases/FEEDER24_submissions.zip','w',zipfile.ZIP_DEFLATED) as z:
  for name in files:z.write(dest/name,name)
 print('Final copies verified and synchronized. Frozen bytes are unchanged.')
if __name__=='__main__':main()
