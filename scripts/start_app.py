"""Build if needed, then serve React and FastAPI together on localhost."""
from pathlib import Path
import argparse,subprocess,sys,urllib.request,json,threading,webbrowser,os
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser();p.add_argument('--open',action='store_true');args=p.parse_args()
url='http://127.0.0.1:8000'
try:
    with urllib.request.urlopen(url+'/api/health',timeout=1) as response:healthy=json.load(response).get('application')=='FEEDER'
except Exception:healthy=False
if healthy:
    print('FEEDER is already running:',url)
    if args.open:webbrowser.open(url)
    raise SystemExit(0)
if not (ROOT/'data/feeders.csv').exists():subprocess.run([sys.executable,'scripts/restore_data.py'],cwd=ROOT,check=True)
if not (ROOT/'outputs/reference/submission_b.csv').exists():subprocess.run([sys.executable,'scripts/restore_champion.py'],cwd=ROOT,check=True)
if not (ROOT/'frontend/dist/index.html').exists():
    if not (ROOT/'frontend/node_modules').exists():subprocess.run(['npm','ci','--cache',str(ROOT/'frontend/.npm-cache')],cwd=ROOT/'frontend',check=True)
    subprocess.run(['npm','run','build'],cwd=ROOT/'frontend',check=True)
if not (ROOT/'mlflow.db').exists() and (ROOT/'releases/final_submission/results.json').exists():
    subprocess.run([sys.executable,'scripts/import_tracking.py'],cwd=ROOT,check=True)
try:
    urllib.request.urlopen('http://127.0.0.1:5001/health',timeout=1).close()
except Exception:
    (ROOT/'logs').mkdir(exist_ok=True)
    stream=open(ROOT/'logs/mlflow_server.log','a')
    subprocess.Popen([sys.executable,'-m','mlflow','server','--backend-store-uri','sqlite:///'+str(ROOT/'mlflow.db'),'--host','127.0.0.1','--port','5001','--workers','1'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'MLFLOW_DISABLE_AGENT_HINT':'1'})

if args.open:threading.Timer(2,lambda:webbrowser.open(url)).start()
print('FEEDER Grid Intelligence:',url,flush=True)
import uvicorn
uvicorn.run('backend.main:app',host='127.0.0.1',port=8000,log_level='info')
