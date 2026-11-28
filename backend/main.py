from __future__ import annotations
import json,sqlite3,uuid,subprocess,sys,threading,time,zipfile,shutil,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI,HTTPException,UploadFile,File
from fastapi.responses import FileResponse,JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from feeder24.optimizer import solve_station,replay
RUNTIME=ROOT/'runtime';RUNTIME.mkdir(exist_ok=True);DB=RUNTIME/'app.sqlite';LOCK=threading.Lock()
REQUIRED={'meter_readings.csv','weather.csv','trip_log.csv','shedding_log.csv','task_a_rows.csv','task_b_rows.csv','station_supply.csv'}

def connection():
    c=sqlite3.connect(DB,timeout=20);c.row_factory=sqlite3.Row;return c

def initialize():
    with connection() as c:
        c.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, dataset TEXT, state TEXT NOT NULL, output TEXT, error TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP, completed TEXT)')
        c.execute('CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY,name TEXT NOT NULL,folder TEXT NOT NULL,created TEXT DEFAULT CURRENT_TIMESTAMP)')
        c.execute("INSERT OR IGNORE INTO datasets(id,name,folder) VALUES ('provided','Competition windows',?)",(str(ROOT/'data/test'),))
        c.execute("UPDATE jobs SET state='failed', error='Application restarted before this job completed.' WHERE state IN ('queued','running')")

def active_model():
    frozen=ROOT/'releases/final_submission/models.pkl'
    if frozen.exists():return frozen
    audited=ROOT/'artifacts/audited_models/models.pkl'
    if audited.exists():return audited
    final=ROOT/'artifacts/final_evaluation'
    status=final/'status.json'
    if (final/'models.pkl').exists() and status.exists() and json.loads(status.read_text()).get('state')=='complete':return final/'models.pkl'
    candidate=ROOT/'artifacts/history/model_comparison/models.pkl'
    return candidate if candidate.exists() else ROOT/'artifacts/history/optimized/models.pkl'

def job_info(j):
    d=dict(j);d.pop('output',None);d['progress']=1. if d['state']=='complete' else 0.
    log=RUNTIME/'logs'/f'{d["id"]}.log'
    if log.exists() and d['state']=='running':
        text=log.read_text(errors='replace');d['message']=text.strip().splitlines()[-1] if text.strip() else 'Preparing models…'
        done=sum(line.startswith('predicted window') for line in text.splitlines())
        windows=15
        if d.get('dataset'):windows=max(1,int(pd.read_csv(dataset_folder(d['dataset'])/'task_b_rows.csv').window_id.nunique()))
        d['progress']=min(.95,done/windows) if done else .02
    return d

def execute_job(job,cmd):
    with connection() as c:c.execute("UPDATE jobs SET state='running' WHERE id=?",(job,))
    log=RUNTIME/'logs'/f'{job}.log';log.parent.mkdir(exist_ok=True)
    try:
        with log.open('w') as stream:
            completed=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=7200,env={**os.environ,'MLFLOW_DISABLE_AGENT_HINT':'1'})
        if completed.returncode:
            lines=log.read_text(errors='replace').strip().splitlines();last=lines[-1] if lines else ''
            message=last.split(': ',1)[-1] if last.startswith(('ValueError:','AssertionError:')) else 'The analysis could not complete. Check the dataset format and local logs.'
            raise RuntimeError(message)
        with connection() as c:c.execute("UPDATE jobs SET state='complete',completed=CURRENT_TIMESTAMP WHERE id=?",(job,))
    except Exception as e:
        with connection() as c:c.execute("UPDATE jobs SET state='failed',error=?,completed=CURRENT_TIMESTAMP WHERE id=?",(str(e),job))

def dataset_folder(id):
    with connection() as c:row=c.execute('SELECT * FROM datasets WHERE id=?',(id,)).fetchone()
    if row is None:raise HTTPException(404,'Dataset not found')
    return Path(row['folder'])

def run_folder(id):
    if id=='reference':return ROOT/'outputs/reference',ROOT/'data/test'
    with connection() as c:row=c.execute('SELECT * FROM jobs WHERE id=? AND kind=?',(id,'inference')).fetchone()
    if row is None:raise HTTPException(404,'Analysis run not found')
    if row['state']!='complete':raise HTTPException(409,'Analysis has not completed')
    return Path(row['output']),dataset_folder(row['dataset'])

@lru_cache(maxsize=8)
def load_run(out_string,folder_string,version):
    out,folder=Path(out_string),Path(folder_string)
    meta=pd.read_csv(ROOT/'data/feeders.csv')
    a=pd.read_csv(folder/'task_a_rows.csv').merge(pd.read_csv(out/'submission_a.csv'),on='row_id',validate='one_to_one').merge(meta,on='feeder_id')
    b=pd.read_csv(folder/'task_b_rows.csv').merge(pd.read_csv(out/'submission_b.csv'),on='row_id',validate='one_to_one').merge(pd.read_csv(out/'submission_c.csv'),on='row_id',validate='one_to_one').merge(meta,on='feeder_id')
    supply=pd.read_csv(folder/'station_supply.csv')
    return a,b,supply

def frames(id):
    out,folder=run_folder(id)
    if not (out/'submission_b.csv').exists():raise HTTPException(409,'Run a forecast first')
    paths=[out/f'submission_{task}.csv' for task in ['a','b','c']]+[folder/name for name in ['task_a_rows.csv','task_b_rows.csv','station_supply.csv']]+[ROOT/'data/feeders.csv']
    version=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths)
    return load_run(str(out),str(folder),version)

def safe_json(value):
    return json.loads(json.dumps(value,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False))

@asynccontextmanager
async def lifespan(app):
    initialize()
    with ThreadPoolExecutor(max_workers=2) as pool:
        app.state.pool = pool
        yield

app=FastAPI(title='FEEDER Grid Intelligence',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5173','http://localhost:5173'],allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['Content-Type'])

class RunRequest(BaseModel):
    dataset_id:str='provided'
    name:str=Field(default='Grid analysis',min_length=1,max_length=80)

class PlanRequest(BaseModel):
    run_id:str='reference'
    station:str
    date:str
    margin:float=Field(default=.03,ge=0,le=.30)

@app.get('/api/health')
def health():return {'status':'ok','model_ready':active_model().exists(),'application':'FEEDER','version':'1.0.0'}

@app.get('/api/datasets')
def datasets():
    with connection() as c:rows=[dict(r) for r in c.execute('SELECT id,name,created FROM datasets ORDER BY created DESC')]
    for r in rows:
        folder=dataset_folder(r['id']);d=pd.read_csv(folder/'task_b_rows.csv');r['windows']=int(d.window_id.nunique());r['feeders']=int(d.feeder_id.nunique())
    return rows

@app.post('/api/datasets',status_code=201)
async def upload_dataset(file:UploadFile=File(...)):
    if not file.filename or not file.filename.lower().endswith('.zip'):raise HTTPException(422,'Upload a ZIP containing the test-folder CSV files.')
    id=uuid.uuid4().hex;dest=RUNTIME/'datasets'/id;dest.mkdir(parents=True)
    archive=dest/'upload.zip';total=0
    try:
        with archive.open('wb') as f:
            while chunk:=await file.read(1024*1024):
                total+=len(chunk)
                if total>100*1024*1024:raise HTTPException(413,'Upload exceeds the 100 MB limit.')
                f.write(chunk)
        with zipfile.ZipFile(archive) as z:
            if len(z.infolist())>1000 or sum(i.file_size for i in z.infolist())>500*1024*1024:raise HTTPException(413,'Expanded archive exceeds the size limit.')
            for item in z.infolist():
                target=(dest/item.filename).resolve()
                if not target.is_relative_to(dest.resolve()) or ((item.external_attr>>16)&0o170000)==0o120000:raise HTTPException(422,'Archive has an invalid path.')
            z.extractall(dest)
        parents={p.parent for p in dest.rglob('task_b_rows.csv')}
        folders=[p for p in parents if all((p/name).is_file() for name in REQUIRED)]
        if len(folders)!=1:raise HTTPException(422,'Archive must contain exactly one test folder with all seven required CSV files.')
        folder=folders[0];rows=pd.read_csv(folder/'task_b_rows.csv')
        if not {'row_id','window_id','feeder_id','date','hour'}.issubset(rows.columns) or rows.row_id.duplicated().any():raise HTTPException(422,'Demand rows have missing columns or duplicate IDs.')
        if not set(rows.feeder_id).issubset(set(pd.read_csv(ROOT/'data/feeders.csv').feeder_id)):raise HTTPException(422,'The folder contains unknown feeder IDs.')
        with connection() as c:c.execute('INSERT INTO datasets(id,name,folder) VALUES (?,?,?)',(id,file.filename[:-4],str(folder)))
        archive.unlink(missing_ok=True)
        return {'id':id,'name':file.filename[:-4],'windows':int(rows.window_id.nunique())}
    except HTTPException:shutil.rmtree(dest,ignore_errors=True);raise
    except (zipfile.BadZipFile,pd.errors.ParserError,UnicodeError,ValueError) as e:
        shutil.rmtree(dest,ignore_errors=True);raise HTTPException(422,'Unable to read this dataset archive.') from e
    finally:await file.close()

@app.get('/api/runs')
def runs():
    default={'id':'reference','kind':'inference','name':'Validated reference run','dataset':'provided','state':'complete','progress':1.,'created':'2026-11-28'}
    with connection() as c:rows=[job_info(r) for r in c.execute('SELECT * FROM jobs ORDER BY created DESC')]
    return [default,*rows]

@app.post('/api/runs',status_code=202)
def create_run(body:RunRequest):
    folder=dataset_folder(body.dataset_id)
    with LOCK,connection() as c:
        running=c.execute("SELECT id FROM jobs WHERE state IN ('queued','running') AND kind='inference'").fetchone()
        if running:raise HTTPException(409,'A forecast is already running. Wait for it to finish.')
        id=uuid.uuid4().hex;out=RUNTIME/'runs'/id;out.mkdir(parents=True)
        c.execute('INSERT INTO jobs(id,kind,name,dataset,state,output) VALUES (?,?,?,?,?,?)',(id,'inference',body.name,body.dataset_id,'queued',str(out)))
    import hashlib
    model=active_model();digest=hashlib.sha256(model.read_bytes()).hexdigest();snapshots=RUNTIME/'models';snapshots.mkdir(exist_ok=True)
    snapshot=snapshots/(digest+'.pkl')
    if not snapshot.exists():
        temp=snapshots/(digest+'.tmp');shutil.copy2(model,temp);temp.replace(snapshot)
    reserve_path=ROOT/'artifacts/margin/selection.json';margin=float(json.loads(reserve_path.read_text()).get('margin',.03)) if reserve_path.exists() else .03
    (out/'model_info.json').write_text(json.dumps({'sha256':digest,'artifact':model.name,'margin':margin}))
    app.state.pool.submit(execute_job,id,[sys.executable,'-u','-m','feeder24.pipeline','predict','--data','data','--folder',str(folder),'--models',str(snapshot),'--margin',str(margin),'--output',str(out)])
    return {'id':id,'state':'queued'}

@app.get('/api/jobs/{id}')
def job(id:str):
    with connection() as c:row=c.execute('SELECT * FROM jobs WHERE id=?',(id,)).fetchone()
    if row is None:raise HTTPException(404,'Job not found')
    return job_info(row)

@app.get('/api/context')
def context(run_id:str='reference'):
    a,b,s=frames(run_id)
    out,_=run_folder(run_id);info=out/'scenario.json' if (out/'scenario.json').exists() else out/'model_info.json'
    margin=float(json.loads(info.read_text()).get('margin',.03)) if info.exists() else .03
    return {'default_margin':margin,'stations':sorted(b.grid_station.unique().tolist()),'dates':sorted(b.date.unique().tolist()),'feeders':int(b.feeder_id.nunique()),'windows':int(b.window_id.nunique()),'run_id':run_id}

@app.get('/api/overview')
def overview(station:str,date:str,run_id:str='reference'):
    a,b,s=frames(run_id);g=b[(b.grid_station==station)&(b.date==date)].copy();risk=a[(a.grid_station==station)&(a.date==date)]
    if g.empty:raise HTTPException(404,'No data for this station and day')
    fs=sorted(g.feeder_id.unique());hourly=[];feeders=[];draw=np.zeros(24);demand=np.zeros(24);off=np.zeros(24);x=[];true=[];weight=[];critical=[]
    for f in fs:
        fg=g[g.feeder_id==f].sort_values('hour');rs=risk[risk.feeder_id==f].sort_values('block');md=fg.iloc[0];streak=0;fh=[]
        if len(fg)!=24:raise HTTPException(422,'Each feeder must have 24 forecast hours.')
        for r in fg.itertuples():
            pickup=0 if r.shed else r.demand_mw*.12*min(3,streak);value=0 if r.shed else r.demand_mw+pickup
            draw[r.hour]+=value;demand[r.hour]+=r.demand_mw;off[r.hour]+=r.demand_mw*r.shed;streak=streak+1 if r.shed else 0
            fh.append({'hour':int(r.hour),'demand':float(r.demand_mw),'draw':float(value),'shed':int(r.shed)})
        feeders.append({'id':f,'category':md.category,'critical':bool(md.critical),'capacity':float(md.capacity_mw),'priority':float(md.priority_weight),'max_risk':float(rs.trip_prob.max()),'flagged':bool(rs.trip_flag.any()),'peak':float(fg.demand_mw.max()),'shed_hours':int(fg.shed.sum()),'energy':float(fg.demand_mw.sum()),'risk':[{'block':int(r.block),'probability':float(r.trip_prob),'flag':int(r.trip_flag)} for r in rs.itertuples()],'hours':fh})
        true.append(fg.demand_mw.to_numpy());x.append(fg.shed.to_numpy());weight.append(float(md.priority_weight));critical.append(bool(md.critical))
    supply=s[(s.grid_station==station)&(s.date==date)].sort_values('hour').available_mw.to_numpy()
    if len(supply)!=24:raise HTTPException(422,'Supply must have 24 hours.')
    for h in range(24):hourly.append({'hour':h,'label':f'{h:02d}:00','demand':float(demand[h]),'supply':float(supply[h]),'draw':float(draw[h]),'unserved':float(off[h]),'overload':bool(draw[h]>supply[h]+1e-9)})
    costs=replay(np.array(true),supply,np.array(weight),np.array(critical),np.array(x))
    stations=[]
    for st,z in b[b.date==date].groupby('grid_station'):
        ds=z.groupby('hour').demand_mw.sum();sp=s[(s.grid_station==st)&(s.date==date)].sort_values('hour').available_mw.to_numpy()
        stations.append({'id':st,'peak':float(ds.max()),'peak_supply':float(sp.max()),'deficit_hours':int((ds.to_numpy()>sp).sum())})
    return safe_json({'station':station,'date':date,'run_id':run_id,'hours':hourly,'feeders':feeders,'stations':stations,'summary':{'peak_demand':float(demand.max()),'peak_supply':float(supply.max()),'energy':float(demand.sum()),'shed_hours':int(g.shed.sum()),'unserved_energy':float(off.sum()),'at_risk':sum(f['flagged'] for f in feeders),'critical_shed':int(((g.critical==1)&(g.shed==1)).sum()),'overload_hours':costs['overload_hours'],'forecast_cost':costs['cost']}})

@app.post('/api/plans')
def simulate(body:PlanRequest):
    _,b,s=frames(body.run_id);g=b[(b.grid_station==body.station)&(b.date==body.date)].sort_values(['feeder_id','hour'])
    if g.empty:raise HTTPException(404,'No data for this station and day')
    fs=sorted(g.feeder_id.unique());d=g.pivot(index='feeder_id',columns='hour',values='demand_mw').loc[fs].to_numpy();meta=g.drop_duplicates('feeder_id').set_index('feeder_id').loc[fs]
    supply=s[(s.grid_station==body.station)&(s.date==body.date)].sort_values('hour').available_mw.to_numpy();w=meta.priority_weight.to_numpy();critical=meta.critical.to_numpy()
    x=solve_station(d,supply,w,critical,margin=body.margin,seconds=3)
    score=replay(d,supply,w,critical,x)
    id=uuid.uuid4().hex
    result=safe_json({'id':id,'run_id':body.run_id,'station':body.station,'date':body.date,'margin':body.margin,'scope':'Forecast-based scenario, not measured real-demand cost.','forecast_cost':score['cost'],'overload_hours':score['overload_hours'],'shed_hours':int(x.sum()),'critical_shed':int(x[critical.astype(bool)].sum()),'feeders':[{'id':f,'hours':x[i].tolist()} for i,f in enumerate(fs)]})
    (RUNTIME/'plans').mkdir(exist_ok=True)
    (RUNTIME/'plans'/(id+'.json')).write_text(json.dumps(result))
    return result

@app.get('/api/models')
def models():
    from urllib.parse import quote
    frozen=ROOT/'releases/final_submission/results.json'
    if frozen.exists():
        result=json.loads(frozen.read_text())
        view=RUNTIME/'mlflow_view.json';experiment=json.loads(view.read_text())['experiment_id'] if view.exists() else result['final_experiment_id']
        return {'state':'complete','current':'Final models selected and frozen','winners':result['winners'],'models':[],'comparison_url':f'http://127.0.0.1:5001/#/experiments/{experiment}/runs?workflowType=machine_learning&searchFilter='+quote("tags.release = 'final-2026-11-28'")}
    p=ROOT/'artifacts/final_evaluation/status.json'
    if p.exists():
        value=json.loads(p.read_text());experiment=value.get('final_experiment_id')
        value['comparison_url']=f"http://127.0.0.1:5001/#/experiments/{experiment}/runs?workflowType=machine_learning&searchFilter="+quote("tags.phase = 'final_comparison'") if experiment else 'http://127.0.0.1:5001'
        return value
    return {'state':'not_started','models':[],'winners':{},'current':'Preparing the final official-metric comparison'}

@app.post('/api/benchmarks',status_code=202)
def benchmark():
    status_file=ROOT/'artifacts/final_evaluation/status.json'
    if status_file.exists() and json.loads(status_file.read_text()).get('state') in ['running','refitting']:raise HTTPException(409,'The final model evaluation is already running.')
    with LOCK,connection() as c:
        active=c.execute("SELECT id FROM jobs WHERE kind='benchmark' AND state IN ('queued','running')").fetchone()
        if active:raise HTTPException(409,'A model comparison is already running.')
        id=uuid.uuid4().hex;c.execute('INSERT INTO jobs(id,kind,name,state) VALUES (?,?,?,?)',(id,'benchmark','Model family comparison','queued'))
    app.state.pool.submit(execute_job,id,[sys.executable,'-u','-m','feeder24.final_evaluation'])
    return {'id':id,'state':'queued'}

@app.get('/api/runs/{id}/export/{task}')
def export(id:str,task:Literal['a','b','c']):
    out,_=run_folder(id);path=out/f'submission_{task}.csv'
    if not path.is_file():raise HTTPException(404,'Export is not ready')
    return FileResponse(path,filename={'a':'trip-risk.csv','b':'demand-forecast.csv','c':'dispatch-plan.csv'}[task],media_type='text/csv')

@app.post('/api/plans/{id}/apply',status_code=201)
def apply_plan(id:str):
    import re
    if not re.fullmatch(r'[0-9a-f]{32}',id):raise HTTPException(404,'Plan not found')
    path=RUNTIME/'plans'/(id+'.json')
    if not path.exists():raise HTTPException(404,'Plan not found')
    saved=json.loads(path.read_text());source,folder=run_folder(saved['run_id']);_,b,_=frames(saved['run_id'])
    new_id=uuid.uuid4().hex;out=RUNTIME/'runs'/new_id;out.mkdir(parents=True)
    for task in ['a','b','c']:shutil.copy2(source/f'submission_{task}.csv',out/f'submission_{task}.csv')
    dispatch=pd.read_csv(out/'submission_c.csv')
    target=b[(b.grid_station==saved['station'])&(b.date==saved['date'])]
    proposed={f['id']:f['hours'] for f in saved['feeders']}
    updates={int(r.row_id):int(proposed[r.feeder_id][r.hour]) for r in target.itertuples()}
    for r in target.itertuples():
        if r.critical and updates[r.row_id]:raise HTTPException(422,'Critical feeders cannot be deliberately shed.')
    dispatch['shed']=[updates.get(int(r.row_id),int(r.shed)) for r in dispatch.itertuples()]
    dispatch.to_csv(out/'submission_c.csv',index=False)
    (out/'scenario.json').write_text(json.dumps(saved,indent=2))
    with connection() as c:
        if saved['run_id']=='reference':dataset='provided'
        else:dataset=c.execute('SELECT dataset FROM jobs WHERE id=?',(saved['run_id'],)).fetchone()['dataset']
        c.execute("INSERT INTO jobs(id,kind,name,dataset,state,output,completed) VALUES (?,?,?,?,?,?,CURRENT_TIMESTAMP)",(new_id,'inference',f"{saved['station']} dispatch · {saved['margin']*100:g}% reserve",dataset,'complete',str(out)))
    return {'id':new_id,'state':'complete'}

BUILD=ROOT/'frontend/dist'
if BUILD.exists():app.mount('/',StaticFiles(directory=BUILD,html=True),name='frontend')
