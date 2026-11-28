"""Run a real uploaded one-window dataset through the live API and saved models."""
from pathlib import Path
import io,zipfile,time,json
import pandas as pd
import httpx
root=Path(__file__).resolve().parents[1]
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
 for name in ['meter_readings','weather','trip_log','shedding_log','task_a_rows','task_b_rows','station_supply']:
  d=pd.read_csv(root/'data/test'/f'{name}.csv');d=d[d.window_id==0].copy();d['window_id']=9001
  archive.writestr('new-window/'+name+'.csv',d.to_csv(index=False))
with httpx.Client(base_url='http://127.0.0.1:8000',timeout=30) as client:
 response=client.post('/api/datasets',files={'file':('one-window-integration.zip',buffer.getvalue(),'application/zip')});response.raise_for_status();dataset=response.json()
 response=client.post('/api/runs',json={'dataset_id':dataset['id'],'name':'New-window integration check'});response.raise_for_status();id=response.json()['id']
 for _ in range(180):
  state=client.get('/api/jobs/'+id).json()
  if state['state'] in ['complete','failed']:break
  time.sleep(1)
 assert state['state']=='complete',state
 context=client.get('/api/context',params={'run_id':id}).json();assert context['windows']==1
 result=client.get('/api/overview',params={'run_id':id,'station':'GS1','date':context['dates'][0]});result.raise_for_status();assert result.json()['summary']['critical_shed']==0
 for task,count in [('a',160),('b',960),('c',960)]:
  response=client.get(f'/api/runs/{id}/export/{task}');response.raise_for_status();frame=pd.read_csv(io.BytesIO(response.content));assert len(frame)==count,(task,len(frame))
 report={'result':'passed','dataset_id':dataset['id'],'run_id':id,'windows':1,'rows':{'trip':160,'demand':960,'dispatch':960},'critical_shed':0}
 (root/'reports/app_integration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
