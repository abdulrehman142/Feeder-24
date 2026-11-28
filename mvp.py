"""Folder-in, genuine saved-model inference, downloadable CSVs and control-room report."""
import argparse,json,time
from pathlib import Path
from pipeline import predict,read

def report(data,folder,models,output,margin):
    result=predict(data,folder,models,output,margin)
    return build_report(data,folder,output,result)

def build_report(data,folder,output,result):
    a=read(Path(folder)/'task_a_rows.csv').merge(result['a'],on='row_id')
    b=read(Path(folder)/'task_b_rows.csv').merge(result['b'],on='row_id').merge(result['c'],on='row_id')
    meta=read(Path(data)/'feeders.csv');b=b.merge(meta,on='feeder_id');a=a.merge(meta,on='feeder_id')
    payload={'a':a.to_dict('records'),'b':b.to_dict('records'),'s':read(Path(folder)/'station_supply.csv').to_dict('records')}
    template='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FEEDER-24 control room</title>
<style>body{font:16px system-ui;background:#f5f7fb;color:#17233b;max-width:1200px;margin:32px auto;padding:20px}section{background:white;padding:24px;border-radius:12px;margin:20px 0}select,a{padding:10px;margin:4px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:center}.off{background:#ffe0b2}.critical{color:#076d61}svg{width:100%;height:300px}#schedule{overflow-x:auto}a{color:#1d4ed8}select{background:white;border:1px solid #aab5c5;border-radius:6px}p{line-height:1.5}</style>
<h1>FEEDER-24 control room</h1><p><a href="http://127.0.0.1:5001" target="_blank" rel="noopener">Compare experiments in MLflow</a> · <a href="../artifacts/optimized/leaderboard_a.csv" download>Trip model comparison</a> · <a href="../artifacts/optimized/leaderboard_b.csv" download>Demand model comparison</a></p><p>Forecasts, trip risk and a pickup-aware shedding plan generated from the supplied folder using saved trained models.</p>
<label>Station <select id="station"></select></label><label>Target day <select id="day"></select></label>
<section><h2>Hourly demand and available supply</h2><p>Blue: forecast demand · Green: supply · Orange: planned draw including restoration pickup</p><svg id="chart" viewBox="0 0 1000 300"></svg><p id="summary"></p></section>
<section><h2>Trip risk by six-hour block</h2><div id="risks"></div></section>
<section><h2>Hourly shedding plan</h2><p>Orange cells mean deliberately switched off. Critical feeders stay on. Actual station overload can still interrupt all feeders.</p><div id="schedule"></div></section>
<section><h2>Export submissions</h2><a download href="submission_a.csv">Trip risk CSV</a><a download href="submission_b.csv">Demand CSV</a><a download href="submission_c.csv">Shedding CSV</a></section>
<script>const data=PAYLOAD;
const station=document.getElementById('station'),day=document.getElementById('day');
[...new Set(data.b.map(r=>r.grid_station))].sort().forEach(s=>station.add(new Option(s,s)));
[...new Set(data.b.map(r=>r.date))].sort().forEach(s=>day.add(new Option(s,s)));
function draw(){let b=data.b.filter(r=>r.grid_station===station.value&&r.date===day.value),a=data.a.filter(r=>r.grid_station===station.value&&r.date===day.value),s=data.s.filter(r=>r.grid_station===station.value&&r.date===day.value).sort((a,b)=>a.hour-b.hour);
let demand=Array(24).fill(0),served=Array(24).fill(0);let feeders=[...new Set(b.map(r=>r.feeder_id))].sort();
feeders.forEach(f=>{let k=0;b.filter(r=>r.feeder_id===f).sort((a,b)=>a.hour-b.hour).forEach(r=>{demand[r.hour]+=r.demand_mw;served[r.hour]+=r.shed?0:r.demand_mw*(1+.12*Math.min(k,3));k=r.shed?k+1:0})});
let supply=s.map(r=>r.available_mw),max=Math.max(...demand,...supply,...served)*1.1;
function line(v,color){return '<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+v.map((y,i)=>(40+i*40)+','+(260-y/max*230)).join(' ')+'"/>'}
chart.innerHTML=[0,.25,.5,.75,1].map(q=>'<line x1="40" y1="'+(260-q*230)+'" x2="970" y2="'+(260-q*230)+'" stroke="#e5e7eb"/><text x="0" y="'+(264-q*230)+'" font-size="12">'+(q*max).toFixed(0)+'</text>').join('')+'<path d="M40 20V260H970" stroke="#aaa" fill="none"/>'+line(demand,'#2563eb')+line(supply,'#059669')+line(served,'#d97706')+[0,6,12,18,23].map(h=>'<text x="'+(40+h*40)+'" y="285">'+h+':00</text>').join('');
summary.textContent='Peak forecast: '+Math.max(...demand).toFixed(2)+' MW · Planned shedding: '+b.reduce((v,r)=>v+r.shed,0)+' feeder-hours · Critical feeders shed: '+b.filter(r=>r.critical&&r.shed).length;
risks.innerHTML='<table><tr><th>Feeder</th>'+[0,1,2,3].map(h=>'<th>'+h*6+'–'+(h+1)*6+'h</th>').join('')+'</tr>'+feeders.map(f=>'<tr><td>'+f+'</td>'+[0,1,2,3].map(h=>{let r=a.find(r=>r.feeder_id===f&&r.block===h);return '<td>'+ (r?(100*r.trip_prob).toFixed(1)+'%'+(r.trip_flag?' ⚑':''):'—')+'</td>'}).join('')+'</tr>').join('')+'</table>';
schedule.innerHTML='<table><tr><th>Feeder</th>'+Array.from({length:24},(_,h)=>'<th>'+h+'</th>').join('')+'</tr>'+feeders.map(f=>{let rows=b.filter(r=>r.feeder_id===f).sort((a,b)=>a.hour-b.hour);return '<tr><td class="'+(rows[0].critical?'critical':'')+'">'+f+(rows[0].critical?' *':'')+'</td>'+rows.map(r=>'<td class="'+(r.shed?'off':'')+'">'+(r.shed?'OFF':'·')+'</td>').join('')+'</tr>'}).join('')+'</table>'}
station.onchange=day.onchange=draw;draw();</script>'''
    path=Path(output)/'control_room.html';path.write_text(template.replace('PAYLOAD',json.dumps(payload).replace('</','<\\/')));print('Open',path.resolve())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--folder',default='data/test');p.add_argument('--models',default='artifacts/optimized/models.pkl');p.add_argument('--output',default='submissions');p.add_argument('--margin',type=float,default=None);a=p.parse_args();report(a.data,a.folder,a.models,a.output,a.margin)
