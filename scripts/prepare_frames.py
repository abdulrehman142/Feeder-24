"""Export browser-ready derivatives of the supplied animation frames; originals stay intact."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import json
base=Path(__file__).resolve().parents[1]/'frontend';source=base/'frames';out=base/'public/sequence';out.mkdir(parents=True,exist_ok=True)
files=sorted(source.glob('frame_*.png'))
if not files:raise SystemExit('Add the original PNG sequence to frontend/frames/.')
def convert(p):
    target=out/(p.stem+'.webp')
    if target.exists() and target.stat().st_mtime>=p.stat().st_mtime:return
    with Image.open(p) as image:
        image=image.convert('RGB');image.thumbnail((1280,720));image.save(target,'WEBP',quality=82,method=4)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(convert,files))
(out/'manifest.json').write_text(json.dumps({'count':len(files),'width':1280,'height':720,'frames':[p.stem+'.webp' for p in files]},indent=2))
print('Exported',len(files),'frames;',round(sum(p.stat().st_size for p in out.glob('*.webp'))/1024/1024,1),'MB total')
