"""Package tracked source/assets, supplied CSV data and current reference outputs."""
from pathlib import Path
import hashlib,subprocess,zipfile
ROOT=Path(__file__).resolve().parents[1]
files={ROOT/p for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0') if p}
files.update((ROOT/'data').rglob('*.csv'));files.update(p for p in (ROOT/'outputs/reference').iterdir() if p.is_file())
files=sorted(p for p in files if p.is_file())
manifest=ROOT/'releases/CONTENTS.sha256';manifest.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n' for p in files))
archive=ROOT/'releases/FEEDER24_solution.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files+[manifest]:z.write(p,Path('Feeder-24')/p.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert not any('control_room.html' in n for n in z.namelist())
    assert 'Feeder-24/frontend/src/App.tsx' in z.namelist()
print(f'Verified solution archive: {archive.stat().st_size:,} bytes')
