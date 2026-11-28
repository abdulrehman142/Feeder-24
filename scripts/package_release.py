"""Package tracked source/assets, supplied CSV data and current reference outputs."""
from pathlib import Path
import hashlib,subprocess,zipfile
ROOT=Path(__file__).resolve().parents[1]
files={ROOT/p for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0') if p}
files.update((ROOT/'data').rglob('*.csv'));files.update(p for p in (ROOT/'outputs/reference').iterdir() if p.is_file())
files.update(ROOT/p for p in ["OPTIMIZATION_REPORT.md","scripts/rolling_diagnostics.py","scripts/evaluate_refinement.py","tests/test_release_inference.py","scripts/verify_refit.py"])
files.update((ROOT/"reports/rolling").glob("*.csv"))
files.update((ROOT/"reports").glob("refinement_*.csv"))
files.update((ROOT/"reports").glob("confirmation_*.csv"))
files.update((ROOT/"reports").glob("subset_*.csv"))
files.update(ROOT/p for p in ["scripts/evaluate_subsets.py","scripts/dispatch_subset_candidate.py","scripts/evaluate_recent_calibration.py",
             "scripts/evaluate_observed_dispatch.py","reports/observed_dispatch.csv","reports/forward_calibration.csv"])
files.update(ROOT/p for p in ["src/feeder24/analog_demand.py","scripts/evaluate_analog.py",
             "scripts/evaluate_trip_blocks.py","scripts/fit_audited_models.py","reports/forecast_dispatch.csv","reports/paired_forecast_replay.csv",
             "reports/trip_blocks_comparison.csv","reports/may_trip_confirmation.csv","reports/analog_comparison.csv","reports/refit_check.json"])
files.update((ROOT/"artifacts/audited_models").rglob("*"))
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
