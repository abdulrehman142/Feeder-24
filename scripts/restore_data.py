"""Restore the supplied data archive locally; no external data is fetched."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'dataset/FEEDER-24_data.zip') as archive:
    for info in archive.infolist():
        dest=(root/info.filename).resolve()
        if not dest.is_relative_to(root/'data'):raise ValueError('Unexpected archive path')
    archive.extractall(root)
print('Restored data/ from the supplied competition archive.')
