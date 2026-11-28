"""Exercise the desktop checkpoint and CSV contract with unsorted supplied rows."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import io
import time
import zipfile
from unittest.mock import patch
from fastapi.testclient import TestClient
import backend.main as server

import pandas as pd

from backend.main import active_model



class ReleaseInferenceTest(unittest.TestCase):
    def test_shuffled_real_window(self):
        root = Path("data")
        manifest = json.loads(Path("releases/final_submission/manifest.json").read_text())
        model = active_model()
        self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(), manifest["model_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for source in (root / "test").glob("*.csv"):
                rows = pd.read_csv(source)
                if "window_id" not in rows:
                    continue
                rows = rows[rows.window_id == 0]
                if source.name.startswith("task_"):
                    rows = rows.sample(frac=1, random_state=42)
                rows.to_csv(folder/source.name,index=False)
            payload = io.BytesIO()
            with zipfile.ZipFile(payload,"w",zipfile.ZIP_DEFLATED) as archive:
                for csv in folder.glob("*.csv"):
                    archive.write(csv,csv.name)
            with patch.object(server,"RUNTIME",folder), patch.object(server,"DB",folder/"app.sqlite"), TestClient(server.app) as client:
                upload = client.post("/api/datasets",files={"file":("window.zip",payload.getvalue(),"application/zip")})
                upload.raise_for_status()
                job = client.post("/api/runs",json={"dataset_id":upload.json()["id"],"name":"release regression"})
                job.raise_for_status()
                job_id = job.json()["id"]
                deadline = time.monotonic()+120
                while time.monotonic()<deadline:
                    status = client.get(f"/api/jobs/{job_id}").json()
                    if status["state"] in {"complete","failed"}:
                        break
                    time.sleep(.5)
                self.assertEqual(status["state"],"complete",status)
                for task in "abc":
                    response = client.get(f"/api/runs/{job_id}/export/{task}")
                    response.raise_for_status()
                    (folder/f"submission_{task}.csv").write_bytes(response.content)
            out = folder
            for task in "abc":
                actual = pd.read_csv(out/f"submission_{task}.csv")
                rows = pd.read_csv(folder/f"task_{'a' if task=='a' else 'b'}_rows.csv")
                self.assertTrue(actual.row_id.equals(rows.row_id))
                if task in "ab":
                    ref = pd.read_csv(Path("outputs/reference")/f"submission_{task}.csv")
                    pd.testing.assert_frame_equal(actual,ref.set_index("row_id").loc[rows.row_id].reset_index(),atol=1e-10,rtol=1e-10)
