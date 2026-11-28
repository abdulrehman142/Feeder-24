import io,json,tempfile,unittest,zipfile
from pathlib import Path
from fastapi.testclient import TestClient
import backend.main as server
class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(dir=server.ROOT/'runtime');cls.old_db=server.DB;cls.old_runtime=server.RUNTIME
        server.RUNTIME=Path(cls.temp.name);server.DB=server.RUNTIME/'test.sqlite';cls.client=TestClient(server.app);cls.client.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None);server.DB=cls.old_db;server.RUNTIME=cls.old_runtime;cls.temp.cleanup()
    def test_health_and_context(self):
        self.assertEqual(self.client.get('/api/health').json()['status'],'ok')
        self.assertEqual(len(self.client.get('/api/context').json()['stations']),5)
    def test_backend_root_is_api_only(self):
        response=self.client.get('/')
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['service'],'FEEDER API')
        self.assertIn('application/json',response.headers['content-type'])
    def test_aggregate_forecast_matches_feeders(self):
        r=self.client.get('/api/overview',params={'station':'GS1','date':'2026-07-08'});self.assertEqual(r.status_code,200);d=r.json()
        self.assertEqual(len(d['hours']),24);self.assertEqual(d['summary']['critical_shed'],0)
        self.assertAlmostEqual(sum(f['energy'] for f in d['feeders']),d['summary']['energy'])
    def test_unknown_run_is_404(self):self.assertEqual(self.client.get('/api/context?run_id=unknown').status_code,404)
    def test_invalid_station_is_404(self):self.assertEqual(self.client.get('/api/overview?station=UNKNOWN&date=2026-07-08').status_code,404)
    def test_upload_path_traversal_is_rejected(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:z.writestr('../evil.csv','secret')
        response=self.client.post('/api/datasets',files={'file':('bad.zip',b.getvalue(),'application/zip')})
        self.assertEqual(response.status_code,422);self.assertFalse((server.RUNTIME/'evil.csv').exists())
    def test_plan_generate_save_and_export(self):
        r=self.client.post('/api/plans',json={'station':'GS1','date':'2026-07-08','margin':.03});self.assertEqual(r.status_code,200)
        plan=r.json();self.assertEqual(plan['critical_shed'],0)
        saved=self.client.post('/api/plans/'+plan['id']+'/apply');self.assertEqual(saved.status_code,201)
        result=self.client.get('/api/overview',params={'station':'GS1','date':'2026-07-08','run_id':saved.json()['id']})
        self.assertEqual(result.status_code,200);self.assertEqual(result.json()['summary']['critical_shed'],0)
        self.assertEqual(self.client.get('/api/runs/'+saved.json()['id']+'/export/c').status_code,200)
    def test_bad_plan_id_rejected(self):self.assertEqual(self.client.post('/api/plans/not-a-plan/apply').status_code,404)
    def test_plan_margin_range_is_validated(self):self.assertEqual(self.client.post('/api/plans',json={'station':'GS1','date':'2026-07-08','margin':3}).status_code,422)
    def test_dispatch_only_update_refreshes_dashboard(self):
        import shutil
        import pandas as pd
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=server.RUNTIME) as temp:
            out=Path(temp)
            for task in ['a','b','c']:shutil.copy2(server.ROOT/'outputs/reference'/f'submission_{task}.csv',out/f'submission_{task}.csv')
            with patch.object(server,'run_folder',return_value=(out,server.ROOT/'data/test')):
                first=self.client.get('/api/overview',params={'station':'GS1','date':'2026-07-08'}).json()
                self.assertGreater(first['summary']['shed_hours'],0)
                c=pd.read_csv(out/'submission_c.csv');c['shed']=0;c.to_csv(out/'submission_c.csv',index=False)
                second=self.client.get('/api/overview',params={'station':'GS1','date':'2026-07-08'}).json()
                self.assertEqual(second['summary']['shed_hours'],0)

if __name__=='__main__':unittest.main()
