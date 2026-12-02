"""Tests run exclusively against copied data and the new backend."""
import tempfile, unittest, io, zipfile
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import app as web
from store import Store
from demo_data import create_demo
from pipeline import MockPipeline
from unittest.mock import patch

class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();p=Path(cls.tmp.name)/'data';create_demo(p)
        cls.original=web.store;web.store=Store(p);cls.client=TestClient(web.app).__enter__()
    @classmethod
    def tearDownClass(cls):cls.client.__exit__(None,None,None);web.store=cls.original;cls.tmp.cleanup()
    def test_01_snapshot(self):
        expected={'2026-11-24':[0,0,0],'2026-11-25':[2,1,1],'2026-11-26':[2,1,1]}
        for date,counts in expected.items():self.assertEqual(self.client.get('/api/snapshot',params={'date':date}).json()['counts'],counts)
        self.assertEqual(self.client.get('/api/snapshot?date=invalid').status_code,400)
    def test_02_history_and_media(self):
        r=self.client.get('/api/objects/1?date=2026-11-26');self.assertEqual(r.status_code,200);self.assertEqual(len(r.json()['history']),2)
        self.assertEqual([o['status'] for o in r.json()['history']],[1,0])
        self.assertEqual(self.client.get('/api/objects/999?date=2026-11-26').status_code,404)
        self.assertEqual(self.client.get('/media/images/demo_1_1.jpg').status_code,200)
        self.assertEqual(self.client.get('/media/images/../../app.py').status_code,404)
    def test_03_review(self):
        old=self.client.get('/api/objects/3?date=2026-11-26').json()['history'][0]
        self.assertEqual(self.client.post(f'/api/observations/{old["id"]}/review',json={'status':0,'damage':'invalid'}).status_code,400)
        self.assertEqual(self.client.post(f'/api/observations/{old["id"]}/review',json={'status':0}).status_code,200)
        new=self.client.get('/api/objects/3?date=2026-11-26').json();self.assertEqual(new['object']['status'],0);self.assertEqual(new['history'][0]['status'],old['status'])
    @patch.object(web, 'pipeline', MockPipeline())
    def test_04_import(self):
        b=io.BytesIO();Image.new('RGB',(48,48),'white').save(b,'JPEG');raw=b.getvalue()
        def files(table):return [('photos',('new.jpg',raw,'image/jpeg')),('metadata',('meta.csv',table.encode(),'text/csv'))]
        header='filename,external_id,type_code,latitude,longitude,address,status,damage,confidence\n';valid=header+'new.jpg,TEST-001,manhole,55.75,37.62,Example,2,Crack,0.85\n'
        r=self.client.post('/api/import/preview',data={'date':'2026-11-25'},files=files(valid));self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()['valid'],1)
        r=self.client.post('/api/import/commit',data={'date':'2026-11-25'},files=files(valid));self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()['saved']['observations'],1)
        snap=self.client.get('/api/snapshot?date=2026-11-25').json();o=next(x for x in snap['items'] if x['external_id']=='TEST-001');self.assertEqual(o['status'],2);self.assertEqual(o['confidence'],.85)
        later=header+'new.jpg,TEST-001,manhole,,,,0,,\n'
        r=self.client.post('/api/import/commit',data={'date':'2026-11-26'},files=files(later));self.assertEqual(r.status_code,200,r.text)
        o=next(x for x in self.client.get('/api/snapshot?date=2026-11-26').json()['items'] if x['external_id']=='TEST-001');self.assertEqual(o['status'],2)
        bad=header+'new.jpg,BAD,manhole,300,37.62,Example,0,,\n';r=self.client.post('/api/import/commit',data={'date':'2026-11-25'},files=files(bad));self.assertEqual(r.status_code,422)
        with web.store.connect() as c:self.assertEqual(c.execute('PRAGMA integrity_check').fetchone()[0],'ok');self.assertEqual(c.execute('PRAGMA foreign_key_check').fetchall(),[])
    def test_05_zip_traversal(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:z.writestr('../evil.jpg',b'bad')
        r=self.client.post('/api/import/preview',data={'date':'2026-11-25'},files=[('photos',('bad.zip',b.getvalue())),('metadata',('meta.csv',b'filename,external_id\nx,a'))]);self.assertEqual(r.status_code,400)

if __name__=='__main__':unittest.main()
