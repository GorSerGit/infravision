import io
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import app as web
from pipeline import Pipeline, Prediction, MockPipeline, validate_prediction
from store import Store
from demo_data import create_demo


class RecordingPipeline(Pipeline):
    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, image_bytes, record):
        self.calls.append((image_bytes, dict(record)))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / 'data'
        create_demo(root)
        self.original_store, self.original_pipeline = web.store, web.pipeline
        web.store = Store(root)
        self.client = TestClient(web.app)
        stream = io.BytesIO()
        Image.new('RGB', (32, 32), 'white').save(stream, 'JPEG')
        self.raw = stream.getvalue()

    def tearDown(self):
        web.store, web.pipeline = self.original_store, self.original_pipeline
        self.client.close()
        self.tmp.cleanup()

    def upload(self, mode, row='new.jpg,PIPE-001,manhole,55.75,37.62,2,Reference,0.99'):
        header = 'filename,external_id,type_code,latitude,longitude,status,damage,confidence\n'
        return self.client.post('/api/import/'+mode, data={'date':'2026-11-25'}, files=[('photos', ('new.jpg',self.raw,'image/jpeg')),('metadata',('meta.csv',(header+row+'\n').encode(),'text/csv'))])

    def counts(self):
        with web.store.connect() as c:
            return tuple(c.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ('objects','images','observations'))

    def test_abstract_and_mock(self):
        with self.assertRaises(TypeError):
            Pipeline()
        mock = MockPipeline(seed=42)
        context = {'type_code':'manhole','external_id':'PIPE-001'}
        a = mock.predict(self.raw, context)
        self.assertEqual(a, MockPipeline(seed=42).predict(self.raw, context))
        validate_prediction(a)
        outcomes = {mock.predict(self.raw, dict(context, external_id=str(i))).status for i in range(100)}
        self.assertEqual(outcomes, {0,1,2})
        self.assertEqual(mock.predict(self.raw, dict(context,status='2',damage='Crack',confidence='0.85')), Prediction(2,'Crack',{'Crack':0.85}))

    def test_preview_and_real_pipeline(self):
        pipeline = RecordingPipeline(Prediction(1,'Model result',{'Model result':0.72}))
        web.pipeline = pipeline
        before = self.counts()
        r = self.upload('preview')
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(pipeline.calls,[])
        self.assertEqual(self.counts(),before)
        r = self.upload('commit')
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(pipeline.calls),1)
        self.assertFalse(set(pipeline.calls[0][1]) & {'status','damage','confidence'})
        self.assertEqual(self.counts(),tuple(x+1 for x in before))
        snap=self.client.get('/api/snapshot?date=2026-11-25').json()
        self.assertFalse(snap['pipeline']['is_mock'])
        obj=next(x for x in snap['items'] if x['external_id']=='PIPE-001')
        self.assertEqual((obj['status'],obj['damage'],obj['confidence']),(1,'Model result',.72))

    def test_failed_inference_no_writes(self):
        before=self.counts()
        images = set((web.store.root/'images').iterdir())
        for result in (Prediction(3),Prediction(2,'Bad',{'Bad':float('nan')}),RuntimeError('Test failure')):
            web.pipeline=RecordingPipeline(result)
            with self.assertLogs('app',level='ERROR'):
                r=self.upload('commit')
            self.assertEqual(r.status_code,500,r.text)
            self.assertEqual(self.counts(),before)
            self.assertEqual(set((web.store.root/'images').iterdir()),images)

    def test_invalid_input_no_calls(self):
        web.pipeline=RecordingPipeline(Prediction(0))
        r=self.upload('commit','new.jpg,PIPE-001,manhole,300,37.62,,,')
        self.assertEqual(r.status_code,422,r.text)
        self.assertEqual(web.pipeline.calls,[])

    def test_unlabeled_mock_import(self):
        web.pipeline=MockPipeline()
        row='new.jpg,PIPE-001,manhole,55.75,37.62,,,'
        r=self.upload('preview',row)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()['warnings'],[])
        r=self.upload('commit',row)
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()['pipeline']['is_mock'])
        self.assertEqual(r.json()['saved']['observations'],1)
