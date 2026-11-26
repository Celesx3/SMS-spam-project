"""Интерфэйсийн хадгалалт, сургалт, HTTP хамгаалалтын тестүүд."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from collections import Counter
import shutil
from src.data import read_csv, split_groups
from src.generate_training_data import ARCHIVED_DEMO, generate
from src.interface import InterfaceStore
from src.webapp import make_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InterfaceTests(unittest.TestCase):
    """Хувийн өгөгдөл ба загварын амьдралын мөчлөгийг шалгана."""

    def setUp(self):
        """Тест бүр тусдаа түр өгөгдлийн хавтастай."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = InterfaceStore(self.temp.name)

    def test_save_mask_and_persist(self):
        """Хадгалах үед хувийн түгээмэл утгыг масклаад CSV-д бичнэ."""
        self.store.add('Дуудлага 99112233 ирсэн', 'ham', '', True)
        self.assertEqual(InterfaceStore(self.temp.name).state()['counts']['ham'], 1)
        self.assertNotIn('99112233', self.store.csv.read_text(encoding='utf-8-sig'))

    def test_requires_review_and_rejects_duplicates(self):
        """Хяналтгүй эсвэл ижил текстийг дахин хадгалахгүй."""
        with self.assertRaises(ValueError): self.store.add('тест мессеж', 'ham', '', False)
        self.store.add('тест мессеж', 'ham', '', True)
        with self.assertRaises(ValueError): self.store.add('ТЕСТ МЕССЕЖ!', 'spam', '', True)
        self.assertEqual(self.store.state()['total'], 1)

    def test_group_label_conflict(self):
        """Нэг бүлэг хоёр ангилалтай болохгүй."""
        self.store.add('эхний мессеж', 'ham', 'same', True)
        with self.assertRaises(ValueError): self.store.add('өөр мессеж', 'spam', 'same', True)

    def test_small_model_without_fake_metrics(self):
        """Хоёр жишээнээс сургах боловч зохиомол accuracy гаргахгүй."""
        with self.assertRaises(ValueError): self.store.train()
        self.store.add('маргааш уулзъя', 'ham', '', True)
        with self.assertRaises(ValueError): self.store.train()
        self.store.add('шагнал хожлоо мөнгө төл', 'spam', '', True)
        first = self.store.train()
        self.assertIsNone(first['evaluation'])
        self.assertEqual(self.store.predict('шагнал хожлоо')['label'], 'spam')
        self.store.add('өглөө хичээлтэй', 'ham', '', True)
        self.assertTrue(self.store.state()['needs_retrain'])
        second = self.store.train()
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertFalse(self.store.state()['needs_retrain'])
        self.assertTrue((self.store.runs/first['run_id']/'model.json').exists())

    def test_evaluation_and_all_data_model_are_distinct(self):
        """Тусдаа test үнэлгээ, бүх өгөгдлөөр сурсан загвар хоёрыг ялгана."""
        # Зөвхөн энэ түр тестийн сан дотор real горимын тооцоог шалгана.
        # Эдгээр зохиомол fixture нь хэрэглэгчийн бодит CSV-д хэзээ ч орохгүй.
        for row in read_csv(PROJECT_ROOT/ARCHIVED_DEMO):
            self.store.add(row['text'], row['label'], row['group_id'], True)
        result = self.store.train()
        self.assertEqual(result['n'], 72)
        self.assertEqual(result['evaluation']['test']['n'], 12)
        self.assertEqual(self.store.predict('тест мессеж')['model_messages'], 72)

    def test_failed_training_keeps_active_model(self):
        """Амжилтгүй сургалт өмнөх идэвхтэй загварыг солихгүй."""
        from unittest.mock import patch
        self.store.add('энгийн мессеж', 'ham', '', True)
        self.store.add('спам мессеж', 'spam', '', True)
        first = self.store.train()
        with patch('src.interface.NaiveBayes.fit', side_effect=ValueError('test failure')):
            with self.assertRaises(ValueError): self.store.train()
        self.assertEqual(self.store.state()['model']['run_id'], first['run_id'])

    def test_training_dataset_balance_and_no_group_leakage(self):
        """600 жишээ тэнцвэртэй, synthetic, бүлгүүд хэсэг хооронд давхцахгүй."""
        root = Path(self.temp.name)
        generate(root, source=PROJECT_ROOT/ARCHIVED_DEMO)
        rows = read_csv(root/'data/training_sms_600.csv')
        self.assertEqual(len(rows), 600)
        self.assertEqual(Counter(r['label'] for r in rows), {'ham': 300, 'spam': 300})
        self.assertEqual({r['provenance'] for r in rows}, {'synthetic'})
        parts = split_groups(rows)
        groups = [{r['group_id'] for r in part} for part in parts.values()]
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                self.assertFalse(groups[i] & groups[j])

    def test_synthetic_model_does_not_change_real_collection(self):
        """Сургалтын жишээ болон real өгөгдөл, загварыг холихгүй."""
        root = Path(self.temp.name)
        (root/'data').mkdir()
        shutil.copy(PROJECT_ROOT/'data/training_sms_600.csv', root/'data/training_sms_600.csv')
        self.store.add('Өглөө уулзъя', 'ham', '', True)
        original = self.store.csv.read_bytes()
        synthetic = InterfaceStore(root, 'synthetic')
        with self.assertRaises(ValueError): synthetic.add('шинэ мессеж', 'ham', '', True)
        result = synthetic.train()
        self.assertEqual(result['n'], 600)
        self.assertEqual(result['provenance'], 'synthetic')
        self.assertEqual(synthetic.predict('тест')['trained_on'], 'synthetic')
        self.assertEqual(self.store.csv.read_bytes(), original)
        self.assertIsNone(self.store.state()['model'])


class HttpTests(unittest.TestCase):
    """Браузер ашиглахтай ижил хүсэлтээр API шалгана."""

    def setUp(self):
        """Дурын сул localhost порт дээр түр сервер асаана."""
        self.temp = tempfile.TemporaryDirectory()
        self.server = make_server(self.temp.name, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.addCleanup(self.close)

    def close(self):
        """Сервер болон зөвхөн тестийн түр санг цэвэрлэнэ."""
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def test_full_flow_and_origin_guard(self):
        """Хуудас, нэмэх, сургах, таамаглах урсгал болон CSRF шалгалт."""
        with urlopen(self.url) as r:
            self.assertIn('Монгол SMS'.encode(), r.read())
        with urlopen(self.url+'/api/state') as r:
            state = json.load(r)
        def post(path, payload, origin=None):
            """Тестийн JSON хүсэлт илгээнэ."""
            req = Request(self.url+path, json.dumps(payload).encode(), headers={
                'Content-Type': 'application/json', 'Origin': origin or self.url,
                'X-CSRF-Token': state['token']})
            with urlopen(req) as r: return json.load(r)
        with self.assertRaises(HTTPError) as error:
            post('/api/train', {}, 'https://example.com')
        error.exception.close()
        self.assertEqual(error.exception.code, 403)
        for label, text in [('ham', 'маргааш уулзъя'), ('spam', 'шагнал мөнгө төл')]:
            post('/api/messages', {'text': text, 'label': label, 'reviewed': True})
        self.assertEqual(post('/api/train', {})['result']['n'], 2)
        prediction = post('/api/predict', {
            'text': 'Шагнал мөнгө авахын тулд урьдчилгаа хураамж төл.'
        })['result']
        self.assertEqual(prediction['label'], 'spam')
        probabilities = prediction['model_probabilities_uncalibrated']
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertGreater(probabilities['spam'], probabilities['ham'])
        self.assertEqual(prediction['rule_based']['label'], 'spam')
        self.assertEqual(prediction['rule_based']['rule'], 'advance_fee')
        with urlopen(self.url+'/api/state?dataset=synthetic') as r:
            synthetic = json.load(r)
        self.assertEqual(synthetic['provenance'], 'synthetic')
        self.assertEqual(synthetic['total'], 0)
        with self.assertRaises(HTTPError) as error:
            post('/api/messages', {'dataset': 'synthetic', 'text': 'шинэ', 'label': 'ham', 'reviewed': True})
        error.exception.close()
        self.assertEqual(error.exception.code, 400)
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url+'/data/private/real_sms.csv')
        error.exception.close()
        self.assertEqual(error.exception.code, 404)
