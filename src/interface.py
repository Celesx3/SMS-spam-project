"""Интерфэйсийн хувийн CSV ба хувилбартай сургалтын үйлчилгээ."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
from uuid import uuid4
from src.algorithms.naive_bayes import NaiveBayes
from src.algorithms import rule_based
from src.app import run_real_experiment, run_experiment
from src.data import prepare, read_csv, write_csv
from src.models.text import clean_text, fingerprint


def atomic_json(path, value):
    """Manifest-ийг бүтэн бичигдсэний дараа идэвхжүүлнэ."""
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


class InterfaceStore:
    """Бодит цуглуулга болон сургалтын жишээг тусдаа замаар ашиглана."""

    def __init__(self, root, provenance='real'):
        """Өгөгдөл, хувийн сургалтын замуудыг тогтооно."""
        self.root = Path(root)
        if provenance not in ('real', 'synthetic'):
            raise ValueError('Өгөгдлийн төрөл буруу')
        self.provenance = provenance
        self.csv = self.root/('data/private/real_sms.csv' if provenance == 'real' else 'data/training_sms_600.csv')
        self.runs = self.root/('results/private-ui' if provenance == 'real' else 'results/training-ui')
        self.lock = threading.RLock()

    def rows(self):
        """GUI өгөгдлийг уншина, байхгүй бол хоосон буцаана."""
        if not self.csv.exists():
            return []
        rows, _ = prepare(read_csv(self.csv))
        if any(r['provenance'] != self.provenance for r in rows):
            raise ValueError('Өгөгдлийн гарал сонгосон горимтой зөрлөө')
        return rows

    def state(self):
        """Мессеж, бүлгийн тоо, идэвхтэй загварын төлөвийг гаргана."""
        with self.lock:
            rows = self.rows()
            counts = Counter(r['label'] for r in rows)
            groups = {label: len({r['group_id'] for r in rows if r['label'] == label})
                      for label in ('ham', 'spam')}
            manifest = self.runs/'active.json'
            model = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else None
            digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            return {'provenance': self.provenance, 'total': len(rows), 'counts': {k: counts[k] for k in ('ham', 'spam')},
                    'groups': groups, 'can_train': all(counts[k] for k in ('ham', 'spam')),
                    'can_evaluate': all(groups[k] >= 7 for k in ('ham', 'spam')),
                    'model': model, 'needs_retrain': bool(model and model['dataset_hash'] != digest),
                    'messages': list(reversed(rows[-30:]))}

    def add(self, text, label, group_id, reviewed):
        """Маскласан, шошготой SMS нэмнэ; хуулбар, зөрчлийг хориглоно."""
        if self.provenance != 'real':
            raise ValueError('Бодит SMS цуглуулгыг сонгоод шинэ мессеж нэмнэ үү')
        if reviewed is not True:
            raise ValueError('Зөвшөөрөл болон хувийн мэдээллийн хяналтаа батална уу')
        if not isinstance(text, str) or len(text) > 4000 or not fingerprint(text):
            raise ValueError('1–4000 тэмдэгттэй, үг агуулсан SMS оруулна уу')
        if label not in ('ham', 'spam'):
            raise ValueError('spam эсвэл ham сонгоно уу')
        if not isinstance(group_id, str) or len(group_id) > 100:
            raise ValueError('Бүлгийн нэр 100 тэмдэгтээс хэтрэхгүй')
        with self.lock:
            rows = self.rows()
            for row in rows:
                if fingerprint(row['text']) == fingerprint(text):
                    raise ValueError('Ижил SMS аль хэдийн хадгалагдсан. Шошго зөрсөн эсэхийг CSV дээр хянана уу')
            record_id = 'real-'+uuid4().hex[:12]
            group_id = group_id.strip() or record_id
            if any(r['group_id'] == group_id and r['label'] != label for r in rows):
                raise ValueError('Энэ бүлэг нөгөө ангиллын мессеж агуулж байна')
            item = {'id': record_id, 'text': clean_text(text), 'label': label,
                    'group_id': group_id, 'provenance': 'real'}
            rows.append(item)
            temp = self.csv.with_suffix('.tmp')
            write_csv(temp, rows)
            os.replace(temp, self.csv)
            return item

    def train(self):
        """Бүх хадгалсан мөрөөр загвар сургаж, боломжтой үед тусдаа үнэлнэ."""
        with self.lock:
            state = self.state()
            if not state['can_train']:
                raise ValueError('Сургахын тулд ham, spam тус бүр дор хаяж нэг SMS оруулна уу')
            rows = self.rows()
            run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:6]
            folder = self.runs/run_id
            write_csv(folder/'dataset.csv', rows)
            report = None
            alpha = 1.0
            if state['can_evaluate']:
                evaluate_fn = run_real_experiment if self.provenance == 'real' else run_experiment
                report = evaluate_fn(folder/'dataset.csv', folder/'evaluation')
                alpha = report['selected_alpha']
            model = NaiveBayes(alpha).fit([r['text'] for r in rows], [r['label'] for r in rows])
            model.provenance = self.provenance
            model.save(folder/'model.json')
            manifest = {'run_id': run_id, 'trained_at': datetime.now(timezone.utc).isoformat(),
                        'n': len(rows), 'alpha': alpha, 'evaluation': report, 'provenance': self.provenance,
                        'model_fit': 'all saved messages',
                        'dataset_hash': hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}
            atomic_json(folder/'training.json', manifest)
            atomic_json(self.runs/'active.json', manifest)
            return manifest

    def predict(self, text):
        """Идэвхтэй загвар болон дүрмээр нэг SMS-ийг ангилна."""
        if not isinstance(text, str) or not fingerprint(text) or len(text) > 4000:
            raise ValueError('Шалгах SMS оруулна уу')
        with self.lock:
            manifest = self.runs/'active.json'
            if not manifest.exists():
                raise ValueError('Эхлээд сонгосон өгөгдлөөр загвар сургана уу')
            info = json.loads(manifest.read_text(encoding='utf-8'))
            model = NaiveBayes.load(self.runs/info['run_id']/'model.json')
            return {
                'label': model.predict(text),
                'model_probabilities_uncalibrated': model.probabilities(text),
                'trained_on': model.provenance,
                'model_messages': info['n'],
                'rule_based': rule_based.classify(text),
            }
