"""Multinomial Naive Bayes: Counter ба math-аар өөрсдөө хэрэгжүүлэв."""
from collections import Counter
import json
import math
from pathlib import Path
from src.models.text import tokenize


class NaiveBayes:
    """Үгийн давтамж, Laplace smoothing, лог магадлалд суурилсан ангилагч."""

    def __init__(self, alpha=1.0):
        """Эерэг smoothing параметр хадгална."""
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha эерэг, төгсгөлөг тоо байх ёстой')
        self.alpha = float(alpha)
        self.vocabulary = set()
        self.documents = Counter()
        self.counts = {}
        self.totals = {}
        self.provenance = 'unspecified'

    def fit(self, texts, labels):
        """Зөвхөн сургалтын хэсгээс үгийн сан, тооллого, prior сурна."""
        texts, labels = list(texts), list(labels)
        if not texts or len(texts) != len(labels):
            raise ValueError('Хоосон эсвэл урт нь зөрсөн сургалтын өгөгдөл')
        if set(labels) != {'ham', 'spam'}:
            raise ValueError('Сургалт ham болон spam хоёр ангилалтай байна')
        self.vocabulary = set()
        self.documents = Counter(labels)
        self.counts = {label: Counter() for label in self.documents}
        for text, label in zip(texts, labels):
            tokens = tokenize(text)
            self.vocabulary.update(tokens)
            self.counts[label].update(tokens)
        if not self.vocabulary:
            raise ValueError('Сургалтын өгөгдөлд таних үг алга')
        self.totals = {label: sum(c.values()) for label, c in self.counts.items()}
        return self

    def scores(self, text):
        """log P(c) + Σ count(w) log P(w|c) оноог тооцно."""
        if not self.vocabulary:
            raise ValueError('Эхлээд загвараа сургана уу')
        frequencies = Counter(t for t in tokenize(text) if t in self.vocabulary)
        n = sum(self.documents.values())
        result = {}
        for label in sorted(self.documents):
            score = math.log(self.documents[label] / n)
            denominator = self.totals[label] + self.alpha * len(self.vocabulary)
            for word, count in frequencies.items():
                score += count * math.log((self.counts[label][word] + self.alpha) / denominator)
            result[label] = score
        return result

    def predict(self, text):
        """Их лог оноотой ангиллыг сонгоно; тэнцвэл ham-г сонгоно."""
        scores = self.scores(text)
        return max(sorted(scores), key=scores.get)

    def probabilities(self, text):
        """Тогтвортой softmax гаргана. Энэ нь баталгаажуулсан эрсдэлийн хувь биш."""
        scores = self.scores(text)
        largest = max(scores.values())
        weights = {label: math.exp(value-largest) for label, value in scores.items()}
        total = sum(weights.values())
        return {label: value / total for label, value in weights.items()}

    def save(self, path):
        """Сурсан загварыг ил тод JSON хэлбэрээр хадгална."""
        if not self.vocabulary:
            raise ValueError('Хоосон загвар хадгалах боломжгүй')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'version': 1, 'alpha': self.alpha,
            'provenance': self.provenance,
            'vocabulary': sorted(self.vocabulary), 'documents': dict(self.documents),
            'counts': {k: dict(v) for k, v in self.counts.items()}},
            ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path):
        """Өөрсдийн JSON загварыг сэргээнэ; pickle ашиглахгүй."""
        obj = json.loads(Path(path).read_text(encoding='utf-8'))
        if obj.get('version') != 1:
            raise ValueError('Загварын хувилбар дэмжигдэхгүй')
        model = cls(obj['alpha'])
        model.provenance = obj.get('provenance', 'unspecified')
        model.vocabulary = set(obj['vocabulary'])
        model.documents = Counter(obj['documents'])
        model.counts = {k: Counter(v) for k, v in obj['counts'].items()}
        model.totals = {k: sum(v.values()) for k, v in model.counts.items()}
        return model
