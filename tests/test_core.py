"""pytest болон unittest хоёул цуглуулах бодит зан төлөвийн тестүүд."""
import math
from pathlib import Path
import tempfile
import unittest
from src.algorithms.naive_bayes import NaiveBayes
from src.data import prepare, split_groups
from src.metrics import evaluate
from src.models.text import clean_text, tokenize


class NaiveBayesTests(unittest.TestCase):
    """Сургалт, магадлал, сериалчлалын шалгалтууд."""

    def setUp(self):
        """Гараар тооцоход хялбар жижиг загвар байгуулна."""
        self.model = NaiveBayes().fit(['а а б', 'б в'], ['spam', 'ham'])

    def test_hand_calculated_log_likelihood(self):
        """Smoothing бүхий тооцоо гараар бодсон утгатай таарна."""
        scores = self.model.scores('а')
        self.assertAlmostEqual(scores['spam'], math.log(0.5)+math.log(3/6))
        self.assertAlmostEqual(scores['ham'], math.log(0.5)+math.log(1/5))

    def test_repeated_word_changes_likelihood(self):
        """Multinomial загвар үгийн давталтыг тооцно."""
        self.assertAlmostEqual(self.model.scores('а а')['spam'], math.log(0.5)+2*math.log(3/6))

    def test_unseen_words_use_only_prior(self):
        """Танихгүй үг ангиллын тооллогыг өөрчлөхгүй."""
        self.assertEqual(self.model.scores('шинэ үг'), self.model.scores(''))
        self.assertEqual(self.model.predict(''), 'ham')

    def test_roundtrip(self):
        """JSON хадгалалт таамаглалыг өөрчлөхгүй."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.json'
            self.model.save(path)
            loaded = NaiveBayes.load(path)
            self.assertEqual(loaded.scores('а б'), self.model.scores('а б'))

    def test_long_sms_has_finite_probabilities(self):
        """Урт текстийн лог тооцоо underflow үүсгэхгүй."""
        probabilities = self.model.probabilities('а '*10000)
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        self.assertTrue(all(math.isfinite(p) for p in probabilities.values()))

    def test_invalid_training(self):
        """Хоосон, нэг ангилалтай сургалтыг хориглоно."""
        for texts, labels in [([], []), (['а'], ['spam']), (['а'], ['spam', 'ham'])]:
            with self.assertRaises(ValueError): NaiveBayes().fit(texts, labels)
        with self.assertRaises(ValueError): NaiveBayes(0)

    def test_refit_resets_old_vocabulary(self):
        """Дахин сургахад өмнөх үгийн сан үлдэхгүй."""
        self.model.fit(['шагнал', 'уулзъя'], ['spam', 'ham'])
        self.assertNotIn('а', self.model.vocabulary)


class DataTests(unittest.TestCase):
    """Нууцлал, шошго, хуваарилалтын шалгалтууд."""

    def test_mongolian_latin_unicode(self):
        """Ө, Ү, Ё болон латин бичлэг алдагдахгүй."""
        self.assertEqual(tokenize('ӨГЛӨӨ ҮҮ Ёстой Sain uu!'), ['өглөө', 'үү', 'ёстой', 'sain', 'uu'])

    def test_mask_common_identifiers(self):
        """Түгээмэл утас, имэйл, URL, код масклагдана."""
        cleaned = clean_text('92345678 user@example.com https://example.com/x OTP 123456')
        for secret in ('92345678', 'user@example.com', 'example.com', '123456'):
            self.assertNotIn(secret, cleaned)
        self.assertEqual(cleaned, '<number> <email> <url> otp <number>')
        self.assertEqual(clean_text(cleaned), cleaned)

    def test_duplicates_after_cleaning(self):
        """URL нь өөр ч ижил хэв загвартай SMS давхар орохгүй."""
        rows = [{'text': 'Шагнал https://example.com/'+x, 'label': 'spam', 'provenance': 'synthetic'} for x in ('a', 'b')]
        cleaned, report = prepare(rows)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report['duplicates_removed'], 1)

    def test_conflicting_labels_fail(self):
        """Зөрүүтэй шошгыг хянах шаардлагатайг илрүүлнэ."""
        rows = [{'text': 'адил текст', 'label': label, 'provenance': 'synthetic'} for label in ('ham', 'spam')]
        with self.assertRaises(ValueError): prepare(rows)

    def test_reproducible_group_split(self):
        """Хуваарилалт дахин давтагдаж, бүлэг хоорондоо огтлолцохгүй."""
        rows = [{'id': f'{label}-{g}-{i}', 'group_id': f'{label}-{g}', 'label': label,
                 'text': 'үг', 'provenance': 'synthetic'}
                for label in ('ham', 'spam') for g in range(10) for i in range(2)]
        parts = split_groups(rows)
        self.assertEqual(parts, split_groups(rows))
        ids = [{r['group_id'] for r in part} for part in parts.values()]
        for i in range(3):
            for j in range(i+1, 3): self.assertFalse(ids[i] & ids[j])
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        self.assertTrue(all({r['label'] for r in p} == {'ham', 'spam'} for p in parts.values()))

    def test_real_and_synthetic_never_mix(self):
        """Зохиомол ба бодит гаралтай мөрийг нэг туршилтад холихгүй."""
        with self.assertRaises(ValueError):
            split_groups([{'provenance': 'real'}, {'provenance': 'synthetic'}])


class MetricsTests(unittest.TestCase):
    """Confusion matrix-ийн чиглэл ба тэг хуваарийн шалгалт."""

    def test_confusion_matrix(self):
        """FP, FN-ийг андуурахгүй, F1 зөв гарна."""
        report = evaluate(['ham', 'ham', 'spam', 'spam'], ['ham', 'spam', 'ham', 'spam'])
        self.assertEqual(report['confusion_matrix'], {'tn': 1, 'fp': 1, 'fn': 1, 'tp': 1})
        self.assertEqual(report['f1'], 0.5)

    def test_no_spam_predictions(self):
        """Эерэг таамаглалгүй үед precision, F1-ийг 0 гэж тайлагнана."""
        report = evaluate(['spam', 'ham'], ['ham', 'ham'])
        self.assertEqual(report['precision'], 0)
        self.assertEqual(report['f1'], 0)


if __name__ == '__main__':
    unittest.main()
