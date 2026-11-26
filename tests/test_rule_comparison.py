"""Дүрмийн шүүгч болон ижил test мөрөөр үнэлэх туршилтын тест."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.algorithms.rule_based import classify
from src.app import run_experiment
from src.data import read_csv
from src.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
SAVED_TEST = ROOT/'results/training-ui/20261117T010324Z-28be01/evaluation/test.csv'


class RuleComparisonTests(unittest.TestCase):
    def test_normalization_and_combined_signals(self):
        result = classify('ШАГНАЛ ХОЖЛОО! Урьдчилгаа хураамж төлнө үү.')
        self.assertEqual((result['label'], result['rule']), ('spam', 'advance_fee'))
        self.assertEqual((result['matched_conditions'], result['total_conditions']), (3, 3))
        self.assertTrue(result['reason'])
        self.assertEqual(classify('Сургуулийн шагнал гардуулах ёслол маргааш.')['label'], 'ham')
        self.assertEqual(classify('Хичээлийн хуваарь https://example.org/schedule')['label'], 'ham')
        partial = classify('Ажилд орохын тулд урьдчилгаа хураамж хэрэгтэй.')
        self.assertEqual(partial['label'], 'ham')
        self.assertEqual((partial['matched_conditions'], partial['total_conditions']), (2, 3))

    def test_credential_request_and_legitimate_code_warning(self):
        result = classify('Нэг удаагийн кодоо бидэнд илгээнэ үү.')
        self.assertEqual((result['label'], result['rule']), ('spam', 'credential_request'))
        self.assertEqual(classify('Нэг удаагийн код 321654. Кодоо бусдад бүү хэлээрэй.')['label'], 'ham')

    def test_both_methods_use_the_archived_100_sms(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            report = run_experiment(ROOT/'data/training_sms_600.csv', output, seed=42)
            saved = read_csv(SAVED_TEST)
            self.assertEqual(len(saved), 100)
            self.assertEqual(read_csv(output/'test.csv'), saved)
            with (output/'comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
                paired = list(csv.DictReader(stream))
            self.assertEqual(
                [(r['id'], r['actual']) for r in paired],
                [(r['id'], r['label']) for r in saved],
            )
            with SAVED_TEST.with_name('predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
                original_nb = [r['predicted'] for r in csv.DictReader(stream)]
            self.assertEqual([r['naive_bayes'] for r in paired], original_nb)
            actual = [r['actual'] for r in paired]
            for column, key in [('naive_bayes', 'test'), ('rule_based', 'rule_based_test')]:
                self.assertEqual(evaluate(actual, [r[column] for r in paired]), report[key])
