"""CLI демо: python -m src.app --help."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from src.algorithms.naive_bayes import NaiveBayes
from src.algorithms import rule_based
from src.data import prepare, read_csv, write_csv, split_groups
from src.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, obj):
    """UTF-8 тайлан хадгална."""
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def chart(path, scores, title):
    """Гадны сан шаардахгүй, туршилтын хэмжилтийн SVG график гаргана."""
    from html import escape
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="410" viewBox="0 0 900 410">',
             '<rect width="900" height="410" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#142c3c">',
             f'<text x="45" y="40" font-size="23">{escape(title)}</text>',
             '<text x="45" y="72" font-size="15">SYNTHETIC DEMO ONLY — not real SMS performance</text>']
    for i, (label, score) in enumerate(scores):
        y = 110+i*55
        parts.extend([f'<text x="45" y="{y+22}" font-size="17">{escape(label)}</text>',
            f'<rect x="270" y="{y}" width="500" height="30" fill="#eef2f2"/>',
            f'<rect x="270" y="{y}" width="{score*500:.2f}" height="30" fill="#007b73"/>',
            f'<text x="790" y="{y+22}" font-size="17">{score:.3f}</text>'])
    parts.append('</g></svg>')
    Path(path).write_text(''.join(parts), encoding='utf-8')


def run_experiment(input_path, output_dir, seed=42):
    """Dev дээр alpha сонгоод test дээр нэг удаа сонгосон загварыг үнэлнэ."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, cleaning = prepare(read_csv(input_path))
    splits = split_groups(rows, seed)
    origin = rows[0]['provenance']
    if origin == 'real':
        raise ValueError('Бодит SMS-д эхлээд нэр, хаяг, зөвшөөрлийг хүн хянаж, '
                         'prepare командаар цэвэрлэсэн CSV-г ашиглан run_real_experiment() дуудах зааврыг README-ээс үзнэ үү')
    return _experiment(rows, splits, cleaning, output, seed, origin)


def run_real_experiment(input_path, output_dir, seed=42):
    """Хүн хянасан, зөвшөөрөлтэй бодит CSV-д ижил туршилтыг ажиллуулна."""
    rows, cleaning = prepare(read_csv(input_path))
    if {r['provenance'] for r in rows} != {'real'}:
        raise ValueError('Энэ горим зөвхөн real өгөгдөл авна')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    return _experiment(rows, split_groups(rows, seed), cleaning, output, seed, 'real')


def _experiment(rows, splits, cleaning, output, seed, origin):
    """Хуваарилалт, тохируулга, үнэлгээг нэг протоколоор хэрэгжүүлнэ."""
    for name, part in splits.items():
        write_csv(output / f'{name}.csv', part)
    write_csv(output / 'cleaned.csv', rows)
    train, dev, test = (splits[x] for x in ('train', 'dev', 'test'))
    candidates = []
    for alpha in (0.5, 1.0, 2.0):
        model = NaiveBayes(alpha).fit([r['text'] for r in train], [r['label'] for r in train])
        model.provenance = origin
        metrics = evaluate([r['label'] for r in dev], [model.predict(r['text']) for r in dev])
        candidates.append((metrics['f1'], metrics['precision'], alpha, model, metrics))
    # Сонголт зөвхөн dev хэмжүүрээр, alpha бага утгаар тэнцлийг шийднэ.
    best = max(candidates, key=lambda x: (x[0], x[1], -x[2]))
    model = best[3]
    actual = [r['label'] for r in test]
    predicted = [model.predict(r['text']) for r in test]
    rule_predictions = [rule_based.classify(r['text']) for r in test]
    test_metrics = evaluate(actual, predicted)
    rule_metrics = evaluate(actual, [result['label'] for result in rule_predictions])
    majority = sorted(Counter(r['label'] for r in train).items(), key=lambda x: (-x[1], x[0]))[0][0]
    baseline = evaluate(actual, [majority]*len(test))
    report = {'provenance': origin, 'seed': seed, 'cleaning': cleaning,
        'warning': 'Зохиомол жишээн дээрх туршилт. Бодит SMS-ийн гүйцэтгэл биш.' if origin == 'synthetic' else 'Зөвхөн энэ бодит өгөгдлийн хуваарилалтад хамаарна.',
        'split_counts': {k: dict(Counter(r['label'] for r in v)) for k, v in splits.items()},
        'split_unit': 'group_id, label stratified; approximate 70/15/15',
        'dev_candidates': [{'alpha': x[2], **x[4]} for x in candidates],
        'selected_alpha': best[2], 'test': test_metrics, 'rule_based_test': rule_metrics,
        'majority_baseline': baseline}
    write_json(output / 'metrics.json', report)
    model.save(output / 'model.json')
    with (output / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'actual', 'predicted', 'correct'])
        writer.writeheader()
        writer.writerows({'id': row['id'], 'actual': row['label'], 'predicted': pred,
                          'correct': row['label'] == pred} for row, pred in zip(test, predicted))
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'actual', 'naive_bayes', 'rule_based', 'matched_rule'])
        writer.writerows(
            (row['id'], row['label'], nb, rule['label'], rule['rule'])
            for row, nb, rule in zip(test, predicted, rule_predictions)
        )
    label = 'SYNTHETIC DEMO' if origin == 'synthetic' else 'REAL DATASET'
    chart(output / 'dev_f1.svg', [(f'alpha = {x[2]}', x[4]['f1']) for x in candidates], f'{label}: development F1')
    chart(output / 'test_metrics.svg', [(k, test_metrics[k]) for k in ('accuracy', 'precision', 'recall', 'f1')], f'{label}: selected model test metrics')
    if origin == 'real':
        # Графикийн гарал нь тайлангийн бодит гаралтай тохирно.
        for file in ('dev_f1.svg', 'test_metrics.svg'):
            p = output/file
            p.write_text(p.read_text(encoding='utf-8').replace('SYNTHETIC DEMO ONLY — not real SMS performance',
                'One dataset split only — review sample size and class counts'), encoding='utf-8')
    return report


def main():
    """Командын мөрийн аргументуудыг шалгаж, сонгосон ажлыг ажиллуулна."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Монгол SMS Naive Bayes прототип')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_p = sub.add_parser('prepare', help='CSV цэвэрлэх, давхардал шалгах')
    prepare_p.add_argument('--input', type=Path, required=True)
    prepare_p.add_argument('--output', type=Path, required=True)
    experiment = sub.add_parser('experiment', help='Тохируулга ба шалгах туршилт')
    experiment.add_argument('--input', type=Path, default=ROOT/'data/training_sms_600.csv')
    experiment.add_argument('--output', type=Path, default=ROOT/'results/reproduction')
    experiment.add_argument('--seed', type=int, default=42)
    experiment.add_argument('--reviewed-real', action='store_true', help='Хүн хянасан real CSV, тусдаа үр дүнгийн хавтас ашиглана')
    predict = sub.add_parser('predict', help='SMS ангилах')
    predict.add_argument('--method', choices=('naive-bayes', 'rule-based'), default='naive-bayes')
    predict.add_argument('--model', type=Path, default=ROOT/'results/demo/model.json')
    predict.add_argument('--text', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            rows, report = prepare(read_csv(args.input))
            write_csv(args.output, rows)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.command == 'experiment':
            if args.reviewed_real and args.output.resolve() in {
                (ROOT/'results/demo').resolve(), (ROOT/'results/reproduction').resolve()
            }:
                raise ValueError('Бодит туршилтад --output results/private-real гэх мэт тусдаа хавтас заана')
            fn = run_real_experiment if args.reviewed_real else run_experiment
            report = fn(args.input, args.output, args.seed)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.method == 'rule-based':
            print(json.dumps(rule_based.classify(args.text), ensure_ascii=False, indent=2))
        else:
            model = NaiveBayes.load(args.model)
            print(json.dumps({'label': model.predict(args.text), 'scores': model.scores(args.text),
                'model_probabilities_uncalibrated': model.probabilities(args.text),
                'trained_on': model.provenance}, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Алдаа: {exc}\n')


if __name__ == '__main__':
    main()
