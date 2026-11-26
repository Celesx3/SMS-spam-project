"""72 зохиомол эх жишээнээс 600 сургалтын хувилбар үүсгэнэ."""
from collections import defaultdict, Counter
from pathlib import Path
from src.data import read_csv, write_csv, prepare

ARCHIVED_DEMO = Path('results/demo/cleaned.csv')


def generate(root, source=None):
    """Бүлэг бүрийн 25 хувилбарыг synthetic гаралтай хадгална."""
    root = Path(root)
    if source is None:
        demo = root/'data/demo_sms.csv'
        source = demo if demo.is_file() else root/ARCHIVED_DEMO
    groups = defaultdict(list)
    for row in read_csv(source):
        if row['provenance'] != 'synthetic':
            raise ValueError('Эх жишээ зөвхөн synthetic байх ёстой')
        groups[(row['label'], row['group_id'])].append(row['text'])
    if len(groups) != 24:
        raise ValueError('24 бүлэгтэй эх жишээ шаардлагатай')
    prefixes = ['', 'Сайн байна уу.', 'Мэдээлэл:', 'Сануулахад,', 'Сайн уу.']
    suffixes = ['', 'Дэлгэрэнгүйг шалгана уу.', 'Хариу бичээрэй.',
                'Энэ тухай мэдэгдэж байна.', 'Завтай үедээ уншаарай.']
    rows = []
    for (label, group), examples in sorted(groups.items()):
        for i in range(25):
            text = ' '.join(x for x in [prefixes[i % 5], examples[i % len(examples)], suffixes[i // 5]] if x)
            rows.append({'id': f'training-{group}-{i+1:02}', 'text': text, 'label': label,
                         'group_id': group, 'provenance': 'synthetic'})
    cleaned, report = prepare(rows)
    if len(cleaned) != 600 or Counter(r['label'] for r in cleaned) != {'ham': 300, 'spam': 300}:
        raise ValueError('600 давхардалгүй, тэнцвэртэй мөр үүссэнгүй')
    write_csv(root/'data/training_sms_600.csv', cleaned)
    return report


if __name__ == '__main__':
    print(generate(Path(__file__).resolve().parents[1]))
