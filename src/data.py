"""CSV шалгалт, цэвэрлэгээ, бүлэг хадгалсан хуваарилалт."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from src.models.text import clean_text, fingerprint

FIELDS = ['id', 'text', 'label', 'group_id', 'provenance']


def read_csv(path):
    """UTF-8 CSV уншина. provenance нь real эсвэл synthetic байна."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'text', 'label', 'provenance'} <= set(reader.fieldnames or []):
            raise ValueError('text, label, provenance баганууд шаардлагатай')
        return list(reader)


def write_csv(path, rows):
    """Тогтмол баганатай UTF-8 CSV бичнэ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: row[k] for k in FIELDS} for row in rows)


def prepare(rows):
    """Хоосон/давхардсан мөрийг хасна; зөрүүтэй шошгыг чимээгүй орхихгүй."""
    cleaned, seen, ids = [], {}, set()
    counts = Counter()
    for index, row in enumerate(rows, 1):
        label = row.get('label', '').strip().lower()
        origin = row.get('provenance', '').strip().lower()
        if label not in {'ham', 'spam'} or origin not in {'real', 'synthetic'}:
            raise ValueError(f'Мөр {index}: label/provenance буруу')
        key = fingerprint(row.get('text', ''))
        if not key:
            counts['empty_removed'] += 1
            continue
        if key in seen:
            if seen[key]['label'] != label:
                raise ValueError(f'Мөр {index}: ижил текст зөрүүтэй шошготой')
            if seen[key]['provenance'] != origin:
                raise ValueError(f'Мөр {index}: real/synthetic гарал давхцав')
            counts['duplicates_removed'] += 1
            continue
        record_id = row.get('id', '').strip() or f'sms-{index:05}'
        if record_id in ids:
            raise ValueError(f'Мөр {index}: id давхардсан')
        ids.add(record_id)
        item = {'id': record_id, 'text': clean_text(row['text']), 'label': label,
                'group_id': row.get('group_id', '').strip() or record_id,
                'provenance': origin}
        seen[key] = item
        cleaned.append(item)
    if not cleaned:
        raise ValueError('Цэвэрлэгээний дараа өгөгдөл үлдсэнгүй')
    return cleaned, {'input_rows': len(rows), 'kept_rows': len(cleaned),
                     'empty_removed': counts['empty_removed'],
                     'duplicates_removed': counts['duplicates_removed']}


def split_groups(rows, seed=42):
    """Ангилал тус бүрийн бүлгүүдийг ойролцоогоор 70/15/15 хуваана.

    Нэг group_id хоёр хэсэгт орохгүй. Хувь нь бүлгийн тоонд хамаарна.
    """
    origins = {r['provenance'] for r in rows}
    if len(origins) != 1:
        raise ValueError('Бодит ба зохиомол өгөгдлийг тусад нь туршина')
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    by_label = defaultdict(list)
    for key, members in sorted(groups.items()):
        labels = {r['label'] for r in members}
        if len(labels) != 1:
            raise ValueError(f'{key}: бүлэг зөрүүтэй шошготой')
        by_label[next(iter(labels))].append(key)
    if set(by_label) != {'ham', 'spam'} or any(len(v) < 7 for v in by_label.values()):
        raise ValueError('Ангилал бүрт дор хаяж 7 бие даасан бүлэг хэрэгтэй')
    rng = random.Random(seed)
    result = {k: [] for k in ('train', 'dev', 'test')}
    for label in sorted(by_label):
        keys = by_label[label][:]
        rng.shuffle(keys)
        n_test = max(1, round(len(keys)*0.15))
        n_dev = max(1, round(len(keys)*0.15))
        for part, selected in [('test', keys[:n_test]), ('dev', keys[n_test:n_test+n_dev]),
                                ('train', keys[n_test+n_dev:])]:
            result[part].extend(row for key in selected for row in groups[key])
    return result
