"""CLO2 — SMS-ийн шинжүүдийг ил тод IF/THEN дүрмээр шалгана."""
from __future__ import annotations

from dataclasses import dataclass
import re

from src.models.text import tokenize


@dataclass(frozen=True)
class SpamRule:
    name: str
    reason: str
    signals: tuple[re.Pattern, ...]
    exception: re.Pattern | None = None


# Нэг дүрмийн бүх нөхцөл таарвал spam. Жагсаалтын дараалал нь
# хэд хэдэн дүрэм таарсан үед хэрэглэгчид аль тайлбарыг харуулахыг шийднэ.
RULES = (
    SpamRule(
        'credential_request',
        'Нууц мэдээлэл эсвэл картын мэдээлэл өгөхийг хүссэн.',
        (
            re.compile(r'\b(?:нууц (?:код|үг|түлхүүр)|нэг удаагийн код|картын (?:дугаар|мэдээлэл)|сэргээх үг)\w*\b'),
            re.compile(r'\b(?:илгээ\w*|баталгаажуул\w*|оруул\w*|явуул\w*|хэл|хэлээрэй|хэлнэ)\b'),
        ),
        exception=re.compile(r'\b(?:бүү (?:хэл|илгээ|явуул)\w*|хэнд ч (?:хэлэхгүй|өгөхгүй)|код асуухгүй)\b'),
    ),
    SpamRule(
        'advance_fee',
        'Санал, боломж эсвэл үйлчилгээ авахын тулд урьдчилан төлбөр нэхсэн.',
        (
            re.compile(r'\b(?:шагнал|азтан|зээл|тэтгэлэг|тусламж|хүргэлт|илгээмж|бэлэг|бүртгэл|ажил|эрх нээх|shagnal)\w*\b'),
            re.compile(r'\b(?:урьдчилгаа|урьдчилж|хураамж|шимтгэл|баталгааны төлбөр|шилжүүлгийн зардал|huraamj)\w*\b'),
            re.compile(r'\b(?:төл|шилжүүл|шаардлагатай|даана|tul)\w*\b'),
        ),
    ),
    SpamRule(
        'prize_claim',
        'Шагнал, сугалаа эсвэл мөнгөн урамшуулал амлаж үйлдэл хийхийг хүссэн.',
        (
            re.compile(r'\b(?:шагнал|азтан|сугалаа|хож|их хэмжээний мөнгө|shagnal)\w*\b'),
            re.compile(r'\b(?:бүртгүүл|холбоос|дар|бөглө|мөнгө ав|шилжүүл|burtgel)\w*\b|<url>'),
        ),
    ),
    SpamRule(
        'gambling_offer',
        'Мөрийтэй тоглоомын саналд бүртгүүлэх, тоглох эсвэл мөнгө хийхийг уриалсан.',
        (
            re.compile(r'\b(?:казино|бооцоо|слот)\w*\b'),
            re.compile(r'\b(?:бонус|тогло|бүртгүүл|цэнэглэ|урамшуулал)\w*\b'),
        ),
    ),
    SpamRule(
        'guaranteed_return',
        'Хөрөнгө оруулалтын ашиг эсвэл өгөөж баталгаатай гэж амласан.',
        (
            re.compile(r'\b(?:хөрөнгө оруул|крипто|койн|мөнгөө|өндөр хүү)\w*\b'),
            re.compile(r'\b(?:баталгаатай ашиг|эрсдэлгүй|хоёр нугал|өндөр хүү амла)\w*\b'),
        ),
    ),
    SpamRule(
        'urgent_promotion',
        'Хямдрал эсвэл урамшуулал санал болгож, яаралтай захиалахыг уриалсан.',
        (
            re.compile(r'\b(?:хямдар|хямдрал|урамшуулал|бэлэгтэй)\w*\b'),
            re.compile(r'\b(?:зөвхөн өнөөдөр|сүүлийн боломж|одоо худалдан ав|шууд захиал)\w*\b'),
        ),
    ),
)


def classify(text):
    """Ангилал, дүрмийн тайлбар, хамгийн өндөр тохирлын тоог буцаана."""
    normalized = ' '.join(tokenize(text))
    best_matched = 0
    best_total = 0
    for rule in RULES:
        if rule.exception is not None and rule.exception.search(normalized):
            continue
        matched = sum(signal.search(normalized) is not None for signal in rule.signals)
        total = len(rule.signals)
        if matched == total:
            return {
                'label': 'spam', 'rule': rule.name, 'reason': rule.reason,
                'matched_conditions': matched, 'total_conditions': total,
            }
        if best_total == 0 or matched / total > best_matched / best_total:
            best_matched, best_total = matched, total
    return {
        'label': 'ham',
        'rule': 'no_rule_match',
        'reason': 'Спамын дүрэмтэй таарах шинжийн хослол илрээгүй.',
        'matched_conditions': best_matched,
        'total_conditions': best_total,
    }
