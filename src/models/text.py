"""Ижил цэвэрлэгээг сургалт болон таамаглалд хэрэглэнэ."""
import re
import unicodedata


def clean_text(text):
    """Түгээмэл таних мэдээллийг масклаж, Unicode ба зайг жигдэлнэ.

    Хүний нэр, хаягийг автоматаар танихгүй. Нийтлэхийн өмнө хүн хянана.
    """
    text = unicodedata.normalize('NFKC', text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' <url> ', text)
    text = re.sub(r'[\w.+-]+@[\w.-]+\.[a-z]{2,}', ' <email> ', text)
    # Утас, данс, код: урт тоо болон зай/зураасаар салгасан тоон бүлгүүд.
    text = re.sub(r'(?<!\w)\+?\d[\d ()-]{5,}\d(?!\w)', ' <number> ', text)
    text = re.sub(r'\d{4,}', ' <number> ', text)
    return ' '.join(text.split())


def tokenize(text):
    """Кирилл, латин үг болон маскны токенуудыг ялгана."""
    return re.findall(r'<(?:url|email|number)>|[a-zа-яөүё]+', clean_text(text))


def fingerprint(text):
    """Ижил үгийн дараалалтай хуулбарыг таних түлхүүр гаргана."""
    return ' '.join(tokenize(text))
