"""Arabic text normalisation helpers used for robust label matching."""
from __future__ import annotations

import re

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"


def to_western_digits(text: str) -> str:
    """'٢٠٢٣/٠٩/١٠' -> '2023/09/10' (handles Arabic-Indic and Persian digits)."""
    return text.translate(_ARABIC_INDIC)


def normalise_arabic(text: str) -> str:
    """Normalise for *matching* only (not for display):
    strip diacritics/tatweel, unify alef/yaa/taa-marbuta forms, western digits, collapse spaces."""
    t = to_western_digits(text)
    t = _DIACRITICS.sub("", t).replace(_TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = t.replace("،", ",").replace("؛", ";").replace("：", ":")
    return re.sub(r"\s+", " ", t).strip()


def clean_value(text: str) -> str:
    t = text.strip(" :.-_|،")
    t = re.sub(r"\s+", " ", t)
    return t.strip()
