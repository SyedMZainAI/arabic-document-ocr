"""
Field definitions for the demo "registration form".

To support a new document type, add another list of FieldSpec objects:
aliases are the Arabic (or English) labels as printed on the document, and
`pattern` / `postprocess` validate and clean the value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .text_utils import to_western_digits


def _digits_only(v: str) -> str:
    return re.sub(r"\D", "", to_western_digits(v))


def _date(v: str) -> str:
    v = to_western_digits(v)
    m = re.search(r"(\d{4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})", v)
    if m:
        y, mo, d = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    m = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})", v)
    if m:
        d, mo, y = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"
    return v.strip()


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label_en: str
    aliases: tuple[str, ...]
    pattern: Optional[str] = None                 # regex the cleaned value should match
    postprocess: Optional[Callable[[str], str]] = None
    arabic_text: bool = False                     # value is Arabic words (OCR with the Arabic model first)
    choices: tuple[str, ...] = ()                 # optional vocabulary to snap fuzzy OCR output to


NATIONALITIES = (
    "سعودي", "مصري", "أردني", "إماراتي", "كويتي", "عماني", "مغربي", "قطري", "بحريني",
    "يمني", "سوري", "لبناني", "عراقي", "سوداني", "تونسي", "جزائري", "ليبي", "فلسطيني",
)

REGISTRATION_FORM: list[FieldSpec] = [
    FieldSpec("name", "Full Name", ("الاسم", "الاسم الكامل", "اسم"), arabic_text=True),
    FieldSpec("id_number", "ID Number", ("رقم الهوية", "رقم الهويه", "الهوية"),
              pattern=r"^\d{10}$", postprocess=_digits_only),
    FieldSpec("dob", "Date of Birth", ("تاريخ الميلاد", "الميلاد"),
              pattern=r"^\d{4}-\d{2}-\d{2}$", postprocess=_date),
    FieldSpec("nationality", "Nationality", ("الجنسية", "الجنسيه"), arabic_text=True,
              choices=NATIONALITIES),
    FieldSpec("phone", "Phone", ("رقم الهاتف", "الهاتف", "الجوال"),
              pattern=r"^05\d{8}$", postprocess=_digits_only),
    FieldSpec("city", "City", ("المدينة", "المدينه"), arabic_text=True),
    FieldSpec("address", "Address", ("العنوان",)),
    FieldSpec("issue_date", "Issue Date", ("تاريخ الإصدار", "تاريخ الاصدار", "الإصدار"),
              pattern=r"^\d{4}-\d{2}-\d{2}$", postprocess=_date),
]

DOCUMENT_TYPES = {"registration_form": REGISTRATION_FORM}
