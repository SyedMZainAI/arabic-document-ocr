"""
Key-field extraction from a preprocessed Arabic document image.

Strategy (works well for "label : value" forms):
    1. split the page into text lines with a horizontal projection profile
    2. split each line into horizontal segments (label block / value block) by gaps
    3. OCR each segment separately with PyTesseract (psm 7 = single text line)
    4. fuzzy-match the right-most segment against known Arabic labels
    5. clean + validate the value, attach Tesseract's word confidence
"""
from __future__ import annotations

import difflib
import re
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import pytesseract

from .fields import DOCUMENT_TYPES, FieldSpec
from .preprocess import preprocess
from .text_utils import clean_value, normalise_arabic, to_western_digits

LABEL_MATCH_THRESHOLD = 0.72


@dataclass
class ExtractedField:
    key: str
    label: str
    value: str
    confidence: float      # 0-100 (Tesseract mean word confidence)
    valid: bool            # passed the field's regex validation
    raw: str               # raw OCR text of the value segment


@dataclass
class OcrLine:
    y0: int
    y1: int
    segments: list[tuple[int, int]]       # (x0, x1), right-to-left order


# --------------------------------------------------------------------------- layout

def _runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def find_lines(binary: np.ndarray) -> list[OcrLine]:
    ink = (binary < 128).astype(np.uint8)
    h, w = ink.shape
    rows = ink.sum(axis=1) > w * 0.002
    lines = []
    bands = _runs(rows, min_len=max(10, h // 200))
    for i, (y0, y1) in enumerate(bands):
        # Thin descenders/dots fall under the projection threshold -> pad the band,
        # but never into the neighbouring line.
        pad = max(6, (y1 - y0) // 4)
        y0 = max(y0 - pad, bands[i - 1][1] if i else 0)
        y1 = min(y1 + pad, bands[i + 1][0] if i + 1 < len(bands) else h)
        band = ink[y0:y1]
        gap = max(40, w // 25)  # gaps wider than this separate label from value
        joined = cv2.dilate(band, np.ones((1, gap), np.uint8)).sum(axis=0) > 0
        segs = [(max(0, a), min(w, b)) for a, b in _runs(joined)]
        segs = [s for s in segs if band[:, s[0]:s[1]].sum() > 50]
        if segs:
            lines.append(OcrLine(y0, y1, list(reversed(segs))))  # RTL: right-most first
    return lines


def _ocr_once(img: np.ndarray, lang: str, psm: int) -> tuple[str, float]:
    padded = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    data = pytesseract.image_to_data(
        padded, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )
    words, confs = [], []
    for txt, conf in zip(data["text"], data["conf"]):
        txt = txt.strip()
        if txt:
            words.append(txt)
            confs.append(float(conf))
    text = " ".join(words).replace("‎", "").replace("‏", "")
    return text.strip(), (round(sum(confs) / len(confs), 1) if confs else 0.0)


# Tesseract's single-line mode occasionally returns nothing for a perfectly
# readable crop, so fall back through other segmentation modes / a 1.5x upscale.
_ATTEMPTS = ((7, 1.0), (6, 1.0), (7, 1.5), (13, 1.0))


def _ocr(img: np.ndarray, lang: str, accept=lambda text: bool(text)) -> tuple[str, float]:
    best = ("", 0.0)
    for psm, scale in _ATTEMPTS:
        src = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        text, conf = _ocr_once(src, lang, psm)
        if accept(text):
            return text, conf
        if len(text) > len(best[0]):
            best = (text, conf)
    return best


# --------------------------------------------------------------------------- matching

def _match_label(text: str, specs: list[FieldSpec]) -> tuple[FieldSpec | None, float, str]:
    """Return (spec, score, remainder) — remainder is any text after the label on the same segment."""
    norm = normalise_arabic(text)
    head, _, tail = norm.partition(":")
    head = head.strip()
    best, best_score = None, 0.0
    for spec in specs:
        for alias in spec.aliases:
            a = normalise_arabic(alias)
            score = 1.0 if head == a else difflib.SequenceMatcher(None, head, a).ratio()
            # Longer aliases win ties ("تاريخ الميلاد" over "الميلاد")
            if score > best_score or (score == best_score and best and len(a) > len(best.aliases[0])):
                best, best_score = spec, score
    if best_score < LABEL_MATCH_THRESHOLD:
        return None, best_score, ""
    remainder = text.split(":", 1)[1] if ":" in text else ""
    return best, best_score, remainder


_ARABIC_CHAR = re.compile(r"[ء-ي]")
_ARABIC_WORDS = re.compile(r"[ء-ي٠-٩\s]+")


def _arabic_ratio(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    return sum(bool(_ARABIC_CHAR.match(c)) for c in letters) / len(letters) if letters else 0.0


def _clean_arabic_text(text: str) -> str:
    # keep Arabic words of 2+ letters; drop digits, stray punctuation and single-glyph noise
    words = [w for w in text.split() if len(_ARABIC_CHAR.findall(w)) >= 2]
    return " ".join(words)


def _snap(value: str, choices: tuple[str, ...]) -> str:
    if not value or not choices:
        return value
    norm = normalise_arabic(value)
    scored = [(difflib.SequenceMatcher(None, norm, normalise_arabic(c)).ratio(), c) for c in choices]
    score, best = max(scored)
    return best if score >= 0.75 else value


def _finalise(spec: FieldSpec, raw: str, conf: float) -> ExtractedField:
    value = clean_value(raw)
    if spec.arabic_text:
        value = _snap(_clean_arabic_text(value), spec.choices)
    if spec.postprocess:
        value = spec.postprocess(value)
    valid = bool(value) and (re.fullmatch(spec.pattern, value) is not None if spec.pattern else True)
    if spec.arabic_text:
        valid = valid and _arabic_ratio(value) > 0.9
    if spec.choices:
        valid = valid and value in spec.choices
    return ExtractedField(spec.key, spec.label_en, value, conf, valid, raw)


# --------------------------------------------------------------------------- public API

def extract_fields(binary: np.ndarray, doc_type: str = "registration_form",
                   lang_label: str = "ara", lang_value: str = "ara+eng") -> dict:
    specs = DOCUMENT_TYPES[doc_type]
    found: dict[str, ExtractedField] = {}
    full_text: list[str] = []

    is_label = lambda t: _match_label(t, specs)[0] is not None  # noqa: E731

    for line in find_lines(binary):
        band = binary[line.y0:line.y1]
        label_seg = band[:, line.segments[0][0]:line.segments[0][1]]
        label_text, conf = _ocr(label_seg, lang_label, accept=is_label)
        spec, _, remainder = _match_label(label_text, specs)

        if len(line.segments) == 1 and (spec is None or not remainder.strip()):
            # Label and value may sit in one segment (or the value holds Latin digits)
            # -> OCR the whole line once more with the mixed Arabic+English model
            text2, conf2 = _ocr(label_seg, lang_value, accept=is_label)
            spec2, _, rem2 = _match_label(text2, specs)
            if spec2 is not None:
                spec, remainder, label_text, conf = spec2, rem2, text2, conf2

        value_seg = None
        if len(line.segments) > 1:
            value_seg = band[:, line.segments[-1][0]:line.segments[1][1]]

        line_text = label_text
        if spec and spec.key not in found:
            if value_seg is not None:
                accept = lambda t, s=spec: _finalise(s, t, 0).valid  # noqa: E731
                # Arabic words -> Arabic model first; numbers/dates -> mixed model (Latin digits)
                first, second = (lang_label, lang_value) if spec.arabic_text else (lang_value, lang_label)
                raw, conf = _ocr(value_seg, first, accept=accept)
                if not _finalise(spec, raw, conf).valid:  # second chance with the other model
                    raw2, conf2 = _ocr(value_seg, second, accept=accept)
                    if _finalise(spec, raw2, conf2).valid:
                        raw, conf = raw2, conf2
            else:
                raw = remainder
            found[spec.key] = _finalise(spec, raw, conf)
            line_text = f"{label_text} {raw}"
        elif spec is None:
            # Not a form field (header, footer, notes) -> read the whole line with the mixed model
            line_text, _ = _ocr_once(band[:, line.segments[-1][0]:line.segments[0][1]], lang_value, 6)
        full_text.append(line_text.strip())

    fields = []
    for spec in specs:
        f = found.get(spec.key) or ExtractedField(spec.key, spec.label_en, "", 0.0, False, "")
        fields.append(asdict(f))
    return {"fields": fields, "text": "\n".join(t for t in full_text if t)}


def process_document(img: np.ndarray, doc_type: str = "registration_form", keep_steps: bool = True) -> dict:
    t0 = time.perf_counter()
    pre = preprocess(img, keep_steps=keep_steps)
    result = extract_fields(pre.image, doc_type)
    found = [f for f in result["fields"] if f["value"]]
    result.update(
        skew_angle=pre.skew_angle,
        steps=pre.steps,
        fields_found=len(found),
        fields_total=len(result["fields"]),
        mean_confidence=round(sum(f["confidence"] for f in found) / len(found), 1) if found else 0.0,
        seconds=round(time.perf_counter() - t0, 2),
    )
    return result


def tesseract_info() -> dict:
    try:
        return {"version": str(pytesseract.get_tesseract_version()),
                "languages": pytesseract.get_languages(config="")}
    except Exception as exc:  # pragma: no cover - environment specific
        return {"version": None, "languages": [], "error": str(exc)}


__all__ = ["process_document", "extract_fields", "find_lines", "tesseract_info", "to_western_digits"]
