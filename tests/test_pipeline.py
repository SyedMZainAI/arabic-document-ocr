import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr.exporter import results_to_dataframe, to_excel_bytes
from ocr.fields import REGISTRATION_FORM
from ocr.extractor import _finalise, _match_label
from ocr.preprocess import estimate_skew, preprocess
from ocr.text_utils import normalise_arabic, to_western_digits

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SPEC = {s.key: s for s in REGISTRATION_FORM}
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


# ------------------------------------------------------------------ text utils
def test_arabic_indic_digits():
    assert to_western_digits("٢٠٢٣/٠٩/١٠") == "2023/09/10"


def test_normalise_unifies_letter_forms():
    assert normalise_arabic("تاريخ الإصدار") == normalise_arabic("تاريخ الاصدار")
    assert normalise_arabic("الجنسية") == normalise_arabic("الجنسيه")


# ------------------------------------------------------------------ field logic
@pytest.mark.parametrize("ocr_text,key", [
    ("الاسم:", "name"),
    ("رقم الهويه:", "id_number"),
    ("تاريخ الميلاد :", "dob"),
    ("الجنسبة:", "nationality"),      # one-letter OCR slip still matches
    ("تاريخ الاصدار:", "issue_date"),
])
def test_label_matching(ocr_text, key):
    spec, score, _ = _match_label(ocr_text, REGISTRATION_FORM)
    assert spec is not None and spec.key == key


def test_unrelated_text_is_not_a_label():
    assert _match_label("SAMPLE DOCUMENT", REGISTRATION_FORM)[0] is None


def test_date_normalised_and_validated():
    f = _finalise(SPEC["dob"], "٢٠٠١/٣/٧", 90)
    assert f.value == "2001-03-07" and f.valid


def test_bad_phone_flagged():
    assert not _finalise(SPEC["phone"], "05123", 80).valid


def test_nationality_snaps_to_vocabulary():
    assert _finalise(SPEC["nationality"], "عمانى", 80).value == "عماني"


# ------------------------------------------------------------------ preprocessing
def test_deskew_detects_rotation():
    img = np.full((800, 1200), 255, np.uint8)
    for y in range(100, 700, 60):
        cv2.putText(img, "LOREM IPSUM DOLOR SIT AMET", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    M = cv2.getRotationMatrix2D((600, 400), 3, 1.0)
    rotated = cv2.warpAffine(img, M, (1200, 800), borderValue=255)
    assert abs(abs(estimate_skew(rotated)) - 3) < 1.0


def test_preprocess_returns_binary():
    img = cv2.imread(str(SAMPLES / "sample_01.jpg"))
    res = preprocess(img)
    assert set(np.unique(res.image)) <= {0, 255}
    assert {"grayscale", "denoised", "deskewed", "binary"} <= set(res.steps)


# ------------------------------------------------------------------ export
def test_excel_export_roundtrip(tmp_path):
    import pandas as pd
    recs = [{"file": "a.jpg", "fields": [{"key": "name", "value": "سارة", "confidence": 90, "valid": True}]}]
    df = results_to_dataframe(recs)
    out = tmp_path / "x.xlsx"
    out.write_bytes(to_excel_bytes(df))
    back = pd.read_excel(out)
    assert back.loc[0, "Full Name"] == "سارة"
    assert back.loc[0, "Needs Review"] == "No"


# ------------------------------------------------------------------ end to end
@needs_tesseract
def test_end_to_end_on_samples():
    from ocr.extractor import process_document

    truth = json.loads((SAMPLES / "ground_truth.json").read_text(encoding="utf-8"))
    correct = total = 0
    for row in truth[:3]:
        res = process_document(cv2.imread(str(SAMPLES / row["file"])), keep_steps=False)
        for f in res["fields"]:
            expected = row[f["key"]].replace("/", "-") if f["key"] in ("dob", "issue_date") else row[f["key"]]
            correct += f["value"] == expected
            total += 1
    assert correct / total >= 0.85
