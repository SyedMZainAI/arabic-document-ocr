"""
Generate synthetic, fully fictional Arabic "registration form" scans for the demo.

No real people, organisations or official document layouts are used.
Each image gets light noise, rotation and blur so it looks like a phone scan,
which gives the OpenCV preprocessing step something to do.

Usage:
    python samples/generate_samples.py            # writes 5 samples into samples/
    python samples/generate_samples.py --count 10 --out my_dir
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/amiri/amiri-regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]
BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
] + FONT_CANDIDATES

FIRST = ["أحمد", "محمد", "خالد", "عمر", "يوسف", "سارة", "فاطمة", "مريم", "ليلى", "نور"]
LAST = ["العتيبي", "الحربي", "القحطاني", "الشمري", "الزهراني", "المالكي", "الدوسري", "السبيعي"]
NATIONALITIES = ["سعودي", "مصري", "أردني", "إماراتي", "كويتي", "عماني", "مغربي"]
CITIES = ["الرياض", "جدة", "الدمام", "مكة", "المدينة", "أبها", "تبوك"]
STREETS = ["شارع الملك فهد", "شارع العليا", "شارع التحلية", "طريق الأمير سلطان", "شارع الستين"]

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).exists():
            kw = {"layout_engine": ImageFont.Layout.RAQM} if features.check("raqm") else {}
            return ImageFont.truetype(path, size, **kw)
    raise SystemExit("No Arabic-capable TTF font found. Install DejaVu or Noto Naskh Arabic.")


def fake_record(rng: random.Random) -> dict:
    y = rng.randint(1965, 2004)
    issue_y = rng.randint(2018, 2025)
    return {
        "doc_no": f"DEMO-{rng.randint(100000, 999999)}",
        "name": f"{rng.choice(FIRST)} {rng.choice(FIRST)} {rng.choice(LAST)}",
        "id_number": str(rng.randint(1_000_000_000, 2_999_999_999)),
        "dob": f"{y}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}",
        "nationality": rng.choice(NATIONALITIES),
        "phone": f"05{rng.randint(10_000_000, 99_999_999)}",
        "city": rng.choice(CITIES),
        "address": f"{rng.choice(STREETS)} {rng.randint(1, 250)}",
        "issue_date": f"{issue_y}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}",
    }


def render(record: dict, rng: random.Random, arabic_digits: bool = False) -> Image.Image:
    W, H = 1240, 1754  # A4 @ 150 dpi
    img = Image.new("RGB", (W, H), (250, 249, 244))
    d = ImageDraw.Draw(img)
    f_title = _font(BOLD_CANDIDATES, 52)
    f_label = _font(BOLD_CANDIDATES, 36)
    f_val = _font(FONT_CANDIDATES, 36)
    f_small = _font(FONT_CANDIDATES, 24)
    rtl = {"direction": "rtl", "language": "ar"} if features.check("raqm") else {}

    # Header (fictional organisation)
    d.rectangle([60, 60, W - 60, 200], outline=(30, 60, 90), width=4)
    d.text((W - 100, 95), "نموذج تسجيل بيانات", font=f_title, fill=(20, 40, 70), anchor="ra", **rtl)
    d.text((100, 110), "Demo Registration Form", font=f_small, fill=(90, 90, 90))
    d.text((100, 145), f"No. {record['doc_no']}", font=f_small, fill=(90, 90, 90))

    fields = [
        ("الاسم", record["name"]),
        ("رقم الهوية", record["id_number"]),
        ("تاريخ الميلاد", record["dob"]),
        ("الجنسية", record["nationality"]),
        ("رقم الهاتف", record["phone"]),
        ("المدينة", record["city"]),
        ("العنوان", record["address"]),
        ("تاريخ الإصدار", record["issue_date"]),
    ]
    y = 290
    for label, value in fields:
        if arabic_digits:
            value = value.translate(ARABIC_DIGITS)
        d.text((W - 100, y), f"{label}:", font=f_label, fill=(10, 10, 10), anchor="ra", **rtl)
        d.text((W - 420, y), value, font=f_val, fill=(25, 25, 25), anchor="ra", **rtl)
        d.line([100, y + 58, W - 420, y + 58], fill=(180, 180, 180), width=2)
        y += 120

    d.text((W - 100, H - 220), "التوقيع: ______________", font=f_label, fill=(40, 40, 40), anchor="ra", **rtl)
    d.text((100, H - 120), "SAMPLE DOCUMENT - FICTIONAL DATA FOR DEMO ONLY", font=f_small, fill=(160, 40, 40))

    # Make it look scanned: rotate, noise, blur, uneven lighting
    img = img.rotate(rng.uniform(-3.5, 3.5), expand=True, fillcolor=(235, 235, 230), resample=Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    gradient = np.linspace(rng.uniform(0.82, 0.95), 1.0, w)[None, :, None]
    arr = arr * gradient + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arabic-digits", action="store_true",
                    help="render numbers as Eastern Arabic numerals (needs tessdata_best ara for good OCR)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = []
    for i in range(1, args.count + 1):
        rec = fake_record(rng)
        # Every third sample uses Arabic-Indic digits (٠١٢٣) to exercise normalisation
        img = render(rec, rng, arabic_digits=args.arabic_digits)
        name = f"sample_{i:02d}.jpg"
        img.save(out / name, quality=88)
        truth.append({"file": name, **rec})
        print("wrote", out / name)
    (out / "ground_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
