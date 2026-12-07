"""
Command-line batch mode: OCR every image in a folder and write one spreadsheet.

    python batch_extract.py samples/ -o output/extracted.xlsx
    python batch_extract.py scans/ -o output/extracted.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ocr.exporter import results_to_dataframe, to_csv_bytes, to_excel_bytes
from ocr.extractor import process_document

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("output/extracted.xlsx"))
    args = ap.parse_args()

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {args.folder}")

    records = []
    for i, path in enumerate(files, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{i}/{len(files)}] skip {path.name} (unreadable)")
            continue
        res = process_document(img, keep_steps=False)
        records.append({"file": path.name, "fields": res["fields"]})
        flag = "" if all(f["valid"] for f in res["fields"]) else "  <- needs review"
        print(f"[{i}/{len(files)}] {path.name}: {res['fields_found']}/{res['fields_total']} fields, "
              f"conf {res['mean_confidence']}%, {res['seconds']}s{flag}")

    df = results_to_dataframe(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = to_csv_bytes(df) if args.output.suffix.lower() == ".csv" else to_excel_bytes(df)
    args.output.write_bytes(data)
    print(f"\nSaved {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
