"""Turn extraction results into a structured spreadsheet with Pandas."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from .fields import DOCUMENT_TYPES


def results_to_dataframe(records: list[dict], doc_type: str = "registration_form") -> pd.DataFrame:
    """records: [{"file": "a.jpg", "fields": [{key, value, confidence, valid}, ...]}, ...]"""
    specs = DOCUMENT_TYPES[doc_type]
    rows = []
    for rec in records:
        by_key = {f["key"]: f for f in rec.get("fields", [])}
        row = {"File": rec.get("file", "")}
        for spec in specs:
            row[spec.label_en] = by_key.get(spec.key, {}).get("value", "")
        found = [f for f in by_key.values() if f.get("value")]
        row["Fields Found"] = f"{len(found)}/{len(specs)}"
        row["Avg Confidence"] = round(sum(float(f.get("confidence", 0)) for f in found) / len(found), 1) if found else 0
        row["Needs Review"] = "Yes" if any(not f.get("valid") for f in by_key.values()) else "No"
        rows.append(row)
    return pd.DataFrame(rows)


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="Extracted Data")
        ws = xw.sheets["Extracted Data"]
        from openpyxl.styles import Alignment, Font, PatternFill

        header_fill = PatternFill("solid", fgColor="1F3A5F")
        review_fill = PatternFill("solid", fgColor="FDECEA")
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
        review_col = list(df.columns).index("Needs Review") + 1 if "Needs Review" in df.columns else None
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal="right" if isinstance(cell.value, str) else "center")
            if review_col and row[review_col - 1].value == "Yes":
                for cell in row:
                    cell.fill = review_fill
        for col in ws.columns:
            width = max(len(str(c.value or "")) for c in col) + 4
            ws.column_dimensions[col[0].column_letter].width = min(max(width, 12), 45)
        ws.freeze_panes = "B2"
        ws.sheet_view.rightToLeft = False

        meta = pd.DataFrame(
            {"Key": ["Generated", "Documents", "Tool"],
             "Value": [datetime.now().strftime("%Y-%m-%d %H:%M"), len(df), "Arabic Document OCR (demo)"]}
        )
        meta.to_excel(xw, index=False, sheet_name="Info")
    return buf.getvalue()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    # utf-8-sig so Excel opens Arabic text correctly
    return df.to_csv(index=False).encode("utf-8-sig")
