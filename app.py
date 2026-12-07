"""
Arabic Document OCR — demo web app.

    python app.py            -> http://127.0.0.1:5000
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import io

from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory


from ocr.exporter import results_to_dataframe, to_csv_bytes, to_excel_bytes
from ocr.extractor import process_document, tesseract_info
from ocr.fields import DOCUMENT_TYPES
from ocr.preprocess import decode_image

BASE = Path(__file__).parent
SAMPLES = BASE / "samples"
ALLOWED = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

app = Flask(__name__)
app.json.sort_keys = False  # keep pipeline steps in order
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB per request


def _thumb_b64(img, max_w: int = 700) -> str:
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


@app.get("/")
def index():
    samples = sorted(p.name for p in SAMPLES.glob("*.jpg"))
    fields = [{"key": s.key, "label": s.label_en, "arabic": s.aliases[0]} for s in DOCUMENT_TYPES["registration_form"]]
    return render_template("index.html", samples=samples, fields=fields)


@app.get("/samples/<path:name>")
def sample_file(name: str):
    if not name.endswith(".jpg"):
        abort(404)
    return send_from_directory(SAMPLES, name)


@app.get("/api/health")
def health():
    return jsonify(status="ok", tesseract=tesseract_info())


@app.post("/api/extract")
def extract():
    """multipart/form-data: file=<image>  OR  sample=<sample file name>"""
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        name = f.filename
        if Path(name).suffix.lower() not in ALLOWED:
            return jsonify(error=f"Unsupported file type. Use: {', '.join(sorted(ALLOWED))}"), 400
        data = f.read()
    elif request.form.get("sample"):
        name = Path(request.form["sample"]).name
        path = SAMPLES / name
        if not path.exists():
            return jsonify(error="Sample not found"), 404
        data = path.read_bytes()
    else:
        return jsonify(error="No file uploaded"), 400

    try:
        img = decode_image(data)
        result = process_document(img, keep_steps=True)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception as exc:  # Tesseract missing, etc.
        app.logger.exception("OCR failed")
        return jsonify(error=f"OCR failed: {exc}"), 500

    steps = {k: _thumb_b64(v) for k, v in result.pop("steps").items()}
    steps = {"original": _thumb_b64(img), **steps}
    return jsonify(file=name, steps=steps, **result)


@app.post("/api/export")
def export():
    """JSON body: {"format": "xlsx"|"csv", "records": [{file, fields:[...]}, ...]}"""
    payload = request.get_json(silent=True) or {}
    records = payload.get("records") or []
    if not records:
        return jsonify(error="Nothing to export"), 400
    df = results_to_dataframe(records)
    if payload.get("format") == "csv":
        return send_file(io.BytesIO(to_csv_bytes(df)), mimetype="text/csv",
                         as_attachment=True, download_name="extracted_documents.csv")
    return send_file(
        io.BytesIO(to_excel_bytes(df)),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True, download_name="extracted_documents.xlsx",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
