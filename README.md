# Arabic Document OCR

Extracts key fields from scanned Arabic documents and fills a structured spreadsheet automatically.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Tesseract](https://img.shields.io/badge/PyTesseract-OCR-5A5A5A)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-export-150458?logo=pandas&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-web%20demo-000000?logo=flask)

> **About this repository:** the original version of this tool was built for and used on **real scanned
> Arabic documents**. That code and the documents are confidential, so they are not published here.
>
> This repo is a **public demo re-implementation** of the same approach (OpenCV preprocessing → Tesseract OCR →
> field extraction → spreadsheet), written so it can be shared and run by anyone. All sample documents are
> **synthetic and contain fictional data only**. The template is a generic registration form, not any real
> organisation's document.

![Demo](docs/demo.gif)

▶️ [Watch the full-quality demo video (MP4)](docs/demo.mp4) · 🖼️ [Screenshot](docs/screenshot.png)

## What it does

1. **Upload** one or more scanned or photographed Arabic documents (PNG / JPG / TIFF).
2. **Preprocess with OpenCV:** grayscale and upscale, shadow removal, denoising, automatic **deskew**,
   adaptive thresholding, and removal of ruling lines.
3. **OCR with Tesseract (`ara` + `eng`):** the page is split into text lines, and each line into label and value
   blocks, which are read separately. This is far more reliable on forms than reading the whole page at once.
4. **Extract fields:** fuzzy-matches Arabic labels (`الاسم`, `رقم الهوية`, `تاريخ الميلاد` …), normalises
   alef/yaa/taa-marbuta variants and Eastern Arabic numerals (`٢٠٢٣` → `2023`), then validates each value
   (10-digit ID, `05xxxxxxxx` phone, ISO dates, nationality vocabulary).
5. **Review:** every field shows a confidence score and a `valid` / `check` flag. Values can be corrected inline.
6. **Export with Pandas** to a formatted **Excel** sheet (rows needing review are highlighted) or **CSV**.

## Results on the bundled samples

| Set | Documents | Fields | Exact match |
|---|---|---|---|
| `samples/` (seed 42) | 6 | 48 | 46 / 48 (96%) |
| Unseen set (seed 7) | 12 | 96 | 96 / 96 (100%) |

Samples are rotated ±3.5°, noised, blurred and unevenly lit. Remaining errors are one-dot letter confusions
(ب / ي, ف / ق), which the review step catches. Average time is about 4 s per page on a laptop CPU.

## Quick start

### 1. Install Tesseract with Arabic

| OS | Command |
|---|---|
| Ubuntu / Debian | `sudo apt install tesseract-ocr tesseract-ocr-ara` |
| macOS | `brew install tesseract tesseract-lang` |
| Windows | Install from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and tick **Arabic** under additional languages. Add the install folder to `PATH`. |

Check it with `tesseract --list-langs` (you should see `ara`).

### 2. Run the web app

```bash
git clone https://github.com/SyedMZainAI/arabic-document-ocr.git
cd arabic-document-ocr
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>, then click a sample or drop in your own scan.

### Or with Docker

```bash
docker build -t arabic-ocr .
docker run -p 5000:5000 arabic-ocr
```

### Batch mode (no UI)

```bash
python batch_extract.py samples/ -o output/extracted.xlsx
```

## Project structure

```
├── app.py                  Flask web app + JSON API
├── batch_extract.py        CLI: folder of scans -> one spreadsheet
├── ocr/
│   ├── preprocess.py       OpenCV pipeline (illumination, denoise, deskew, binarise, line removal)
│   ├── extractor.py        line/segment detection, PyTesseract calls, label matching, validation
│   ├── fields.py           field definitions (labels, regex, post-processing) — add document types here
│   ├── text_utils.py       Arabic normalisation + Eastern Arabic digit conversion
│   └── exporter.py         Pandas -> styled Excel / CSV
├── templates/ static/      front end (vanilla JS, no build step)
├── samples/                synthetic scans + generator + ground truth
└── tests/                  pytest suite (unit + end-to-end)
```

## API

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| `GET` | `/api/health` | — | Tesseract version and installed languages |
| `POST` | `/api/extract` | multipart `file=<image>` or `sample=<name>` | fields, confidence, raw text, pipeline images |
| `POST` | `/api/export` | JSON `{format: "xlsx"\|"csv", records: [...]}` | spreadsheet file |

```bash
curl -F file=@samples/sample_01.jpg http://127.0.0.1:5000/api/extract
```

## Adding a new document type

Define the fields in `ocr/fields.py`:

```python
INVOICE = [
    FieldSpec("invoice_no", "Invoice No.", ("رقم الفاتورة",), pattern=r"^\d+$", postprocess=_digits_only),
    FieldSpec("date", "Date", ("التاريخ",), postprocess=_date),
    FieldSpec("total", "Total", ("الإجمالي", "المجموع")),
]
DOCUMENT_TYPES["invoice"] = INVOICE
```

## Generate more samples

```bash
python samples/generate_samples.py --count 20 --seed 1 --out my_samples
python samples/generate_samples.py --arabic-digits   # numbers as ٠١٢٣٤٥٦٧٨٩
```

**Note on Eastern Arabic numerals:** the code normalises `٠-٩` correctly, but the default `ara.traineddata`
shipped by most package managers reads them poorly. For documents that use them, install the
[`tessdata_best`](https://github.com/tesseract-ocr/tessdata_best) Arabic model.

## Tests

```bash
pytest -q
```

## License

MIT
