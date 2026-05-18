# ERP Invoice Extractor

Fully offline, open-source invoice data extraction.  

## Stack

| Layer | Library | Purpose |
|---|---|---|
| Web server | Flask | HTTP + routing |
| Image processing | OpenCV | Deskew, binarise, denoise |
| OCR | Tesseract 5 + pytesseract | Text recognition |
| Parsing | Python stdlib (re, datetime) | Field extraction |
| Image I/O | Pillow | Open/convert images |

---

## Setup

### 1. Install Tesseract (system package)

**Ubuntu / Debian**
```bash
sudo apt-get install tesseract-ocr
```

**macOS**
```bash
brew install tesseract
```

**Windows**
Download the installer from https://github.com/UB-Mannheim/tesseract/wiki

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

```bash
python app.py
```

Open http://localhost:5000

---

## REST API

### `POST /api/extract`

**Request:** `multipart/form-data` with field `image` (JPEG / PNG / WEBP / TIFF)

**Response:** JSON object with all extracted fields.

```bash
curl -X POST http://localhost:5000/api/extract \
  -F "image=@invoice.jpg"
```

### `GET /api/health`

Returns Tesseract version and server status.

---

## Extraction pipeline

```
Upload → OpenCV preprocessing → Tesseract OCR → Regex/heuristic parsing → Validation → JSON
```

1. **Preprocess** — upscale, deskew, adaptive threshold, denoise
2. **OCR** — Tesseract PSM 6 (uniform block), word-level + full-text passes
3. **Parse** — regex patterns for dates, amounts, invoice number, vendor, email, phone, tax, line items
4. **Validate** — check required fields present; verify subtotal + tax = grand total
5. **Flag** — set status VALID or FLAGGED_FOR_REVIEW with reason

---

## Configuration

| Env var | Default | Description |
|---|---|---|
| `PORT` | `5000` | Port to listen on |
| `FLASK_DEBUG` | `false` | Debug mode (exposes raw OCR in response) |
