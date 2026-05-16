"""
=============================================================================
  AUTONOMOUS ERP INVOICE AGENT  (v4 - final, Windows / Python 3.11)
=============================================================================
  Pipeline:
    [Invoice Image] -> [OCR Cascade] -> [Ollama LLM] -> [Validator] -> [SQLite]

  OCR CASCADE (tries in order, uses first that works):
    1. EasyOCR    - best quality (needs torch installed first)
    2. Tesseract  - solid fallback (needs binary + pytesseract)
    3. PIL stub   - keeps pipeline alive, logs a warning

  LLM: Ollama running locally on http://localhost:11434
  DB:  erp_vault.db  (SQLite, auto-created)

  QUICK START:
    1. fix_windows.bat          <- run once to install all deps correctly
    2. ollama serve             <- keep open in a separate terminal
    3. ollama pull llama3       <- one-time model download
    4. python generate_mock_invoices.py  <- create test invoices (optional)
    5. python app.py            <- run the agent
    6. python diagnose.py       <- run if anything breaks
=============================================================================
"""

import json
import re
import sqlite3
import logging
import sys
import traceback
from pathlib import Path
from datetime import datetime

import cv2
import requests
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION  (edit here if needed)
# ---------------------------------------------------------------------------

INVOICES_DIR   = Path("invoices")
DB_PATH        = "erp_vault.db"
OLLAMA_BASE    = "http://localhost:11434"
OLLAMA_API     = OLLAMA_BASE + "/api/generate"
OLLAMA_TAGS    = OLLAMA_BASE + "/api/tags"
MODEL_PRIORITY = ["tinyllama", "gemma2", "llama3.2", "mistral", "phi3"]
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
TOLERANCE      = 0.02   # max cents difference for subtotal+tax==total

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-7s]  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("erp_agent")

# ---------------------------------------------------------------------------
# PRE-FLIGHT: check Ollama before touching any invoice
# ---------------------------------------------------------------------------

def check_ollama() -> str:
    """
    Ping Ollama, list installed models, pick the best one.
    Exits with a clear fix guide if anything is wrong.
    """
    log.info("--- PRE-FLIGHT: Ollama ---")
    try:
        requests.get(OLLAMA_BASE, timeout=5)
        log.info("Ollama reachable at %s", OLLAMA_BASE)
    except requests.exceptions.ConnectionError:
        _fatal(
            "Ollama is not running.\n"
            "\n"
            "  FIX:\n"
            "    Terminal 1:  ollama serve\n"
            "    Terminal 2:  ollama pull llama3\n"
            "    Terminal 2:  python app.py\n"
            "\n"
            "  Download Ollama: https://ollama.com/download"
        )

    installed = []
    try:
        r = requests.get(OLLAMA_TAGS, timeout=10)
        r.raise_for_status()
        installed = [m["name"].split(":")[0] for m in r.json().get("models", [])]
        log.info("Installed models: %s", installed or "(none found)")
    except Exception as exc:
        log.warning("Cannot list models (%s). Probing MODEL_PRIORITY.", exc)

    chosen = next(
        (c for c in MODEL_PRIORITY
         if not installed or any(c in n for n in installed)),
        None
    )
    if not chosen:
        _fatal(
            "No usable LLM model installed.\n"
            "  Have : %s\n"
            "  Need : one of %s\n"
            "\n"
            "  FIX:  ollama pull llama3" % (installed, MODEL_PRIORITY)
        )
    log.info("Using model: %s", chosen)
    return chosen


def _fatal(msg: str) -> None:
    border = "=" * 65
    print("\n" + border + "\n  FATAL\n" + border)
    for line in msg.splitlines():
        print("  " + line)
    print(border + "\n")
    sys.exit(1)

# ---------------------------------------------------------------------------
# LAYER 1 - OCR CASCADE
# ---------------------------------------------------------------------------

# ── Engine A: EasyOCR ──────────────────────────────────────────────────────

def _ocr_easyocr(image_path: str) -> str:
    """
    Best quality. Requires torch installed BEFORE easyocr.
    Run fix_windows.bat which handles the correct install order.
    """
    import easyocr
    reader  = easyocr.Reader(["en"], gpu=False, verbose=False)
    results = reader.readtext(image_path, detail=1)
    if not results:
        raise RuntimeError("EasyOCR: no detections")
    results_sorted = sorted(results, key=lambda r: r[0][0][1])
    return "\n".join(t.strip() for (_, t, _) in results_sorted if t.strip())


# ── Engine B: Tesseract ────────────────────────────────────────────────────

def _ocr_tesseract(image_path: str) -> str:
    """
    Solid fallback. Two steps to install:
      1. Binary:  https://github.com/UB-Mannheim/tesseract/wiki
      2. Wrapper: pip install pytesseract
    """
    import pytesseract
    from PIL import Image as PILImage
    img  = PILImage.open(image_path).convert("RGB")
    text = pytesseract.image_to_string(img, config="--psm 6")
    if not text.strip():
        raise RuntimeError("Tesseract: empty result")
    return text.strip()


# ── Engine C: PIL stub ─────────────────────────────────────────────────────

def _ocr_pil_stub(image_path: str) -> str:
    """
    No extra install needed. Does NOT read pixels.
    Keeps the pipeline alive so errors are logged, not crashed.
    Replace with a real engine for production.
    """
    log.warning(
        "PIL stub active -- no real OCR engine is installed.\n"
        "  Run fix_windows.bat to install EasyOCR correctly."
    )
    return (
        "STUB OCR -- no engine available for: %s\n"
        "Install EasyOCR via fix_windows.bat." % Path(image_path).name
    )


# ── Cascade ────────────────────────────────────────────────────────────────

OCR_ENGINES = [
    ("EasyOCR",   _ocr_easyocr),
    ("Tesseract", _ocr_tesseract),
    ("PIL-stub",  _ocr_pil_stub),
]


def extract_text_from_image(image_path: str) -> str:
    """
    Try each OCR engine in order; return the first successful result.
    Raises RuntimeError only if ALL engines fail completely.
    """
    log.info("OCR  <-- %s", image_path)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(
            "Cannot open image: '%s'\n"
            "  - Verify it is a valid JPG/PNG.\n"
            "  - Move to a path with no spaces, e.g. C:\\erp\\invoices\\" % image_path
        )

    last_err = None
    for name, fn in OCR_ENGINES:
        try:
            log.info("  Trying: %s", name)
            text = fn(image_path)
            if text and text.strip():
                log.info("  %s succeeded: %d chars", name, len(text))
                return text
        except Exception as exc:
            if "No module named" in str(exc):
                log.warning("  %s not installed: %s", name, exc)
            else:
                log.warning("  %s failed: %s", name, exc)
            last_err = exc

    raise RuntimeError(
        "All OCR engines failed for '%s'. Last error: %s\n"
        "Run fix_windows.bat to fix EasyOCR." % (image_path, last_err)
    )

# ---------------------------------------------------------------------------
# LAYER 2 - LLM AGENT  (Ollama)
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = """\
You are a financial data-extraction agent. Read the invoice text below and \
extract ONLY these five fields. Reply with ONE valid JSON object and \
absolutely nothing else -- no explanation, no markdown fences, no comments.

Required JSON schema (use null for any field you cannot find):
{{
  "vendor_name":  "<string>",
  "invoice_date": "<YYYY-MM-DD or original string>",
  "subtotal":     <number>,
  "tax_amount":   <number>,
  "grand_total":  <number>
}}

Rules:
- Monetary values must be plain numbers without currency symbols.
- Do NOT add extra keys.
- Do NOT wrap in markdown code fences.

Invoice text:
---
{ocr_text}
---
"""


def call_llm_agent(ocr_text: str, model: str) -> dict:
    """POST OCR text to Ollama; parse and return the five-field dict."""
    payload = {
        "model":  model,
        "prompt": EXTRACTION_PROMPT.format(ocr_text=ocr_text),
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 400},
    }

    log.info("LLM  --> Ollama (model=%s) ...", model)
    try:
        resp = requests.post(OLLAMA_API, json=payload, timeout=180)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Ollama disconnected mid-run. Keep 'ollama serve' open.\n%s" % exc
        ) from exc
    except requests.exceptions.HTTPError as exc:
        body = exc.response.text[:400] if exc.response else ""
        raise RuntimeError("Ollama HTTP %s: %s" % (exc.response.status_code, body)) from exc

    resp_json    = resp.json()
    raw_response = resp_json.get("response", "")
    log.info("LLM: %s", raw_response[:250].replace("\n", " "))

    if not raw_response.strip():
        raise ValueError("Ollama returned empty response: %s" % json.dumps(resp_json)[:400])

    # Strip any markdown fences the model added despite instructions
    cleaned = re.sub(r"```(?:json)?\s*|```", "", raw_response).strip()
    m = re.search(r"\{.*?\}", cleaned, re.DOTALL)
    if not m:
        raise ValueError("No JSON object in LLM response:\n%s" % cleaned[:400])

    try:
        data = json.loads(m.group())
    except json.JSONDecodeError as exc:
        raise ValueError("JSON parse error: %s\nRaw: %s" % (exc, m.group()[:400])) from exc

    for key in ("vendor_name", "invoice_date", "subtotal", "tax_amount", "grand_total"):
        data.setdefault(key, None)

    for field in ("subtotal", "tax_amount", "grand_total"):
        val = data[field]
        if isinstance(val, str):
            stripped = re.sub(r"[^\d.]", "", val)
            data[field] = float(stripped) if stripped else None
        elif val is not None:
            try:
                data[field] = float(val)
            except (TypeError, ValueError):
                data[field] = None

    log.info("Extracted: vendor=%s date=%s sub=%s tax=%s total=%s",
             data["vendor_name"], data["invoice_date"],
             data["subtotal"], data["tax_amount"], data["grand_total"])
    return data

# ---------------------------------------------------------------------------
# LAYER 3 - VALIDATION
# ---------------------------------------------------------------------------

def validate_invoice(record: dict) -> dict:
    """
    Check subtotal + tax_amount == grand_total (+/- TOLERANCE).
    Stamps 'status' and 'flag_reason' onto the record dict.
    """
    sub   = record.get("subtotal")
    tax   = record.get("tax_amount")
    total = record.get("grand_total")

    if any(v is None for v in (sub, tax, total)):
        missing = [k for k, v in
                   {"subtotal": sub, "tax_amount": tax, "grand_total": total}.items()
                   if v is None]
        record["status"]      = "FLAGGED_FOR_REVIEW"
        record["flag_reason"] = "Missing fields: %s" % ", ".join(missing)
        log.warning("FLAGGED -- %s", record["flag_reason"])
        return record

    computed = round(sub + tax, 2)
    actual   = round(total, 2)

    if abs(computed - actual) <= TOLERANCE:
        record["status"]      = "VALID"
        record["flag_reason"] = ""
        log.info("VALID: %.2f + %.2f = %.2f", sub, tax, total)
    else:
        record["status"]      = "FLAGGED_FOR_REVIEW"
        record["flag_reason"] = (
            "Math mismatch: %.2f + %.2f = %.2f  !=  grand_total %.2f"
            % (sub, tax, computed, actual)
        )
        log.warning("FLAGGED -- %s", record["flag_reason"])
    return record

# ---------------------------------------------------------------------------
# LAYER 4 - SQLITE PERSISTENCE
# ---------------------------------------------------------------------------

DDL = """
CREATE TABLE IF NOT EXISTS invoices (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file   TEXT,
    vendor_name   TEXT,
    invoice_date  TEXT,
    subtotal      REAL,
    tax_amount    REAL,
    grand_total   REAL,
    status        TEXT,
    flag_reason   TEXT,
    processed_at  TEXT
);
"""


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(DDL)
    conn.commit()
    log.info("SQLite ready: %s", db_path)
    return conn


def save_record(conn: sqlite3.Connection, record: dict, source_file: str) -> int:
    cursor = conn.execute(
        """INSERT INTO invoices
           (source_file, vendor_name, invoice_date, subtotal, tax_amount,
            grand_total, status, flag_reason, processed_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (source_file,
         record.get("vendor_name"),     record.get("invoice_date"),
         record.get("subtotal"),        record.get("tax_amount"),
         record.get("grand_total"),     record.get("status", "ERROR"),
         record.get("flag_reason", ""), datetime.utcnow().isoformat()),
    )
    conn.commit()
    log.info("DB row #%d saved [%s]", cursor.lastrowid, record.get("status"))
    return cursor.lastrowid

# ---------------------------------------------------------------------------
# ORCHESTRATOR
# ---------------------------------------------------------------------------

def process_invoice(image_path: str, conn: sqlite3.Connection, model: str) -> dict:
    """Run all four layers for one image. All errors are caught and persisted."""
    log.info("-" * 60)
    log.info("Processing: %s", image_path)

    # Step 1: OCR
    try:
        ocr_text = extract_text_from_image(image_path)
    except Exception as exc:
        log.error("OCR FAILED -- %s\n%s", exc, traceback.format_exc())
        rec = {
            "status": "ERROR", "flag_reason": "[OCR] " + str(exc),
            "vendor_name": None, "invoice_date": None,
            "subtotal": None, "tax_amount": None, "grand_total": None,
        }
        save_record(conn, rec, image_path)
        return rec

    # Step 2: LLM
    try:
        record = call_llm_agent(ocr_text, model=model)
    except Exception as exc:
        log.error("LLM FAILED -- %s\n%s", exc, traceback.format_exc())
        rec = {
            "status": "ERROR", "flag_reason": "[LLM] " + str(exc),
            "vendor_name": None, "invoice_date": None,
            "subtotal": None, "tax_amount": None, "grand_total": None,
        }
        save_record(conn, rec, image_path)
        return rec

    # Step 3: Validate
    record = validate_invoice(record)

    # Step 4: Persist
    save_record(conn, record, image_path)
    return record

# ---------------------------------------------------------------------------
# BATCH LOOP
# ---------------------------------------------------------------------------

def run_invoice_batch(invoices_dir: str = str(INVOICES_DIR)) -> pd.DataFrame:
    """Scan invoices/, run all four layers per image, print summary table."""
    model = check_ollama()

    folder = Path(invoices_dir)
    if not folder.exists():
        folder.mkdir(parents=True)
        log.warning("Created '%s'. Add invoice images and re-run.", folder)

    images = sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )
    if not images:
        log.warning("No images found in '%s'. Add JPG/PNG files and re-run.", folder)
        return pd.DataFrame()

    log.info("Found %d image(s). Starting pipeline...", len(images))
    conn    = init_db()
    results = []

    for img_path in images:
        rec = process_invoice(str(img_path), conn, model=model)
        rec["source_file"] = img_path.name
        results.append(rec)

    conn.close()

    df       = pd.DataFrame(results)
    show_col = [c for c in ["source_file", "vendor_name", "invoice_date",
                             "subtotal", "tax_amount", "grand_total", "status"]
                if c in df.columns]
    border = "=" * 70
    print("\n" + border)
    print("  ERP INVOICE AGENT  --  BATCH SUMMARY")
    print(border)
    print(df[show_col].to_string(index=False))
    print(border)
    print("  VALID             : %d" % int((df["status"] == "VALID").sum()))
    print("  FLAGGED_FOR_REVIEW: %d" % int((df["status"] == "FLAGGED_FOR_REVIEW").sum()))
    print("  ERROR             : %d" % int((df["status"] == "ERROR").sum()))
    print("  Saved to          : %s" % DB_PATH)
    print(border + "\n")

    non_valid = df[df["status"] != "VALID"]
    if not non_valid.empty:
        print("  Non-VALID details:")
        for _, row in non_valid.iterrows():
            print("    [%s] %s" % (row.get("status"), row.get("source_file")))
            reason = str(row.get("flag_reason", ""))
            if reason:
                print("      -> %s" % reason[:220])
        print()

    return df


if __name__ == "__main__":
    run_invoice_batch()
