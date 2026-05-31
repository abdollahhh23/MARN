"""
Flask Web Application
=====================
Local web UI for invoice upload, extraction review, and export.

Run:
  python app.py
Then open: http://localhost:5000
"""

import json
import logging
import os
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from invoice_extractor import InvoiceParser

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static",
)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB
app.config["UPLOAD_FOLDER"] = tempfile.gettempdir()

ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}

# Lazy-load the parser (avoids loading models at import time during tests)
_parser: InvoiceParser = None


def get_parser() -> InvoiceParser:
    global _parser
    if _parser is None:
        logger.info("Initialising InvoiceParser (first request)…")
        _parser = InvoiceParser(
            model_path=os.getenv("MODEL_PATH", "data/models/distilbert-invoice-ner"),
            ocr_engine=os.getenv("OCR_ENGINE", "tesseract"),
            use_gpu=os.getenv("USE_GPU", "false").lower() == "true",
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.70")),
        )
    return _parser


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Web UI routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    """Server status and model info."""
    model_path = os.getenv("MODEL_PATH", "data/models/distilbert-invoice-ner")
    return jsonify({
        "status": "ok",
        "model_path": model_path,
        "model_fine_tuned": Path(model_path).exists(),
        "ocr_engine": os.getenv("OCR_ENGINE", "tesseract"),
        "confidence_threshold": float(os.getenv("CONFIDENCE_THRESHOLD", "0.70")),
        "timestamp": time.time(),
    })


@app.route("/api/fields", methods=["GET"])
def list_fields():
    """List all extractable fields and their expected accuracy ranges."""
    from invoice_extractor.fields import FIELD_ACCURACY, REQUIRED_FIELDS
    return jsonify({
        "fields": [
            {
                "name": name,
                "required": name in REQUIRED_FIELDS,
                "expected_accuracy_low":  rng[0],
                "expected_accuracy_high": rng[1],
            }
            for name, rng in FIELD_ACCURACY.items()
        ]
    })


@app.route("/api/extract", methods=["POST"])
def extract():
    """
    Upload a single invoice and return extracted JSON.

    Form fields:
      file     : invoice file (required)
      validate : "true" to include validation details (optional)
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    filename = secure_filename(file.filename)
    tmp_path = Path(app.config["UPLOAD_FOLDER"]) / filename

    try:
        file.save(str(tmp_path))
        result = get_parser().process(str(tmp_path))
        data = result.to_dict()

        # Optionally strip verbose validation detail
        if request.form.get("validate", "true").lower() != "true":
            data.pop("validation", None)

        return jsonify(data)

    except Exception as exc:
        logger.exception("Extraction failed")
        return jsonify({"error": str(exc)}), 500

    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@app.route("/api/batch", methods=["POST"])
def batch():
    """
    Upload multiple invoices.
    Returns a list of extracted results, one per file.

    Form fields:
      files[] : one or more invoice files
    """
    files = request.files.getlist("files[]")
    if not files:
        return jsonify({"error": "No files provided"}), 400

    parser = get_parser()
    results = []
    tmp_paths = []

    try:
        for file in files:
            if not file.filename or not allowed_file(file.filename):
                results.append({
                    "source_file": file.filename,
                    "error": "Unsupported file type",
                    "needs_review": True,
                })
                continue

            filename = secure_filename(file.filename)
            tmp_path = Path(app.config["UPLOAD_FOLDER"]) / filename
            tmp_paths.append(tmp_path)
            file.save(str(tmp_path))

        for tmp_path in tmp_paths:
            try:
                result = parser.process(str(tmp_path))
                results.append(result.to_dict())
            except Exception as exc:
                logger.warning(f"Failed to process {tmp_path.name}: {exc}")
                results.append({
                    "source_file": tmp_path.name,
                    "error": str(exc),
                    "needs_review": True,
                })

        flagged = sum(1 for r in results if r.get("needs_review"))
        return jsonify({
            "results": results,
            "total": len(results),
            "flagged": flagged,
        })

    finally:
        for p in tmp_paths:
            if p.exists():
                p.unlink()


@app.route("/api/validate", methods=["POST"])
def validate_invoice():
    """
    Validate the totals of already-extracted invoice data.
    Accepts JSON body with invoice fields.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    from invoice_extractor.post_processor import _validate
    validation = _validate(data)
    return jsonify(validation)


@app.route("/api/export/json", methods=["POST"])
def export_json():
    """
    Accept extracted invoice JSON in request body,
    return it as a downloadable .json file.
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    )
    json.dump(data, tmp, indent=2, default=str)
    tmp.close()

    inv_no = (data.get("invoice_number") or "invoice").replace("/", "-")
    filename = f"invoice_{inv_no}.json"

    return send_file(tmp.name, as_attachment=True, download_name=filename,
                     mimetype="application/json")


@app.route("/api/export/csv", methods=["POST"])
def export_csv():
    """
    Accept extracted invoice JSON, return as downloadable CSV.
    """
    import csv, io
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    skip = {"line_items", "field_confidences", "validation", "review_flags"}
    flat = {k: v for k, v in data.items() if k not in skip}

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(flat.keys()))
    writer.writeheader()
    writer.writerow(flat)

    inv_no = (data.get("invoice_number") or "invoice").replace("/", "-")
    filename = f"invoice_{inv_no}.csv"

    from flask import Response
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Maximum size is 32 MB."}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    host  = os.getenv("FLASK_HOST", "0.0.0.0")
    port  = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    logger.info(f"Starting Invoice Extractor web server on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)
