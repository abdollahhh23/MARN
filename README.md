# Invoice Data Extraction Tool

A fully offline, open-source invoice data extraction tool that uses **DistilBERT-based Named Entity Recognition (NER)** to intelligently extract key fields from invoices—even when layouts vary. Unlike template-based systems, this tool learns patterns, not positions, making it robust to new and unseen invoice formats.

## Features

- **Fully Offline** — No external APIs, no cloud dependencies, your data stays local
- **Intelligent Extraction** — DistilBERT NER model learns patterns, not rigid templates
- **12+ Invoice Fields** including invoice number, dates, amounts, quantities, tax, due dates, and vendor/customer names
- **Hybrid Architecture** — NER + fuzzy matching + rule-based fallbacks for maximum accuracy
- **Multi-Format Support** — PDF, JPG, PNG, TIFF, BMP
- **Web Interface** — Local Flask-based UI for easy upload and review
- **Batch Processing** — Process entire folders at once
- **CSV/JSON Export** — Structured output for accounting systems

## Extracted Fields

| Field | Auto-extracted | Method | Expected Accuracy |
|-------|---------------|--------|-------------------|
| Invoice Number | ✅ | NER | 95-100% |
| Date (Invoice) | ✅ | NER | 80-90% |
| Due Date | ✅ | NER + Rules | 65-75% |
| Total Amount | ✅ | NER | 85-92% |
| Subtotal | ✅ | NER | 80-85% |
| Tax Amount | ✅ | NER | 70-80% |
| Vendor Name | ✅ | NER | 85-90% |
| Customer Name | ✅ | NER | 80-85% |
| Quantity (line items) | ✅ | NER | 85-90% |
| Contract Term Length | ⚠️ | Fuzzy Match + NER | 55-65% |
| Paid Status | 🟡 | Keyword + User override | User-assisted |
| Line Items (full table) | ✅ | NER + Positional | 70-80% |

##  Prerequisites

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 4 GB | 8 GB |
| Storage | 2 GB | 5 GB |
| CPU | Any dual-core | 4+ cores |
| GPU | Not required | 4GB VRAM (faster training) |
| OS | Linux/macOS/Windows | Ubuntu 20.04+ |

### Required System Packages

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng poppler-utils libyaml-dev
```

**macOS:**
```bash
brew install tesseract poppler libyaml
```

**Windows:**
- Download Tesseract from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- Install to `C:\Program Files\Tesseract-OCR\` and add to PATH
- Download [poppler binaries](https://github.com/oschwartz10612/poppler-windows/releases)

## Installation

```bash
git clone https://github.com/abdollahhh23/Invoice-Data-Extractor.git
cd Invoice-Data-Extractor
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Download Pre-trained Model
```bash
python scripts/download_pretrained_model.py
```

### Or Train on Your Own Invoices
```bash
# Generate mock data to test the pipeline first
python scripts/generate_mock_invoices.py --count 100 --images --output data/labeled/

# Prepare the dataset
python training/prepare_dataset.py --input data/labeled/ --output data/processed/training.pt

# Train
python training/train.py --epochs 20 --batch-size 8 --learning-rate 2e-5
```

## Usage

### Web Interface
```bash
python app.py
# Open http://localhost:5000
```

### Command Line — Single invoice
```bash
python -m invoice_extractor --input invoice.pdf --output result.json
```

### Command Line — Batch + validation summary
```bash
python -m invoice_extractor --input data/raw/ --output results.csv --validate
```

### Batch Script
```bash
python scripts/batch_process.py --input data/raw/ --output data/processed/results.csv
```

### Python API
```python
from invoice_extractor import InvoiceParser

parser = InvoiceParser()

result = parser.process("invoice.pdf")
print(result.invoice_number)
print(result.total_amount)
print(result.needs_review)       # True if flagged
print(result.review_flags)       # list of flag dicts

results = parser.batch_process("data/raw/")
parser.export_to_csv(results, "output.csv")
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/extract` | POST | Upload invoice, get extracted JSON |
| `/api/batch` | POST | Upload multiple invoices |
| `/api/health` | GET | Server status |
| `/api/fields` | GET | List all extractable fields |
| `/api/validate` | POST | Validate totals of extracted data |
| `/api/export/json` | POST | Download result as JSON file |
| `/api/export/csv` | POST | Download result as CSV file |

## Review Flag Triggers

The tool automatically flags invoices for human review when:

| Trigger | Severity |
|---------|----------|
| Invoice number / vendor / total missing | Critical |
| `subtotal + tax ≠ total` | Critical |
| Due date before invoice date | Critical |
| Line items sum ≠ subtotal | Warning |
| Individual line item math wrong | Warning |
| Field confidence below threshold | Warning |
| Overall extraction confidence < 65% | Warning |
| Invoice status is OVERDUE | Warning |

## Training Your Own Model

```bash
# Step 1 — Label invoices (or generate synthetic data)
python scripts/generate_mock_invoices.py --count 200 --images

# Step 2 — Prepare dataset
python training/prepare_dataset.py

# Step 3 — Train
python training/train.py --epochs 20

# Step 4 — Evaluate
python training/evaluate.py --model data/models/distilbert-invoice-ner \
                             --test data/labeled/
```

## Docker

```bash
docker build -t invoice-extractor .
docker run -p 5000:5000 -v $(pwd)/data:/app/data invoice-extractor
```

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
Invoice-Data-Extractor/
├── app.py                          # Flask web application
├── requirements.txt
├── Dockerfile
├── .env                            # Configuration
│
├── invoice_extractor/              # Core library
│   ├── __init__.py
│   ├── __main__.py                 # CLI entry point
│   ├── fields.py                   # Label schemas, field definitions
│   ├── ocr_engine.py               # Tesseract / EasyOCR wrapper
│   ├── ner_model.py                # DistilBERT inference
│   ├── post_processor.py           # IOB grouping, validation, flags
│   └── hybrid_parser.py            # Main orchestrator (public API)
│
├── training/
│   ├── config.yaml                 # Hyperparameters
│   ├── prepare_dataset.py          # IOB JSON → HuggingFace dataset
│   ├── train.py                    # Fine-tuning loop
│   └── evaluate.py                 # Precision / Recall / F1 report
│
├── templates/                      # YAML rule-based fallback templates
│   ├── amazon.yml
│   ├── walmart.yml
│   └── generic_fallback.yml
│
├── scripts/
│   ├── batch_process.py
│   ├── generate_mock_invoices.py
│   ├── download_pretrained_model.py
│   ├── evaluate_accuracy.py
│   └── export_to_accounting.py     # QuickBooks / Xero / generic export
│
├── tests/
│   ├── conftest.py
│   ├── test_ocr.py
│   ├── test_ner.py
│   └── test_post_processor.py
│
├── web/
│   ├── templates/index.html        # Web UI
│   └── static/
│       ├── css/style.css
│       └── js/app.js
│
└── data/
    ├── raw/                        # Input files
    ├── labeled/                    # Training data (IOB JSON)
    ├── processed/                  # Outputs
    └── models/                     # Saved model weights
```
## Contact

Abdullah Bin Noman — [@abdollahhh23](https://github.com/abdollahhh23)  
Project: https://github.com/abdollahhh23/Invoice-Data-Extractor
