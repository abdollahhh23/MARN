"""
generate_mock_invoices.py
--------------------------
Creates three synthetic invoice PNG images in ./invoices/
so you can test app.py without real documents.

  invoice_001.png  -- math correct, VALID
  invoice_002.png  -- math correct, VALID
  invoice_003_bad_math.png -- grand_total wrong, FLAGGED_FOR_REVIEW

Usage:
    python generate_mock_invoices.py
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("invoices")
OUT.mkdir(exist_ok=True)

INVOICES = [
    dict(filename="invoice_001.png",
         vendor="Acme Supplies Co.",       date="2024-06-15",
         subtotal=1200.00, tax=96.00,      total=1296.00),  # correct
    dict(filename="invoice_002.png",
         vendor="Global Tech Parts Ltd.",  date="2024-06-18",
         subtotal=4750.50, tax=380.04,     total=5130.54),  # correct
    dict(filename="invoice_003_bad_math.png",
         vendor="Dodgy Vendors Inc.",      date="2024-06-20",
         subtotal=800.00,  tax=64.00,      total=999.00),   # WRONG (should be 864)
]

FONT_PATHS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

def load_font(size):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()

def make_invoice(d):
    W, H = 794, 580
    img  = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_lg = load_font(26)
    f_md = load_font(18)
    f_sm = load_font(13)

    # Header bar
    draw.rectangle([0, 0, W, 75], fill=(25, 55, 115))
    draw.text((30, 18), "TAX INVOICE", font=f_lg, fill=(255, 255, 255))
    draw.text((540, 24), "ERP SYSTEMS INC.", font=f_sm, fill=(180, 210, 255))

    # Vendor
    draw.text((30, 95),  "Vendor:",   font=f_sm,  fill=(100, 100, 100))
    draw.text((30, 112), d["vendor"], font=f_md,  fill=(10, 10, 10))

    # Date
    draw.text((530, 95),  "Date:",    font=f_sm, fill=(100, 100, 100))
    draw.text((530, 112), d["date"],  font=f_md, fill=(10, 10, 10))

    # Divider + column headers
    draw.line([(30, 160), (764, 160)], fill=(200, 200, 200), width=1)
    draw.text((30,  168), "Description",  font=f_sm, fill=(80, 80, 80))
    draw.text((610, 168), "Amount",       font=f_sm, fill=(80, 80, 80))
    draw.line([(30, 186), (764, 186)], fill=(200, 200, 200), width=1)

    items = [("Professional Services", "$800.00"),
             ("Software Licences (3 mo)", "$400.00")]
    y = 195
    for desc, amt in items:
        draw.text((30,  y), desc, font=f_sm, fill=(30, 30, 30))
        draw.text((610, y), amt,  font=f_sm, fill=(30, 30, 30))
        y += 26

    # Totals block
    draw.line([(420, y + 12), (764, y + 12)], fill=(180, 180, 180), width=1)
    y += 22
    for label, value, bold in [
        ("Subtotal",    "$%.2f" % d["subtotal"], False),
        ("Tax (8%%)",   "$%.2f" % d["tax"],      False),
        ("Grand Total", "$%.2f" % d["total"],    True),
    ]:
        f = f_md if bold else f_sm
        c = (5, 5, 5) if bold else (50, 50, 50)
        draw.text((430, y), label, font=f, fill=c)
        draw.text((620, y), value, font=f, fill=c)
        y += 30

    # Footer
    draw.rectangle([0, H - 45, W, H], fill=(240, 240, 245))
    draw.text((30, H - 30),
              "Thank you for your business. Payment due within 30 days.",
              font=f_sm, fill=(100, 100, 100))

    path = OUT / d["filename"]
    img.save(path, "PNG")
    print("  Created: %s" % path)

if __name__ == "__main__":
    print("Generating %d mock invoices in ./%s/" % (len(INVOICES), OUT))
    for inv in INVOICES:
        make_invoice(inv)
    print("Done. Run:  python app.py")
