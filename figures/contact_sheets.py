"""All charts as thumbnails with their names, twelve per sheet: out/contact_sheet_<n>.png.

Run from the repository root after the fig_*.py scripts: .venv/bin/python figures/contact_sheets.py"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ORDER = json.loads((HERE / "gallery_order.json").read_text(encoding="utf-8"))  # theme -> chart names
names = [name for group in ORDER.values() for name in group]

COLS, ROWS = 3, 4
CELL_W, CELL_H = 760, 470      # one thumbnail cell in px, name included
PAD, LABEL_H = 28, 44
BACKGROUND, CARD, INK = "#f3f4f5", "#ffffff", "#1d2226"
font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 26)

# drop old sheets so a shorter set leaves no stale page
for old in OUT.glob("contact_sheet_*.png"):
    old.unlink()

per_sheet = COLS * ROWS
for sheet in range((len(names) + per_sheet - 1) // per_sheet):
    chunk = names[sheet * per_sheet:(sheet + 1) * per_sheet]
    rows = (len(chunk) + COLS - 1) // COLS
    page = Image.new("RGB", (PAD + COLS * (CELL_W + PAD), PAD + rows * (CELL_H + PAD)), BACKGROUND)
    draw = ImageDraw.Draw(page)
    for i, name in enumerate(chunk):
        x = PAD + (i % COLS) * (CELL_W + PAD)
        y = PAD + (i // COLS) * (CELL_H + PAD)
        draw.rectangle([x, y, x + CELL_W, y + CELL_H], fill=CARD)
        picture = Image.open(OUT / f"{name}.png").convert("RGB")
        picture.thumbnail((CELL_W - 30, CELL_H - LABEL_H - 30), Image.LANCZOS)
        page.paste(picture, (x + (CELL_W - picture.width) // 2, y + 15 + (CELL_H - LABEL_H - 30 - picture.height) // 2))
        draw.text((x + 16, y + CELL_H - LABEL_H + 6), name, font=font, fill=INK)
    path = OUT / f"contact_sheet_{sheet + 1}.png"
    page.save(path, optimize=True)
    print(f"wrote {path}")
