"""Cuts two free photographs down to 64 by 64 grey pixels for the convolution laboratory.

    python3 training/make_pictures.py <folder with chelsea.png and coins.png from scikit-image>

Chelsea the cat: photograph by Stefan van der Walt, CC0. Greek coins from Pompeii: Brooklyn Museum, no known copyright restrictions.
Writes assets/data/pictures.json: one byte per pixel, in base64.
"""
import base64
import json
import pathlib
import sys

import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "pictures.json"
CUTS = {"cat": ("chelsea.png", (95, 0, 395, 300)), "coins": ("coins.png", (18, 78, 208, 268))}
pictures = {}
for name, (file, box) in CUTS.items():
    grey = np.asarray(Image.open(pathlib.Path(sys.argv[1]) / file).convert("L").crop(box).resize((64, 64), Image.LANCZOS), float)
    low, high = np.percentile(grey, [1, 99])
    pictures[name] = base64.b64encode((np.clip((grey - low) / (high - low), 0, 1) * 255).round().astype(np.uint8).tobytes()).decode()
OUT.write_text(json.dumps({"about": "Made by training/make_pictures.py", "side": 64, "pictures": pictures}) + "\n")
print("wrote", OUT.name, OUT.stat().st_size, "bytes")
