"""Makes the three data files that the deep learning projects read.

    python3 training/make_project_data.py digits <folder with the four original MNIST files, .gz>
    python3 training/make_project_data.py nobody <folder with the photos of the Oxford-IIIT Pet Dataset>
    python3 training/make_project_data.py stories <folder with the Gutenberg books of NLTK>

digits28.npz  6,200 digits of MNIST, chosen at random (Y. LeCun and C. Cortes, CC BY-SA 3.0)
nobody.zip    60 square pieces of background without any animal, from photos of the pet dataset (CC BY-SA 4.0).
              A segmentation network proposed them, and every single one was checked by eye.
stories.txt   Three books in the public domain: S. C. Bryant, Stories to Tell to Children (1918); T. W. Burgess,
              The Adventures of Buster Bear (1920); L. Carroll, Alice's Adventures in Wonderland (1865).
              The last tenth of every book stands at the end of the file, so that it can be held out.
"""
import gzip
import io
import pathlib
import re
import sys
import zipfile

import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data"


def digits(folder):
    read = lambda name, skip: np.frombuffer(gzip.open(folder / name).read(), np.uint8, offset=skip)
    rng, parts = np.random.default_rng(0), {}
    for part, name, total, count in [("train", "train", 60000, 5000), ("test", "t10k", 10000, 1200)]:
        rows = np.sort(rng.choice(total, count, replace=False))
        rng.shuffle(rows)
        parts[part] = read(f"{name}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)[rows]
        parts[part + "_label"] = read(f"{name}-labels-idx1-ubyte.gz", 8)[rows]
    np.savez_compressed(OUT / "digits28.npz", **parts)
    return "digits28.npz"


def nobody(folder):
    pieces = [line.split() for line in NOBODY.strip().splitlines()]
    with zipfile.ZipFile(OUT / "nobody.zip", "w", zipfile.ZIP_STORED) as archive:
        for i, (name, x, y, side) in enumerate(pieces):
            x, y, side = int(x), int(y), int(side)
            photo = Image.open(folder / name).convert("RGB").crop((x, y, x + side, y + side)).resize((128, 128), Image.LANCZOS)
            raw = io.BytesIO()
            photo.save(raw, "JPEG", quality=86)
            archive.writestr(zipfile.ZipInfo(f"{'train' if i < 30 else 'test'}/nobody_{i % 30:03}.jpg"), raw.getvalue())
    return "nobody.zip"


def stories(folder):
    first, last = [], []
    for name in ["bryant-stories", "burgess-busterbrown", "carroll-alice"]:
        text = (folder / f"{name}.txt").read_text(encoding="latin-1").split("]", 1)[1].replace("_", "")
        text = re.sub(r"[^A-Za-z .,;:!?'\"()\n-]", "", text)
        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
        paragraphs = [p for p in paragraphs if p]
        cut = len(paragraphs) * 9 // 10
        first += paragraphs[:cut]
        last += paragraphs[cut:]
    (OUT / "stories.txt").write_text("\n".join(first + last) + "\n")
    return "stories.txt"


# file, left edge, top edge, side in pixels
NOBODY = """
beagle_25.jpg 305 0 184
great_pyrenees_33.jpg 316 0 175
scottish_terrier_168.jpg 303 0 195
Maine_Coon_119.jpg 0 28 194
samoyed_136.jpg 4 115 245
wheaten_terrier_92.jpg 0 0 233
leonberger_46.jpg 0 33 210
leonberger_5.jpg 284 0 208
basset_hound_66.jpg 0 0 235
american_pit_bull_terrier_65.jpg 297 164 201
newfoundland_141.jpg 0 70 219
pomeranian_200.jpg 0 0 184
Sphynx_130.jpg 0 32 232
leonberger_7.jpg 301 0 187
staffordshire_bull_terrier_59.jpg 314 0 179
basset_hound_61.jpg 0 0 232
english_setter_159.jpg 0 20 236
german_shorthaired_172.jpg 0 178 175
keeshond_13.jpg 76 0 193
Sphynx_15.jpg 0 136 171
shiba_inu_44.jpg 281 0 217
shiba_inu_201.jpg 0 0 187
wheaten_terrier_107.jpg 292 0 201
boxer_106.jpg 315 159 184
yorkshire_terrier_8.jpg 304 297 184
wheaten_terrier_102.jpg 181 0 233
wheaten_terrier_55.jpg 267 84 226
saint_bernard_111.jpg 270 196 229
great_pyrenees_105.jpg 294 0 193
english_cocker_spaniel_78.jpg 268 268 223
staffordshire_bull_terrier_130.jpg 0 169 201
Maine_Coon_49.jpg 0 0 233
basset_hound_67.jpg 242 113 217
wheaten_terrier_61.jpg 321 0 170
great_pyrenees_10.jpg 158 0 223
saint_bernard_107.jpg 298 118 201
boxer_150.jpg 313 0 184
german_shorthaired_108.jpg 303 130 195
Sphynx_136.jpg 0 0 195
miniature_pinscher_12.jpg 0 172 184
keeshond_95.jpg 0 0 175
german_shorthaired_61.jpg 317 0 179
staffordshire_bull_terrier_45.jpg 259 0 233
pomeranian_9.jpg 282 0 217
shiba_inu_81.jpg 0 0 210
pomeranian_106.jpg 33 17 217
newfoundland_163.jpg 0 0 186
keeshond_44.jpg 56 199 175
american_pit_bull_terrier_14.jpg 0 0 200
german_shorthaired_13.jpg 0 5 210
saint_bernard_169.jpg 0 151 173
staffordshire_bull_terrier_77.jpg 323 59 175
newfoundland_89.jpg 0 0 225
japanese_chin_92.jpg 0 0 186
scottish_terrier_102.jpg 326 85 171
Egyptian_Mau_116.jpg 259 0 190
english_setter_59.jpg 323 174 175
Russian_Blue_103.jpg 168 177 193
staffordshire_bull_terrier_74.jpg 0 0 179
Bengal_64.jpg 0 186 175
"""

if __name__ == "__main__":
    made = {"digits": digits, "nobody": nobody, "stories": stories}[sys.argv[1]](pathlib.Path(sys.argv[2]))
    print("wrote", made, (OUT / made).stat().st_size, "bytes")
