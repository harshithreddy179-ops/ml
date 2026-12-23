"""Records what CLIP sees in photographs of cats and dogs. For the laboratory "Pictures and sentences".

    python3 training/record_pairs.py <folder with the photographs of the Oxford-IIIT Pet Dataset>

Photographs: O. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, Oxford-IIIT Pet Dataset, CC BY-SA 4.0 (60 of each of the 37 breeds were used).
Model: CLIP ViT-B/32 (A. Radford and others, OpenAI, 2021, MIT licence), from the Hugging Face hub.
Every photograph and every sentence becomes an arrow with 512 numbers. The page needs only the cosines between them.
Writes assets/data/pairs.json, pairs.bin (one byte for each cosine) and assets/photos/forty.webp. Needs PyTorch, transformers and Pillow.
"""
import json
import pathlib
import sys

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = pathlib.Path(__file__).resolve().parent.parent / "assets"
NAME, SIDE, ACROSS = "openai/clip-vit-base-patch32", 176, 8
PHOTOS = """keeshond_13 pomeranian_47 saint_bernard_111 leonberger_100 basset_hound_68 shiba_inu_170 saint_bernard_29 german_shorthaired_161
staffordshire_bull_terrier_49 boxer_161 yorkshire_terrier_170 boxer_75 newfoundland_169 keeshond_17 scottish_terrier_45 boxer_184
chihuahua_55 samoyed_136 yorkshire_terrier_1 miniature_pinscher_87 Abyssinian_32 Birman_52 Russian_Blue_81 British_Shorthair_101
Egyptian_Mau_70 Siamese_160 Bengal_75 Abyssinian_155 Bombay_153 Bombay_31 British_Shorthair_88 Egyptian_Mau_51
Siamese_183 Maine_Coon_47 Bengal_51 Abyssinian_105 Persian_118 Egyptian_Mau_62 Sphynx_36 Bengal_123""".split()
WHO = ["a dog", "a cat", "a puppy", "a kitten", "an animal", "two cats"]
HOW = ["", "black", "white", "grey", "orange", "brown", "spotted", "small", "big", "young", "old", "sleeping", "happy", "angry", "funny", "wet"]
WHERE = ["", "on a beach", "in the snow", "in the water", "on the grass", "in autumn leaves", "in a cardboard box", "in a sink", "in a basket", "in a car", "on a sofa", "on a bed", "on a chair", "on the stairs", "at a window", "at a computer", "on a piano",
         "with a ball", "with a toy", "with a stick", "with its tongue out", "eating from a bowl", "jumping", "yawning", "without a ball", "that is not in a box"]
FORMS = [("{}", "only the name"), ("a photo of a {}.", "a photo of a …"), ("a photo of a {}, a type of pet.", "a photo of a …, a type of pet"), ("a drawing of a {}.", "a drawing of a …")]


def unit(v):
    v = v if torch.is_tensor(v) else v.pooler_output
    return v / v.norm(dim=1, keepdim=True)


if __name__ == "__main__":
    model, read = CLIPModel.from_pretrained(NAME).eval(), CLIPProcessor.from_pretrained(NAME)
    files = sorted(pathlib.Path(sys.argv[1]).glob("*.jpg"))
    kept = pathlib.Path(sys.argv[1]).parent / "clip-photos.pt"                       # reading 2,220 photographs takes some minutes, so the result is kept
    if not kept.exists():
        with torch.no_grad():
            torch.save(torch.cat([unit(model.get_image_features(**read(images=[Image.open(f).convert("RGB") for f in files[i:i + 32]], return_tensors="pt"))) for i in range(0, len(files), 32)]), kept)
    photos, scale = torch.load(kept, weights_only=True), model.logit_scale.exp().item()

    def words(lines):
        with torch.no_grad():
            return torch.cat([unit(model.get_text_features(**read(text=lines[i:i + 256], padding=True, return_tensors="pt"))) for i in range(0, len(lines), 256)])

    # 1. which breed? The names alone are the classifier; nothing was trained for this
    breed = [f.stem.rsplit("_", 1)[0] for f in files]
    names = sorted(set(breed), key=str.lower)
    said = [n.replace("_", " ") for n in names]
    truth, forms, best = torch.tensor([names.index(b) for b in breed]), [], None
    chosen = torch.tensor([next(i for i, f in enumerate(files) if f.stem == p) for p in PHOTOS])
    for pattern, label in FORMS:
        score = photos @ words([pattern.format(n) for n in said]).T
        right = (score.argmax(1) == truth).float().mean().item()
        cats = torch.tensor([n[0].isupper() for n in names])
        kind = (cats[score.argmax(1)] == cats[truth]).float().mean().item()
        chance = (score[chosen] * scale).softmax(1)
        top = chance.topk(4)
        forms.append({"label": label, "right": round(right, 3), "kind": round(kind, 3), "top": [[[i, round(p, 3)] for i, p in zip(a, b)] for a, b in zip(top.indices.tolist(), top.values.tolist())]})
        print(f"{label:34} breed {right:.3f}, cat or dog {kind:.3f}")
    # 2. sentences
    line = lambda who, how, where: ("a photo of " + (who if not how else {"a": "an" if how[0] in "aou" else "a", "an": "an" if how[0] in "aou" else "a", "two": "two"}[who.split()[0]] + f" {how} {who.split()[1]}") + (f" {where}" if where else "") + ".")
    lines = [line(a, b, c) for a in WHO for b in HOW for c in WHERE]
    cos = words(lines) @ photos[chosen].T
    low, high = cos.min().item(), cos.max().item()
    (ROOT / "data" / "pairs.bin").write_bytes(((cos - low) / (high - low) * 255).round().to(torch.uint8).numpy().tobytes())
    print(len(lines), "sentences, cosines from", round(low, 3), "to", round(high, 3))
    for q in ["a photo of a dog with a ball.", "a photo of a dog without a ball.", "a photo of a cat in a cardboard box.", "a photo of a cat that is not in a box.", "a photo of two cats.", "a photo of an orange cat."]:
        order = cos[lines.index(q)].argsort(descending=True)[:6].tolist()
        print(q, [PHOTOS[i] for i in order])
    # 3. the photographs as one picture
    sheet = Image.new("RGB", (ACROSS * SIDE, len(PHOTOS) // ACROSS * SIDE))
    for n, name in enumerate(PHOTOS):
        im = Image.open(pathlib.Path(sys.argv[1]) / f"{name}.jpg").convert("RGB")
        s = min(im.size)
        left, top = (im.width - s) // 2, (im.height - s) // 2                         # the middle square is all that CLIP sees
        sheet.paste(im.crop((left, top, left + s, top + s)).resize((SIDE, SIDE), Image.LANCZOS), (n % ACROSS * SIDE, n // ACROSS * SIDE))
    sheet.save(ROOT / "photos" / "forty.webp", quality=74, method=6)
    out = {"model": "CLIP ViT-B/32", "scale": round(scale, 2), "side": SIDE, "across": ACROSS, "who": WHO, "how": HOW, "where": WHERE, "low": round(low, 4), "high": round(high, 4), "breeds": [n.replace("_", " ") for n in names], "truth": truth[chosen].tolist(), "tested": len(files), "forms": forms}
    (ROOT / "data" / "pairs.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("wrote pairs.json, pairs.bin and forty.webp", (ROOT / "photos" / "forty.webp").stat().st_size, "bytes")
