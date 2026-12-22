"""Runs a real detector and a real segmentation model on five photographs and records what they say before any clean-up.

    python3 training/record_objects.py <folder with pet photographs> <folder with their trimaps> <folder with PyTorch weights>

Photographs and outlines: Oxford-IIIT Pet Dataset (O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar), CC BY-SA 4.0.
Models: SSDlite320 MobileNetV3 and LRASPP MobileNetV3 from torchvision, trained on COCO. The boxes in TRUTH were marked by hand for this site.
Writes assets/data/scenes.json and assets/photos/*.webp. Needs PyTorch, torchvision and Pillow.
"""
import base64
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor

SITE = pathlib.Path(__file__).resolve().parent.parent / "assets"
photos, outlines, weights = (pathlib.Path(p) for p in sys.argv[1:4])
SCENES = {"dogs": ("Three dogs", "saint_bernard_78"), "cats": ("Two cats, one chair", "Bengal_44"), "laptop": ("Cat and laptop", "Egyptian_Mau_70"), "kittens": ("Two kittens", "Abyssinian_104")}
TRUTH = {"dogs": [("dog", 1, 150, 385, 368), ("dog", 288, 28, 482, 206), ("dog", 30, 78, 140, 190)], "cats": [("cat", 137, 100, 330, 233), ("cat", 352, 297, 478, 374), ("chair", 97, 12, 366, 374)],
         "laptop": [("cat", 18, 138, 420, 328), ("laptop", 150, 3, 412, 328)], "kittens": [("cat", 12, 108, 424, 304), ("cat", 345, 54, 580, 218)]}
MASKS = {"laptop": ("Cat on a laptop", "Egyptian_Mau_70", "cat"), "kitchen": ("Dog in a kitchen", "english_setter_159", "dog")}

finder = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, nms_thresh=1.0, score_thresh=0.05, detections_per_img=2000)
finder.load_state_dict(torch.load(weights / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth", weights_only=True))
painter = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
painter.load_state_dict(torch.load(weights / "lraspp_mobilenet_v3_large-d234d4ea.pth", weights_only=True))
finder.eval(), painter.eval()
names = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta["categories"]
classes, prepare = LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1.meta["categories"], LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1.transforms()
text = lambda a: base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


def load(name, key):
    picture = Image.open(photos / f"{name}.jpg").convert("RGB")
    picture.resize((500, round(500 * picture.height / picture.width)), Image.LANCZOS).save(SITE / "photos" / f"{key}.webp", quality=68, method=6)
    return picture


out = {"about": "Recorded by training/record_objects.py", "scenes": [], "masks": []}
with torch.inference_mode():
    for key, (title, name) in SCENES.items():
        picture = load(name, key)
        wide, found = picture.width, finder([to_tensor(picture)])[0]
        size = lambda b: [round(1000 * float(v) / wide) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1])]     # in thousandths of the width
        boxes = [[names[k], round(float(s), 2), *size(b)] for b, s, k in zip(found["boxes"], found["scores"], found["labels"])]
        out["scenes"].append({"id": key, "name": title, "tall": round(1000 * picture.height / wide), "truth": [[t[0], *size(t[1:])] for t in TRUTH[key]], "boxes": boxes})
        print(title, len(boxes), "boxes before any clean-up")
    for key, (title, name, kind) in MASKS.items():
        picture = load(name, key)
        w, h = 125, round(125 * picture.height / picture.width)
        chance = torch.nn.functional.interpolate(painter(prepare(picture)[None])["out"].softmax(1), (h, w), mode="bilinear")[0, classes.index(kind)]
        trimap = np.asarray(Image.open(outlines / f"{name}.png").resize((w, h), Image.NEAREST))              # 1 pet, 2 background, 3 unsure rim
        out["masks"].append({"id": key, "name": title, "kind": kind, "w": w, "h": h, "chance": text((chance.numpy() * 255).round()), "truth": text(trimap)})
        sure, says = trimap != 3, chance.numpy() > 0.5
        print(title, "overlap", round(((trimap == 1) & says & sure).sum() / (((trimap == 1) | says) & sure).sum(), 3))
(SITE / "data" / "scenes.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
print("wrote scenes.json", (SITE / "data" / "scenes.json").stat().st_size, "bytes;", {p.name: p.stat().st_size for p in (SITE / "photos").iterdir()})
