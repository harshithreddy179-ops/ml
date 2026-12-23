"""Records the experiments behind the laboratory "Borrowed eyes", and packs the small photo collection used by a lesson and a project.

    python3 training/record_borrowed.py <folder with photos of the Oxford-IIIT Pet Dataset> <folder with resnet18-f37072fd.pth>

Photos: Oxford-IIIT Pet Dataset (Parkhi, Vedaldi, Zisserman, Jawahar), CC BY-SA 4.0. The first 60 photos of each of the 37 breeds were
used. File names of cats start with a capital letter, those of dogs with a small one. Network: ResNet-18 of torchvision, trained on ImageNet.

1. "What it sees": 48 photos of six breeds that are not among the 1,000 classes of ImageNet. For each one, the most similar photos by
   pixels (32 x 32 colours) and by the 512 numbers that ResNet-18 gives just before its last layer.
2. "How many photos": cat or dog, learned from 10 to 960 photos in three ways, three times each, tested on 480 other photos.
3. pets.zip: 240 photos to learn from and 200 to test, 128 x 128 pixels.
Writes assets/data/borrowed.json, assets/data/pets.zip and assets/photos/pets.webp. Needs PyTorch, torchvision and Pillow.
"""
import io
import json
import pathlib
import sys
import zipfile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import resnet18

ROOT, PETS = pathlib.Path(__file__).resolve().parent.parent, pathlib.Path(sys.argv[1])
SIDE, SIZES, SEEDS = 128, [10, 20, 50, 100, 200, 500, 960], 3
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
CHOSEN = {"Sphynx": [1, 2, 4, 5, 8, 9, 12, 14], "Bombay": [0, 1, 3, 7, 8, 9, 10, 15], "Abyssinian": [1, 3, 4, 5, 7, 8, 10, 15],
          "shiba_inu": [2, 3, 4, 5, 8, 11, 12, 14], "havanese": [0, 1, 3, 4, 5, 6, 9, 11], "american_bulldog": [0, 2, 4, 5, 6, 7, 11, 15]}
torch.set_num_threads(3)

files = {}
for file in sorted(PETS.glob("*.jpg")):
    files.setdefault(file.stem.rsplit("_", 1)[0], []).append(file)
square = lambda file, side: ImageOps.fit(Image.open(file).convert("RGB"), (side, side), Image.LANCZOS)
tensor = lambda images: torch.stack([torch.tensor(np.array(im)).permute(2, 0, 1) for im in images]).float().div(255).sub(MEAN).div(STD)
is_cat = lambda file: file.name[0].isupper()


def eyes():
    net = resnet18()
    net.load_state_dict(torch.load(pathlib.Path(sys.argv[2]) / "resnet18-f37072fd.pth", weights_only=True))
    return net


def features(images):
    net = eyes().eval()
    net.fc = nn.Identity()
    with torch.no_grad():
        return torch.cat([net(part) for part in tensor(images).split(64)])


def neighbours():
    photos = [files[b][i] for b, rows in CHOSEN.items() for i in rows]
    breeds = np.array([b for b, rows in CHOSEN.items() for _ in rows])
    sheet = Image.new("RGB", (8 * 128, 6 * 128))
    for i, f in enumerate(photos):
        sheet.paste(square(f, 128), (i % 8 * 128, i // 8 * 128))
    sheet.save(ROOT / "assets/photos/pets.webp", quality=72, method=6)
    out = {"breeds": breeds[::8].tolist()}
    pixels = torch.stack([torch.tensor(np.array(square(f, 32))).float().flatten() for f in photos])
    for name, table in [("pixels", -torch.cdist(pixels, pixels)), ("eyes", None)]:
        if table is None:
            z = nn.functional.normalize(features([square(f, 224) for f in photos]), dim=1)
            table = z @ z.T
        table.fill_diagonal_(-1e9)
        near = table.topk(5).indices.numpy()
        out[name] = near.tolist()
        same = breeds[near] == breeds[:, None]
        print(name, f"same breed among the five nearest: {same.mean():.1%}, same animal: {np.mean((near // 24) == (np.arange(48)[:, None] // 24)):.1%}")
    return out


def small_network():
    layers, last = [], 3
    for wide in (16, 32, 64, 128):
        layers += [nn.Conv2d(last, wide, 3, padding=1), nn.BatchNorm2d(wide), nn.ReLU(), nn.MaxPool2d(2)]
        last = wide
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 2))


def vary(x, r):
    """Mirrors half of the photos and moves them by up to 12 pixels, so that the network never sees quite the same photo twice."""
    x = torch.where(torch.rand(len(x), 1, 1, 1, generator=r) < 0.5, x.flip(3), x)
    dy, dx = torch.randint(-12, 13, (2,), generator=r).tolist()
    return torch.roll(x, (dy, dx), (2, 3))


def learn(model, groups, x, y, rounds, r, frozen_norms):
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = rounds * int(np.ceil(len(x) / 20))
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=steps)
    for _ in range(rounds):
        model.train()
        if frozen_norms:
            [m.eval() for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        for rows in torch.randperm(len(x), generator=r).split(20):
            loss = nn.functional.cross_entropy(model(vary(x[rows], r)), y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            plan.step()


def curves():
    learnfrom, test = [f for b in files.values() for f in b[:40]], [f for b in files.values() for f in b[40:]]
    r = np.random.default_rng(0)
    cats, dogs = ([f for f in learnfrom if is_cat(f) == kind] for kind in (True, False))
    judge = [f for f in test if is_cat(f)] + list(r.permutation([f for f in test if not is_cat(f)])[:240])
    images = {f: square(f, SIDE) for f in cats + dogs + judge}
    exam, truth = tensor([images[f] for f in judge]), torch.tensor([int(is_cat(f)) for f in judge])
    seen = features([images[f] for f in cats + dogs])
    row = {f: i for i, f in enumerate(cats + dogs)}
    exam_seen = features([images[f] for f in judge])

    def right(model, x):
        model.eval()
        with torch.no_grad():
            return (torch.cat([model(p) for p in x.split(64)]).argmax(1) == truth).float().mean().item()

    out = {k: [] for k in ("zero", "frozen", "tuned")}
    for n in SIZES:
        scores = {k: [] for k in out}
        for seed in range(SEEDS):
            r, g = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
            torch.manual_seed(seed)
            pick = list(r.permutation(cats)[: n // 2]) + list(r.permutation(dogs)[: n // 2])
            x, y = tensor([images[f] for f in pick]), torch.tensor([int(is_cat(f)) for f in pick])
            model = small_network()
            learn(model, [{"params": model.parameters(), "lr": 3e-3}], x, y, max(12, min(60, 4000 // n)), g, False)
            scores["zero"].append(right(model, exam))
            head, z = nn.Linear(512, 2), seen[[row[f] for f in pick]]
            optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.1)
            for _ in range(300):
                loss = nn.functional.cross_entropy(head(z), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scores["frozen"].append(right(head, exam_seen))
            model = eyes()
            model.fc = nn.Linear(512, 2)
            model.fc.load_state_dict(head.state_dict())
            body = [p for name, p in model.named_parameters() if not name.startswith("fc")]
            learn(model, [{"params": body, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 1e-3}], x, y, max(4, min(15, 600 // n)), g, True)
            scores["tuned"].append(right(model, exam))
        for k in out:
            out[k].append([round(v, 4) for v in scores[k]])
        print(n, {k: f"{np.mean(v):.3f}" for k, v in scores.items()}, flush=True)
    return {"sizes": SIZES, "test": len(judge), **out}


def pack():
    r = np.random.default_rng(1)
    with zipfile.ZipFile(ROOT / "assets/data/pets.zip", "w", zipfile.ZIP_STORED) as archive:
        for part, begin, end, count in [("train", 0, 40, 120), ("test", 40, 60, 100)]:
            for kind in ("cat", "dog"):
                pool = [f for b in files.values() for f in b[begin:end] if is_cat(f) == (kind == "cat")]
                for i, f in enumerate(r.permutation(pool)[:count]):
                    data = io.BytesIO()
                    square(f, SIDE).save(data, "JPEG", quality=80, optimize=True)
                    archive.writestr(zipfile.ZipInfo(f"{part}/{kind}_{i:03}.jpg"), data.getvalue())
        archive.writestr(zipfile.ZipInfo("LICENSE.txt"), "Photos from the Oxford-IIIT Pet Dataset by O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar,\nhttps://www.robots.ox.ac.uk/~vgg/data/pets/ , licensed under CC BY-SA 4.0. Cut to squares and made smaller.\n")
    print("pets.zip", (ROOT / "assets/data/pets.zip").stat().st_size, "bytes")


if __name__ == "__main__":
    pack()
    out = neighbours()
    out["curves"] = curves()
    (ROOT / "assets/data/borrowed.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
