"""Train a local box regressor on jittered E training crops. Score frozen proposals separately."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import flame_focus as focus, flame_ab as ab, flame_precision as scores
else:
    import flame_focus as focus
    import flame_ab as ab
    import flame_precision as scores

from stove_guard.flame_views import consensus

ROOT = ab.ROOT / "outputs/flame_precision_0101"
SEED = 42
EPOCHS = 50
BATCH = 64
SPAN = 2.0


def network():
    layers = []
    prev = 3
    for channels in (24, 32, 48, 64):
        layers.extend([nn.Conv2d(prev, channels, 3, 2, 1, bias=False), nn.BatchNorm2d(channels), nn.SiLU(),
                       nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels), nn.SiLU()])
        prev = channels
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*4*6, 128), nn.SiLU(), nn.Linear(128, 4))


def extract(image, center, wh, factor, shape):
    # Sample in pixel-centre coordinates. No annotation graphics or masks enter the crop.
    step = wh * factor / shape
    start = center - wh * factor / 2 + step / 2 - .5
    mat = np.column_stack((np.diag(step), start))
    return cv2.warpAffine(image, mat, shape, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def train(out):
    cv2.setNumThreads(1)
    manifest = focus.verify()["recover"]
    out.mkdir(parents=True, exist_ok=False)
    crops = []
    for path in ab.images(focus.DATA / "recover/images"):
        labels = ab.label(path).read_text(encoding="utf-8-sig").splitlines()
        if not any(s.strip() for s in labels):
            continue
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        for row in labels:
            if not row.strip():
                continue
            x, y, w, h = map(float, row.split()[1:])
            dims = np.array(image.shape[:2][::-1])
            crops.append((image, dims*[x, y], dims*[w, h]))
    if len(crops) != manifest[2]:
        raise ValueError("Training box count changed")
    torch.manual_seed(SEED)
    device = "cuda"
    net = network().to(device)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    losses = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        for idx in np.array_split(rng.permutation(len(crops)), int(np.ceil(len(crops)/BATCH))):
            n = len(idx)
            offset = rng.normal(0., .105, size=(n, 2)).clip(-.21, .21)
            scale = np.exp(rng.normal(0., .19, size=(n, 2)).clip(-.38, .38))
            patches = []
            for k, i in enumerate(idx):
                image, center, size = crops[i]
                patches.append(extract(image, center + offset[k]*size, size*scale[k], SPAN, (96, 64)))
            batch = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).to(device).float()
            offset = torch.as_tensor(offset, device=device, dtype=torch.float32)
            scale = torch.as_tensor(scale, device=device, dtype=torch.float32)
            batch = batch * (.75 + .5 * torch.rand(n, 1, 1, 1, device=device))
            y = torch.cat(((-.5-offset)/scale + .5, (.5-offset)/scale - .5), 1)
            loss = F.smooth_l1_loss(net(batch / 127.5 - 1.), y*8, beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * n
        schedule.step()
        losses.append(float(total) / len(crops))
        if (epoch + 1) % 5 == 0:
            print(epoch+1, losses[-1], flush=True)
    torch.save(net.state_dict(), out / "refiner.pt")
    ab.save(out / "training.json", dict(train=manifest, seed=SEED, epochs=EPOCHS, batch=BATCH, losses=losses,
                                       sha256=ab.sha(out / "refiner.pt")))

@torch.inference_mode()
def evaluate(out):
    training = json.loads((out / "training.json").read_bytes())
    if training["sha256"] != ab.sha(out / "refiner.pt") or training["train"] != focus.verify()["recover"]:
        raise ValueError("Unexpected training data or checkpoint")
    net = network()
    net.load_state_dict(torch.load(out / "refiner.pt", map_location="cpu", weights_only=True))
    net.eval()
    base = ROOT / "multi/recover_640"
    metadata = json.loads((base / "meta.json").read_bytes())
    if (metadata["boxes_sha256"] != ab.sha(base / "boxes.json") or metadata["split_sha256"] != ab.SPLITS["dev"][3]
            or metadata["sha256"] != ab.sha(focus.RUN / "recover/weights/best.pt")):
        raise ValueError("Unexpected proposals")
    rows = json.loads((base / "boxes.json").read_bytes())
    if {r["name"] for r in rows} != {p.name for p in ab.images(focus.BASE / "dev/images")}:
        raise ValueError("Unexpected image names")
    variants = {k: [] for k in (0., .5, 1., "stability", "weighted")}
    for row in rows:
        pred = consensus(*(np.asarray(arr, dtype=np.float32).reshape(-1, 5)
                           for arr in (row["raw"], row["flip"], *row["scales"])))
        pred = pred[pred[:, 4] >= .001]
        delta = np.zeros_like(pred)
        quality = np.ones(len(pred), dtype=np.float32)
        if len(pred):
            path = focus.BASE / "dev/images" / row["name"]
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image.shape[:2] != (640, 640):
                raise ValueError("Expected 640 square development input")
            image = cv2.copyMakeBorder(image, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            sides = np.maximum(pred[:, 2:4] - pred[:, :2], 1.)
            centers = (pred[:, 2:4] + pred[:, :2]) * .5
            patches = np.stack([extract(image, c, s, SPAN, (96, 64)) for c, s in zip(centers, sides)])
            tensor = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 127.5 - 1.
            a, b = net(torch.cat([tensor, tensor.flip(3)])).chunk(2)
            b = b[:, [2, 1, 0, 3]] * torch.tensor([-1., 1., -1., 1.])
            # Reduce confidence for inconsistent localizations without changing the AP threshold.
            quality = torch.exp(-((a-b).abs().mean(1) + (a+b).abs().mean(1)) / 8.).numpy()
            delta[:, :4] = ((a+b)/16).clamp(-.25, .25).numpy() * np.tile(sides, (1, 2))
        for strength, items in variants.items():
            amount = strength if isinstance(strength, float) else .25 if strength == "weighted" else 0.
            adjusted = pred + amount * delta
            if isinstance(strength, str):
                adjusted[:, 4] *= quality
            if amount:
                adjusted[:, :4] = adjusted[:, :4].clip(0, 672)
            items.append(dict(row, raw=adjusted))
    metrics = {}
    for strength, items in variants.items():
        result = scores.run(items, "raw")
        metrics[str(strength)] = {k: result[k] for k in ("map50", "map75", "map50_95", "ap_by_iou")}
        print(strength, result["map50"], result["map75"], result["map50_95"], flush=True)
    ab.save(out / "quality.json", dict(proposals=metadata, model=training["sha256"], results=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    (train if args.action == "train" else evaluate)(args.out)
