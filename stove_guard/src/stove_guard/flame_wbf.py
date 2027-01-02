"""Shared normalized box fusion for offline evaluation and live inference."""
import numpy as np


def iou(a, b):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:4], b[:, 2:4])
    inter = np.maximum(hi - lo, 0).prod(axis=-1)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b - inter, 1e-12)


def fuse(sources, weights, method="WBF", threshold=.55):
    """One vote per source per cluster. Inputs are normalized xyxy plus confidence."""
    counts = list(map(len, sources))
    if not sum(counts):
        return np.empty((0, 5))
    ids = np.repeat(np.arange(len(sources)), counts)
    boxes = np.concatenate(sources).astype(float)
    mass = boxes[:, 4] * np.asarray(weights)[ids]
    order = np.argsort(-mass, kind="stable")
    boxes, ids, mass = boxes[order], ids[order], mass[order]
    result = np.zeros_like(boxes)
    if method == "WNMS":
        # Fixed seed clusters; score remains the top calibrated confidence.
        active = np.ones(len(boxes), dtype=bool)
        n = 0
        for j in range(len(boxes)):
            if not active[j]:
                continue
            idx = np.flatnonzero(active)
            group = idx[iou(boxes[j:j+1], boxes[idx])[0] >= threshold]
            if not len(group):
                continue
            active[group] = False
            votes = group[np.unique(ids[group], return_index=True)[1]]
            result[n, :4] = np.average(boxes[votes, :4], axis=0, weights=mass[votes])
            result[n, 4] = mass[j] / max(weights)
            n += 1
        return result[:n]
    if method != "WBF":
        raise ValueError(method)
    # Match against moving centroids. A missing vote contributes zero confidence.
    used = np.zeros((len(boxes), len(weights)), dtype=bool)
    n = 0
    for j, source in enumerate(ids):
        idx = np.flatnonzero(~used[:n, source])
        k = n
        if idx.size:
            overlaps = iou(boxes[j:j+1], result[idx])[0]
            best = int(overlaps.argmax())
            if overlaps[best] >= threshold:
                k = idx[best]
        if k == n:
            n += 1
        used[k, source] = True
        old = result[k, 4]
        result[k, :4] = (result[k, :4] * old + boxes[j, :4] * mass[j]) / (old + mass[j])
        result[k, 4] += mass[j]
    result[:n, 4] /= sum(weights)
    return result[:n]


def predict_em(frame, models, device, conf):
    """E then M, each voting once for base, mirror and large, in frozen order."""
    import cv2
    import torch

    sources = []
    mirror = cv2.flip(frame, 1)
    for model in models:
        for size, images in ((640, [frame, mirror]), (800, [frame])):
            results = model.predict(images, imgsz=size, device=device, rect=False, half=False,
                                    conf=.001, iou=.70, max_det=300, verbose=False, save=False)
            for index, (_, result) in enumerate(zip(images, results, strict=True)):
                boxes = result.boxes
                arr = torch.cat((boxes.xyxyn, boxes.conf[:, None]), dim=1).cpu().numpy()
                if index == 1:
                    arr[:, [0, 2]] = 1 - arr[:, [2, 0]]
                sources.append(arr)
    merged = fuse(sources, [1] * 6)
    h, w = frame.shape[:2]
    merged[:, :4] *= (w, h, w, h)
    return [(0, float(row[4]), tuple(row[:4].tolist()))
            for row in merged[np.argsort(-merged[:, 4], kind="stable")[:300]] if row[4] >= conf]
