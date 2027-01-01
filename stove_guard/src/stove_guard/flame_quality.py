"""Train-only quality calibration for fused detection confidence. No image or filename features."""
import numpy as np

from .flame_views import matrix


def features(pred, views):
    """Size, per-view confidence, and localization stability in common pixel coordinates."""
    n = len(pred)
    scores = np.zeros((n, len(views)), np.float32)
    overlaps = np.zeros_like(scores)
    for k, view in enumerate(views):
        if not len(view):
            continue
        ov = matrix(pred, view)
        choice = np.argmax(ov, axis=1)
        best = ov[np.arange(n), choice]
        valid = best >= .5
        scores[:, k] = view[choice, 4] * valid
        overlaps[:, k] = best * valid
    w, h = np.maximum(pred[:, 2:4] - pred[:, :2], 1.).T
    result = [pred[:, 4], np.sqrt(pred[:, 4]), np.log(w), np.log(h), np.log(w/h)]
    for idx in (slice(None), slice(0, 4), slice(4, 8)):
        c, v = scores[:, idx], overlaps[:, idx]
        total = np.maximum(c.sum(axis=1), 1e-7)
        mean = (v*c).sum(axis=1) / total
        result.extend([c.mean(axis=1), c.max(axis=1), c.min(axis=1), c.std(axis=1), (c > .1).mean(axis=1),
                       mean, np.sqrt((c*(v-mean[:, None])**2).sum(axis=1) / total), (v*c).mean(axis=1)])
    return np.stack(result, axis=1).astype(np.float32)


def adjust(pred, quality, amount):
    result = pred.copy()
    result[:, 4] = pred[:, 4] ** (1.-amount) * quality.clip(.001, 1.) ** amount
    return result[np.argsort(-result[:, 4], kind="stable")]
