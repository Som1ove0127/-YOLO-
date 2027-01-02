"""Conservative box fusion for repeated views of a single-class detector."""
import numpy as np


def matrix(a, b):
    left = np.maximum(a[:, None, :2], b[:, :2])
    right = np.minimum(a[:, None, 2:4], b[:, 2:4])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    areas = (a[:, 2:4] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return intersection / (areas - intersection + 1e-7)


def combine(raw, *views):
    """Input N×5 XYXY-confidence arrays in common coordinates, sorted by score.

    Require an anchor in the original frame. Each auxiliary detection can support
    only one anchor, and every missing view contributes a zero confidence vote.
    """
    if not views:
        raise ValueError("Requires at least one auxiliary view")
    merged = raw.copy()
    votes = np.ones((len(raw), 1), dtype=np.float32)
    for view in views:
        if not len(view):
            continue
        overlap = matrix(raw, view)
        for i in range(len(raw)):
            j = overlap[i].argmax()
            if overlap[i, j] >= .5:
                merged[i] += view[j]
                votes[i] += 1
                overlap[:, j] = -1
    merged[:, :4] /= votes
    merged[:, 4] /= 1 + len(views)
    return merged[np.argsort(-merged[:, 4], kind="stable")]


def augmented_outputs(images, infer, postprocess, *, multiscale, extended=False):
    """Run the mirrored view and optional scale probes on the same padded input tensor."""
    import torch.nn.functional as functional

    height, width = images.shape[-2:]
    result = [postprocess(infer(images.flip(3)))]
    for pred in result[0]:
        coords = pred["bboxes"]
        coords[:, [0, 2]] = width - coords[:, [2, 0]]
    if multiscale:
        for scale in ((.8, 1.2, 1.45) if extended else (.8, 1.2)):
            h, w = (max(32, round(dim * scale / 32) * 32) for dim in (height, width))
            resized = functional.interpolate(images, (h, w), mode="bilinear", align_corners=False)
            view = postprocess(infer(resized))
            for pred in view:
                coords = pred["bboxes"]
                coords[:, [0, 2]] *= width / w
                coords[:, [1, 3]] *= height / h
            result.append(view)
            if extended:
                mirrored = postprocess(infer(resized.flip(3)))
                for pred in mirrored:
                    coords = pred["bboxes"]
                    coords[:, [0, 2]] = (w - coords[:, [2, 0]]) * (width / w)
                    coords[:, [1, 3]] *= height / h
                result.append(mirrored)
    return result


def consensus(raw, *views, agreement=True, minimum=0.0):
    """Fuse all detector views. At most one vote per view contributes to any cluster."""
    if not views:
        raise ValueError("Requires at least one auxiliary view")
    boxes = np.vstack((raw, *views))
    tags = np.concatenate([np.full(len(v), i) for i, v in enumerate([raw, *views])])
    # Compute only the seed rows needed for deployment. Keep low-scoring
    # support boxes: removing them before clustering would change coordinates.
    overlap = None if minimum else matrix(boxes, boxes)
    active = np.ones(len(boxes), dtype=bool)
    merged = []
    for i in np.argsort(-boxes[:, 4]):
        if not active[i]:
            continue
        # All remaining votes are <= the seed and agreement never increases
        # the mean. The margin protects the boundary against float32 rounding.
        if boxes[i, 4] < minimum - 1e-5:
            break
        row = matrix(boxes[i:i+1], boxes)[0] if overlap is None else overlap[i]
        indices = [i]
        for j in range(len(views) + 1):
            if j == tags[i]:
                continue
            mask = active & (tags == j) & (row >= .5)
            if mask.any():
                indices.append(np.argmax(mask * row))
        active[indices] = False
        match = boxes[indices]
        avg = np.average(match, weights=match[:, 4], axis=0)
        avg[4] = match[:, 4].sum() / (1 + len(views))
        if agreement:
            avg[4] *= row[indices].mean()
        merged.append(avg)
    return np.array(sorted(merged, key=lambda x: -x[4])[:300], dtype=np.float32).reshape(-1, 5)


def paired_views(images, secondary, postprocess):
    """Reuse the same four input transforms with a second detector."""
    return [postprocess(secondary(images)), *augmented_outputs(images, secondary, postprocess, multiscale=True)]


def weighted_consensus(*arrays):
    """Four views per model. Give each primary view a double vote without rerunning it."""
    if len(arrays) != 8:
        raise ValueError("Expected four views for each checkpoint")
    return consensus(*arrays[:4], *arrays)


def triple_consensus(*arrays):
    """Use E twice, I and J once each, with four actual forward passes per detector."""
    if len(arrays) != 12:
        raise ValueError("Expected four views for each of three checkpoints")
    return consensus(*arrays[:4], *arrays)


def secondary_model(path, device):
    from ultralytics.nn.autobackend import AutoBackend
    model = AutoBackend(model=str(path), device=device, fp16=False, verbose=False).eval()
    if len(model.names) != 1 or model.names[0].casefold() not in {"fire", "flame"}:
        raise ValueError("Expected a single flame class")
    return model


def image_predictor(helpers=(), *, equal=False):
    """Lazy import. Process one frame at a time with single-class PyTorch models."""
    if len(helpers) not in ((2, 3) if equal else (0, 1, 2)):
        raise ValueError("Unsupported image ensemble")
    import torch
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import nms

    class FlameViews(DetectionPredictor):
        def pre_transform(self, im):
            # Validation uses half a stride of extra padding on each side of 640-square images.
            # Add this border explicitly and undo it before mapping back to the original photo.
            return [np.pad(x, ((16, 16), (16, 16), (0, 0)), constant_values=114)
                    for x in super().pre_transform(im)]

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            if len(self.model.names) != 1 or img.shape[0] != 1:
                raise ValueError("Expected one flame class and one image")

            def decode(output):
                results = nms.non_max_suppression(output, .001, .70, max_det=300)
                return [{"bboxes": result[:, :4], "conf": result[:, 4]} for result in results]

            def array(view):
                item = view[0]
                return torch.cat((item["bboxes"], item["conf"][:, None]), dim=1).float().cpu().numpy()

            views = augmented_outputs(img, self.model, decode, multiscale=True)
            if not hasattr(self, "_helpers"):
                self._helpers = [secondary_model(path, img.device) for path in helpers]
            for model in self._helpers:
                views.extend(paired_views(img, model, decode))
            merge = consensus if equal else (consensus, weighted_consensus, triple_consensus)[len(self._helpers)]
            options = {"minimum": self.args.conf} if merge is consensus else {}
            merged = merge(array(decode(preds)), *(array(v) for v in views), **options)
            merged = merged[merged[:, 4] >= self.args.conf]
            rows = torch.as_tensor(merged, device=img.device)
            rows = torch.cat((rows, torch.zeros_like(rows[:, :1])), 1)
            rows[:, :4] -= 16
            return self.construct_results([rows], img[:, :, 16:-16, 16:-16], orig_imgs)

    return FlameViews
