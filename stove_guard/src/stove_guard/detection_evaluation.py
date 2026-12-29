"""Fixed-threshold, one-to-one bounding-box evaluation (not mAP)."""


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.


def match_boxes(predictions, targets, threshold=.5):
    """Predictions have xyxy and confidence. Targets have xyxy and source_class."""
    unmatched = set(range(len(targets)))
    matches = []
    for pred in sorted(predictions, key=lambda p: p['confidence'], reverse=True):
        candidate = max(unmatched, key=lambda j: iou(pred['xyxy'], targets[j]['xyxy']), default=None)
        if candidate is not None and iou(pred['xyxy'], targets[candidate]['xyxy']) >= threshold:
            matches.append(candidate)
            unmatched.remove(candidate)
    return dict(tp=len(matches), fp=len(predictions)-len(matches), fn=len(unmatched),
                matched_target_indices=matches, missed_target_indices=sorted(unmatched))
