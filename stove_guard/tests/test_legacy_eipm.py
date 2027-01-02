import numpy as np

from scripts.compare_legacy_eipm import matched_targets


def test_matched_targets_keeps_image_identity_and_counts_duplicates():
    labels = [np.array([[0., 0., 1., 1.]]), np.empty((0, 4)), np.array([[0., 0., 1., 1.]])]
    box = np.array([[0., 0., 1., 1., .6]])
    preds = [np.vstack([box, box]), box, np.empty((0, 5))]
    hits, fp = matched_targets(preds, labels, .6)
    assert hits == {(0, 0)}
    assert fp == 2
    assert matched_targets(preds, labels, .7) == (set(), 0)


def test_ranked_detections_match_highest_available_iou():
    labels = [np.array([[0., 0., .7, 1.], [.3, 0., 1., 1.]])]
    preds = [np.array([[.1, 0., .8, 1., .6], [0., 0., .7, 1., .9]])]
    assert matched_targets(preds, labels, .5) == ({(0, 0), (0, 1)}, 0)
