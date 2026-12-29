from stove_guard.detection_evaluation import iou, match_boxes


def test_iou_handles_empty_boxes():
    assert iou([0,0,1,1], [0,0,1,1]) == 1
    assert iou([0,0,0,0], [0,0,0,0]) == 0
    assert iou([0,0,1,1], [2,2,3,3]) == 0


def test_duplicate_predictions_cannot_both_match_one_target():
    p = dict(xyxy=[0,0,10,10], confidence=.8)
    result = match_boxes([p,p], [dict(xyxy=[0,0,10,10],source_class='gas')])
    assert (result['tp'],result['fp'],result['fn']) == (1,1,0)


def test_misses_and_false_positives_and_empty_inputs():
    result=match_boxes([dict(xyxy=[0,0,1,1],confidence=.9)], [dict(xyxy=[8,8,9,9])])
    assert (result['tp'],result['fp'],result['fn']) == (0,1,1)
    assert match_boxes([],[])['tp'] == 0
