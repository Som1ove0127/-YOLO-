import pytest

from stove_guard.inference import detections_from_result, names_by_id, resolve_class_ids


class _Value:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Coordinates:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Box:
    cls = _Value(0)
    conf = _Value(0.92)
    xyxy = [_Coordinates([10.0, 20.0, 60.0, 100.0])]


class _Result:
    boxes = [_Box()]


def test_resolve_class_ids_accepts_ultralytics_dict_and_casefolds_names():
    assert resolve_class_ids({0: "Flame", 1: "Person"}) == {"flame": 0, "person": 1}


def test_resolve_class_ids_fails_for_coco_weights_without_flame():
    with pytest.raises(ValueError, match="missing required class.*flame"):
        resolve_class_ids({0: "person", 1: "bicycle"})


def test_detections_from_result_converts_selected_boxes():
    names = names_by_id({0: "flame"})

    detections = detections_from_result(_Result(), names)

    assert len(detections) == 1
    assert detections[0].class_name == "flame"
    assert detections[0].confidence == 0.92
    assert detections[0].xyxy == (10.0, 20.0, 60.0, 100.0)


def test_empty_ultralytics_boxes_are_a_valid_empty_result():
    class EmptyResult:
        boxes = None

    assert detections_from_result(EmptyResult(), {}) == []
