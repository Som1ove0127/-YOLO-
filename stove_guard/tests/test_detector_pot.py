import numpy as np

from stove_guard.detector import DetectorConfig, StoveDetector


class _Backend:
    def __init__(self, label: str, rows=()):
        self.label = label
        self.rows = list(rows)

    def class_name(self, class_id: int) -> str:
        return self.label if class_id == 2 else str(class_id)

    def predict(self, frame, conf: float):
        return self.rows


class _NamedBackend:
    def __init__(self, names, rows=()):
        self.class_names = names
        self.rows = list(rows)

    def predict(self, frame, conf: float):
        return self.rows


def test_non_custom_backend_reports_pot_unknown():
    detector = StoveDetector(DetectorConfig(use_flame_heuristic=False), backend=_Backend("bird"))
    detector._mode = "coco"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.pot_present is None
    assert result.as_dict()["pot_present"] is None


def test_custom_backend_with_explicit_pot_class_reports_absence():
    detector = StoveDetector(DetectorConfig(use_flame_heuristic=False), backend=_Backend("pot"))
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.pot_present is False


def test_custom_backend_with_pot_detection_reports_presence():
    detector = StoveDetector(
        DetectorConfig(use_flame_heuristic=False),
        backend=_Backend("pot", [(2, 0.9, (10.0, 10.0, 50.0, 50.0))]),
    )
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.pot_present is True
    assert result.pot_confidence == 0.9


def test_named_flame_model_uses_its_class_names_and_separate_person_backend():
    flame = _NamedBackend(
        {0: "flame", 1: "flame-reflection", 2: "no-flame"},
        [(0, 0.91, (20.0, 20.0, 50.0, 50.0)), (1, 0.99, (30.0, 30.0, 60.0, 60.0))],
    )
    person = _NamedBackend({0: "person"}, [(0, 0.88, (5.0, 5.0, 45.0, 75.0))])
    detector = StoveDetector(
        DetectorConfig(use_flame_heuristic=False),
        backend=flame,
        person_backend=person,
    )
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.flame_present is True
    assert result.flame_confidence == 0.91
    assert result.person_present is True
    assert result.person_confidence == 0.88
    assert {box.label for box in result.boxes} == {"flame", "flame-reflection", "person"}
