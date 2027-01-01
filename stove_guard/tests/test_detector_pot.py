import numpy as np
from types import SimpleNamespace

from stove_guard.detector import DetectorConfig, StoveDetector
from stove_guard.profiles import FLAME, POT, model_key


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


def test_separate_cookware_model_runs_alongside_flame_model():
    flame = _NamedBackend({0: "flame"}, [(0, 0.91, (20.0, 20.0, 50.0, 50.0))])
    cookware = _NamedBackend({0: "cookware"}, [(0, 0.86, (15.0, 15.0, 60.0, 60.0))])
    detector = StoveDetector(
        DetectorConfig(use_flame_heuristic=False, cookware_weights="local-cookware.pt"),
        backend=flame,
        pot_backend=cookware,
    )
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.flame_present is True
    assert result.pot_present is True
    assert result.pot_confidence == 0.86
    assert {box.label for box in result.boxes} == {"flame", "cookware"}
    status = detector.status()
    assert status["cookware_backend_loaded"] is True
    assert status["cookware_class_names"] == ["cookware"]


def test_separate_cookware_model_reports_absence_when_it_has_no_detection():
    cookware = _NamedBackend({0: "cookware"})
    detector = StoveDetector(
        DetectorConfig(use_flame_heuristic=False),
        backend=_NamedBackend({0: "flame"}),
        pot_backend=cookware,
    )
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.pot_present is False
    assert result.pot_confidence == 0.0


def test_separate_model_without_cookware_class_keeps_pot_unknown():
    detector = StoveDetector(
        DetectorConfig(use_flame_heuristic=False),
        backend=_NamedBackend({0: "flame"}),
        pot_backend=_NamedBackend({0: "person"}, [(0, 0.99, (1.0, 1.0, 20.0, 20.0))]),
    )
    detector._mode = "custom"

    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)

    assert result.pot_present is None


def test_live_boxes_use_each_class_threshold_and_clear_between_calls():
    backend = _NamedBackend({0: "flame", 1: "person", 2: "cookware"}, [
        (0, .44, (5, 5, 20, 20)), (1, .39, (10, 10, 30, 70)), (2, .34, (20, 20, 50, 50)),
    ])
    detector = StoveDetector(DetectorConfig(use_flame_heuristic=False), backend=backend)
    detector._mode = "custom"
    frame = np.full((80, 80, 3), 100, dtype=np.uint8)
    assert detector.detect(frame, 1).boxes == ()
    backend.rows = [(0, .8, (5, 5, 20, 20))]
    assert [b.label for b in detector.detect(frame, 2).boxes] == ["flame"]
    backend.rows = []
    assert detector.detect(frame, 3).boxes == ()


def test_coco_boxes_only_show_person_not_unrelated_objects():
    backend = _NamedBackend({0: "person", 67: "cell phone"}, [
        (0, .9, (10, 5, 50, 70)), (67, .99, (20, 20, 40, 40)),
    ])
    detector = StoveDetector(DetectorConfig(use_flame_heuristic=False), backend=backend)
    detector._mode = "coco"
    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1)
    assert [b.label for b in result.boxes] == ["person"]


def test_missing_person_model_is_an_error_even_with_a_working_flame_model(tmp_path, monkeypatch):
    flame = _NamedBackend({0: "flame"})
    monkeypatch.setattr("stove_guard.detector._YoloBackend", lambda *args: flame)
    detector = StoveDetector(DetectorConfig(weights="flame.pt", coco_model=str(tmp_path / "missing.pt")))
    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)
    assert "人体模型缺失" in result.error


def test_wrong_model_classes_make_monitoring_unavailable(tmp_path, monkeypatch):
    person_path = tmp_path / "wrong.pt"
    person_path.touch()
    monkeypatch.setattr("stove_guard.detector._YoloBackend", lambda *args: _NamedBackend({0: "flame"}))
    detector = StoveDetector(DetectorConfig(weights="flame.pt", coco_model=str(person_path)))
    frame = np.full((80, 80, 3), 100, dtype=np.uint8)
    assert "person" in detector.detect(frame, 1.0).error
    monkeypatch.setattr("stove_guard.detector._YoloBackend", lambda *args: _NamedBackend({0: "cookware"}))
    detector = StoveDetector(DetectorConfig(weights="wrong.pt"))
    assert "没有火焰类别" in detector.detect(frame, 1.0).error


def test_r19_exports_load_and_emit_standard_labels(tmp_path, monkeypatch):
    import ultralytics

    person = tmp_path / "person.pt"
    person.touch()
    flame, pot = FLAME["r19-u2-640"], POT["r19-pot-ft"]
    assert model_key(flame, FLAME) == "r19-u2-640"
    assert model_key(pot, POT) == "r19-pot-ft"
    names = {flame: ["fire"], pot: {0: "pot"}, str(person): {0: "person", 58: "potted plant"}}
    box = SimpleNamespace(cls=[0], conf=[.8], xyxy=np.array([[5, 5, 60, 60]]))
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: SimpleNamespace(
        names=names[path], predict=lambda **kwargs: [SimpleNamespace(boxes=[box])]))
    detector = StoveDetector(DetectorConfig(weights=flame, cookware_weights=pot, coco_model=str(person)))
    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)
    assert result.valid and result.flame_present and result.person_present and result.pot_present
    assert {b.label for b in result.boxes} == {"person", "flame", "cookware"}
    assert detector.status()["cookware_error"] == ""


def test_aliases_do_not_reinterpret_other_models(monkeypatch):
    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLO", lambda *args, **kwargs: SimpleNamespace(
        names={0: "fire", 1: "pot", 2: "potted plant"}, predict=lambda **kwargs: []))
    detector = StoveDetector(DetectorConfig(weights="other.pt", cookware_weights="other.pt"))
    result = detector.detect(np.full((80, 80, 3), 100, dtype=np.uint8), 1.0)
    assert not result.valid and result.pot_present is None
    assert detector.status()["cookware_error"] == "cookware_model_missing_class"
