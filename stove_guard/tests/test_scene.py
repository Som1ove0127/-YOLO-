import pytest

from stove_guard.scene import Detection, SceneAnalyzer, StoveZone


ZONE = StoveZone(((0.25, 0.25), (0.75, 0.25), (0.75, 0.85), (0.25, 0.85)))


def test_zone_contains_interior_and_boundary_but_not_exterior_points():
    assert ZONE.contains_normalized((0.5, 0.5))
    assert ZONE.contains_normalized((0.25, 0.5))
    assert not ZONE.contains_normalized((0.1, 0.5))


def test_analyzer_uses_flame_center_and_person_bottom_center():
    analyzer = SceneAnalyzer(ZONE, confidence_threshold=0.4)
    detections = [
        Detection("flame", 0.8, (450, 300, 550, 400)),
        Detection("person", 0.7, (400, 100, 600, 650)),
    ]

    observation = analyzer.analyze(detections, frame_size=(1000, 800))

    assert observation.valid
    assert observation.flame_present
    assert observation.person_present


def test_analyzer_ignores_low_confidence_and_out_of_zone_detections():
    analyzer = SceneAnalyzer(ZONE, confidence_threshold=0.5)
    detections = [
        Detection("flame", 0.49, (450, 300, 550, 400)),
        Detection("person", 0.9, (0, 100, 100, 700)),
    ]

    observation = analyzer.analyze(detections, frame_size=(1000, 800))

    assert not observation.flame_present
    assert not observation.person_present


@pytest.mark.parametrize(
    "points",
    [(), ((0.0, 0.0), (1.0, 0.0)), ((-0.1, 0.0), (1.0, 0.0), (0.5, 1.0))],
)
def test_zone_rejects_invalid_polygons(points):
    with pytest.raises(ValueError):
        StoveZone(points)


def test_analyzer_rejects_non_finite_confidence_threshold():
    with pytest.raises(ValueError):
        SceneAnalyzer(ZONE, confidence_threshold=float("nan"))
