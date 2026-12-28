"""Stack-level tests: the packages, config and weights this project needs actually resolve."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_core_packages_import():
    import cv2
    import numpy
    import onnxruntime
    import pandas
    import yaml

    assert cv2.__version__
    assert numpy.__version__
    assert yaml.__version__
    assert pandas.__version__
    assert onnxruntime.get_available_providers()


def test_ultralytics_imports_and_reports_version():
    import ultralytics

    assert ultralytics.__version__


def test_project_config_has_expected_sections():
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    assert config["project"]["name"] == "stove_guard"
    assert config["detection"]["model"] == "models/pretrained/yolo11n.pt"
    assert config["detection"]["classes"] == ["flame", "person"]


def test_configured_weights_exist():
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    weights = ROOT / config["detection"]["model"]
    if not weights.exists():
        pytest.skip(f"pretrained weights not downloaded: {weights}")
    assert weights.stat().st_size > 1_000_000


def test_cuda_is_available_on_this_machine():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device in this session")
    assert torch.cuda.get_device_capability(0)[0] >= 7
    tensor = torch.rand((64, 64), device="cuda")
    assert tensor.device.type == "cuda"
