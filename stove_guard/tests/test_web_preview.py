"""Run deterministic browser preview unit tests when Node.js is installed."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("script", ["web_preview.test.cjs", "web_image.test.cjs"])
def test_preview_javascript_regressions(script):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js 未安装，需另行执行前端 JavaScript 回归测试")
    result = subprocess.run(
        [node, "--test", str(Path(__file__).with_name(script))],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
