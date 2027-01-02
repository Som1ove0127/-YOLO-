import json
from pathlib import Path

import pytest

from scripts import extend_eipm as ext


def write_result(folder, epochs, top, score):
    (folder / "weights").mkdir(parents=True)
    (folder / "weights/best.pt").write_bytes(b"placeholder")
    (folder / "results.csv").write_text(
        f"epoch,{ext.METRIC}\n{top},{score}\n{epochs},0.30\n", encoding="utf-8"
    )


@pytest.mark.parametrize("base,first,epoch,targets", [
    (.61, .62, 18, []),
    (.51, .50, 17, [60]),
    (.51, .55, 10, [60]),
    (.51, .604, 19, [60]),
    (.51, .55, 18, [60, 80]),
])
def test_conditional_queue(tmp_path, monkeypatch, base, first, epoch, targets):
    monkeypatch.setattr(ext, "ROOT", tmp_path)
    run = tmp_path / "eipm_1"
    out = run / "extension"
    out.mkdir(parents=True)
    arms = {}
    for arm in ext.ARMS:
        write_result(run / arm, 40, 35, base if arm == "P" else .40)
        arms[arm] = {"loss": "overlap", "params": {"lr0": .00055}}
    ext.write(run / "plan.json", dict(arms=arms, sha256="test"))
    ext.write(run / "status.json", dict.fromkeys(arms, "complete"))
    launched = []

    def fake_stage(command, **kwargs):
        target = int(command[-1])
        launched.append(target)
        folder = out / f"to{target}"
        spec = json.loads((folder / "plan.json").read_bytes())
        assert list(spec["arms"]) == ["P"]
        cfg = spec["arms"]["P"]
        assert cfg["params"]["epochs"] == 20
        assert Path(tmp_path / cfg["initial"]).is_file()
        assert cfg["loss"] == "overlap"
        write_result(folder / "P", 20, epoch, first if target == 60 else .52)

    monkeypatch.setattr(ext.subprocess, "run", fake_stage)
    state = {}
    ext.wait_and_extend(run, out, state)
    assert launched == targets
    assert state["status"] == "complete"
    assert state["best"]["score"] == (max(base, first) if targets else base)
    assert state["total_epochs"] == 40 + 20 * len(targets)
