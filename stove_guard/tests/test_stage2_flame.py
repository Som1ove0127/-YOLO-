import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from scripts import flame_cascade as cascade, replay_flame_cascade as replay
from scripts.train_flame_overlap import overlap_score
from stove_guard.web import flame_evidence as panel

TRIALS = Path(__file__).resolve().parents[1]/"docs/evidence/flame_trials"
ARM = TRIALS/"flame_overlap_stage2"


def test_local_views_reject_truncation_and_record_inverse():
    a = replay.boxes([[32,32,160,256,.7],[1,5,150,200,.8]])
    tile = (100,200,256,"fire")
    normal = cascade.unproject(a,tile,False)
    mirror = cascade.unproject(a,tile,True)
    assert normal.shape == mirror.shape == (1,5)
    np.testing.assert_allclose(normal[0],[116,216,180,328,.7])
    np.testing.assert_allclose(mirror[0],[276,216,340,328,.7])
    assert a[0,0] == 32


def test_zoom_search_is_bounded_and_not_dependent_on_pan():
    empty = replay.boxes([])
    rows = replay.boxes([[1,2,30,20,.7],[1,2,30,20,.6],[610,302,640,320,.32]])
    windows = cascade.windows(rows,empty,320,640)
    assert len(windows) == 2 and all(tag == "fire" for *_,tag in windows)
    assert all(x>=0 and y>=0 and x+s<=640 and y+s<=320 for x,y,s,_ in windows)
    assert cascade.windows(empty,empty,320,640) == []
    assert cascade.windows(empty,rows,320,640)[0][-1] == "pot"


def test_zoom_needs_two_views_and_is_not_double_counted():
    raw = [[0,0,12,12,.7]]
    paired = dict(raw=raw,flip=raw)
    assert not len(replay.local_boxes([dict(raw=raw,flip=[])]))
    local = replay.local_boxes([paired,paired])
    assert len(local) == 1
    base = replay.boxes([[0,0,12,12,.23],[14,14,24,24,.1]])
    verified = replay.merge(base,local,"verify")
    assert verified[0,4] > .30
    np.testing.assert_allclose(verified[1],base[1])
    np.testing.assert_allclose(verified[:,:4],base[:,:4])
    assert base[0,4] == pytest.approx(.23)
    np.testing.assert_allclose(replay.merge(base,replay.boxes([]),"verify"),base)


def test_support_requires_more_than_one_model():
    base = replay.boxes([[0,0,12,12,.12]])
    same = replay.boxes([[0,0,12,12,.91]])
    empty = replay.boxes([])
    np.testing.assert_allclose(replay.supported_score(base,[same]*4+[empty]*12),base)
    assert replay.supported_score(base,[same]*8+[empty]*8)[0,4] > .3


def test_overlap_penalty_keeps_ciou_terms_and_increases_high_iou_gradient():
    x = np.array([0.,.1,.8,1.])
    score = overlap_score(x-.03,x)
    np.testing.assert_allclose(score+.03,.5*(x+x**3))
    assert (score[-1]-score[-2])/.2 > 1
    assert np.all(np.diff(score)>0)


def test_overlap_run_is_controlled_and_uses_the_new_loss():
    control = json.loads((TRIALS/"flame_burner_0101/protocol.json").read_bytes())
    changed = json.loads((ARM/"protocol.json").read_bytes())
    for k in ("train","val","review_sha256","start_sha256","torch","ultralytics"):
        assert changed[k] == control[k]
    assert control["splits"]["burner"] == changed["splits"]["overlap"]
    with (ARM/"calls.csv").open() as stream:
        calls = list(csv.DictReader(stream))
    assert [int(r["epoch"]) for r in calls] == list(range(1,6))
    assert all(int(r["batches_with_foreground"])>0 for r in calls)
    audit = json.loads((ARM/"audit.json").read_bytes())
    assert audit["dev"] == panel.DEV and audit["r15"]["exact_shared"] == 24
    for v in audit["counts"].values():
        assert v["fn"] == v["only_low"]+v["absent"]+v["loose"]+v["conflict"]
        assert v["fn"]+v["tp"] == 374


def test_p_reports_do_not_accept_k_as_third_weight(tmp_path):
    target = tmp_path/"docs/evidence/flame_trials"
    shutil.copytree(TRIALS,target)
    label = "E + I + P + M · 16 次推理"
    page = panel.render(tmp_path)
    assert page.count(label) == 3
    assert "同一厨房的不同画面" in page
    path = target/"views/quad_p_dev.json"
    record = json.loads(path.read_bytes())
    record["third_sha256"] = panel.K_CHECKPOINT
    path.write_text(json.dumps(record))
    assert panel.render(tmp_path).count(label) == 2
    (target/"flame_overlap_stage2/protocol.json").write_text("{}")
    assert label not in panel.render(tmp_path)
