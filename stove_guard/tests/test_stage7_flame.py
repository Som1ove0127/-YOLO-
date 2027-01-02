import csv
import json

import numpy as np
import pytest
import torch

from scripts import check_flame_dfl as dfl, check_flame_iou as crop, check_flame_open as branch

ROOT = branch.rank.TRIALS/"flame_quality_stage7"


def read(name):
    return json.loads((ROOT/name).read_bytes())


def test_crop_iou_for_exact_shifted_and_background():
    labels = torch.tensor([[-.5,-.5,.5,.5,1.],[-.5,-.5,.5,.5,1.],[0,0,0,0,0.]])
    shift = torch.tensor([[0.,0.],[.5,0.],[0.,0.]])
    delta, iou = crop.fit.targets(labels,shift,torch.ones_like(shift))
    assert iou.tolist() == pytest.approx([1.,1/3,0.])
    assert delta[1].tolist() == [-.5,0.,-.5,0.]
    assert crop.fit.network().eval()(torch.zeros(1,3,64,96)).shape == (1,14)


def test_pixel_vote_and_padding():
    bank = torch.tensor([[1.,0.]]*9+[[0.,1.]]*9)
    assert branch.vote(bank,torch.arange(18)<9,torch.eye(2)).tolist() == [True,False]
    x = torch.full((1,3,48,48),.5)
    a,b = branch.exposure(x)
    assert (a[:,:,16:32,16:32]>.5).all() and (b[:,:,16:32,16:32]<.5).all()
    assert (a[:,:,:16]==.5).all() and (b[:,:,:16]==.5).all() and (x==.5).all()


def test_no_new_boxes_from_empty_views():
    blank = np.empty((0,5),np.float32)
    assert all(x.shape==(0,5) for x in branch.choices([blank]*16,[blank]*4,[blank]*2,True).values())
    assert all(x.shape==(0,5) for x in dfl.methods([np.empty((0,9),np.float32)]*16).values())
    sample = np.array([[10,10,40,50,.7]],np.float32)
    control = branch.choices([sample]*16,[blank]*4,[blank]*2,False)
    np.testing.assert_allclose(control["routed"],control["control"])


def test_edge_weighting_and_crop_correction_are_non_destructive():
    a = np.array([[10,10,40,40,.6,.05,.05,.05,.05]],np.float32)
    b = np.array([[14,10,44,40,.6,.20,.05,.20,.05]],np.float32)
    output = dfl.methods([a,b])
    assert output["edges"][0,0] < output["control"][0,0]
    assert output["edges"][0,1] == pytest.approx(10)
    boxes = a[:,:5]
    result = crop.variants(boxes,boxes,np.ones((1,1)),np.array([[.5,.1,0,0,0],[.5,0,0,0,0]]))
    assert result["correct"][0,0] == pytest.approx(11.5)
    assert a[0,0] == 10


def test_full_development_evidence():
    train, quality, models, edges = [read(f"{name}.json") for name in ("train","evaluation","branches","dfl")]
    assert train["sha256"] == quality["training"]
    assert train["training"] == models["model"]["parent"] == branch.s.SPLIT
    assert train["epochs"] == len(train["losses"]) == 60
    assert models["model"]["open"][:3] == [773,344,573]
    assert models["model"]["sha256"] == models["open"]["sha256"]
    assert models["model"]["train"] == branch.fit.PARAMS
    with (ROOT/"open.csv").open(encoding="utf-8-sig") as f:
        assert [int(row["epoch"]) for row in csv.DictReader(f)] == list(range(1,9))
    assert models["reference"] == quality["caches"]
    assert [models["reference"][k]["sha256"] for k in "EIPM"] == edges["sha256"]
    assert quality["dev"] == models["model"]["dev"] == edges["dev"] == list(branch.ab.SPLITS["dev"])
    assert quality["val"] == models["model"]["val"] == edges["val"] == branch.ab.VAL
    direct = json.loads((ROOT.parent/"views/quad_p_dev.json").read_bytes())
    assert edges["direct"] == pytest.approx(direct["map50_95"],abs=1e-6)
    assert edges["results"]["control"]["map50_95"] == pytest.approx(edges["direct"],abs=1e-6)
    assert quality["results"]["control"]["ap_by_iou"] == models["results"]["control"]["ap_by_iou"]
    vertical = read("vertical.json")
    assert vertical["results"]["control"] == models["results"]["control"]
    assert vertical["examples"] == 3*vertical["proposals"]
    for doc in (quality,models,edges,vertical):
        for row in doc["results"].values():
            ap = row["ap_by_iou"]
            assert len(ap)==10 and all(0<=v<=1 for v in ap)
            assert (ap[0],ap[5],np.mean(ap)) == pytest.approx((row["map50"],row["map75"],row["map50_95"]))
            point = row["fixed"]
            assert point["tp"] + point["fn"] == 374
            if "sources" in row:
                assert sum(r["images"] for r in row["sources"].values()) == 754
                for k in ("tp","fp","fn"):
                    assert sum(r[k] for r in row["sources"].values()) == point[k]


def test_geometry_diagnostic_and_vertical_movement():
    from scripts import attribute_flame_errors as errors, check_flame_vertical as vertical
    gt = np.array([[0,0,10,10]],np.float32)
    boxes = np.array([[0,2,10,8,.9],[0,0,10,10,.4]],np.float32)
    assert errors.attribute(gt,boxes) == {"height":1, "fp_on_positive":1, "missed":0}
    assert errors.classify(gt[0],np.array([0,2,10,12])) == "center_y"
    changed = vertical.correct(boxes,np.array([[-.2,.2],[.1,.1]]))
    np.testing.assert_array_equal(changed[:,[0,2,4]],boxes[:,[0,2,4]])
    np.testing.assert_allclose(changed[:,[1,3]],[[1.04,8.96],[1,11]],atol=1e-6)
    total = read("errors.json")["total"]
    ref = read("branches.json")["results"]["control"]["fixed"]
    assert sum(total[k] for k in ("center_x","center_y","width","height","tight")) == ref["tp"]
    assert total["missed"] == ref["fn"]
    assert total["fp_on_empty"]+total["fp_on_positive"] == ref["fp"]


def test_training_only_alignment_check():
    from scripts import review_flame_alignment as review
    paired = read("alignment.json")
    labels = read("blind_boxes.json")
    assert paired["train"] == branch.s.SPLIT
    assert len(labels["xyxy"]) == len(paired["rows"]) == 24
    assert review.match([[0,0,8,8]],[[0,0,3,3],[0,0,8,8]]) == pytest.approx([1])
    for key in ("kitchen","fyp","all"):
        sample = [r for r in paired["rows"] if key in ("all",r["source"])]
        assert all(len(labels["xyxy"][r["index"]]) == r["review"] for r in sample)
        values = [x for r in sample for x in r["ious"]]
        report = paired["groups"][key]
        assert len(values) == report["pairs"]
        assert report["median"] == pytest.approx(np.median(values))
        assert report["at50"] == sum(x>=.5 for x in values)
        assert report["at75"] == sum(x>=.75 for x in values)
