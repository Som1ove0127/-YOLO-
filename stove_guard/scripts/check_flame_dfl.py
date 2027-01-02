"""Look inside YOLO's per-edge distance distributions. Never use labels to fuse boxes."""
import json
from pathlib import Path
import numpy as np
import torch

from stove_guard.flame_views import consensus, matrix, augmented_outputs, paired_views, secondary_model
if __package__:
    from . import check_flame_open as branch
else:
    import check_flame_open as branch

ab, rank, OUT = branch.ab, branch.rank, branch.OUT


def decode(pred):
    from ultralytics.utils.nms import non_max_suppression
    decoded, raw = pred
    rows, ids = non_max_suppression(decoded,.001,.70,return_idxs=True)
    logits = raw["boxes"].transpose(1,2)
    counts = [x.shape[2]*x.shape[3] for x in raw["feats"]]
    if logits.shape[-1]!=64 or len(counts)!=3 or sum(counts)!=logits.shape[1]:
        raise ValueError("Expected 3 levels and 16 bins")
    strides = torch.cat([logits.new_full((count,),stride) for count,stride in zip(counts,(8,16,32),strict=True)])
    result = []
    for r,i,z in zip(rows,ids,logits,strict=True):
        i = i.flatten()
        p = z[i].reshape(-1,4,16).softmax(2)
        grid = torch.arange(16,device=z.device)
        avg = (p*grid).sum(2)
        var = (p*(grid-avg[:,:,None]).square()).sum(2)
        # Minimum variance for linear interpolation between neighbouring bins.
        fraction = avg.frac()
        std = ((var-fraction*(1-fraction)).clamp(min=0)+.09).sqrt()*strides[i,None]
        wh = (r[:,2:4]-r[:,:2]).clamp(min=1)
        rel = std/wh.repeat(1,2)
        result.append(dict(bboxes=r[:,:4],conf=r[:,4],rel=rel))
    return result


def methods(boxes):
    control = consensus(*(v[:,:5] for v in boxes))
    values = np.vstack(boxes)
    overlap = matrix(control,values)
    moved = control.copy()
    ranks = np.ones(len(control),np.float32)
    for i, row in enumerate(control):
        match = values[overlap[i]>=.5]
        if not len(match):
            continue
        conf = match[:,4:5]
        error = match[:,5:].clip(.02,.5)
        weights = conf/error
        center = (weights*match[:,:4]).sum(0)/weights.sum(0)
        if np.all(center[2:]>center[:2]):
            moved[i,:4] = center
        uncertainty = np.average(error.mean(1),weights=conf[:,0])
        ranks[i] = np.exp(3*(.09-uncertainty))
    result = dict(control=control,edges=moved)
    for key,base in (("rank",control),("joint",moved)):
        revised = base.copy()
        revised[:,4] = np.minimum(.999,base[:,4]*ranks)
        result[key] = revised[np.argsort(-revised[:,4],kind="stable")]
    return result


def run():
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    branch.s.check()
    torch.set_num_threads(2)
    records = {}
    paths, hashes = [],[]
    for key in "EIPM":
        folder, name, run = rank.SOURCES[key]
        path = ab.ROOT/"models/runs"/run/name/"weights/best.pt"
        meta,_ = rank.previous.pair.read(folder,name,run)
        if ab.sha(path)!=meta["sha256"]:
            raise ValueError("Model hash mismatch")
        paths.append(path)
        hashes.append(meta["sha256"])
    helpers = [secondary_model(p,torch.device("cuda:0")) for p in paths[1:]]

    class Inspect(DetectionValidator):
        def init_metrics(self,model):
            super().init_metrics(model)
            self.detector = model

        def postprocess(self,preds):
            return decode(preds)

        def update_metrics(self,preds,batch):
            views = [preds,*augmented_outputs(batch["img"],self.detector,decode,multiscale=True)]
            for model in helpers:
                views.extend(paired_views(batch["img"],model,decode))
            # Match the original orientation of left/right uncertainty in the flipped views.
            for view in views[1::4]:
                for r in view:
                    r["rel"] = r["rel"][:,[2,1,0,3]]
            results = []
            for items,truth in zip(zip(*views,strict=True),self._prepare_batch(batch),strict=True):
                arrays = [torch.cat([r["bboxes"],r["conf"][:,None],r["rel"]],dim=1).cpu().numpy() for r in items]
                options = methods(arrays)
                for name, pred in options.items():
                    records.setdefault(name,[]).append(dict(name=Path(truth["im_file"]).name,
                        gt=truth["bboxes"].tolist(),raw=pred,flip=[]))
                base = options["control"]
                x = torch.as_tensor(base[base[:,4]>=.001],device=batch["img"].device)
                results.append(dict(bboxes=x[:,:4],conf=x[:,4],cls=torch.zeros_like(x[:,4]),extra=x[:,5:]))
            super().update_metrics(results,batch)

    direct = YOLO(str(paths[0])).val(validator=Inspect,data=str(branch.s.q.focus.BASE/"dev.yaml"),
                                    project=str(OUT),name="dfl_val",**ab.VAL)
    weak = set(json.loads(rank.groups.GROUPS.read_bytes())["weak"])
    report = dict(dev=ab.SPLITS["dev"], val=ab.VAL, sha256=hashes, direct=float(direct.box.map), results={})
    for key, rows in records.items():
        result = branch.summary(rows,weak)
        report["results"][key] = result
        print(key,result["map50"],result["map50_95"],result["fixed"],flush=True)
    ref = json.loads((rank.TRIALS/"views/quad_p_dev.json").read_bytes())
    if (abs(report["direct"]-ref["map50_95"])>1e-6
            or abs(report["direct"]-report["results"]["control"]["map50_95"])>1e-6):
        raise ValueError("Different reference results")
    ab.save(OUT/"dfl.json",report)


if __name__=="__main__":
    run()
