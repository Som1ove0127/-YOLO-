"""Pixel-only routing, open-flame specialist and exposure probes on the full frozen split."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize

from stove_guard.flame_views import consensus, augmented_outputs
if __package__:
    from . import train_flame_open as fit, rank_flame_views as rank, check_flame_edges as groups
else:
    import train_flame_open as fit
    import rank_flame_views as rank
    import check_flame_edges as groups

ab, s, OUT = fit.ab, fit.s, fit.OUT


def vote(library, labels, images):
    neighbours = (normalize(images) @ normalize(library).T).topk(9, dim=1).indices
    return labels[neighbours].sum(1) >= 5


@torch.inference_mode()
def route():
    from ultralytics import YOLO
    if ab.sha(s.q.START) != s.q.START_HASH:
        raise ValueError("Unexpected feature extractor")
    net = YOLO(str(s.q.START)).model.cuda().eval()

    def embed(files):
        chunks = []
        for i in range(0,len(files),32):
            batch = []
            for path in files[i:i+32]:
                image = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
                batch.append(cv2.resize(image,(320,320),interpolation=cv2.INTER_AREA))
            tensor = torch.from_numpy(np.stack(batch)).cuda().flip(3).permute(0,3,1,2).float()/255
            chunks.append(torch.stack(net(tensor,embed=[6,10])))
        return torch.cat(chunks)

    train = ab.images(s.OUT/"images")
    dev = ab.images(s.q.DEV/"images")
    labels = torch.tensor([fit.open_scene(p.name) for p in train],device="cuda")
    decisions = vote(embed(train),labels,embed(dev))
    return dict(zip([p.name for p in dev], decisions.tolist(),strict=True))


def exposure(img):
    output = []
    for power in (.65,1.55):
        x = img.clone()
        x[:,:,16:-16,16:-16] = x[:,:,16:-16,16:-16].pow(power)
        output.append(x)
    return output


def capture(path, key):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    records = []

    class Capture(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.detector = model

        def update_metrics(self,preds,batch):
            super().update_metrics(preds,batch)
            img = batch["img"]
            if tuple(img.shape[-2:]) != (672,672):
                raise ValueError("Unexpected canvas")
            if key == "open":
                views = augmented_outputs(img,self.detector,self.postprocess,multiscale=True)
            else:
                views = [self.postprocess(self.detector(x)) for x in exposure(img)]
            for truth,*rows in zip(self._prepare_batch(batch),preds,*views,strict=True):
                arrays = [torch.cat([r["bboxes"],r["conf"][:,None]],1).cpu().tolist() for r in rows]
                records.append(dict(name=Path(truth["im_file"]).name, gt=truth["bboxes"].tolist(),views=arrays))

    result = YOLO(str(path)).val(validator=Capture,data=str(s.q.focus.BASE/"dev.yaml"),
                                 project=str(OUT),name=key+"_val",**ab.VAL)
    ab.save(OUT/(key+"_boxes.json"),records)
    return records, dict(map50=float(result.box.map50),map50_95=float(result.box.map),
                         sha256=ab.sha(path),records=ab.sha(OUT/(key+"_boxes.json")))


def as_views(item):
    return [np.asarray(a,dtype=np.float32).reshape(-1,5) for a in item["views"]]


def choices(base, specialist, light, use_open):
    control = consensus(*base)
    mix = consensus(*base,*specialist)
    return dict(control=control, open_single=specialist[0], open_four=consensus(*specialist),
                equal=mix, routed=mix if use_open else control,
                specialist=consensus(*specialist,*base[:4]) if use_open else control,
                exposure=consensus(*base,*light),
                complementary=mix if use_open else consensus(*base,*light))


def summary(rows, weak):
    from ultralytics.utils.metrics import _match_iou,ap_per_class
    from stove_guard.flame_views import matrix
    raw = rank.previous.scores.run(rows,"raw")
    result = {k:raw[k] for k in ("map50","map75","map50_95","ap_by_iou")}
    result["fixed"] = rank.diagnose(rows,weak)["thresholds"]["0.3"]
    levels = torch.linspace(.5,.95,10).numpy()
    result["sources"] = {}
    for key,(n,targets) in groups.SOURCES.items():
        hits,conf = [],[]
        frames = [r for r in rows if groups.source(r["name"])==key]
        if (len(frames),sum(len(r["gt"]) for r in frames)) != (n,targets):
            raise ValueError("Changed group")
        tp = fp = 0
        for row in frames:
            gt = np.array(row["gt"],np.float32).reshape(-1,4)
            pred = row["raw"]
            pred = pred[pred[:,4]>=.001]
            overlaps = matrix(gt,pred)
            hits.append(_match_iou(overlaps,levels))
            conf.append(pred[:,4])
            active = overlaps[:,pred[:,4]>=.30]
            count = int(_match_iou(active,levels[:1]).sum())
            tp += count
            fp += active.shape[1]-count
        scores = np.concatenate(conf)
        ap = ap_per_class(np.concatenate(hits),scores,np.zeros_like(scores),np.zeros(targets,np.float32))[5][0]
        result["sources"][key] = dict(images=n,targets=targets,map50=float(ap[0]),map50_95=float(ap.mean()),
                                      tp=tp,fp=fp,fn=targets-tp)
    return result


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    path = fit.RUN/"open/weights/last.pt"
    meta = json.loads((fit.RUN/"completed.json").read_bytes())
    if meta["open"]!=fit.check() or meta["sha256"]!=ab.sha(path) or meta["train"]!=fit.PARAMS:
        raise ValueError("Changed branch")
    cache = {k:rank.previous.pair.read(*rank.SOURCES[k]) for k in "EIPM"}
    gate = route()
    ab.save(OUT/"routing.json",gate)
    a, spec = capture(path,"open")
    b, phot = capture(fit.audit.START,"exposure")
    if abs(phot["map50_95"]-cache["P"][0]["map50_95"])>1e-6:
        raise ValueError("Could not reproduce P")
    report = dict(model=meta,reference={k:v[0] for k,v in cache.items()},open=spec,exposure=phot,
                  routing=dict(coco=s.q.START_HASH,selected=sum(gate.values()),sha256=ab.sha(OUT/"routing.json")),
                  results={})
    jobs = {}
    for extra, gamma, *items in zip(a,b,*(v[1] for v in cache.values()),strict=True):
        if any((r["gt"],r["name"])!=(extra["gt"],extra["name"]) for r in [gamma,*items]):
            raise ValueError("Mismatched views")
        views = [v for item in items for v in rank.previous.pair.views(item)]
        for k,boxes in choices(views,as_views(extra),as_views(gamma)[1:],gate[extra["name"]]).items():
            jobs.setdefault(k,[]).append(dict(name=extra["name"],gt=extra["gt"],raw=boxes,flip=[]))
    weak = set(json.loads(rank.groups.GROUPS.read_bytes())["weak"])
    for key, rows in jobs.items():
        result = summary(rows,weak)
        report["results"][key] = result
        print(key,result["map50"],result["map50_95"],result["fixed"],flush=True)
    ref = json.loads((rank.TRIALS/"flame_overlap_stage2/audit.json").read_bytes())
    if (abs(report["results"]["control"]["map50_95"]-ref["cached_map50_95"]["EIPM"])>1e-7
            or abs(report["results"]["open_single"]["map50_95"]-spec["map50_95"])>1e-5):
        raise ValueError("Reproduction mismatch")
    ab.save(OUT/"branches.json",report)


if __name__=="__main__":
    run()
