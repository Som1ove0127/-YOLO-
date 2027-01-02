"""Learn a vertical-only correction using training proposals and vertical colour profiles."""
import json
import cv2
import numpy as np
import torch

if __package__:
    from . import check_flame_open as branch, train_flame_iou as crop
else:
    import check_flame_open as branch
    import train_flame_iou as crop

from stove_guard.flame_views import consensus, matrix
ab, rank = branch.ab, branch.rank


def profile(image, proposal):
    x,y,r,b = proposal[:4]
    w,h = max(1,r-x),max(1,b-y)
    roi = cv2.getRectSubPix(image,(max(1,round(w)),max(1,round(h*2))), (float((x+r-1)/2),float((y+b-1)/2)))
    roi = cv2.resize(roi,(48,32),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    blue,green,red = cv2.split(roi)
    light = roi.mean(axis=2)
    cold = np.maximum(blue-np.maximum(red,green),0.)
    hot = np.maximum(red-blue,0.)*red
    edges = np.abs(np.gradient(light,axis=0))
    parts = []
    for channel in (cold,hot,edges,light):
        z = channel.mean(1)
        parts.append(z/(np.linalg.norm(z)+.08))
    parts.append(np.array([np.log(w/160),np.log(h/w),y/640],np.float32)*.45)
    return np.concatenate(parts)


def correct(boxes, delta):
    result = boxes.copy()
    h = boxes[:,3]-boxes[:,1]
    result[:,[1,3]] = (boxes[:,[1,3]]+h[:,None]*np.clip(delta,-.16,.16))
    return result


def fit():
    branch.s.check()
    if ab.sha(crop.CACHE)!=crop.HASH:
        raise ValueError("Unexpected training predictions")
    rng = np.random.default_rng(42)
    x, y = [], []
    seen = 0
    for row in json.loads(crop.CACHE.read_bytes()):
        path = branch.s.OUT/"images"/row["file"]
        if ab.sha(path)!=row["sha256"] or crop.audit.boxes(path)!=row["gt"]:
            raise ValueError("Changed training data")
        image = crop.read(path)
        for pred in row["pred"]:
            if not row["gt"]:
                continue
            gt = max(row["gt"],key=lambda a:crop.audit.iou(a,pred[:4]))
            if crop.audit.iou(gt,pred[:4])<.5:
                continue
            seen += 1
            for scale in (0.,.08,.12):
                p = np.array(pred[:4])
                p[[1,3]] += (p[3]-p[1])*rng.normal(size=2).clip(-2,2)*scale
                x.append(profile(image,p))
                y.append((np.array(gt)[[1,3]]-p[[1,3]])/(p[3]-p[1]))
    library = torch.from_numpy(np.stack(x)).double()
    labels = torch.from_numpy(np.stack(y)).double()
    kernel = torch.exp(-torch.cdist(library,library).square())
    kernel.diagonal().add_(.15)
    weights = torch.linalg.solve(kernel,labels)
    return library,weights,seen


def run():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    library,weights,n = fit()
    sources = [rank.previous.pair.read(*rank.SOURCES[k])[1] for k in "EIPM"]
    jobs = {k:[] for k in ("control","height","center","both")}
    for items in zip(*sources,strict=True):
        a = items[0]
        if any((r["name"],r["gt"])!=(a["name"],a["gt"]) for r in items):
            raise ValueError("Cache misalignment")
        boxes = consensus(*(v for r in items for v in rank.previous.pair.views(r)))
        boxes = boxes[boxes[:,4]>=.001]
        options = {k:boxes.copy() for k in jobs}
        if len(boxes):
            raw = boxes[:,:4]-16
            frame = crop.read(branch.s.q.DEV/"images"/a["name"])
            feats = torch.from_numpy(np.stack([profile(frame,p) for p in raw])).double()
            move = (torch.exp(-torch.cdist(feats,library).square()) @ weights).numpy()
            center = move.mean(1,keepdims=True)
            for key,delta in (("height",move-center),("center",center),("both",move)):
                options[key][:,[1,3]] = correct(raw,delta)[:,[1,3]]+16
        for key, pred in options.items():
            jobs[key].append(dict(name=a["name"],gt=a["gt"],raw=pred,flip=[]))
    weak = set(json.loads(rank.groups.GROUPS.read_bytes())["weak"])
    report = dict(dev=ab.SPLITS["dev"],training=branch.s.SPLIT,cache_sha256=crop.HASH,
                  proposals=n,examples=len(library),seed=42,results={})
    for key,rows in jobs.items():
        result = branch.summary(rows,weak)
        report["results"][key] = result
        print(key,result["map50"],result["map50_95"],result["fixed"],flush=True)
    ref = json.loads((branch.OUT/"branches.json").read_bytes())["results"]["control"]
    if report["results"]["control"]!=ref:
        raise ValueError("Inconsistent control")
    ab.save(branch.OUT/"vertical.json",report)


if __name__=="__main__":
    run()
