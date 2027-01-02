"""Ablate visual box selection, edge correction and ranking on frozen EIPM cache."""
import json
import numpy as np
import torch
from stove_guard.flame_views import consensus, matrix

if __package__:
    from . import train_flame_iou as fit, rank_flame_views as rank
else:
    import train_flame_iou as fit
    import rank_flame_views as rank

ab = fit.ab
KEYS = ("control", "select", "correct", "rerank", "joint")


@torch.inference_mode()
def estimate(net, patches):
    outputs = []
    for start in range(0,len(patches),256):
        x = torch.from_numpy(np.stack(patches[start:start+256])).cuda().permute(0,3,1,2)
        zeros = torch.zeros(len(x),2,device=x.device)
        crops = fit.inputs(x, zeros, zeros+1)
        y = net(torch.cat([crops,crops.flip(3)]))
        a,b = y.chunk(2)
        q = .5*(a[:,:10].sigmoid()+b[:,:10].sigmoid()).mean(1,keepdim=True)
        delta = (a[:,10:]+b[:,[12,11,10,13]]*a.new_tensor([-1,1,-1,1]))/16
        outputs.append(torch.cat([q,delta],dim=1).cpu().numpy())
    return np.vstack(outputs)


def variants(boxes, pool, overlap, estimates):
    out = {k: boxes.copy() for k in KEYS}
    if not len(boxes):
        return out
    quality = estimates[:len(boxes),0]
    offsets = np.clip(estimates[:len(boxes),1:],-.2,.2)
    for i,row in enumerate(boxes):
        ids = np.flatnonzero(overlap[i] >= .5)
        if len(ids):
            values = estimates[len(boxes)+ids,0]
            best = values.argmax()
            if values[best] > quality[i]+.04:
                out["select"][i,:4] = pool[ids[best],:4]
    move = offsets*np.tile(boxes[:,2:4]-boxes[:,:2], (1,2))
    for key in ("correct","joint"):
        out[key][:,:4] = np.clip(boxes[:,:4]+.5*move,0,672)
    for key in ("rerank","joint"):
        out[key][:,4] *= .5+quality
        out[key][:,4] = np.minimum(out[key][:,4],1.)
        out[key] = out[key][np.argsort(-out[key][:,4],kind="stable")]
    return out


def evaluate():
    torch.set_num_threads(2)
    fit.audit.s.check()
    dest = fit.OUT/"crop"
    train = json.loads((dest/"train.json").read_bytes())
    if train["sha256"] != ab.sha(dest/"quality.pt") or train["training"] != fit.audit.s.SPLIT:
        raise ValueError("Changed training")
    model = fit.network()
    model.load_state_dict(torch.load(dest/"quality.pt",map_location="cpu",weights_only=True))
    model.cuda().eval()
    cache = {k:rank.previous.pair.read(*rank.SOURCES[k]) for k in "EIPM"}
    jobs = {k:[] for k in KEYS}
    for sample in zip(*(v[1] for v in cache.values()),strict=True):
        a = sample[0]
        if any(a["name"] != b["name"] or a["gt"] != b["gt"] for b in sample):
            raise ValueError("Unaligned caches")
        views = [v for row in sample for v in rank.previous.pair.views(row)]
        merged = consensus(*views)
        boxes = merged[merged[:,4]>=.001]
        pool = np.vstack(views)
        keep = matrix(boxes,pool).max(0,initial=0)>=.5
        pool = pool[keep]
        if len(boxes):
            img = fit.read(fit.audit.s.q.DEV/"images"/a["name"])
            patches = [fit.patch(img,r[:4]-16) for r in np.vstack((boxes,pool))]
            scores = estimate(model,patches)
        else:
            scores = np.empty((0,5))
        output = variants(boxes,pool,matrix(boxes,pool),scores)
        for key,pred in output.items():
            jobs[key].append(dict(name=a["name"],gt=a["gt"],raw=pred,flip=[]))
    report = dict(training=train["sha256"], dev=ab.SPLITS["dev"], val=ab.VAL,
                  caches={k:v[0] for k,v in cache.items()}, results={})
    weak = set(json.loads(rank.groups.GROUPS.read_bytes())["weak"])
    for key, rows in jobs.items():
        metrics = rank.previous.scores.run(rows,"raw")
        result = {k:metrics[k] for k in ("map50","map75","map50_95","ap_by_iou")}
        result["fixed"] = rank.diagnose(rows,weak)["thresholds"]["0.3"]
        report["results"][key] = result
        print(key,result["map50"],result["map75"],result["map50_95"],result["fixed"],flush=True)
    ref = json.loads((rank.TRIALS/"flame_overlap_stage2/audit.json").read_bytes())
    if abs(report["results"]["control"]["map50_95"]-ref["cached_map50_95"]["EIPM"])>1e-7:
        raise ValueError("Cannot reproduce fusion")
    ab.save(dest/"evaluation.json",report)


if __name__ == "__main__":
    evaluate()
