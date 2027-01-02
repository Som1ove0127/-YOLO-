"""Fit a crop-based IoU estimator on S only. No development labels in training or inference."""
import json

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import audit_flame_edges as audit
else:
    import audit_flame_edges as audit

ab = audit.ab
OUT = ab.ROOT/"outputs/flame_stage7"
CACHE = audit.WORK/"review/train.json"
HASH = "1fe351b250a6a1b8cea3761c4efd9eb110338caab3f1a1e277507ecaf220e383"
EPOCHS = 60
SEED = 42


def network():
    blocks = []
    prev = 3
    for ch in (24, 48, 80, 96):
        for stride in (2, 1):
            blocks.extend([nn.Conv2d(prev, ch, 3, stride, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU()])
            prev = ch
    return nn.Sequential(*blocks, nn.Flatten(), nn.Linear(96*4*6, 160), nn.SiLU(), nn.Dropout(.15),
                         nn.Linear(160, 14))


def patch(image, box):
    a, b = np.asarray(box, dtype=np.float32).reshape(2, 2)
    size = (b-a).clip(min=1)
    step = 3*size/[144, 96]
    origin = (a+b)/2 - 1.5*size + .5*step-.5
    return cv2.warpAffine(image, np.column_stack((np.diag(step), origin)), (144, 96),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(114,)*3)


def read(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(path)
    return cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)


def examples():
    if audit.s.check() != audit.s.SPLIT or ab.sha(CACHE) != HASH:
        raise ValueError("Unexpected training cache")
    images, labels = [], []
    files = {p.name:p for p in ab.images(audit.s.OUT/"images")}
    for row in json.loads(CACHE.read_bytes()):
        path = files.pop(row["file"])
        if ab.sha(path) != row["sha256"] or audit.boxes(path) != row["gt"]:
            raise ValueError("Training content mismatch")
        image = read(path)
        for proposal in row["gt"] + [p[:4] for p in row["pred"]]:
            target = max(row["gt"], key=lambda b: audit.iou(proposal,b), default=None)
            positive = target is not None and audit.iou(proposal,target) >= .20
            p = np.array(proposal)
            size = (p[2:]-p[:2]).clip(min=1)
            if positive:
                coords = (np.array(target)-np.tile((p[2:]+p[:2])*.5, 2))/np.tile(size, 2)
            else:
                coords = np.zeros(4)
            images.append(patch(image, proposal))
            labels.append([*coords, float(positive)])
    if files or len(images) != 3777:
        raise ValueError("Incomplete training stream")
    return torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2), torch.tensor(labels, device="cuda", dtype=torch.float32)


def inputs(images, offset, scale):
    theta = torch.cat((torch.diag_embed(scale*(2/3)), offset.unsqueeze(2)*(2/3)), dim=2)
    grid = F.affine_grid(theta, (len(images),3,64,96), align_corners=False)
    return F.grid_sample(images.float(), grid, align_corners=False)/127.5-1.


def targets(labels, offset, scale):
    a = (labels[:,:2]-offset)/scale
    b = (labels[:,2:4]-offset)/scale
    inter = (b.clamp(max=.5)-a.clamp(min=-.5)).clamp(min=0.).prod(1)
    iou = labels[:,4]*inter/(1+(b-a).prod(1)-inter).clamp(min=1e-6)
    delta = torch.cat((a+.5, b-.5), dim=1)
    return delta, iou


def train():
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    data, labels = examples()
    dest = OUT/"crop"
    dest.mkdir(exist_ok=False)
    net = network().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    levels = torch.linspace(.5, .95, 10, device="cuda")
    logs = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(len(data),device="cuda").split(96):
            n = len(idx)
            strength = torch.rand((n,1),device="cuda")
            off = (torch.randn(n,2,device="cuda")*.12*strength).clamp(-.21,.21)
            scale = (torch.randn(n,2,device="cuda")*.22*strength).clamp(-.29,.23).exp()
            x = inputs(data[idx],off,scale)
            delta, iou = targets(labels[idx],off,scale)
            if torch.rand(1).item() < .5:
                x = x.flip(3)
                delta = delta[:,[2,1,0,3]]*delta.new_tensor([-1,1,-1,1])
            x = x*(.85+.3*torch.rand(n,1,1,1,device="cuda")) + .06*torch.randn(n,1,1,1,device="cuda")
            y = net(x.contiguous(memory_format=torch.channels_last))
            quality = F.binary_cross_entropy_with_logits(y[:,:10], (iou[:,None]>=levels).float())
            regress = F.smooth_l1_loss(y[:,10:], delta*8, reduction="none", beta=.5)
            loss = quality+(regress.mean(1)*(iou>.4)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach()*n
        schedule.step()
        logs.append(float(total)/len(data))
        if (epoch+1)%10 == 0:
            print(epoch+1, logs[-1],flush=True)
    torch.save(net.state_dict(),dest/"quality.pt")
    ab.save(dest/"train.json",dict(seed=SEED, epochs=EPOCHS, losses=logs, examples=len(data),
            training=audit.s.SPLIT, cache_sha256=HASH, sha256=ab.sha(dest/"quality.pt")))


if __name__ == "__main__":
    train()
