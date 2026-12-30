"""Read both v1 datasets through Ultralytics on disposable, independent file copies."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from audit_round13 import BASE, OUT, SPLITS, TASKS, path_at, read_csv


def main():
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    import ultralytics
    from ultralytics.data.dataset import YOLODataset

    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(read_csv('manifest.csv'))
    report = dict(ultralytics=ultralytics.__version__, torch=torch.__version__, partitions={})
    for task in TASKS:
        cfg = yaml.safe_load((BASE/task/'data.yaml').read_text(encoding='utf8'))
        if cfg['names'] != {0: task} or cfg['nc'] != 1 or Path(cfg['path']) != BASE/task:
            raise ValueError(task)
        for split in SPLITS:
            if cfg[split] != f'images/{split}':
                raise ValueError(cfg[split])
            subset = [r for r in rows if r['task'] == task and r['split'] == split]
            with tempfile.TemporaryDirectory(dir=OUT) as scratch:
                root = Path(scratch) / task
                for role in ('images', 'labels'):
                    (root/role/split).mkdir(parents=True)
                copied = {}
                for r in subset:
                    for col in ('new_path', 'new_label'):
                        src = path_at(BASE, r[col])
                        dst = root / src.relative_to(BASE/task)
                        shutil.copyfile(src, dst)
                        if col == 'new_path':
                            copied[dst] = r['orig_sha256']
                ds = YOLODataset(img_path=str(root / cfg[split]), data={**cfg, 'path': str(root)},
                                 imgsz=640, augment=False, cache=False, batch_size=4,
                                 rect=False, task='detect')
                expected = {r['uid']: int(r['n_boxes']) for r in subset}
                actual = {Path(x['im_file']).stem: len(x['cls']) for x in ds.labels}
                if len(ds) != len(subset) or expected != actual:
                    raise ValueError((task, split, 'image or label count changed'))
                if any(hashlib.sha256(path.read_bytes()).hexdigest() != sha for path,sha in copied.items()):
                    raise ValueError((task, split, 'changed image'))
                ids = [i for pos in (True, False) for i in
                       [j for j,x in enumerate(ds.labels) if bool(len(x['cls'])) == pos][:2]]
                loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, ids),
                    batch_size=4, num_workers=0, collate_fn=ds.collate_fn)
                batch = next(iter(loader))
                uids = [Path(x).stem for x in batch['im_file']]
                counts = [expected[u] for u in uids]
                n = sum(counts)
                if (len(counts) != 4 or counts.count(0) != 2 or batch['img'].shape != (4, 3, 640, 640)
                        or batch['bboxes'].shape != (n, 4) or torch.any(batch['cls'] != 0)
                        or not torch.isfinite(batch['bboxes']).all()):
                    raise ValueError((task, split, 'invalid mixed batch'))
                key = f'{task}/{split}'
                report['partitions'][key] = dict(indexed=len(ds), boxes=sum(actual.values()),
                    batch_uids=uids, batch_boxes=counts, shape=list(batch['img'].shape))
                print(key, report['partitions'][key], flush=True)
    (OUT/'loader.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
