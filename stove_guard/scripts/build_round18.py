"""Build an isolated real-only flame cohort. Review grid is 400 x 250 pixels."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from mine_round18 import OUT, ROOT, candidates, locked
from synthesize_round16 import (DATA, DEST, SPLITS, fingerprint, nearest_hashes, normalized,
                                phash, read, review, save_sample, sha256)
from train_round16 import check
from build_round13_v2 import check_v9

TARGET = ROOT / 'data/processed/round18/flame'
FIRE = {
    882: [(79, 103, 196, 182), (183, 50, 271, 98)],
    529: [(194, 209, 315, 219)],
    23: [(0, 116, 400, 214)],
    127: [(115, 75, 312, 190)],
    728: [(86, 67, 263, 175)],
    761: [(21, 53, 297, 222)],
    5766: [(308, 86, 376, 141)],
    896: [(112, 123, 272, 178)],
}
NEG = [1889, 1107, 5627, 1529, 1790, 2269, 2033, 2309, 2146, 1211, 2314, 1843, 2270,
       2176, 6199, 2021, 6513, 1127, 5652, 397, 2452, 2530, 2522, 5528, 1704, 6216,
       1392, 336, 2126, 2025]
# Deliberately selected R13 false alarms, never for training or model selection.
CHALLENGE = [6176, 2362, 1625, 6218, 5695, 354, 1594, 1547, 2119, 2436]


def config():
    return dict(path=str(TARGET), train='images/train', names=['flame'],
                val=str(DEST / 'flame/images/val'))


def sources(numbers):
    pool = candidates()
    rows = {f'R{n:06}': pool[f'R{n:06}'] for n in numbers}
    if len({r['group'] for r in rows.values()}) != len(numbers):
        raise ValueError('Repeated group')
    for row in rows.values():
        locked(ROOT / row['path'], row['sha'])
    check_v9([dict(image_sha=r['sha'], phash=phash(ROOT / r['path'])) for r in rows.values()])
    return rows


def audit(folder):
    files = sorted((folder / 'images/train').glob('*.jpg'))
    labels = sorted((folder / 'labels/train').glob('*.txt'))
    digests = set(map(sha256, files))
    if (len(files) != len(digests) or len(files) != 211 + len(FIRE) + len(NEG)
            or [p.stem for p in files] != [p.stem for p in labels]):
        raise ValueError('Incorrect training files')
    hashes = list(map(phash, files))
    scores = {}
    checks = {tag: sorted((base / 'images' / split).glob('*.*'))
              for tag, base, split, expected in SPLITS}
    checks['challenge'] = [ROOT / row['path'] for row in sources(CHALLENGE).values()]
    for tag, expected in [(t, n) for t, _, _, n in SPLITS] + [('challenge', len(CHALLENGE))]:
        held = checks[tag]
        if len(held) != expected or digests.intersection(map(sha256, held)):
            raise ValueError(tag)
        dist, ids = nearest_hashes(hashes, list(map(phash, held)))
        if min(dist) <= 8:
            i = dist.index(min(dist))
            raise ValueError((tag, files[i].name, held[ids[i]].name, min(dist)))
        scores[tag] = min(dist)
    counts = [len(p.read_text().splitlines()) for p in labels]
    return dict(images=len(files), positives=sum(bool(n) for n in counts), boxes=sum(counts),
                min_phash=scores, dataset=fingerprint(folder))


def build():
    check('real')
    if TARGET.exists():
        raise FileExistsError(TARGET)
    OUT.mkdir(exist_ok=True, parents=True)
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    selected = sources([*FIRE, *NEG, *CHALLENGE])
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        folder = Path(tmp)
        for kind in ['images', 'labels']:
            dst = folder / kind / 'train'
            dst.mkdir(parents=True)
            for p in (DATA / 'real' / kind / 'train').iterdir():
                if not p.name.startswith('pair_'):
                    shutil.copyfile(p, dst / p.name)
        names = []
        for n in [*FIRE, *NEG]:
            uid = f'R{n:06}'
            names.append(uid)
            save_sample(folder, uid, read(ROOT / selected[uid]['path']),
                        [normalized(b) for b in FIRE.get(n, [])])
        review(folder, names, OUT / 'review.jpg', w=260, h=158)
        summary = audit(folder)
        print(summary)
        (folder / 'data.yaml').write_text(yaml.safe_dump(config()), encoding='utf8')
        (folder / 'sources.json').write_text(json.dumps(selected, indent=2), encoding='utf8')
        (OUT / 'data.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
        shutil.copytree(folder, TARGET)


if __name__ == '__main__':
    build()
