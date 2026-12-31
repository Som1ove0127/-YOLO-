"""Train-only blue-flame composites. All reference coordinates use a 400 by 250 grid."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from stove_guard.dataset_integrity import nearest_hashes, phash, sha256
from train_round15 import BASE, DEST, ROOT, sha, target_rows, verify_inputs

OUT = ROOT / 'outputs/round16'
DATA = ROOT / 'data/synthetic/round16'
ARMS = ('real', 'transfer')
# New visible-flame annotations on cookware TRAIN images. Watermarks stay intact.
RELABEL = {
    'N028496': [(158, 186, 312, 235)],
    'N028640': [(0, 165, 58, 188), (137, 154, 294, 183)],
    'N029385': [(123, 155, 257, 210)],
    'N030204': [(137, 100, 300, 175)],
    'N030232': [(83, 202, 224, 229)],
    'N030305': [(173, 189, 292, 217)],
    'N036872': [(74, 216, 264, 250)],
    'N036877': [(0, 196, 95, 217), (196, 137, 294, 154)],
    'N036879': [(82, 144, 254, 211)],
    'N036928': [(127, 158, 289, 181)],
    'N036930': [(164, 163, 277, 198)],
    'N036933': [(115, 134, 192, 154), (202, 172, 285, 222)],
    'N037007': [(87, 147, 152, 180), (250, 130, 298, 174)],
}
# Center and radii of the flame envelope, clockwise angle, front arc only under pots.
SITES = [
    ('N035868', 121, 142, 32, 19, -5, False),
    ('N035868', 251, 113, 29, 16, 5, False),
    ('N035889', 117, 129, 33, 23, 0, False),
    ('N035889', 275, 110, 29, 18, 5, False),
    ('N035948', 182, 58, 53, 36, -12, False),
    ('O002796', 131, 53, 29, 13, 0, False),
    ('O002796', 276, 102, 24, 14, 0, False),
    ('O002821', 115, 161, 33, 30, -12, False),
    ('O002821', 205, 61, 21, 16, 8, False),
    ('R000777', 310, 114, 57, 31, -7, False),
    ('R000803', 112, 158, 38, 27, -10, False),
    ('R000803', 208, 70, 26, 16, -9, False),
    ('R000956', 190, 101, 45, 23, 0, False),
    ('O002819', 111, 132, 41, 8, -2, True),
    ('O002819', 315, 145, 39, 9, 1, True),
    ('N030126', 201, 93, 39, 11, 3, True),
    ('N030181', 191, 191, 49, 11, 1, True),
    ('N030183', 111, 161, 46, 9, 0, True),
]
# Donors are cut from the reviewed flame training partition only.
RINGS = {'O002724': (25, 29, 351, 226), 'O002729': (48, 60, 351, 214),
         'O002766': (39, 66, 359, 212), 'R000263': (18, 18, 388, 225)}
ARCS = {'N036890': (38, 190, 228, 232), 'O002739': (107, 103, 308, 155),
        'R005823': (174, 130, 349, 170), 'R005760': (107, 171, 203, 208)}


def read(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)


def crop(im, bounds):
    x1, y1, x2, y2 = bounds
    w, h = im.shape[1] / 400, im.shape[0] / 250
    return im[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]


def extract(im):
    """Soft blue chroma matte with tapered edges. Keep cyan cores and actual jet spacing."""
    b, g, r = cv2.split(im.astype(np.float32) / 255)
    blue = b - np.minimum(r, g)
    strength = np.clip((blue - .07) * 2.8, 0, 1) * np.clip((b - r + .03) * 5, 0, 1)
    strength = cv2.GaussianBlur(strength, (0, 0), .9)
    h, w = b.shape
    edge = np.minimum(np.hanning(h)[:, None], np.hanning(w)[None, :])
    strength *= np.clip(edge * 18, 0, 1)
    layer = np.stack([b, .70*g + .09*b, .68*r + .10*b], axis=-1) * strength[..., None]
    peak = float(np.percentile(layer[:, :, 0], 98))
    if peak < .1:
        raise ValueError('No usable donor')
    return np.clip(layer / peak, 0, 1).astype(np.float32)


def composite(im, layer, site, variant):
    uid, x, y, rx, ry, angle, pot = site
    h, w = im.shape[:2]
    sw, sh = w / 400, h / 250
    centre = (x * sw, y * sh)
    width = round(2 * rx * sw * (1., .94, 1.06)[variant])
    height = round(2 * ry * sh * (1., .86, 1.05)[variant])
    if variant == 1:
        layer = cv2.flip(layer, 1)
    layer = cv2.resize(layer, (width, height), interpolation=cv2.INTER_AREA)
    theta = np.deg2rad(angle)
    a, b = np.cos(theta), np.sin(theta)
    rot = np.array([[a, -b*sw/sh], [b*sh/sw, a]])
    shift = centre - rot @ np.array([width/2, height/2])
    light = cv2.warpAffine(layer, np.column_stack([rot, shift]), (w, h))
    # Suppress light behind the base of the pot, not the visible front edge.
    if pot:
        local_y = (np.arange(h)[:, None] - centre[1]) / height
        light *= np.clip((local_y + .42)*8, 0, 1)[..., None]
    glow = cv2.GaussianBlur(light, (0, 0), max(1., width*.032))
    base = im.astype(np.float32) / 255
    gain = (.76, .58, .84)[variant]
    mixed = base + (1-base) * gain * np.clip(light * .94 + glow * .32, 0, 1)
    visible = (mixed[:, :, 0] - base[:, :, 0] > .095) & (light[:, :, 0] > .17)
    if int(visible.sum()) < max(12, width * height * .04):
        raise ValueError(('Insufficient visible pixels', uid, variant))
    left, top, bw, bh = cv2.boundingRect(visible.astype('uint8'))
    box = ((left+bw/2)/w, (top+bh/2)/h, bw/w, bh/h)
    return np.rint(255*mixed).astype(np.uint8), box


def normalized(box):
    x, y, right, bottom = box
    return (x+right)/800, (y+bottom)/500, (right-x)/400, (bottom-y)/250


def label_text(boxes):
    return ''.join('0 ' + ' '.join(f'{v:.8f}' for v in box) + '\n' for box in boxes)


def save_sample(folder, name, im, boxes):
    ok, data = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(name)
    image = folder / 'images/train' / (name + '.jpg')
    label = folder / 'labels/train' / (name + '.txt')
    image.write_bytes(data.tobytes())
    label.write_text(label_text(boxes), encoding='utf8', newline='\n')
    if len(target_rows(label)) != len(boxes):
        raise ValueError(name)


def generate(folder):
    for task in ('flame', 'cookware'):
        verify_inputs(task)
    records = json.loads((BASE / 'records.json').read_bytes())
    flame = {r['uid']: r for r in records['flame']}
    cookware = {r['uid']: r for r in records['cookware']}
    extras = set(RELABEL) | {s[0] for s in SITES if s[0] not in flame}
    donors = RINGS | ARCS
    if (extras.intersection(flame) or not extras <= cookware.keys()
            or any(flame[uid]['boxes'] < 1 for uid in donors)
            or any(flame[s[0]]['boxes'] for s in SITES if s[0] in flame)
            or set(RELABEL).intersection(s[0] for s in SITES)):
        raise ValueError('Review source assignment')
    inputs = {uid: BASE / t / 'images/train' / r['image'] for t, recs in
              [('cookware', cookware), ('flame', flame)] for uid, r in recs.items()}
    textures = {uid: extract(crop(read(inputs[uid]), bounds)) for uid, bounds in donors.items()}
    for arm in ARMS:
        for kind in ('images', 'labels'):
            (folder / arm / kind / 'train').mkdir(parents=True)
        cfg = dict(path=str(DATA / arm), train='images/train', names=['flame'],
                   val=str(DEST / 'flame/images/val'))
        (folder / arm / 'data.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
    # Re-encode both sets identically. No hard links to any prior training files.
    real = {}
    for uid in sorted(flame.keys() | extras):
        boxes = (target_rows(BASE / 'flame/labels/train' / (uid + '.txt')) if uid in flame
                 else [normalized(b) for b in RELABEL.get(uid, [])])
        real[uid] = boxes
        im = read(inputs[uid])
        for arm in ARMS:
            save_sample(folder / arm, uid, im, boxes)
    # One extra positive per slot for both arms. Keep identical number of batches.
    control = sorted(set(RELABEL) | donors.keys() | {'R000049', 'R000272', 'R000619',
                     'O002719', 'N036852', 'N036889', 'N036981', 'N036994', 'O002832', 'R000986'})
    control = [uid for uid in control if len(real[uid]) == 1]
    pairs = []
    for i, site in enumerate(SITES):
        uid = site[0]
        choices = list(ARCS if site[-1] else RINGS)
        for variant, gain in enumerate((.86, .58, .98)):
            donor = choices[(i+variant) % len(choices)]
            cycle, offset = divmod(len(pairs), len(control))
            ref = control[(offset + cycle) % len(control)]
            name = f'pair_{len(pairs):03}'
            background = np.rint(read(inputs[uid]) * gain).astype(np.uint8)
            image, box = composite(background, textures[donor], site, variant)
            save_sample(folder / 'transfer', name, image, [box])
            ctrl = np.rint(read(inputs[ref]) * gain).astype(np.uint8)
            save_sample(folder / 'real', name, ctrl, real[ref])
            pairs.append(dict(id=name, background=uid, donor=donor, control=ref, exposure=gain,
                              site=i, variant=variant, under_pot=site[-1], box=box))
    return dict(pairs=pairs, real_images=len(real), new_labels=sorted(RELABEL),
                backgrounds=sorted({s[0] for s in SITES}), donors=sorted(donors))


def review(folder, names, output, cols=4, w=288, h=186):
    sheet = Image.new('RGB', (cols*w, ((len(names)+cols-1)//cols)*(h+18)))
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        x, y = i%cols*w, i//cols*(h+18)
        with Image.open(folder / 'images/train' / (name+'.jpg')) as im:
            thumb = im.resize((w, h))
        sheet.paste(thumb, (x, y+18))
        draw.text((x+3, y+2), name, 'white')
        for a, b, c, d in target_rows(folder / 'labels/train' / (name+'.txt')):
            draw.rectangle((x+(a-c/2)*w, y+18+(b-d/2)*h, x+(a+c/2)*w, y+18+(b+d/2)*h),
                           outline='#ff5048', width=1)
    sheet.save(output, quality=95)


def fingerprint(folder):
    sums = {f.relative_to(folder).as_posix(): sha(f.read_bytes()) for kind in ('images','labels')
            for f in (folder / kind / 'train').iterdir()}
    return sha(json.dumps(sums, sort_keys=True).encode())


PRIOR = DEST.parent / 'flame_commons_12'
SPLITS = [('validation', DEST / 'flame', 'val', 24), ('old_val', PRIOR, 'val', 15),
          ('test', DEST / 'flame', 'test', 34), ('prior', PRIOR, 'test', 17)]


def screening(data=DATA, arms=ARMS):
    result = {}
    for arm in arms:
        folder = data / arm
        files = sorted((folder / 'images/train').glob('*.jpg'))
        digests = {sha256(f) for f in files}
        hashes = [phash(f) for f in files]
        if len(files) != 265 or len(digests) != len(files):
            raise ValueError('Duplicate training images')
        scores = {}
        for tag, base, split, expected in SPLITS:
            held = list((base / 'images' / split).glob('*.*'))
            if len(held) != expected or digests.intersection(map(sha256, held)):
                raise ValueError(tag)
            distance = min(nearest_hashes(hashes, [phash(f) for f in held])[0])
            if distance <= 8:
                raise ValueError((tag, distance))
            scores[tag] = distance
        labels = [p.read_text().splitlines() for p in (folder / 'labels/train').glob('*.txt')]
        result[arm] = dict(images=len(files), boxes=sum(map(len, labels)),
                           positives=sum(bool(s) for s in labels), min_phash=scores)
        if len(labels) != 265 or result[arm]['boxes'] != 297 or result[arm]['positives'] != 210:
            raise ValueError('Unbalanced training data')
    return result


def build():
    if DATA.exists():
        raise FileExistsError(DATA)
    DATA.parent.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=DATA.parent) as tmp:
        stage = Path(tmp) / 'ready'
        meta = generate(stage)
        meta['hashes'] = {arm: fingerprint(stage / arm) for arm in ARMS}
        screening(stage)
        names = [p['id'] for p in meta['pairs']]
        for i in range(0, len(names), 24):
            review(stage/'transfer', names[i:i+24], OUT / f'sheet{i//24}.jpg')
        review(stage/'real', sorted(RELABEL), OUT / 'relabeled.jpg')
        raw = json.dumps(meta, sort_keys=True, indent=2).encode()
        (stage / 'manifest.json').write_bytes(raw)
        print('review lock', sha(raw), len(names), meta['real_images'], flush=True)
        stage.rename(DATA)


def build_pot():
    """Follow-up trial: start with the control, swap only identical-index under-pot pairs."""
    meta = json.loads((DATA / 'manifest.json').read_bytes())
    for arm in ARMS:
        if fingerprint(DATA / arm) != meta['hashes'][arm]:
            raise ValueError(arm)
    selected = {r['id'] for r in meta['pairs'] if r['under_pot']}
    if len(selected) != 15 or (DATA / 'pot').exists():
        raise ValueError('Unexpected subset or destination already exists')
    with TemporaryDirectory(dir=DATA.parent) as tmp:
        stage = Path(tmp) / 'pot'
        for kind in ('images', 'labels'):
            sub = Path(kind) / 'train'
            (stage / sub).mkdir(parents=True)
            for item in (DATA / 'real' / sub).iterdir():
                source = 'transfer' if item.stem in selected else 'real'
                shutil.copyfile(DATA / source / sub / item.name, stage / sub / item.name)
        cfg = dict(path=str(DATA / 'pot'), train='images/train', names=['flame'],
                   val=str(DEST / 'flame/images/val'))
        (stage / 'data.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
        print(screening(Path(tmp), ['pot']), fingerprint(stage))
        stage.rename(DATA / 'pot')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pot-only', action='store_true')
    if parser.parse_args().pot_only:
        build_pot()
    else:
        build()
