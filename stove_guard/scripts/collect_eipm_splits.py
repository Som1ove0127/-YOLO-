"""Collect the verified E/I/P/M splits without changing the experiment directories."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/eipm_v1/flame"
EVIDENCE = ROOT / "docs/evidence/flame_trials/eipm_v1/verification.json"
SPLITS = ("train", "val", "test")


def verify(folder, split, expected):
    """Compare filenames, image bytes and label bytes to the frozen evidence."""
    images = list((folder / "images").iterdir())
    labels = {p.name for p in (folder / "labels").iterdir()}
    if len(images) != len(labels) or labels != {p.stem + ".txt" for p in images}:
        raise ValueError(f"Unpaired labels in {folder}")
    digest = hashlib.sha256()
    positives = boxes = 0
    hashes = set()
    for p in sorted(images, key=lambda p: p.name.casefold() if split == "val" else p.name):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        hashes.add(h)
        raw = (folder / "labels" / (p.stem + ".txt")).read_bytes()
        count = sum(bool(line.strip()) for line in raw.decode("utf-8-sig").splitlines())
        positives += count > 0
        boxes += count
        digest.update(f"{p.name}\t{h}\t{hashlib.sha256(raw).hexdigest()}\n".encode())
    actual = [len(images), positives, boxes, digest.hexdigest()]
    if actual != expected:
        raise ValueError(f"Unexpected {split} content in {folder}: {actual}")
    return hashes


def collect():
    models = json.loads(EVIDENCE.read_bytes())["models"]
    expected = models["E"]
    if any(m[k] != expected[k] for m in models.values() for k in SPLITS):
        raise ValueError("The four original split records disagree")
    config = dict(path=DATA.as_posix(), names=["flame"], **{s: f"{s}/images" for s in SPLITS})
    target = DATA / "data.yaml"
    if target.exists() and yaml.safe_load(target.read_bytes()) != config:
        raise ValueError(f"Refusing to overwrite {target}")
    # The test directory already exists from the held-out split preparation.
    seen = verify(DATA / "test", "test", expected["test"])
    with tempfile.TemporaryDirectory(dir=DATA.parent) as scratch:
        pending = {}
        for split in ("train", "val"):
            dest = DATA / split
            if not dest.exists():
                cfg = yaml.safe_load((ROOT / expected["config"]).read_bytes())
                source = Path(cfg["path"]) / cfg[split]
                if source.name != "images":
                    raise ValueError(f"Expected images directory: {source}")
                dest = Path(scratch) / split
                for part in ("images", "labels"):
                    shutil.copytree(source.parent / part, dest / part)
                pending[split] = dest
            hashes = verify(dest, split, expected[split])
            if seen & hashes:
                raise ValueError(f"Cross-split image overlap in {split}")
            seen.update(hashes)
        for split, folder in pending.items():
            folder.rename(DATA / split)
        if not target.exists():
            with target.open("x", encoding="utf-8") as stream:
                yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
    for split in SPLITS:
        print(split, *expected[split])
    print(target)


if __name__ == "__main__":
    collect()
