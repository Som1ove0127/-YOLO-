"""Freeze the current E/I/P/M folders as-is, without split selection or deduplication."""
import hashlib
import json
import shutil
import stat
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/eipm_v1/flame"
FROZEN = ROOT / "data/frozen"
SPLITS = ("train", "val", "test")


def readonly(path):
    path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def freeze(source=SOURCE, parent=FROZEN):
    tag = datetime.now().strftime("eipm_%Y%m%d_%H%M%S_%f")
    dest = parent / tag
    dest.mkdir(parents=True)
    cfg = yaml.safe_load((source / "data.yaml").read_bytes())
    cfg["path"] = dest.resolve().as_posix()
    files = []
    for key in SPLITS:
        cfg[key] = f"{key}/images"
        for kind in ("images", "labels"):
            directory = source / key / kind
            (dest / key / kind).mkdir(parents=True)
            for src in sorted(directory.rglob("*")):
                if not src.is_file() or src.suffix.lower() in {".cache", ".npy"}:
                    continue
                rel = src.relative_to(source)
                dst = dest / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                readonly(dst)
                files.append([rel.as_posix(), hashlib.sha256(dst.read_bytes()).hexdigest()])
    config = dest / "data.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf8")
    readonly(config)
    # Fingerprint paths relative to this snapshot so a new timestamp does not change it.
    payload = json.dumps({"config": dict(cfg, path="."), "files": files},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    manifest = dest / "manifest.json"
    manifest.write_bytes(payload)
    readonly(manifest)
    digest = hashlib.sha256(payload).hexdigest()
    stamp = dest / "SHA256.txt"
    stamp.write_bytes(f"{digest}  manifest.json\n".encode())
    readonly(stamp)
    return config, digest


if __name__ == "__main__":
    print(*freeze(), sep="\n")
