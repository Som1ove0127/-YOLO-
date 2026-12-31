"""Rename harvest keys to ASCII video ids.

Windows + non-ASCII file names are painful for the tools around this project
(PowerShell 5.1 mangles them, some label tools refuse them), while the source
video is already recorded in the manifest.  So the harvested frames get keys of
the form v<index>_<seconds> and the manifest keeps the original video path.

Idempotent: frames already named v... are left alone.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "processed" / "r19" / "raw"
MANIFEST = RAW / "manifest.jsonl"

SECONDS = re.compile(r"_(\d+\.\d+)$")


def main():
    recs = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    order: dict[str, int] = {}
    new_recs = []
    renamed = 0
    for rec in recs:
        video = rec["video"]
        if video not in order:
            order[video] = len(order)
        if not re.match(r"^v\d+_", rec["key"]):
            m = SECONDS.search(rec["key"])
            secs = m.group(1) if m else "0000.0"
            new_key = "v%d_%s" % (order[video], secs)
            for sub, ext in (("images", ".jpg"), ("labels", ".txt"), ("previews", ".jpg")):
                src = RAW / sub / (rec["key"] + ext)
                dst = RAW / sub / (new_key + ext)
                if src.is_file() and not dst.exists():
                    src.rename(dst)
            rec["key"] = new_key
            renamed += 1
        new_recs.append(rec)

    MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in new_recs) + "\n", encoding="utf-8")
    print("renamed %d keys, %d videos:" % (renamed, len(order)))
    for video, idx in order.items():
        n = sum(1 for r in new_recs if r["video"] == video)
        print("  v%-2d %-60s %d frames" % (idx, video.rsplit("/", 1)[-1][:60], n))


if __name__ == "__main__":
    main()
