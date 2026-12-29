"""Package the eight original Blender renders for offline runtime playback."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/kitchen-3d"))
    parser.add_argument("--output", type=Path, default=Path("src/stove_guard/demo_assets"))
    args = parser.parse_args()
    from PIL import Image

    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    keys = {"".join(map(str, bits)) for bits in itertools.product((0, 1), repeat=3)}
    if set(manifest["states"]) != keys:
        raise SystemExit("All eight states must be rendered before packaging.")
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for key in sorted(keys):
        with Image.open(args.input / f"state_{key}.png") as image:
            if list(image.size) != manifest["size"]:
                raise SystemExit("Inconsistent image sizes.")
            destination = args.output / f"state_{key}.webp"
            image.convert("RGB").save(destination, "WEBP", quality=92, method=6)
            hashes[destination.name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest["assets_sha256"] = hashes
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Packaged eight original 3D states", args.output.resolve())


if __name__ == "__main__":
    main()
