"""Compare candidates with the original 20 cases plus fixed hard negatives and fires."""

import argparse
import json
from pathlib import Path

from compare_refinement import ROOT, RUN, compare_flames

HASHES = {
    "ankeny": "4d5e2ee0d9887e5141f537fefa891423a020158242ad0d19bf61fce0add34780",
    "prevent": "4449cbcfb73437bcf8009719132b998bdcf1c52ba8f4d11b8e7c85ad231df282",
    "water": "48096bf8ec2703cd37e6059dc6d065c938046766c75ccd0be7eaa43280340250",
    "grease": "56e96bebd23c15dafb6cc41cd6739868144c5199170338976e27f086ea4a6edd",
}
EXTRA = {
    name: [(t, "extra_negative", []) for t in seconds]
    for name, seconds in {
        "ankeny": [60, 84],
        "prevent": [28, 84, 112, 140],
        "water": [11, 22, 54, 76],
    }.items()
}
EXTRA["grease"] = [
    (20, "extra_warm", [55, 94, 122, 145]),
    (60, "extra_warm", [105, 81, 125, 103]),
    (119, "extra_warm", [230, 70, 275, 128]),
    (139, "extra_warm", [0, 0, 254, 139]),
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    weights = [
        ("v7_best", RUN / "flame_v7/weights/best.pt"),
        ("v8_best", RUN / "flame_v8_blue/weights/best.pt"),
        ("v8_last", RUN / "flame_v8_blue/weights/last.pt"),
    ]
    folder = parser.parse_args().folder
    result = compare_flames(folder, weights, EXTRA, HASHES)
    for size in (832, 960, 1280):
        print("Resolution", size)
        result[str(size)] = compare_flames(folder, weights[:2], EXTRA, HASHES, size)[
            "models"
        ]
    result["low_light"] = compare_flames(
        folder, weights[:1], EXTRA, HASHES, "low_light"
    )["models"]
    result["extra_video_sha256"] = HASHES
    (ROOT / "outputs/blue_comparison.json").write_text(
        json.dumps(result, indent=1), encoding="utf8"
    )
