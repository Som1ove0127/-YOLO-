"""Local model choices shared by diagnostics, still images and live workers."""

from pathlib import Path

U2_STOVE = "r19-u2-stove"
U2_RECOVER = "r19-u2-recover"
U2_DIM = "r19-u2-dim"
HD_REPLAY_MODELS = frozenset({"r19-u2-640", U2_STOVE, U2_RECOVER, U2_DIM})

FLAME = {
    U2_DIM: "models/runs/flame_focus_0101/dim/weights/best.pt",
    U2_RECOVER: "models/runs/flame_focus_0101/recover/weights/best.pt",
    U2_STOVE: "models/runs/flame_ab_0101/stove/weights/best.pt",
    "r19-u2-640": "models/runs/r19_u2_640/weights/best.pt",
    "r19-u2-960": "models/runs/r19_u2_960/weights/best.pt",
    "r18s": "models/runs/r18_flame_s_42/weights/best.pt",
    "v7": "models/runs/flame_v7/weights/best.pt",
    "r13": "models/runs/r13v21_flame_balance/blend50.pt",
    "r14": "models/runs/r14_blue/weights/best.pt",
    "r15": "models/runs/r15_review_flame/weights/best.pt",
    "baseline": "models/runs/gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt",
    "v6": "models/runs/flame_v6/weights/last.pt",
}
IMAGE_OVERLAP = "models/runs/flame_overlap_stage2/overlap/weights/best.pt"
IMAGE_ORIENTED = "models/runs/flame_oriented_next/oriented/weights/best.pt"
IMAGE_BURNER = "models/runs/flame_burner_0101/burner/weights/best.pt"
IMAGE_WARM = "models/runs/flame_warm_0101/warm/weights/best.pt"
IMAGE_SECONDARY = "models/runs/flame_medium_0101/medium/weights/best.pt"
IMAGE_TRIAL = "models/runs/flame_v11_context/weights/best.pt"
POT = {
    "r19-pot-ft": "models/runs/r19_pot_ft/weights/best.pt",
    "r19-pot-640-2": "models/runs/r19_pot_640-2/weights/best.pt",
    "v2": "models/runs/kitchen_safety_pot_v2_grouped_30ep_noamp/weights/best.pt",
    "v3": "models/runs/pot_v3/weights/last.pt",
    "r14": "models/runs/r14_mix_cookware/weights/best.pt",
    "r15": "models/runs/r15_review_cookware/weights/best.pt",
}


EIPM_RUN = "models/runs/eipm_20270102_144908_144728"
# Order defines automatic selection. The historical and retrained E/M are distinct.
FUSIONS = {
    "quad_p": (FLAME[U2_RECOVER], IMAGE_SECONDARY, IMAGE_OVERLAP, IMAGE_ORIENTED),
    "em_tta": (f"{EIPM_RUN}/extension/to80/E/weights/best.pt", f"{EIPM_RUN}/M/weights/best.pt"),
}
FUSION_NAMES = {"quad_p": "E + I + P + M", "em_tta": "E + M"}
FUSION_LABELS = {"quad_p": "首选 · E + I + P + M · 等权四模型 · 16 次推理",
                 "em_tta": "次选 · E + M · 三视角 WBF · 6 次推理"}
FUSION_THRESHOLDS = {"quad_p": .30, "em_tta": 0.4224224224224224}


# Presets only select the fire detector. Camera/video overrides stay in force.
PRESETS = {
    "quad_p": ("高精度", "E + I + P + M", "四模型多尺度复查，适合单图与离线复核"),
    "em_tta": ("均衡", "E + M", "双模型三视角融合，适合视频分析"),
    U2_RECOVER: ("高性能", "E 单模型", "单次主检，优先减少逐帧耗时"),
}


def preset_key(config) -> str:
    return config.flame_profile or model_key(config.weights, FLAME)


def installed_fusions(root: Path) -> list[str]:
    return [key for key, paths in FUSIONS.items() if all((root / name).is_file() for name in paths)]


REPLAY_NAMES = {"global": "跟随全局配置", **FUSION_NAMES, "r18s": "R18S + R13 暖色复查"}


def replay_models(root: Path) -> list[str]:
    choices = ["global", *installed_fusions(root)]
    if all((root / FLAME[k]).is_file() for k in ("r18s", "r13")):
        choices.append("r18s")
    return choices


def default_flame(root: Path) -> Path | None:
    if all((root / FLAME[k]).is_file() for k in ("r18s", "r13")):
        return root / FLAME["r18s"]
    return next(
        (root / FLAME[k] for k in ("r13", "v7", "baseline") if (root / FLAME[k]).is_file()),
        None,
    )


def default_cookware(root: Path) -> Path | None:
    return next(
        (root / POT[k] for k in ("r15", "v2") if (root / POT[k]).is_file()),
        None,
    )


def r18s_input_size(width: int, base: int) -> int:
    """Resolve distant burners on HD inputs, retaining custom inference sizes."""
    return 960 if width >= 960 and base == 640 else base


def model_key(weights, catalog):
    if not weights:
        return "none"
    return next(
        (
            key
            for key, path in catalog.items()
            if Path(weights).as_posix().endswith(path)
        ),
        "custom",
    )
