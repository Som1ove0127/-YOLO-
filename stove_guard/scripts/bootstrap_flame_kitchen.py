"""Paired development-image resampling from the exact per-image validation matches."""
import json

import numpy as np


def capture(name, filenames, stats):
    if __package__:
        from . import train_flame_kitchen as trial
    else:
        import train_flame_kitchen as trial
    if len(filenames) != len(set(filenames)) or len(filenames) != trial.ab.SPLITS["dev"][0]:
        raise ValueError("Incomplete validation stream")
    counts = [len(v) for v in stats["target_cls"]]
    if len(counts) != len(filenames) or sum(counts) != trial.ab.SPLITS["dev"][2]:
        raise ValueError("Missing ground truth")
    with (trial.WORK/"sources"/f"{name}.npz").open("xb") as f:
        np.savez_compressed(f, files=filenames, counts=counts, offsets=np.cumsum([len(v) for v in stats["conf"]]),
                            hits=np.concatenate(stats["tp"]), conf=np.concatenate(stats["conf"]))


def unpack(data, files, counts):
    if not np.array_equal(files, data["files"]) or not np.array_equal(counts, data["counts"]):
        raise ValueError("Unpaired images or labels")
    offsets, hits, conf = data["offsets"], data["hits"], data["conf"]
    if (len(offsets) != len(files) or offsets[-1] != len(conf) or hits.shape != (len(conf), 10)
            or np.any(np.diff(offsets, prepend=0) < 0) or not np.isfinite(conf).all()):
        raise ValueError("Incomplete match stream")
    return list(zip(counts, np.split(hits, offsets[:-1]), np.split(conf, offsets[:-1]), strict=True))


def matches(rows, sources, files):
    # Before the deployment threshold. Include all candidates in the AP sweep.
    result = {}
    for name, (images, targets) in sources.SOURCES.items():
        group = [r for f, r in zip(files, rows, strict=True) if sources.source(f) == name]
        if len(group) != images or sum(r[0] for r in group) != targets:
            raise ValueError("Changed source composition")
        result[name] = np.vstack([r[1] for r in group]).sum(0).astype(int).tolist()
    return result


def run(models):
    if __package__:
        from . import train_flame_kitchen as trial, bootstrap_flame_views as boot
    else:
        import train_flame_kitchen as trial
        import bootstrap_flame_views as boot
    folder = trial.WORK/"sources"
    report = json.loads((folder/"sources.json").read_bytes())
    with np.load(folder/"original.npz") as data:
        files, counts = data["files"], data["counts"]
    inputs = {}
    n, draws, seed = len(files), 1000, 42
    for name in models:
        with np.load(folder/f"{name}.npz") as data:
            inputs[name] = unpack(data, files, counts)
        if abs(boot.evaluate(inputs[name], range(n)) - report["models"][name]["full"]) > 1e-7:
            raise ValueError("Cannot reproduce the AP estimate")
    rng = np.random.default_rng(seed)
    values = {k: np.empty(draws) for k in inputs}
    for i in range(draws):
        ids = rng.integers(n, size=n)
        for k, rows in inputs.items():
            values[k][i] = boot.evaluate(rows, ids)
    levels = [2.5, 50, 97.5]
    result = dict(dev=report["dev"], seed=seed, draws=draws, unit="image", metric="map50_95",
                  percentiles=levels, models={})
    for k, series in values.items():
        result["models"][k] = dict(sha256=report["models"][k]["sha256"],
            matches_by_iou=matches(inputs[k], trial.sources, files),
            quantiles=np.percentile(series, levels).tolist(),
            delta_vs_original=np.percentile(series-values["original"], levels).tolist(),
            delta_vs_p=np.percentile(series-values["overlap"], levels).tolist())
    trial.ab.save(folder/"paired_matches.json", result)
    print(result, flush=True)
