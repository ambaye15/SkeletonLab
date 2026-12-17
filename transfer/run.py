"""Cross-renderer and negative control checks for a fixed 12 Hz estimator.

Prepare caches only the three synthetic sequences. Private inputs are processed
separately and never saved as images, features, masks, identities or traces.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

from .components import panels
from .reference import reference
from .support import Support, flag

HERE = Path(__file__).resolve().parent
SCENES = ("flap", "rock", "both")
SEEDS = (702, 1856, 8132)
SIDE = 160


def read(path, fps):
    v = cv.VideoCapture(str(path))
    try:
        if not v.isOpened() or not np.isclose(v.get(cv.CAP_PROP_FPS), fps):
            raise ValueError(f"Expected a {fps} Hz input")
        a = []
        while True:
            ok, img = v.read()
            if not ok:
                break
            a.append(img)
        return np.stack(a)
    finally:
        v.release()


def resize(images, masks):
    if images.shape[:3] != masks.shape or len(masks.shape) != 3:
        raise ValueError("Video dimensions must match the mask array")
    h, w = masks.shape[1:]
    sw, sh = (round(SIDE * l / max(h, w)) for l in [w, h])
    frames = np.stack(
        [cv.resize(f, (sw, sh), interpolation=cv.INTER_AREA) for f in images]
    )
    ms = np.stack(
        [
            cv.resize(
                (m > 0).astype(np.uint8), (sw, sh), interpolation=cv.INTER_NEAREST_EXACT
            )
            for m in masks
        ]
    )
    if not np.all(ms.any((1, 2))):
        raise ValueError("At least one empty mask")
    return frames, ms


def letterbox(frames, masks):
    # Keep the aspect ratio. The bars are added after sensor perturbations.
    dy, dx = SIDE - frames.shape[1], SIDE - frames.shape[2]
    padding = [(0, 0), (dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2)]
    img = np.pad(frames, padding + [(0, 0)], constant_values=127)
    ms = np.pad(masks, padding)
    return img, ms


def perturb(frames, mode, seed):
    """Each output frame is computed once and shared by both neighboring pairs."""
    if mode == "clean":
        return frames
    if mode not in ("sensor", "composite"):
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    result = []
    width = frames.shape[2]
    for k, frame in enumerate(frames):
        if mode == "sensor":
            g = frame.astype(float)
        else:
            t = k / 12.0
            a = 0.86 + 0.12 * np.sin(4.3 * t)
            shadow = 1 - 0.39 * np.exp(
                -0.5
                * ((np.arange(width) / width - 0.5 - 0.32 * np.sin(5.2 * t)) / 0.15)
                ** 2
            )
            g = a * cv.GaussianBlur(frame, (5, 5), 1.0) * shadow[None, :, None]
        img = np.clip(g + rng.normal(0.0, 12.0, size=g.shape), 0.0, 255.0).astype(
            np.uint8
        )
        if mode == "composite":
            ok, x = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 31])
            if not ok:
                raise ValueError("JPEG encoding failed")
            img = cv.imdecode(x, cv.IMREAD_COLOR)
        result.append(img)
    return np.stack(result)


def plain(frames, masks):
    """Uncorrected DIS medium, with source and advected destination mask tests."""
    gray = [cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in frames]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xy = np.stack(np.indices(gray[0].shape, dtype=np.float32)[::-1], axis=-1)
    vals = []
    for i in range(len(frames) - 1):
        flow = dis.calc(gray[i], gray[i + 1], None)
        next_mask = cv.remap(
            masks[i + 1].astype(np.float32), xy + flow, None, cv.INTER_LINEAR
        )
        y, x = np.where((masks[i] != 0) & (next_mask > 0.5))
        if not len(x):
            raise ValueError("Missing support for plain DIS")
        height = np.ptp(np.where(masks[i])[0]) + 1
        vals.append(
            np.quantile(np.linalg.norm(flow[y, x], axis=-1), 0.75) * 12.0 / height
        )
    return np.array(vals)


def treatments(freeze, matched=True):
    yield "clean", 0
    for seed in SEEDS:
        yield "sensor", seed
        if not freeze:
            yield "composite", seed
            if matched:
                yield "matched_sensor", seed
                yield "moving", seed
                yield "unseen", seed


def measure(frames, masks, freeze, matched=True):
    from dynamics_study.observe import disturb, extract

    if freeze:
        mid = len(frames) // 2
        frames = np.repeat(frames[mid : mid + 1], len(frames), axis=0)
        masks = np.repeat(masks[mid : mid + 1], len(masks), axis=0)
    for mode, seed in treatments(freeze, matched):
        if mode in ("matched_sensor", "moving", "unseen"):
            a, m = disturb(
                *letterbox(frames, masks),
                seed,
                "sensor" if mode == "matched_sensor" else mode,
            )
        else:
            a, m = letterbox(perturb(frames, mode, seed), masks)
        raw = plain(a, m)
        feats = np.asarray(extract(a, m))
        if feats.ndim != 2 or len(feats) != len(raw) or not np.isfinite(feats).all():
            raise ValueError("Missing or non-finite sensor features")
        yield mode, seed, feats, raw


def prepare_one(job):
    scene, out = job
    cv.setNumThreads(1)
    folder = HERE.parent / "films" / scene
    with np.load(folder / "surface.npz") as data:
        data = dict(data)
    frames = read(folder / "clip.mp4", 24)
    if len(frames) != 120 or data["bone"].shape != frames.shape[:3]:
        raise ValueError("Unexpected film dimensions")
    xs, masks = resize(frames[::2], data["bone"][::2])
    rows = reference(data)
    content = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    for freeze in (False, True):
        for mode, seed, features, raw in measure(xs, masks, freeze):
            key = f"{int(freeze)}_{mode}_{seed}"
            content["f_" + key] = features
            content["r_" + key] = raw
    np.savez_compressed(out / f"{scene}.npz", **content)
    return scene


def predict(features, raw, models):
    yield "raw_DIS", raw
    yield "sensor_DIS", features[:, 0]
    for name in models:
        from dynamics_study.fit import infer

        actual = name
        if name == "switch":
            actual = "broad" if flag(features)["warn"] else "joint"
        y = np.asarray(infer(features.copy(), actual))
        if len(y) != len(raw) or not np.isfinite(y).all():
            raise ValueError(f"Missing or non-finite estimates for {name}")
        yield name, y[:, 0]


def corr(x, y):
    return np.corrcoef(x, y)[0, 1] if min(np.std(x), np.std(y)) > 1e-9 else np.nan


def amplitude(y):
    return np.ptp(np.quantile(y, [0.05, 0.95]))


def summarize(model, mode, seed, y, clean):
    return {
        "method": model,
        "mode": mode,
        "seed": seed,
        "n": len(y),
        "mean": y.mean(),
        "sd": y.std(),
        "p95": np.quantile(y, 0.95),
        "abs_change": np.mean(abs(y - clean)),
        "clean_correlation": corr(y, clean),
    }


def compare(y, truth):
    return {
        "mae": np.mean(abs(y - truth)),
        "bias": np.mean(y - truth),
        "rmse": np.sqrt(np.mean((y - truth) ** 2)),
        "correlation": corr(y, truth),
        "true_mean": truth.mean(),
        "true_sd": truth.std(),
        "sd_ratio": y.std() / truth.std() if truth.std() else np.nan,
        "amp_ratio": amplitude(y) / amplitude(truth) if amplitude(truth) else np.nan,
    }


def score(out, models):
    rows, traces, checks = [], [], []
    support = Support()
    shifts = []
    for scene in SCENES:
        with np.load(out / f"{scene}.npz") as d:
            diff = abs(d["truth"] - d["nearest"])
            checks.append(
                {
                    "scene": scene,
                    "n": len(diff),
                    "visible_pixels": d["pixels"].sum(),
                    "source_pixels": d["source_count"].sum(),
                    "fraction": d["pixels"].sum() / d["source_count"].sum(),
                    "interp_mae": diff.mean(),
                    "interp_max": diff.max(),
                }
            )
            for freeze in (False, True):
                clean = {}
                truth = d["truth"] * int(not freeze)
                for mode, seed in treatments(freeze):
                    key = f"{int(freeze)}_{mode}_{seed}"
                    traces.append(
                        pd.DataFrame(
                            {
                                "scene": scene,
                                "frozen": freeze,
                                "mode": mode,
                                "seed": seed,
                                "frame_24hz": d["frame_24hz"],
                                "truth": truth,
                            }
                        )
                    )
                    shifts.append(
                        {
                            "scene": scene,
                            "frozen": freeze,
                            "mode": mode,
                            "seed": seed,
                            **support.check(d["f_" + key]),
                        }
                    )
                    for model, y in predict(d["f_" + key], d["r_" + key], models):
                        if mode == "clean":
                            clean[model] = y
                        traces[-1][model] = y
                        rows.append(
                            dict(
                                scene=scene,
                                frozen=freeze,
                                **summarize(model, mode, seed, y, clean[model]),
                                **compare(y, truth),
                            )
                        )
    pd.DataFrame(shifts).to_csv(out / "input_shift.csv", index=False)
    support.baseline().to_csv(out / "validation_shift.csv", index=False)
    support.attribution().to_csv(out / "support_features.csv", index=False)
    support.audit().to_csv(out / "support_audit.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "composition.csv", index=False)
    all_traces = pd.concat(traces, ignore_index=True)
    panels(all_traces).to_csv(out / "components.csv", index=False)
    all_traces.to_csv(out / "traces.csv", index=False, float_format="%.9g")
    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    summary = (
        df.groupby(["frozen", "mode", "method"])[
            ["mae", "bias", "correlation", "sd_ratio", "amp_ratio", "abs_change"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


def private(raw, mask, out, models):
    with np.load(mask) as src:
        masks = src["mask"]
    frames = read(raw, 12)
    if len(frames) != 73:
        raise ValueError("Expected the pre-specified 73-frame recording")
    a, m = resize(frames, masks)
    rows, clean = [], {}
    support = Support()
    shifts = []
    for mode, seed, feats, base in measure(a, m, False, matched=False):
        shifts.append({"mode": mode, **support.check(feats)})
        for model, y in predict(feats, base, models):
            if mode == "clean":
                clean[model] = y
            rows.append(summarize(model, mode, seed, y, clean[model]))
    # Release only aggregate statistics for this recording. There is no truth label.
    result = (
        pd.DataFrame(rows)
        .groupby(["mode", "method"])
        .agg(
            pairs=("n", "first"),
            repeats=("seed", "size"),
            mean=("mean", "mean"),
            sd=("sd", "mean"),
            abs_change=("abs_change", "mean"),
            clean_correlation=("clean_correlation", "mean"),
        )
    )
    result.to_csv(out / "real_sensitivity.csv")
    pd.DataFrame(shifts).groupby("mode").mean().to_csv(out / "real_input_shift.csv")
    print(result.round(5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "score", "private"])
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--models",
        nargs="*",
        default=["accuracy", "no_loop", "joint", "broad", "switch"],
    )
    p.add_argument("--raw", type=Path)
    p.add_argument("--mask", type=Path)
    arg = p.parse_args()
    arg.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    if arg.action == "prepare":
        with ProcessPoolExecutor(arg.workers) as pool:
            for name in pool.map(prepare_one, [(k, arg.out) for k in SCENES]):
                print("Prepared", name, flush=True)
        return
    if arg.models:
        import torch

        torch.set_num_threads(1)
    if arg.action == "score":
        score(arg.out, arg.models)
    else:
        if not (arg.raw and arg.mask):
            p.error("The private check requires both --raw and --mask")
        private(arg.raw, arg.mask, arg.out, arg.models)


if __name__ == "__main__":
    main()
