"""Frozen 160-square estimator transfer to the RGB clips, scored on wearable timing."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamics_study.observe import extract

from independent.collect import prepare, videos
from independent.score import BOOT, center, corr, interval, phase

cv.setNumThreads(1)


def segment(im):
    side = np.concatenate([im[:, 35:50], im[:, 111:126]], axis=1)
    bg = np.median(side, axis=1, keepdims=True)
    # Preserve signed differences even if the reference image dtype changes.
    delta = np.max(np.abs(im.astype(np.float64) - bg), axis=2)
    m = np.zeros((160, 160), np.uint8)
    m[24:154, 48:106] = delta[24:154, 48:106] > 19
    m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((5, 7), np.uint8))
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((17, 9), np.uint8))
    m = cv.dilate(m, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv.connectedComponentsWithStats(m)
    if n < 2:
        raise ValueError("No central foreground component")
    return (lab == (1 + np.argmax(stats[1:, cv.CC_STAT_AREA]))).astype(np.uint8)


def sample(path):
    cap = cv.VideoCapture(str(path))
    try:
        arr = []
        while True:
            ok, b = cap.read()
            if not ok:
                break
            arr.append(cv.resize(b[:, 80:560], (160, 160), interpolation=cv.INTER_AREA))
        if (
            len(arr) != int(cap.get(cv.CAP_PROP_FRAME_COUNT))
            or cap.get(cv.CAP_PROP_FPS) != 15
        ):
            raise ValueError("Unexpected frame count or nominal FPS")
    finally:
        cap.release()
    # Sample to nominal 12 Hz via linear interpolation, retaining both boundaries.
    stamps = np.linspace(0, len(arr) - 1, 1 + round((len(arr) - 1) * 12 / 15))
    frames = np.stack(
        [
            cv.addWeighted(arr[int(u)], 1 - u % 1, arr[int(np.ceil(u))], u % 1, 0)
            for u in stamps
        ]
    )
    masks = np.stack([segment(b) for b in frames])
    return frames, masks


def features(cache):
    prepare(cache, False)
    with TemporaryDirectory() as d:
        path = Path(d) / "trial.avi"
        for a in (24, 25, 27):
            for key, raw in videos(cache / f"action{a}.part"):
                path.write_bytes(raw)
                frames, masks = sample(path)
                x = extract(frames, masks)
                if not np.isfinite(x).all():
                    raise ValueError(key)
                n = masks.sum((1, 2))
                np.savez(
                    cache / (key + "_features.npz"),
                    x=x,
                    mask_min=n.min(),
                    mask_median=np.median(n),
                    mask_max=n.max(),
                )
                print(key, len(x), int(n.min()), int(n.max()), flush=True)


def adjusted(t):
    """Separate out-of-participant OLS fits with one intercept per activity."""
    out = t.copy()
    onehot = (t.action.to_numpy()[:, None] == [24, 25, 27]).astype(float)
    y = t.gyro_center_pp.to_numpy()
    for name in ("raw", "model"):
        x = np.column_stack((onehot, t[name + "_center_pp"].to_numpy()))
        pred = np.full(len(t), np.nan)
        for person in t.subject.unique():
            test = t.subject.to_numpy() == person
            beta, _, rank, _ = np.linalg.lstsq(x[~test], y[~test], rcond=None)
            if rank < 4:
                raise ValueError("Insufficient independent calibration inputs")
            pred[test] = x[test] @ beta
        out[name + "_ols_pred_pp"] = pred
        out[name + "_ols_abs_pp"] = np.abs(pred - y)
        out[name + "_ols_prior_gain_pp"] = out.prior_abs_pp - out[name + "_ols_abs_pp"]
    out["ols_gain_pp"] = out.raw_ols_abs_pp - out.model_ols_abs_pp
    return out


def measure(cache, out, model):
    from dynamics_study.fit import METHODS, D, infer

    if model not in (*METHODS, "broad", "switch"):
        raise ValueError("Invalid model name")
    rows = []
    refs = {}
    for a in (24, 25, 27):
        for s in range(1, 9):
            for rep in range(1, 5):
                key = f"a{a}_s{s}_t{rep}"
                if key == "a27_s8_t4":
                    continue
                with np.load(cache / (key + "_features.npz")) as d:
                    x = d["x"]
                    chosen = model
                    support = {}
                    if model == "switch":
                        from transfer.support import flag

                        support = flag(x)
                        chosen = "broad" if support["warn"] else "joint"
                        support["chosen"] = chosen
                    pred = np.asarray(infer(x, chosen))[:, 0]
                    if pred.shape != x[:, 0].shape:
                        raise ValueError(key)
                    row = {
                        "trial": key,
                        "subject": s,
                        "action": a,
                        "rep": rep,
                        "pairs": len(x),
                        **support,
                        **{
                            k: float(d[k])
                            for k in ("mask_min", "mask_median", "mask_max")
                        },
                    }
                with np.load(cache / (key + ".npz")) as z:
                    refs[key] = phase(z["gyro"], False)
                row["gyro_center_pp"] = center(refs[key])
                for name, v in [("raw", x[:, 0]), ("model", pred)]:
                    curve = phase(v)
                    row[name + "_center_pp"] = center(curve)
                    row[name + "_abs_pp"] = abs(
                        row[name + "_center_pp"] - row["gyro_center_pp"]
                    )
                    row[name + "_r"] = corr(curve, refs[key])
                    row[name + "_curve"] = curve
                rows.append(row)
    t = pd.DataFrame(rows)
    for i, row in t.iterrows():
        other = t[(t.action == row.action) & (t.subject != row.subject)]
        wrong = t[
            (t.action == row.action) & (t.subject == row.subject) & (t.rep != row.rep)
        ]
        t.loc[i, "prior_abs_pp"] = abs(
            other.gyro_center_pp.median() - row.gyro_center_pp
        )
        for name in ("raw", "model"):
            t.loc[i, name + "_wrong_r"] = np.mean(
                [corr(row[name + "_curve"], refs[k]) for k in wrong.trial]
            )
            t.loc[i, name + "_wrong_abs_pp"] = np.mean(
                abs(row[name + "_center_pp"] - wrong.gyro_center_pp)
            )
    t = adjusted(t.drop(columns=["raw_curve", "model_curve"]))
    t["gain_pp"] = t.raw_abs_pp - t.model_abs_pp
    t["gain_r"] = t.model_r - t.raw_r
    t["repeat_gain_pp"] = t.model_wrong_abs_pp - t.model_abs_pp
    t["repeat_gain_r"] = t.model_r - t.model_wrong_r
    weights = {
        k: hashlib.sha256((D / (k + ".npz")).read_bytes()).hexdigest()
        for k in (("joint", "broad") if model == "switch" else (model,))
    }
    report = {
        "model": model,
        "weights_sha256": weights if model == "switch" else weights[model],
        "pairs": int(t.pairs.sum()),
        "trials": len(t),
        "subjects": t.subject.nunique(),
    }
    if model == "switch":
        report["broad_selected"] = int(t.warn.sum())
        report["joint_selected"] = len(t) - int(t.warn.sum())
    for group, data in [("all", t), *list(t.groupby("action"))]:
        m = data.groupby("subject")[
            [k for k in data if k.endswith(("_abs_pp", "_r", "gain_pp"))]
        ].mean()
        idx = np.random.default_rng(704).integers(0, len(m), size=(BOOT, len(m)))
        report[str(group)] = {k: interval(m[k].to_numpy(), idx) for k in m}
    out.mkdir(exist_ok=True, parents=True)
    t.to_csv(out / f"transfer_{model}.csv", index=False, float_format="%.8f")
    (out / f"transfer_{model}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="joint")
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--reuse-features", action="store_true")
    args = p.parse_args()
    if not args.reuse_features:
        features(args.cache)
    if not args.extract_only:
        measure(args.cache, args.output, args.model)
