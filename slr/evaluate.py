import json
from pathlib import Path

import cv2
import numpy as np

from .bundle import dump

METRICS = ("intensity", "extent", "frequency", "rhythmicity")


def foreground(rgb, closing=3):
    # Frozen appearance baseline for this mannequin. No truth or box input.
    a = rgb.astype(np.int16)
    r, g, b = a.transpose(2, 0, 1)
    mask = ((b > r * 1.25) & (g > r * 1.20) & (b > g * 0.98)) | (
        (r > g * 1.24) & (g > b * 1.18) & (b > 36)
    )
    mask = mask.astype(np.uint8)
    if closing > 1:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing, closing)),
        )
    n, lab, stats, ctr = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask.astype(bool)
    h, w = mask.shape
    idx = np.arange(1, n)
    weights = stats[1:, cv2.CC_STAT_AREA] / (
        1 + 8 * ((ctr[1:, 0] / w - 0.5) ** 2 + (ctr[1:, 1] / h - 0.5) ** 2)
    )
    seed = idx[np.argmax(weights)]
    # Keep nearby body fragments even if a hand is visually separated.
    dist = np.sqrt(((ctr - ctr[seed]) ** 2).sum(1))
    include = (dist < 0.30 * h) & (stats[:, cv2.CC_STAT_AREA] >= 3)
    include[0] = False
    return include[lab]


def intervals_from_mask(active, t, dt):
    a = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
    return [[float(t[i]), float(t[j - 1] + dt)] for i, j in a.reshape(-1, 2)]


def interval_scores(ref, pred, duration):
    def union(rows):
        out = []
        for a, b in sorted(rows):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    r, p = union(ref), union(pred)
    inter = sum(max(0, min(b, d) - max(a, c)) for a, b in r for c, d in p)
    length = lambda a: sum(v - u for u, v in a)
    total = length(r) + length(p) - inter
    return dict(
        iou=inter / total if total else 1.0,
        onset_abs_s=abs(r[0][0] - p[0][0]) if r and p else None,
        offset_abs_s=abs(r[-1][1] - p[-1][1]) if r and p else None,
        count_error=len(p) - len(r),
        duration_abs_s=abs(length(r) - length(p)),
    )


def detect(masks, t):
    delta = np.zeros(len(t))
    delta[1:] = (masks[1:] ^ masks[:-1]).sum((1, 2)) / np.maximum(
        1, masks[1:].sum((1, 2))
    )
    dt = np.median(np.diff(t))
    from scipy.ndimage import maximum_filter1d

    active = maximum_filter1d(delta, size=max(1, round(0.25 / dt))) > 0.026
    return intervals_from_mask(active, t, dt)


def decoded(path):
    cap = cv2.VideoCapture(str(path))
    arr = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            arr.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not arr:
        raise ValueError("Video unreadable")
    return np.asarray(arr)


def measure(rgb, masks, t, gtflow=None, camera="none"):
    from prism.optical_flow import OpticalFlowSettings, analyze_optical_flow_arrays
    from prism.topology import (
        TopologySettings,
        analyze_flow_states,
        framewise_rms_extent,
    )

    result = dict.fromkeys(METRICS)
    issues = []
    try:
        result["extent"] = framewise_rms_extent(masks)["extent_frame_rms"]
    except ValueError as e:
        issues.append(str(e))

    class Oracle:
        def __init__(self):
            self.i = 0

        def estimate(self, prev, cur):
            # Production skips pairs with an empty mask. Retain original pair IDs.
            i = usable[self.i]
            self.i += 1
            return gtflow[i].copy()

    valid = masks.any(axis=(1, 2))
    usable = np.flatnonzero(valid[:-1] & valid[1:])
    if len(usable) < 1:
        return result, ["No observed pairs"]
    settings = OpticalFlowSettings(
        camera_correction=camera,
        region_mode="source",
        forward_backward_check=False,
        minimum_valid_pixels=25,
        torso_minimum_pixels=12,
    )
    output = analyze_optical_flow_arrays(
        np.ascontiguousarray(rgb[..., ::-1]),
        masks,
        t,
        settings=settings,
        estimator=Oracle() if gtflow is not None else None,
    )
    result["intensity"] = output["measurements"].get(
        "optical_flow_pixel_p75_torso_corrected_body_heights_per_sec_median"
    )
    states = output["flow_states"]
    if len(states["pair_indices"]) >= 8:
        try:
            summary = analyze_flow_states(
                states["total"],
                states["confidence"],
                states["timestamps_sec"],
                pair_indices=states["pair_indices"],
                settings=TopologySettings(
                    d=23, n_points=150, flow_lag_profile_power=1, min_cycles=0
                ),
            )["summary"]
            result["frequency"] = summary["period"]["frequency_hz"]
            result["rhythmicity"] = summary["normalized"].get("periodicity_score")
            issues += [str(d) for d in summary.get("issues", [])]
        except ValueError as e:
            issues.append(str(e))
    else:
        issues.append("Too few consecutive signed-flow states")
    return {
        k: float(v) if v is not None and np.isfinite(v) else None
        for k, v in result.items()
    }, issues


def evaluate(out, closing=3, camera="none"):
    out = Path(out)
    truth = json.loads((out / "truth.json").read_text())
    rgb = decoded(out / "clip.mp4")
    with np.load(out / "scene.npz") as scene:
        shift = (
            scene["camera_shift_px"]
            if "camera_shift_px" in scene
            else np.zeros((len(rgb), 2))
        )
    with np.load(out / "observations.npz") as z:
        m = z["mask"]
        t = z["t"]
        f = z["flow_px"]
    if rgb.shape[:3] != m.shape or len(rgb) != len(t):
        raise ValueError("Video and annotation dimensions or timestamps disagree")
    f = f - np.diff(shift, axis=0).astype(np.float32)[:, None, None, :]
    pred = np.array([foreground(im, closing) for im in rgb])
    intervals = truth["intervals"]
    pred_int = detect(pred, t)
    dt = float(np.median(np.diff(t)))
    result = dict(
        boundaries=interval_scores(intervals, pred_int, t[-1] + dt),
        estimated_intervals=pred_int,
        mask_iou=float((m & pred).sum() / max(1, (m | pred).sum())),
        profiles=[],
        settings=dict(
            closing=closing,
            flow="DIS",
            region_mode="source",
            fixed_camera=bool(np.all(shift == 0)),
            camera_correction=camera,
            min_cycles=0,
            n_points=150,
        ),
    )
    if "mechanical_intervals" in truth:
        result["mechanical_boundaries"] = interval_scores(
            truth["mechanical_intervals"], pred_int, t[-1] + dt
        )
    for a, b in intervals:
        use = np.flatnonzero((t >= a) & (t < b))
        if len(use) < 2:
            continue
        sl = slice(use[0], use[-1] + 1)
        im = rgb[sl]
        ts = t[sl]
        # Ground-truth source-pixel displacement is defined even if subsequently occluded.
        combos = [
            ("ideal", m[sl], f[use[0] : use[-1]]),
            ("dis_true_mask", m[sl], None),
            ("dis_rgb_mask", pred[sl], None),
        ]
        row = {"interval": [a, b], "issues": {}}
        for key, mask, field in combos:
            row[key], row["issues"][key] = measure(
                im, mask, ts, field, "none" if key == "ideal" else camera
            )
        row["absolute_errors"] = {
            key: {
                k: abs(row[key][k] - row["ideal"][k])
                if row[key][k] is not None and row["ideal"][k] is not None
                else None
                for k in METRICS
            }
            for key in ("dis_true_mask", "dis_rgb_mask")
        }
        result["profiles"].append(row)
    suffix = "" if camera == "none" else "_" + camera
    dump(out / f"prism_close{closing}{suffix}.json", result)
    return result
