"""Rebuild the site's optical-flow demo from three everyday panel trials.

Run from the repository root with the original panel or a restored equivalent.

    python -m tools.site_dense path/to/panel/A docs/assets/dense.js

The reference is the uncompressed 160 px render at 12 Hz. For each of 59
intervals, the two algorithms share every visible source body pixel whose
surface correspondence is marked valid. In the stressed view the synthetic
screen must also be absent at the source pixel and the nearest pixel to its
true destination. Props, self-occlusions and background are not scored.
Each reported EPE is the sum of Euclidean vector errors divided by the total
number of eligible pixel pairs across the whole clip. Units are px per 1/12 s.
Only the display data use a six-pixel grid, two decimals and WebP compression.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dense.flow import blend, fields
from dynamics_study.observe import GRID, disturb

TASKS = ("flap", "rock", "wipe")
VIEWS = ("clean", "unseen")
STEP = 6
LIMIT = 3_000_000


def get_trial(folder):
    """Load the renderer's motion labels, never any previously degraded RGB."""
    with np.load(folder / "reference.npz", allow_pickle=False) as src:
        frames, ids, u, v = (src[k] for k in ("clean", "ids", "flow", "valid"))
    if (
        frames.shape != (60, 160, 160, 3)
        or frames.dtype != np.uint8
        or ids.shape != frames.shape[:3]
        or u.shape != (59, 160, 160, 2)
        or v.shape != u.shape[:-1]
        or not np.isfinite(v).all()
    ):
        raise ValueError(f"Expected a 60-frame, 160x160 everyday reference in {folder}")
    mask = (ids > 0).astype(np.uint8)
    visible = (v > 0) & (mask[:-1] > 0)
    if not visible.any((1, 2)).all() or not np.isfinite(u[visible]).all():
        raise ValueError(f"Missing or nonfinite reference flow in {folder}")
    # Panel A uses motor seed 42. Respect the original seed when reusing the
    # exporter on a different panel, including the matched screen trajectory.
    metadata = folder / "metadata.json"
    record = (
        json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    )
    if record.get("measurement_hz", 12) != 12 or record.get("passed", True) is not True:
        raise ValueError(f"Expected a mechanically eligible 12 Hz trial in {folder}")
    return frames, mask, u, visible, int(record.get("seed", 42))


def prepare(frames, mask, u, visible, seed, view):
    rgb, observed = disturb(frames, mask, seed, view)
    if view == "clean":
        return rgb, observed, visible
    if view != "unseen":
        raise ValueError("Only fixed-camera clean and unseen views are supported.")
    # An all-ones mask exposes the exact occluder, including pixels beyond
    # the silhouette. It is used solely to construct the reference support.
    _, clear = disturb(frames, np.ones_like(mask), seed, view)
    if not np.array_equal(mask * clear, observed):
        raise ValueError("Unexpected mask transformation in the fixed-camera view")
    keep = visible & (clear[:-1] > 0)
    for t in range(len(keep)):
        destination = GRID + np.where(visible[t, ..., None], u[t], 0).astype(np.float32)
        keep[t] &= cv.remap(clear[t + 1], destination, None, cv.INTER_NEAREST) > 0
    return rgb, observed, keep


def number(x):
    v = round(float(x), 2)
    return int(v) if v.is_integer() else v


def measurements(rgb, observed, truth, keep):
    """Predict from images and observed masks, then score both on the same support."""
    vectors = []
    totals = np.zeros(2, dtype=np.float64)
    count = 0
    for t, support in enumerate(keep):
        x, c = fields(rgb[t], rgb[t + 1], observed[t], observed[t + 1])
        # Candidate 0 is stock OpenCV DIS medium on unmodified grayscale.
        # Compute the unguarded learned blend using only the observed foreground.
        foreground = observed[t] > 0
        if not support.any() or np.any(support & ~foreground):
            raise ValueError(f"Invalid foreground support at pair {t}")
        corrected = np.zeros_like(c[..., 0, :])
        corrected[foreground] = blend(x[foreground], c[foreground])
        raw = c[..., 0, :]
        reference = truth[t]
        target = reference[support].astype(np.float64)
        for j, estimate in enumerate((raw, corrected)):
            error = np.linalg.norm(estimate[support] - target, axis=1)
            if not np.isfinite(error).all():
                raise ValueError(f"Nonfinite predictions at pair {t}")
            totals[j] += error.sum()
        count += len(target)
        y, x = np.nonzero(support[::STEP, ::STEP])
        points = []
        for row, col in zip(y * STEP, x * STEP):
            entries = (*reference[row, col], *raw[row, col], *corrected[row, col])
            points.append([int(col), int(row), *map(number, entries)])
        vectors.append(points)
    dis, calibrated = totals / count
    return {
        "vectors": vectors,
        "dis": round(float(dis), 6),
        "blend": round(float(calibrated), 6),
    }, count


def sheet(frames, quality):
    # Row-major crop for frame t starts at (160*(t%10), 160*floor(t/10)).
    tiles = frames.reshape(6, 10, 160, 160, 3)
    atlas = tiles.transpose(0, 2, 1, 3, 4).reshape(960, 1600, 3)
    ok, data = cv.imencode(".webp", atlas, [cv.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("OpenCV could not encode the WebP sheet")
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")


def export(root, output):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    records, images = {}, {}
    for name in TASKS:
        trial = get_trial(root / name)
        records[name] = {}
        for view in VIEWS:
            rgb, mask, eligible = prepare(*trial, view)
            entry, n = measurements(rgb, mask, trial[2], eligible)
            records[name][view] = entry
            images[name, view] = rgb
            print(
                f"{name:5} {view:6}  n={n:6}  DIS {entry['dis']:.5f}  blend {entry['blend']:.5f}",
                flush=True,
            )
    for quality in (86, 76, 64, 52, 40, 30):
        for (name, view), frames in images.items():
            records[name][view]["img"] = sheet(frames, quality)
        payload = (
            "window.SL_DENSE="
            + json.dumps(records, separators=(",", ":"), allow_nan=False)
            + ";\n"
        )
        if len(payload) <= LIMIT:
            break
    else:
        raise ValueError(
            "Asset exceeds the size budget. Check trial resolution and grid density."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload.encode("ascii"))
    print(f"{output}  {len(payload):,} bytes  WebP quality {quality}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", type=Path, help="Folder containing flap, rock and wipe subfolders"
    )
    parser.add_argument("output", type=Path, help="Output JavaScript file")
    args = parser.parse_args()
    export(args.panel, args.output)
