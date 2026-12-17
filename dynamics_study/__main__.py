"""Run a saved trial, simulate one motion or measure a new five-second 12 Hz sequence."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import cv2 as cv, torch
from .fit import D, infer
from .extension import FOLLOW, challenge
from .observe import extract, truth
from .evaluate import records
from transfer.support import flag


def measure(x):
    check = flag(x)
    estimates = {
        k: infer(x, k) for k in ("raw", "accuracy", "no_loop", "joint", "broad")
    }
    check["selection"] = "broad" if check["warn"] else "joint"
    estimates["switch"] = estimates[check["selection"]]
    return estimates, check


def save(x, out, y=None):
    p, check = measure(x)
    rows = {"time_s": np.arange(len(x)) / 12}
    if y is not None:
        rows["reference"] = y[:, 0]
        check["scores"] = {
            k: {z: float(a[0]) for z, a in records(y[None], u[None]).items()}
            for k, u in p.items()
        }
    else:
        check["notice"] = (
            "Unvalidated on this input. Preserve original DIS and do not infer hidden joint motion from this measurement."
        )
    for k, z in p.items():
        for j, label in enumerate(("whole", "image_left", "image_right")):
            rows[k + "_" + label] = z[:, j]
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(out / "intensity.csv", index=False)
    (out / "audit.json").write_text(json.dumps(check, indent=2, allow_nan=False))
    print(
        "Selected",
        check["selection"],
        "  |  Input warning",
        check["warn"],
        "  |  Output",
        out,
    )


def input_clip(path, masks):
    a = np.load(masks)
    if "mask" not in a:
        raise ValueError("Expected mask in NPZ input")
    m = a["mask"]
    if m.ndim != 3 or len(m) != 60 or not np.isfinite(m).all():
        raise ValueError("Expected 60 finite foreground masks")
    cap = cv.VideoCapture(str(path))
    frames = []
    if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS) - 12) > 0.01:
        raise ValueError("Expected 12 Hz input")
    for j in range(61):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) != 60 or frames[0].shape[:2] != m.shape[1:]:
        raise ValueError("Expect exactly 60 frames with matching mask dimensions")
    if "t" in a and (
        a["t"].shape != (60,) or not np.allclose(np.diff(a["t"]), 1 / 12, atol=0.001)
    ):
        raise ValueError("Expected timestamps at 12 Hz")
    h, w = m.shape[1:]
    H, W = [round(160 * q / max(h, w)) for q in (h, w)]
    if min(H, W) < 64:
        raise ValueError("Crop to a less elongated region")

    def pack(z, scale):
        k = cv.resize(z, (W, H), interpolation=scale)
        return cv.copyMakeBorder(
            k,
            (160 - H) // 2,
            (161 - H) // 2,
            (160 - W) // 2,
            (161 - W) // 2,
            cv.BORDER_CONSTANT,
        )

    return extract(
        np.array([pack(f, cv.INTER_AREA) for f in frames]),
        np.array([pack((f > 0).astype("uint8"), cv.INTER_NEAREST) for f in m]),
    )


def main():
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("replay")
    demo.add_argument("id", type=int, choices=range(240, 312), metavar="ID_240_TO_311")
    new = sub.add_parser("simulate")
    new.add_argument("id", type=int)
    new.add_argument("--mp4", action="store_true",
                     help="Also write a side-by-side comparison.mp4 (requires FFmpeg with libx264)")
    video = sub.add_parser("video")
    video.add_argument("path", type=Path)
    video.add_argument("masks", type=Path)
    for q in [demo, new]:
        q.add_argument("--view", choices=FOLLOW, default="moving")
    for q in [demo, new, video]:
        q.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output folder")
    if a.command == "video":
        save(input_clip(a.path, a.masks), a.out)
        return
    if a.command == "replay":
        d = np.load(D / "confirm.npz")
        save(d["x"][a.id - 240, FOLLOW.index(a.view)], a.out, d["y"][a.id - 240])
        return
    if a.mp4:
        from shutil import which
        if not which("ffmpeg"):
            p.error("--mp4 requires ffmpeg on PATH")
    if not 0 <= a.id <= 10000000:
        p.error("Choose a nonnegative motion index up to 10000000")
    import tempfile
    from .physics import worker
    from .scene import render

    with tempfile.TemporaryDirectory() as d:
        r = worker((a.id, Path(d)))
        if not r["passed"]:
            raise RuntimeError(
                "Mechanical audit rejected this motion. " + json.dumps(r)
            )
        rig = dict(np.load(Path(d) / f"{a.id:03d}.npz"))
    frames, bones, u, v, params = render(rig, a.id)
    observed, mask = challenge(frames, (bones > 0).astype("uint8"), a.id, a.view)
    save(extract(observed, mask), a.out, truth(bones, u, v))
    np.savez_compressed(
        a.out / "reference.npz",
        clean=frames,
        observed=observed,
        mask=mask,
        ids=bones,
        flow=u,
        valid=v,
    )
    (a.out / "motion.json").write_text(
        json.dumps(dict(**r, **params, condition=a.view), indent=2)
    )
    if a.mp4:
        from tools.compare import comparison
        comparison(frames, observed, a.id, a.view, a.out / "comparison.mp4")
    for name, arr in [("observed", observed), ("clean", frames)]:
        f = cv.VideoWriter(
            str(a.out / (name + ".avi")), cv.VideoWriter_fourcc(*"MJPG"), 12, (160, 160)
        )
        if not f.isOpened():
            raise RuntimeError(
                "MJPG writer unavailable. Exact BGR frames saved in reference.npz"
            )
        for image in arr:
            f.write(image)
        f.release()


if __name__ == "__main__":
    main()
