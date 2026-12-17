"""Stream a constant-rate video with per-frame subject masks. Save vector fields optionally."""

from .engine import *
import argparse, csv
from .envelope import summary, sharp
from .bounds import quantile_range


def resize(a, w):
    h, n = a.shape[:2]
    s = min(1, w / max(h, n))
    return (max(1, round(n * s)), max(1, round(h * s)))


def run(
    video,
    masks,
    out,
    limit=288,
    device="cpu",
    fast=False,
    dense=False,
    active=False,
    sparse_only=False,
):
    if fast and active:
        raise ValueError("Choose one mode")
    if not fast:
        import torch

        if device == "cpu":
            torch.set_num_threads(2)
    cv.setNumThreads(1)
    cap = cv.VideoCapture(str(video))
    fps = cap.get(cv.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Readable constant frame rate required")
    with np.load(masks) as archive:
        m = archive["mask"].astype(bool)
        times = archive["t"] if "t" in archive else np.arange(len(m)) / fps
    if (
        m.ndim != 3
        or len(m) < 2
        or len(times) != len(m)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Provide mask[T,H,W] and optional increasing t[T] in seconds.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a new output directory")
    records = []

    def read(i):
        ok, x = cap.read()
        if not ok or m[i].shape != x.shape[:2]:
            raise ValueError(f"Mask/video mismatch at {i}")
        wh = resize(x, limit)
        return cv.resize(x, wh, interpolation=cv.INTER_AREA), cv.resize(
            m[i].astype("uint8"), wh, interpolation=cv.INTER_NEAREST_EXACT
        ) > 0

    a, ma = read(0)
    for i in range(len(m) - 1):
        b, mb = read(i + 1)
        dt = float(times[i + 1] - times[i])
        row = dict(
            frame=i,
            t=float(times[i]),
            dt=dt,
            status="missing_mask",
            fraction=0,
            valid=False,
        )
        if ma.any() and mb.any():
            z = candidates(a, b, ma, mb, device, fast, register=not sparse_only)
            r = combine(z, ma, mb, fast, active)
            mask = r["valid"]
            count = int(mask.sum())
            h = float(np.ptp(np.where(ma)[0]) + 1)
            row.update(
                status=r["status"],
                fraction=count / ma.sum(),
                valid=bool(count >= 100 and count >= ma.sum() * 0.2),
                height=h,
                noise=r["noise"],
            )
            if row["valid"]:
                scale = h * dt
                speed = norm(r["residual"][mask]) / scale
                row.update(
                    p75=float(np.quantile(speed, 0.75)),
                    p90=float(np.quantile(speed, 0.90)),
                    score=float(r["score"][mask].mean()),
                )
                row["p75_lo_10pct_025px"], row["p75_hi_10pct_025px"] = quantile_range(
                    speed, delta=0.25 / scale
                )
                if not fast:
                    # Sensitivity analysis, not confidence bounds. Scale so the Hilbert norm equals RMS speed.
                    bnd = summary(
                        *[z[k][mask] / (scale * np.sqrt(count)) for k in ["d", "r"]]
                    )
                    for rho, name in [(0.5, "50"), (0.9, "90")]:
                        row["rms_lo" + name], row["rms_hi" + name] = sharp(
                            **bnd, rho=rho
                        )
            if dense:
                np.savez_compressed(out / f"{i:06d}.npz", **r)
        records.append(row)
        a, ma = b, mb
    if cap.read()[0]:
        raise ValueError("Video has additional frames")
    cap.release()
    with (out / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in records for k in row))
        )
        w.writeheader()
        w.writerows(records)
    vals = [d["p75"] for d in records if d["valid"]]
    verified = [
        d["p75"]
        for d in records
        if d["valid"] and d["status"] in ("static", "fitted", "registered")
    ]
    stats = dict(
        method="prepared_DIS" if fast else ("active" if active else "blend"),
        pairs=len(records),
        usable=len(vals),
        camera_supported=len(verified),
        working_width=a.shape[1],
        working_height=a.shape[0],
        units="visible mask heights per second",
        camera_supported_median_p75=float(np.median(verified))
        if len(verified) >= 0.8 * len(records)
        else None,
        exploratory_median_p75=float(np.median(vals)) if vals else None,
    )
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "masks", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--limit", type=int, default=288)
    p.add_argument("--device", default="cpu")
    p.add_argument("--active", action="store_true")
    p.add_argument("--sparse-only", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--dense", action="store_true")
    run(**vars(p.parse_args()))
