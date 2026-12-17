"""Same pose and optical-flow representation for real and rendered videos."""

from pathlib import Path
import argparse, os, cv2, numpy as np, time
from concurrent.futures import ProcessPoolExecutor


def keepmask(a):
    n, l, c, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(a, bool)
    return l == 1 + np.argmax(c[1:, cv2.CC_STAT_AREA])


def gaps(a):
    ids = np.flatnonzero(np.r_[True, a, True])
    return np.diff(ids).max() - 1


def observe(rgb, points, masks):
    assert len(rgb) == len(points) == len(masks) == 25
    cv2.setNumThreads(1)
    h, w = rgb.shape[1:3]
    m = np.array([keepmask(a) for a in masks])
    p = points[:, :, :2].astype(float)
    vis = points[:, :, 2]
    ok = (
        np.isfinite(p).all((1, 2))
        & (np.nan_to_num(vis).mean(1) >= 0.45)
        & (m.sum((1, 2)) >= 45)
    )
    ok &= (np.abs(p / np.array([w, h]) - 0.5) < 0.70).all((1, 2))
    size = np.array([np.ptp(np.nonzero(q)[0]) + 1 if q.any() else 0 for q in m])
    meta = dict(
        n_ok=int(ok.sum()),
        high=int(((vis >= 0.5).all(1) & ok).sum()),
        gap=int(gaps(ok)),
    )
    if ok.sum() < 23 or gaps(ok) > 2:
        return meta, {}
    good = np.flatnonzero(ok)
    for i in np.where(~ok)[0]:
        m[i] = m[good[np.argmin(abs(good - i))]]
        for j in range(6):
            for k in range(2):
                p[i, j, k] = np.interp(i, good, p[good, j, k])
    scale = float(np.median(size[ok]))
    if scale < 20:
        return meta, {}
    center = p[:, :2].mean(1, keepdims=True)
    position = (p - center) / scale
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = []
    local = []
    intens = []
    shift = []
    for i in range(24):
        u = dis.calc(gray[i], gray[i + 1], None)
        bg = (
            cv2.dilate((m[i] | m[i + 1]).astype(np.uint8), np.ones((7, 7), np.uint8))
            == 0
        )
        off = np.median(u[bg], axis=0) if bg.sum() > 100 else np.zeros(2)
        shift.append(off)
        u = (u - off) * 12 / scale
        y, x = np.nonzero(m[i])
        vals = u[y, x]
        intens.append(np.percentile(np.linalg.norm(vals, axis=1), [75, 90]))
        # Grid in the visible silhouette box. Background does not vote in the means.
        b = ((y - y.min()) * 4 // (np.ptp(y) + 1)) * 4 + (x - x.min()) * 4 // (
            np.ptp(x) + 1
        )
        n = np.bincount(b, minlength=16)
        v = np.stack([np.bincount(b, weights=c, minlength=16) for c in vals.T], axis=-1)
        flow.append(v / (n[:, None] + 1.0))
        # Local estimates used for a separate check of coupling to annotated pose.
        neighbors = []
        for z in p[i]:
            d2 = (x - z[0]) ** 2 + (y - z[1]) ** 2
            region = d2 <= max(2, 0.035 * scale) ** 2
            neighbors.append(
                np.median(vals[region], axis=0) if region.any() else [np.nan, np.nan]
            )
        local.append(neighbors)
    v = (np.diff(p, axis=0) - np.array(shift)[:, None, :]) * 12 / scale
    f = np.array(flow)
    feat = dict(
        pos=position[:-1].reshape(24, -1),
        vel=v.reshape(24, -1),
        flow=f.reshape(24, -1),
        local=np.array(local),
        intensity=np.array(intens),
        height=scale,
    )
    return meta, {name: np.float32(x) for name, x in feat.items()}


def worker(pair):
    src, out = pair
    dest = out / src.name
    if dest.exists():
        return True
    z = dict(np.load(src, allow_pickle=False))
    rows = []
    for j, rep in enumerate(z["rep"]):
        s = slice(25 * j, 25 * (j + 1))
        rgb = z["rgb"][s]
        meta, desc = observe(
            rgb,
            z["pts"][s, 11:17],
            np.unpackbits(z["mask"][s], axis=-1)[:, :, : rgb.shape[2]].astype(bool),
        )
        rows.append(dict(**meta, **desc, rep=int(rep), keep=bool(desc)))
    arr = {k: z[k] for k in ("unit", "split", "view", "action")}
    for key in ("n_ok", "high", "gap", "rep", "keep"):
        arr[key] = np.array([r[key] for r in rows])
    for key in ["pos", "vel", "flow", "local", "intensity", "height"]:
        if any(r["keep"] for r in rows):
            arr[key] = np.array([r[key] for r in rows if r["keep"]])
    with dest.with_suffix(".tmp").open("wb") as fp:
        np.savez_compressed(fp, **arr)
    os.replace(dest.with_suffix(".tmp"), dest)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        while True:
            files = sorted(a.src.glob("*.npz"))
            waitlist = [(f, a.out) for f in files if not (a.out / f.name).exists()]
            for i, _ in enumerate(pool.map(worker, waitlist)):
                if i % 20 == 0:
                    print("processed", len(list(a.out.glob("*.npz"))), flush=True)
            if len(files) >= 299 or not a.wait:
                break
            time.sleep(2)
