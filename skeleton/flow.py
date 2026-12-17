"""Recover the motion of each rendered surface from Cycles depth and per-body indices."""

from pathlib import Path
import cv2, numpy as np, OpenEXR, json, argparse
from slr.evaluate import decoded


def correspondence(ids, z, next_ids, next_z, cam, foc, p, R, t, extra=None):
    h, w = ids.shape
    y, x = np.nonzero(ids)
    b = ids[y, x]
    mid = (w - 1) / 2
    ray = np.c_[(x - mid) / foc, (mid - y) / foc, -np.ones(len(x))]
    xyz = cam[:3, 3] + (ray * z[y, x, None]) @ cam[:3, :3].T
    # Each pixel is rigidly attached to its z-buffer-winning segment.
    rot = R[t + 1] @ R[t].transpose(0, 2, 1)
    if extra is not None:
        # A separate affine transform for every phalanx, pupil and eyelid detail.
        step = extra[t + 1] @ np.linalg.inv(extra[t])
        rot = np.concatenate([rot, step[:, :3, :3]])
        p = np.concatenate([p, extra[:, :, :3, 3]], 1)
    new = np.einsum("nij,nj->ni", rot[b], xyz - p[t, b]) + p[t + 1, b]
    rel = (new - cam[:3, 3]) @ cam[:3, :3]
    uv = rel[:, :2] * [foc, -foc] / (-rel[:, 2, None]) + mid
    i, j = np.rint(uv).astype(int).T
    valid = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    i = i.clip(0, w - 1)
    j = j.clip(0, h - 1)
    valid &= (next_ids[j, i] == b) & (np.abs(next_z[j, i] + rel[:, 2]) < 0.012)
    return uv - np.c_[x, y], valid


def label(d, raw):
    cv2.setNumThreads(1)
    with np.load(d / "rig.npz") as a:
        p = a["pos"]
        R = a["rot"]
    extra = None
    if (raw / "extra.npz").exists():
        extra = np.load(raw / "extra.npz")["world"]
        assert len(extra) == len(p)
    with np.load(raw / "view.npz") as a:
        c = a["camera"]
        f = a["focal"]
    with np.load(d / "vision.npz") as a:
        assert np.allclose(a["camera"], c, atol=1e-6)
        masks = a["mask"]
    rgb = decoded(d / "clip.mp4")
    gray = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in rgb]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def read(i):
        ch = OpenEXR.File(str(raw / f"{i:04d}.exr")).channels()
        ids = ch["View.IndexOB.X"].pixels.astype("uint8")
        assert ids.max() > 1 and ids.max() < len(p[0]) + (
            0 if extra is None else len(extra[0])
        )
        assert np.array_equal(ids > 0, masks[i]), "Check depth and mask alignment"
        return ids, ch["View.Depth.Z"].pixels

    a, z = read(0)
    ids = [a]
    flows = []
    visible = []
    err = []
    speed = []
    for k in range(len(p) - 1):
        b, w = read(k + 1)
        flow, valid = correspondence(a, z, b, w, c, f, p, R, k, extra)
        u = dis.calc(gray[k], gray[k + 1], None)[a > 0]
        err.append(np.linalg.norm(flow[valid] - u[valid], axis=1))
        speed.append(np.linalg.norm(flow[valid], axis=1))
        flows.append(flow)
        visible.append(valid)
        ids.append(b)
        a, z = b, w
    # Concatenate in row-major order on the foreground. Each displacement is measured in pixels.
    offsets = np.r_[0, np.cumsum([len(v) for v in visible])]
    np.savez_compressed(
        d / "surface.npz",
        bone=ids,
        offsets=offsets,
        flow=np.concatenate(flows).astype(np.float16),
        visible=np.concatenate(visible),
    )
    e = np.concatenate(err)
    s = np.concatenate(speed)
    out = dict(
        task=d.name,
        frame_pairs=len(flows),
        surface_count=int(offsets[-1]),
        valid_count=int(len(e)),
        valid_fraction=float(len(e) / offsets[-1]),
        median_error_px=float(np.median(e)),
        mean_error_px=float(e.mean()),
        p90_error_px=float(np.quantile(e, 0.90)),
        median_motion_px=float(np.median(s)),
        moving_share=float((s > 1).mean()),
        moving_median_error_px=float(np.median(e[s > 1])) if (s > 1).any() else None,
        moving_mean_error_px=float(e[s > 1].mean()) if (s > 1).any() else None,
        moving_median_motion_px=float(np.median(s[s > 1])) if (s > 1).any() else None,
    )
    print(out, flush=True)
    (d / "flow.json").write_text(json.dumps(out, indent=2))


def dense(data, k):
    """Return H x W x 2 and H x W. Invalid source pixels are NaN. Check visibility separately."""
    b = data["bone"][k]
    s = slice(*data["offsets"][k : k + 2])
    u = np.full(b.shape + (2,), np.nan, dtype="float32")
    v = np.zeros_like(b, bool)
    u[b > 0] = data["flow"][s]
    v[b > 0] = data["visible"][s]
    return u, v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("exr", type=Path)
    a = p.parse_args()
    label(a.scene, a.exr)
