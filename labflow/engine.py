"""Dense pixel displacements in (x, y) order. Input uint8 BGR as read by OpenCV."""

from pathlib import Path
from functools import lru_cache
import cv2 as cv
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
I = np.eye(2, 3, dtype="float32")


def norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def grid(shape):
    return np.indices(shape[:2], np.float32)[::-1].transpose(1, 2, 0).copy()


def warp(x, uv):
    return cv.remap(x, uv.astype(np.float32), None, cv.INTER_LINEAR)


def affine(x, A):
    return cv.transform(x.astype(np.float32), A)


def gray(bgr):
    return cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)


def dis(a, b):
    return cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)


def estimate_camera(a, b, ma, mb):
    # Reject points that enter either foreground, fail tracking, or cluster in a small patch.
    h, w = a.shape
    rad = max(4, round(0.03 * h))

    def outside(m):
        return 1 - cv.dilate(m.astype("uint8"), np.ones((2 * rad + 1,) * 2, np.uint8))

    p = cv.goodFeaturesToTrack(a, 650, 0.005, 5, mask=outside(ma), blockSize=5)
    if p is None or len(p) < 12:
        return I, "insufficient_background"
    q, s, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    r, t, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=3)
    valid = ((s * t) > 0) & (norm(r - p) < 1.0) & (warp(outside(mb), q) > 0)
    p, q = p[valid], q[valid]
    if len(p) < 12:
        return I, "insufficient_matches"
    A, m = cv.estimateAffinePartial2D(
        p, q, method=cv.RANSAC, ransacReprojThreshold=1.4, maxIters=800, refineIters=15
    )
    if A is None or m.sum() < 10 or m.mean() < 0.48:
        return I, "poor_fit"
    loc = p[m.ravel() > 0]
    if (
        np.prod(np.ptp(loc, 0)) < 0.12 * w * h
        or not 0.85 < np.linalg.det(A[:, :2]) < 1.18
    ):
        return I, "poor_support"
    points = np.array([[[0, 0], [0, h], [w, h], [w, 0]]], np.float32)
    delta = norm(affine(points, A) - points).max()
    if delta < 0.35:
        return I, "static"
    return A.astype(np.float32), "fitted"


def clean(a, b):
    # Robust sensor estimate via high-pass median absolute deviation.
    f = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    sig = max(
        np.median(abs(cv.filter2D(gray(x), cv.CV_32F, f))) / 4.047 for x in [a, b]
    )
    if sig > 4:

        def den(x):
            return cv.GaussianBlur(x, (5, 5), float(min(1.35, 0.50 + sig / 28)))

        a, b = den(a), den(b)
    g, j = gray(a), gray(b)
    q, u = [np.percentile(z[::3, ::3], [10, 50, 90]) for z in [g, j]]
    if abs(q[1] - u[1]) > 10 and min(q[2] - q[0], u[2] - u[0]) > 12:
        gain = np.clip((q[2] - q[0]) / (u[2] - u[0]), 0.43, 2.35)
        b = np.clip((b.astype("float32") - u[1]) * gain + q[1], 0, 255).astype("uint8")
    return a, b, float(sig)


@lru_cache(2)
def neural(device):
    import torch
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

    return (
        raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False)
        .eval()
        .to(device)
    )


def raft(a, b, device="cpu"):
    import torch

    h, w = a.shape[:2]
    H, W = [max(128, (x + 7) // 8 * 8) for x in (h, w)]

    def pack(x):
        t = (
            torch.from_numpy(x[..., ::-1].copy())
            .permute(2, 0, 1)[None]
            .to(device)
            .float()
            / 127.5
            - 1.0
        )
        return torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode="replicate")

    with torch.inference_mode():
        return (
            neural(device)(pack(a), pack(b), num_flow_updates=12)[-1][0, :, :h, :w]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .copy()
        )


def candidates(a, b, ma=None, mb=None, device="cpu", classical=False, register=False):
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[2] != 3
        or min(a.shape[:2]) < 64
        or a.dtype != np.uint8
        or b.dtype != np.uint8
    ):
        raise ValueError("Use equal BGR uint8 frames at least 64 px on each side")
    if (ma is None) != (mb is None):
        raise ValueError("Supply both masks or neither")
    if ma is not None and (ma.shape != a.shape[:2] or mb.shape != ma.shape):
        raise ValueError("Mask sizes must match video")
    if ma is not None:
        ma, mb = ma.astype(bool), mb.astype(bool)
    a, b, sig = clean(a, b)
    g, j = gray(a), gray(b)
    A, status = (I, "image_only") if ma is None else estimate_camera(g, j, ma, mb)
    if register and status not in ("static", "fitted", "image_only"):
        from .camera import dense_register

        second = dense_register(g, j, ma, mb)
        if second is not None:
            A, status = second, "registered"
    if status in ("fitted", "registered"):
        b = cv.warpAffine(
            b,
            A,
            g.shape[::-1],
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT_101,
        )
        j = gray(b)
    g, j = [cv.GaussianBlur(x, (5, 5), 0.75) for x in (g, j)]
    d = dis(g, j)
    back = dis(j, g)
    xy = grid(g.shape)
    fb = norm(d + warp(back, xy + d))
    r = d.copy() if classical else raft(a, b, device)
    # Only observable features enter the bin. Neither reference flow nor bone IDs enter inference.
    delta = norm(d - r)
    code = (
        np.digitize(norm(r), [0.25, 0.8, 2, 5, 12]) * 12
        + np.digitize(delta, [0.22, 0.8, 2]) * 3
        + np.digitize(fb, [0.20, 0.80])
    )
    return dict(d=d, r=r, code=code, fb=fb, A=A, status=status, sig=sig)


@lru_cache(1)
def table():
    return {
        k: np.array(v, dtype="float32")
        for k, v in json.loads((ROOT / "calibration.json").read_text()).items()
    }


def combine(z, ma=None, mb=None, classical=False, active=False):
    d, r, c, A = z["d"], z["r"], z["code"], z["A"]
    if classical:
        v = d
        risk = z["fb"]
    elif active:
        from .active import active as weighted

        v, risk = weighted(z)
    else:
        cal = table()
        v = d + cal["alpha"][c, None] * (r - d)
        risk = cal["mean_error"][c]
    xy = grid(c.shape)
    dest = affine(xy + v, A)
    h, w = c.shape
    keep = ((dest >= 0) & (dest <= [w - 1, h - 1])).all(-1)
    if ma is not None:
        keep &= ma.astype(bool) & (warp(mb.astype(np.float32), dest) > 0.5)
    # Mask failures are missing measurements, never zero-valued motions.
    return dict(
        residual=v,
        total=dest - xy,
        valid=keep,
        score=risk,
        cam=A,
        status=z["status"],
        noise=z["sig"],
    )


def pair(
    a, b, ma=None, mb=None, device="cpu", classical=False, active=False, register=False
):
    return combine(
        candidates(a, b, ma, mb, device, classical, register), ma, mb, classical, active
    )
