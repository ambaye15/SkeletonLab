"""Re-extract vertical flow and sensor signals from the UTD-MHAD trial files.

Inputs and the intermediate signal cache belong outside the distributed bundle.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import io
import itertools
import struct
import sys
import urllib.request
import zlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from labflow.engine import candidates, combine, pair

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

BASE = "https://personal.utdallas.edu/~kehtar/UTD-MAD/"
# Exact blocks of local ZIP entries, inclusive byte offsets in the official RGB.zip.
PARTS = {
    "action24.part": (
        634404729,
        666822907,
        "bf3041240ba15ecdbb83843462695ce1a21e562c9ebb42c1cb93d098c023951f",
    ),
    "action25.part": (
        666822908,
        701224907,
        "07cf62fa6a68bcf77646d90788fcbf63524f4f400d3ff21cce3efab65318d777",
    ),
    "action27.part": (
        751453927,
        799265270,
        "fadb82590fd8d76591ba0afc16528dfc14cd780bb623c46c27c4c6b463577367",
    ),
    "Inertial.zip": (
        None,
        None,
        "1900de05775c04626dee30b34638b79dd739d481786f0a788f2fbb00663abea4",
    ),
    "Skeleton.zip": (
        None,
        None,
        "f029ea1d4e4c330b2c61307b6d532b34c3920bcac1f4c22c7827f406e2c7ac00",
    ),
}


def prepare(cache, allow):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (start, end, digest) in PARTS.items():
        path = cache / name
        if not path.exists():
            if start is not None and (cache / "RGB.zip").is_file():
                with (cache / "RGB.zip").open("rb") as source:
                    source.seek(start)
                    block = source.read(end - start + 1)
            elif allow:
                req = urllib.request.Request(
                    BASE + ("RGB.zip" if start is not None else name)
                )
                if start is not None:
                    req.add_header("Range", f"bytes={start}-{end}")
                with urllib.request.urlopen(req, timeout=180) as source:
                    if start is not None and source.status != 206:
                        raise OSError(
                            "Range request unavailable. Place the complete RGB.zip in your cache."
                        )
                    block = source.read()
            else:
                raise FileNotFoundError(
                    f"{name} missing. Supply the official archives or use --download."
                )
            if hashlib.sha256(block).hexdigest() != digest:
                raise OSError(
                    f"Unexpected download for {name}. Check the official source."
                )
            path.write_bytes(block)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise OSError(f"Unexpected SHA-256 for {path}")


def videos(path):
    with path.open("rb") as source:
        while h := source.read(30):
            sig, _, flags, method, _, _, crc, n, size, nlen, extra = struct.unpack(
                "<IHHHHHIIIHH", h
            )
            if sig != 0x04034B50 or flags & 9 or method != 8:
                raise OSError("Unexpected RGB ZIP format")
            name = source.read(nlen).decode()
            source.seek(extra, 1)
            data = zlib.decompress(source.read(n), -15)
            if len(data) != size or zlib.crc32(data) != crc:
                raise OSError(f"Bad entry {name}")
            yield Path(name).stem.removesuffix("_color"), data


def read_clip(path):
    cap = cv.VideoCapture(str(path))
    try:
        frames = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(cv.resize(im, (192, 144), interpolation=cv.INTER_AREA))
        if len(frames) != int(cap.get(cv.CAP_PROP_FRAME_COUNT)) or len(frames) < 3:
            raise OSError("Incomplete video decode")
        return np.array(frames), cap.get(cv.CAP_PROP_FPS)
    finally:
        cap.release()


def corrupt(frames, seed):
    """Fixed combined exposure, image translation, sensor noise and JPEG stress."""
    rng = np.random.default_rng(seed)
    for t, im in enumerate(frames):
        dx, dy = rng.normal(0, 1.2, 2)
        moved = cv.warpAffine(
            im,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (192, 144),
            borderMode=cv.BORDER_REFLECT_101,
        )
        photo = (0.88 + 0.11 * np.sin(0.73 * t)) * moved + rng.normal(0, 9, moved.shape)
        encoded = cv.imencode(
            ".jpg",
            np.clip(photo, 0, 255).astype("uint8"),
            [cv.IMWRITE_JPEG_QUALITY, 45],
        )[1]
        yield cv.imdecode(encoded, cv.IMREAD_COLOR)


def signals(frames, correct=True):
    # Fixed, setup-specific camera mask and waist area, identical for every trial.
    mask = np.zeros((144, 192), bool)
    mask[22:143, 60:132] = True
    roi = np.s_[67:111, 73:111]
    output = []
    statuses = Counter()
    for a, b in itertools.pairwise(frames):
        # In the ablation the camera transform stays at identity. The validity mask stays fixed.
        if correct:
            r = pair(a, b, mask, mask, classical=True)
        else:
            r = combine(candidates(a, b, classical=True), mask, mask, classical=True)
        statuses[r["status"]] += 1
        usable = r["valid"][roi] & (r["score"][roi] < 0.8)
        dy = -r["residual"][roi][usable, 1]
        if len(dy) < 80:
            output.append(np.nan)
            continue
        # Upper movement quartile to suppress stationary background inside the box.
        threshold = np.quantile(np.abs(dy), 0.75)
        output.append(np.median(dy[np.abs(dy) >= threshold]))
    return np.asarray(output), statuses


def collect(cache):
    expected = {
        f"a{a}_s{s}_t{t}"
        for a in (24, 25, 27)
        for s in range(1, 9)
        for t in range(1, 5)
    } - {"a27_s8_t4"}
    with (
        TemporaryDirectory() as d,
        ZipFile(cache / "Skeleton.zip") as skel,
        ZipFile(cache / "Inertial.zip") as iner,
    ):
        staged = Path(d) / "trial.avi"
        for action in (24, 25, 27):
            for trial, data in videos(cache / f"action{action}.part"):
                expected.remove(trial)
                target = cache / (trial + ".npz")
                staged.write_bytes(data)
                frames, fps = read_clip(staged)
                seed = zlib.crc32(trial.encode())
                cv.setRNGSeed(seed % (2**31 - 1))
                clean, cs = signals(frames)
                noisy = list(corrupt(frames, seed))
                stress, ss = signals(noisy)
                uncorrected, _ = signals(noisy, correct=False)
                joints = loadmat(
                    io.BytesIO(skel.read(f"Skeleton/{trial}_skeleton.mat"))
                )["d_skel"]
                sensor = loadmat(
                    io.BytesIO(iner.read(f"Inertial/{trial}_inertial.mat"))
                )["d_iner"]
                if joints.shape[:2] != (20, 3) or sensor.shape[1] != 6:
                    raise ValueError(trial)
                # MATLAB row 4 hip center, columns 4-6 gyroscope. Confirmed in Sample_Code.zip.
                hip = joints[3, 1, :]
                gyro = np.linalg.norm(sensor[:, 3:6], axis=1)
                if not (np.isfinite(gyro).all() and np.isfinite(hip).all()):
                    raise ValueError(trial)
                np.savez(
                    target,
                    clean=clean,
                    stress=stress,
                    uncorrected=uncorrected,
                    hip=hip,
                    gyro=gyro,
                    fps=fps,
                    clean_fitted=cs["fitted"],
                    stress_fitted=ss["fitted"],
                    clean_failed=len(clean) - cs["fitted"] - cs["static"],
                    stress_failed=len(stress) - ss["fitted"] - ss["static"],
                )
                print(trial, len(clean) + 1, len(hip), len(gyro), flush=True)
    if expected:
        raise RuntimeError(f"Missing UTD releases: {expected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--download",
        action="store_true",
        help="Download the pinned public archives and 3 RGB ranges",
    )
    args = p.parse_args()
    prepare(args.cache, args.download)
    collect(args.cache)
