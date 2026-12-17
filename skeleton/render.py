"""Render a saved simulation and recover exact object IDs, depth and projected pose."""

from pathlib import Path
import argparse, subprocess, tempfile
import numpy as np
import OpenEXR


class Clean:
    def __init__(self, W):
        import oidn as o

        self.o = o
        self.dev = o.NewDevice()
        o.CommitDevice(self.dev)
        self.f = o.NewFilter(self.dev, "RT")
        self.src = np.empty((W, W, 3), np.float32)
        self.dst = np.empty_like(self.src)
        for k, v in [("color", self.src), ("output", self.dst)]:
            o.SetSharedFilterImage(self.f, k, v, o.FORMAT_FLOAT3, W, W)
        o.CommitFilter(self.f)

    def __call__(self, x):
        self.src[:] = np.clip(x, 0, 1.5)
        self.o.ExecuteFilter(self.f)
        if self.o.GetDeviceError(self.dev) != 0:
            raise ValueError("Denoising failure")
        return self.dst

    def __del__(self):
        self.o.ReleaseFilter(self.f)
        self.o.ReleaseDevice(self.dev)


def frame(path, smooth):
    f = OpenEXR.File(str(path))
    ch = f.channels()
    linear = ch["View.Combined"].pixels[:, :, :3]
    x = smooth(linear)
    y = np.maximum(x, 0.0) * 0.86
    # Gentle highlight rolloff and sRGB transfer
    y = y / (1 + 0.32 * y)
    rgb = np.round(
        255
        * np.clip(
            np.where(y < 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055), 0, 1
        )
    ).astype(np.uint8)
    z = ch["View.Depth.Z"].pixels
    return rgb, ch["View.IndexOB.X"].pixels > 0.5, z


def points(r, camera, focal, W):
    q = (r["sites"] - camera[:3, 3]) @ camera[:3, :3]
    assert (q[:, :, 2] < 0).all()
    return q[:, :, :2] * [focal, -focal] / (-q[:, :, 2, None]) + (W - 1) / 2


def process(raw, folder, store_depth=False):
    folder = Path(folder)
    raw = Path(raw)
    with np.load(folder / "rig.npz") as r, np.load(raw / "view.npz") as z:
        W = int(z["resolution"])
        fps = int(r["fps"])
        camera = z["camera"]
        focal = float(z["focal"])
        uv = points(r, camera, focal, W)
        n = len(uv)
        sites = list(r["site_names"])
        t = r["times"]
    assert np.max(abs(t - np.arange(n) / fps)) <= 0.00101
    clean = Clean(W)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{W}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(folder / "clip.mp4"),
    ]
    masks = []
    depth = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for i in range(n):
            rgb, mask, z = frame(raw / f"{i:04d}.exr", clean)
            writer.stdin.write(rgb.tobytes())
            masks.append(mask)
            if store_depth:
                depth.append(np.where(mask, z, np.inf).astype(np.float16))
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg returned an error")
    arms = [
        sites.index(k + "_" + side)
        for k in ("shoulder", "elbow", "wrist")
        for side in ("l", "r")
    ]
    np.savez_compressed(
        folder / "vision.npz",
        mask=masks,
        joint_uv=uv,
        landmarks=sites,
        pose=uv[:, arms],
        camera=camera,
        focal=focal,
        t=np.arange(n) / fps,
        sample_t=t,
        **(dict(target_depth=depth) if store_depth else {}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--yaw", type=float, default=22)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--from-exr", type=Path)
    p.add_argument(
        "--surface", action="store_true", help="Export surface motion from per-body IDs"
    )
    p.add_argument("--depth", action="store_true")
    a = p.parse_args()
    d = a.folder.resolve()
    if a.size % 2 or a.samples <= 0:
        p.error("Even resolution and positive samples are required")

    def finish_render(path):
        process(path, d, a.depth)
        if a.surface:
            from .flow import label

            label(d, Path(path))

    if a.from_exr:
        finish_render(a.from_exr)
    else:
        with tempfile.TemporaryDirectory() as temp:
            with np.load(d / "rig.npz") as z:
                n = len(z["times"])
            subprocess.run(
                [
                    "blender",
                    "-b",
                    "-t",
                    str(a.threads),
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(Path(__file__).with_name("stage.py").resolve()),
                    "--",
                    str(d / "rig.npz"),
                    temp,
                    "0",
                    str(n),
                    str(a.size),
                    str(a.samples),
                    str(a.yaw),
                    str(a.threads),
                ],
                check=True,
            )
            finish_render(temp)
