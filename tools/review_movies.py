"""Export the study previews from simulation inputs, with no human video or inferred landmarks."""

from pathlib import Path
import argparse, subprocess, os, sys
from functools import lru_cache
import numpy as np, cv2 as cv
from PIL import Image, ImageDraw, ImageFont
from dynamics_study.extension import challenge, FOLLOW
from dynamics_study.scene import render
from dynamics_study.observe import truth
from dynamics_study.fit import D
from .render_review import JOBS

cv.setNumThreads(1)
BG = "#0D1C25"
TXT = "#F7FAF7"
MUTE = "#ADBFCA"
MINT = "#5BE2C1"
GOLD = "#FFB77A"
GRID = "#294350"
BLACK = "#091722"
TITLES = {252: "Flapping", 247: "Rocking", 254: "Flapping and rocking"}
FONTS = Path(os.environ.get("REVIEW_FONTS", "/usr/share/fonts/truetype/dejavu"))


@lru_cache(None)
def font(n, bold, mono):
    f = "DejaVuSans" + ("Mono" if mono else "") + ("-Bold" if bold else "") + ".ttf"
    return ImageFont.truetype(str(FONTS / f), n)


def text(d, xy, s, n=24, c=TXT, b=False, anchor="lm", mono=False):
    d.text(xy, s, font=font(n, b, mono), fill=c, anchor=anchor)


def put(im, frame, x, y, w):
    if w != frame.shape[1]:
        frame = cv.resize(frame, (w, w), interpolation=cv.INTER_CUBIC)
    im.paste(Image.fromarray(frame[:, :, ::-1]), (x, y))


def write(out, w, h, fps, gen):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    n = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for im in gen:
            assert im.size == (w, h)
            p.stdin.write(im.tobytes())
            n += 1
        p.stdin.close()
        if p.wait():
            raise RuntimeError(out)
    print(out, n, n / fps, flush=True)


def progress(d, j, n, y, w, x=0):
    d.rectangle((x, y, x + w - 1, y + 5), fill=GRID)
    d.rectangle((x, y, x + round(w * (j + 1) / n) - 1, y + 5), fill=MINT)


def clock(d, p, j, fps):
    text(d, p, f"{j / fps:4.2f} / 5.00 s", 22, MUTE, False, "rm", True)


def cap(d, x, y, s, c=MUTE):
    text(d, (x, y), s, 21, c, True)


def line(d, x, y, txt, c):
    d.line((x, y, x + 32, y), fill=c, width=5)
    text(d, (x + 43, y), txt, 22, c, True)


def load_video(path):
    v = cv.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = v.read()
        if not ok:
            break
        frames.append(f)
    v.release()
    if len(frames) != 120:
        raise ValueError((path, len(frames)))
    return frames


def benchmark():
    a = dict(np.load(D / "confirm_traces.npz"))
    scenes = [
        (247, "sensor", "Flicker, noise and compression"),
        (254, "moving", "Camera shake and mask shifts"),
        (252, "unseen", "Blur, shadow and obstruction"),
        (247, "compound", "Combined stress"),
    ]
    for n, (i, mode, exposure) in enumerate(scenes):
        # Recreate the original 12 Hz inputs even without the Blender render cache.
        from dynamics_study.physics import worker
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            state = worker((i, Path(tmp)))
            if not state["passed"]:
                raise RuntimeError(state)
            with np.load(Path(tmp) / f"{i:03d}.npz") as z:
                rig = dict(z)
        clean, ids, uv, ok, params = render(rig, i)
        image, mask = challenge(clean, (ids > 0).astype("uint8"), i, mode)
        ans = truth(ids, uv, ok)
        np.testing.assert_allclose(ans, a["truth"][i - 240], atol=1e-6)
        q = FOLLOW.index(mode)
        ref = ans[:, 0]
        est = a["switch"][i - 240, q, :, 0]
        dis = a["raw"][i - 240, q, :, 0]
        r = np.corrcoef(ref, est)[0, 1]
        gain = np.cov(ref, est)[0, 1] / np.var(ref, ddof=1)
        err = np.mean(abs(ref - est))
        # Show the original tested arrays. The MP4 encoding is only for viewing.
        bg = Image.new("RGB", (1080, 1180), BG)
        d = ImageDraw.Draw(bg)
        text(d, (48, 49), "SKELETON LAB    /    MEASUREMENT TEST", 23, MINT, True)
        text(d, (1032, 49), f"{n + 1:02d} / 04", 22, MUTE, False, "rm", True)
        text(d, (45, 109), exposure, 43, TXT, True)
        cap(d, 48, 173, "CLEAN SIMULATION")
        cap(d, 552, 173, "CAMERA INPUT")
        text(d, (48, 727), TITLES[i] + f"   ·   Trial {i}", 25, TXT, True)
        text(d, (1032, 727), "12 fps    /    real time", 21, MUTE, False, "rm")
        line(d, 48, 795, "Reference", TXT)
        line(d, 273, 795, "Adaptive", MINT)
        line(d, 476, 795, "DIS", GOLD)
        text(d, (1032, 795), "Visible heights / s", 21, MUTE, False, "rm")
        top = np.ceil(max(ref.max(), est.max(), dis.max()) * 10) / 10
        if top <= 0.1:
            top = 0.1

        def px(j):
            return round(124 + 903 * j / 58)

        def py(v):
            return round(1011 - 167 * float(v) / top)

        for val in [0, top * 0.5, top]:
            y = py(val)
            d.line((124, y, 1027, y), GRID, width=2)
            text(d, (108, y), f"{val:.2f}", 20, MUTE, False, "rm", True)
        for k in range(5):
            text(d, (px(k * 12), 1040), str(k) + " s", 19, MUTE, False, "mm")
        for sig, color in [(dis, GOLD), (ref, TXT), (est, MINT)]:
            d.line(
                [(px(k), py(z)) for k, z in enumerate(sig)],
                fill=color,
                width=4,
                joint="curve",
            )
        d.line((48, 1072, 1032, 1072), GRID, width=2)
        for x, title, num in [
            (48, "Adaptive MAE", f"{err:.4f}"),
            (405, "Signal gain", f"{gain:.2f}"),
            (758, "Correlation", f"{r:.2f}"),
        ]:
            text(d, (x, 1101), title, 20, MUTE)
            text(d, (x, 1142), num, 32, TXT, True)
        for t in range(60):
            im = bg.copy()
            d = ImageDraw.Draw(im)
            put(im, clean[t], 48, 205, 480)
            put(im, image[t], 552, 205, 480)
            k = min(t, 58)
            x = px(k)
            d.line((x, 835, x, 1016), MUTE, width=2)
            for sig, color in [(dis, GOLD), (ref, TXT), (est, MINT)]:
                y = py(sig[k])
                d.ellipse((x - 7, y - 7, x + 7, y + 7), color, BG, 2)
            progress(d, t, 60, 1174, 1080)
            yield im


def play(root):
    for part, (i, yaw, clothes) in enumerate(JOBS):
        frames = load_video(root / str(i) / "clip.mp4")
        for t, frame in enumerate(frames):
            im = Image.new("RGB", (832, 962), BG)
            d = ImageDraw.Draw(im)
            put(im, frame, 0, 0, 832)
            text(d, (30, 874), TITLES[i], 33, TXT, True)
            text(
                d,
                (32, 924),
                f"SKELETON LAB    /    SIMULATION {i}    /    24 FPS",
                19,
                MINT,
                True,
            )
            clock(d, (798, 876), t, 24)
            progress(d, t, 120, 956, 832)
            yield im


def body_panel(sites, task, angle, t):
    # Orthographic projection of 3D world landmarks. Use perspective-independent, equal horizontal and vertical scales.
    H, W = 540, 404
    im = Image.new("RGB", (W * 2, H * 2), "#132833")
    d = ImageDraw.Draw(im)
    r = np.deg2rad(angle)
    ca, sa = np.cos(r), np.sin(r)
    sitting = task != 252
    scale = 388 if sitting else 344
    U = sites[:, :, 0] * ca - sites[:, :, 2] * sa
    depth = sites[:, :, 0] * sa + sites[:, :, 2] * ca
    # Center around the envelope, never follow the body through time.
    center = (U.max() + U.min()) / 2
    x = W / 2 + scale * (U - center)
    y = H - 26 - scale * sites[:, :, 1]
    all_points = np.rint(np.stack([x, y], 2) * 2).astype(int)
    points = [tuple(u) for u in all_points[t]]
    assert x.min() > 0 and x.max() < W and y.min() > 0 and y.max() < H
    for j in range(7):
        yy = round(2 * (H - 26 - j * 0.25 * scale))
        if yy >= 0:
            d.line((0, yy, 2 * W, yy), "#29424E", width=2)
    for j in range(-2, 3):
        xx = round(2 * (W / 2 + j * 0.25 * scale))
        if xx > 0:
            d.line((xx, 0, xx, 2 * H), "#213A47", width=2)
    d.line((0, 2 * (H - 26), 2 * W, 2 * (H - 26)), "#49616C", width=3)

    def dot(at, r, col):
        d.ellipse((at[0] - r, at[1] - r, at[0] + r, at[1] + r), fill=col)

    def limb(a, b, color, w=11):
        d.line((points[a], points[b]), fill=BLACK, width=w + 5)
        d.line((points[a], points[b]), fill=color, width=w)

    for j, c in [(11, MINT), (15, GOLD)]:
        tint = np.array([int(c[k : k + 2], 16) for k in (1, 3, 5)])
        for f in range(max(t - 12, 0), t):
            mix = 1 - (t - f) / 14
            col = tuple(np.uint8(tint * mix + np.array([19, 40, 51]) * (1 - mix)))
            d.line([tuple(all_points[f, j]), tuple(all_points[f + 1, j])], col, 6)
    body = [
        (0, 1),
        (1, 3),
        (3, 2),
        (2, 4),
        (9, 13),
        (9, 1),
        (13, 1),
        (17, 21),
        (0, 17),
        (0, 21),
    ]
    left = [(9, 10), (10, 11), (11, 12), (17, 18), (18, 19), (19, 20)]
    right = [(13, 14), (14, 15), (15, 16), (21, 22), (22, 23), (23, 24)]
    cells = [
        (a, b, col)
        for chain, col in [(body, "#BED0D8"), (left, MINT), (right, GOLD)]
        for a, b in chain
    ]
    for a, b, col in sorted(cells, key=lambda k: depth[t, k[0]] + depth[t, k[1]]):
        limb(a, b, col, 15 if a == 0 and b == 1 else 11)
        for node in (a, b):
            if node in (2, 4):
                continue
            rad = 14 if node in (11, 15) else 10
            dot(points[node], rad + 3, BLACK)
            dot(points[node], rad, col)
    hx, hy = points[2]
    rx = round(0.08 * scale * 2)
    ry = round(0.102 * scale * 2)
    d.ellipse((hx - rx, hy - ry, hx + rx, hy + ry), "#203D4C", "#CFDEE3", width=5)
    for q in [5, 6]:
        if depth[t, q] > depth[t, 2] - 0.01:
            dot(points[q], 4, TXT)
    if angle:
        limb(2, 4, "#CFDEE3", 5)
    dot(points[4], 6, TXT)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def views(root):
    for part, (i, yaw, clothes) in enumerate(JOBS):
        frames = load_video(root / str(i) / "clip.mp4")
        a = dict(np.load(root / str(i) / "rig.npz"))
        xyz = a["sites"]
        bg = Image.new("RGB", (1440, 900), BG)
        d = ImageDraw.Draw(bg)
        text(d, (42, 47), "SKELETON LAB    /    JOINT MOTION", 22, MINT, True)
        text(d, (1398, 47), f"TRIAL  {i}", 24, MUTE, True, "rm")
        text(d, (40, 110), TITLES[i], 46, TXT, True)
        cap(d, 34, 181, "FRONT")
        cap(d, 450, 181, "SIMULATED CAMERA")
        cap(d, 1002, 181, "SIDE")
        line(d, 36, 809, "Left", MINT)
        line(d, 176, 809, "Right", GOLD)
        text(
            d, (450, 809), "Wrist trails show the last half second of motion.", 26, TXT
        )
        text(
            d,
            (36, 862),
            "Joint locations come directly from the simulation. The two projections show the same instant.",
            22,
            MUTE,
        )
        for slow in (False, True):
            for j in range(120):
                t = 30 + j // 2 if slow else j
                im = bg.copy()
                d = ImageDraw.Draw(im)
                im.paste(body_panel(xyz, i, 0, t), (34, 216))
                im.paste(body_panel(xyz, i, 90, t), (1002, 216))
                put(im, frames[t], 450, 216, 540)
                text(
                    d,
                    (1398, 113),
                    "0.5×   /   middle 2.5 s" if slow else "1×   /   real time",
                    29,
                    GOLD if slow else TXT,
                    True,
                    "rm",
                )
                clock(d, (1397, 809), t, 24)
                progress(d, j, 120, 894, 1440)
                yield im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--only", choices=["stress", "motion", "views", "all"], default="all"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.only in ["all", "stress"]:
        write(a.out / "Skeleton_Lab_Noise_Test.mp4", 1080, 1180, 12, benchmark())
    if a.only in ["all", "motion"]:
        write(a.out / "Skeleton_Lab_In_Motion.mp4", 832, 962, 24, play(a.cache))
    if a.only in ["all", "views"]:
        write(a.out / "Skeleton_Lab_Joint_Views.mp4", 1440, 900, 24, views(a.cache))


if __name__ == "__main__":
    main()
