"""Project the simulated brisk walk into a joint and sampled surface diagram."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from dynamics_study.scene import view


def draw(folder, out):
    rig = dict(np.load(folder / "walk_brisk" / "rig.npz"))
    v, _, f, _, m, _ = view(dict(rig, movement="flap"), 42, 480, 20)
    matrices = np.linalg.solve(m[:, 0:1], m)
    mesh = v[f, :3]
    area = np.linalg.norm(
        np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0]), axis=-1
    )
    rnd = np.random.default_rng(25)
    idx = rnd.choice(len(area), 24000, p=area / area.sum())
    points = np.einsum("ij,ijk->ik", rnd.dirichlet(np.ones(3), len(idx)), mesh[idx])
    b = v[f[idx, 0], 6].astype(int)
    # A slightly elevated oblique view. Offset each pose horizontally for legibility.
    ang = np.deg2rad(-70)
    axes = np.array(
        [[np.cos(ang), 0, -np.sin(ang)], [-0.09 * np.sin(ang), 1, -0.09 * np.cos(ang)]]
    )
    W, H = 1500, 687
    u = 3
    bg = np.ones((H * u, W * u, 3), dtype="uint8") * 255

    def path(pts, col, w):
        cv.polylines(
            bg,
            [np.round(np.asarray(pts) * u).astype("i")],
            False,
            tuple(col[::-1]),
            max(1, round(w * u)),
            cv.LINE_AA,
        )

    def circle(p, r, col):
        cv.circle(
            bg,
            tuple(np.round(np.asarray(p) * u).astype("i")),
            round(r * u),
            tuple(col[::-1]),
            -1,
            cv.LINE_AA,
        )

    def rgb(tint, weight):
        return tuple(round(255 * (1 - weight) + q * weight) for q in tint)

    ink = (74, 54, 213)
    accents = (246, 108, 38)
    lines = [
        [2, 3, 1, 0],
        [9, 1, 13],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
        [17, 0, 21],
        [17, 18, 19, 20],
        [21, 22, 23, 24],
        [2, 4],
    ]
    labels = []
    moments = [24, 30, 36, 42, 48]
    for j, ti in enumerate(moments):
        root = rig["sites"][ti, 0] * [1, 0, 1]

        def project(pts, root=root, j=j):
            return (pts - root) @ axes.T * [398, -398] + [148 + j * 290, 639]

        joints = project(rig["sites"][ti])
        labels.append(joints)
    # Measured wrist and ankle trajectories with time spread along the page.
    tt = np.arange(moments[0], moments[-1] + 1)
    for key, color in [
        (11, (152, 142, 245)),
        (15, (255, 160, 110)),
        (23, (169, 158, 250)),
    ]:
        pathpts = (rig["sites"][tt, key] - rig["sites"][tt, 0] * [1, 0, 1]) @ axes.T * [
            398,
            -398,
        ] + np.column_stack(
            [np.interp(tt, moments, np.arange(5) * 290 + 148), np.full(len(tt), 639)]
        )
        path(pathpts, rgb(color, 0.8), 2.4)
    for j, (ti, joints) in enumerate(zip(moments, labels)):
        root = rig["sites"][ti, 0] * [1, 0, 1]
        M = matrices[ti, b]
        xyz = np.einsum("kij,kj->ki", M[:, :3, :3], points) + M[:, :3, 3]
        cloud = (xyz - root) @ axes.T * [398, -398] + [148 + j * 290, 639]
        pwr = [0.44, 0.63, 0.75, 0.87, 1][j]
        pad = np.zeros((H * u, W * u), dtype="uint8")
        pixels = np.rint(cloud * u).astype(int)
        pad[pixels[:, 1], pixels[:, 0]] = 255
        p = cv.dilate(pad, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        bg[p > 0] = rgb((104, 72, 224), pwr * 0.72)[::-1]
        for l in lines:
            path(joints[l], rgb((255, 255, 255), 1), 9)
            path(joints[l], rgb((39, 24, 142), pwr), 5.25)
        for k in [0, 1, 2, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23]:
            circle(joints[k], 10, (255, 255, 255))
            circle(joints[k], 7.7, rgb(accents if k == 15 else ink, pwr))
            if k != 15:
                circle(joints[k], 3.2, (255, 255, 255))
    # Numerically rendered foreground in premultiplied form over white.
    cv.imwrite(
        str(out),
        cv.resize(bg, (W, H), interpolation=cv.INTER_AREA),
        [cv.IMWRITE_WEBP_QUALITY, 96],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.folder, args.output)
