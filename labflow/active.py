"""Exploratory extension after inspecting moving-pixel results. Only older films enter coefficient fits."""

from .engine import *
import argparse, pandas as pd


def bins(d, r, fb):
    x, y = norm(d), norm(r)
    dot = (d * r).sum(-1) / np.maximum(0.00001, x * y)
    return (
        (
            np.digitize(x, [0.3, 0.8, 1.5, 3.0, 6.0]) * 6
            + np.digitize(y, [0.3, 0.8, 1.5, 3.0, 6.0])
        )
        * 3
        + np.digitize(dot, [0, 0.8])
    ) * 4 + np.digitize(fb, [0.15, 0.5, 1.5])


@lru_cache(1)
def active_table():
    return {
        k: np.asarray(v, np.float32)
        for k, v in json.loads((ROOT / "active.json").read_text()).items()
    }


def active(z):
    t = active_table()
    g = bins(z["d"], z["r"], z["fb"])
    return z["d"] + t["alpha"][g, None] * (z["r"] - z["d"]), t["mean_error"][g]


def train(tmp):
    alpha = np.linspace(0, 1, 21)
    n = 432
    counts = np.zeros(n)
    cost = np.zeros((n, len(alpha)))
    plain = np.zeros_like(cost)
    files = sorted(tmp.glob("train-*.npz"))
    assert len(files) == 252
    for f in files:
        with np.load(f) as z:
            x, d, r, fb = [z[k] for k in ["truth", "d", "r", "fb"]]
        c = bins(d, r, fb)
        a, b = d - x, r - d
        wt = 1 + 2 * (norm(x) > 1)
        counts += np.bincount(c, minlength=n) / len(c)
        for j, t in enumerate(alpha):
            e = norm(a + t * b)
            cost[:, j] += np.bincount(c, e * wt, minlength=n) / len(c)
            plain[:, j] += np.bincount(c, e, minlength=n) / len(c)
    loss = cost + 0.018 * cost.sum(0) / counts.sum()
    i = loss.argmin(1)
    unweighted = (plain + 0.018 * plain.sum(0) / counts.sum()) / (
        counts[:, None] + 0.018
    )
    model = dict(
        alpha=alpha[i].tolist(), mean_error=unweighted[np.arange(n), i].tolist()
    )
    (ROOT / "active.json").write_text(json.dumps(model, indent=2))


def test(tmp):
    rows = []
    for f in sorted(tmp.glob("test-*.npz")):
        with np.load(f) as a:
            z = dict(a)
        _, scene, i, mode = f.stem.split("-")
        v, _ = active(z)
        x = z["truth"]
        speed = norm(x)
        e = norm(v - x)
        rows.append(
            dict(
                scene=scene,
                frame=i,
                mode=mode,
                epe=e.mean(),
                arm_epe=e[z["arms"]].mean(),
                moving=e[speed > 1].mean() if np.any(speed > 1) else np.nan,
                tail=np.quantile(e, 0.95),
                bad1=(e > 1).mean(),
                abs_error=abs(np.quantile(norm(v), 0.75) - np.quantile(speed, 0.75))
                * 24
                / z["height"],
            )
        )
    g = pd.DataFrame(rows)
    assert len(g) == 432
    g.to_csv("evidence/active.csv", index=False)
    print(g.mean(numeric_only=True))
    print(g.groupby("mode").mean(numeric_only=True).round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    train(a.cache)
    test(a.cache)
