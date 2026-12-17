"""Estimate a pose observation model from Penn Action. Units are fractions of median box long side."""

from pathlib import Path
import numpy as np, pandas as pd, json, argparse

DEFAULT = Path(__file__).resolve().parents[1] / "benchmark" / "observation.json"


def read(folder):
    files = sorted(folder.glob("*.res"))
    assert len(files) == len(json.loads((folder / "selected.json").read_text()))
    return [dict(np.load(f)) for f in files]


def errors(z):
    ok = z["visible"] & (z["confidence"] >= 0.45) & np.isfinite(z["pose"]).all(-1)
    e = (z["pose"] - z["truth"]).reshape(len(ok), 12)
    return ok.all(1), np.clip(e, -0.10, 0.10)


def train(clips):
    values = []
    pairs = []
    for z in clips:
        ok, x = errors(z)
        values.extend(x[ok])
        pairs.extend(np.stack([x[:-1], x[1:]], axis=1)[ok[:-1] & ok[1:]])
    mean = np.mean(values, axis=0)
    cov = np.cov(np.array(values).T)
    cov = 0.9 * cov + 0.1 * np.diag(np.diag(cov)) + 1e-8 * np.eye(12)
    whitened = np.linalg.solve(
        np.linalg.cholesky(cov), (np.array(pairs) - mean).reshape(-1, 12).T
    ).T.reshape(-1, 2, 12)
    a, b = whitened.transpose(1, 0, 2)
    phi = float(np.clip((a * b).sum() / (a * a).sum(), 0, 0.99))
    return dict(
        clips=len(clips),
        frames=len(values),
        pairs=len(pairs),
        mean=mean.tolist(),
        cov=cov.tolist(),
        phi=phi,
    )


def perturb(x, box_size, seed, mode="ar", model=DEFAULT, step=1.0):
    """Return noisy 2D observations. x has shape (T,6,2), L/R shoulder, elbow, wrist.
    step is the number of fitted observation intervals per output frame.
    The default counts adjacent frames. This is not an estimate of physical time.
    """
    if step <= 0 or not np.isfinite(step) or box_size <= 0:
        raise ValueError("Positive box size and step required")
    if x.ndim != 3 or x.shape[1:] != (6, 2):
        raise ValueError("Expected T x 6 x 2")
    data = json.loads(Path(model).read_text())
    rng = np.random.default_rng(seed)
    cov = np.array(data["cov"])
    if mode == "white":
        cov = np.diag(np.diag(cov))
    phi = {"white": 0.0, "spatial": 0.0, "ar": data["phi"] ** step}[mode]
    noise = rng.standard_normal((len(x), 12)) @ np.linalg.cholesky(cov).T
    for i in range(1, len(noise)):
        noise[i] = phi * noise[i - 1] + np.sqrt(1 - phi**2) * noise[i]
    return x + (noise + data["mean"]).reshape(-1, 6, 2) * box_size


def score(z, model):
    ok, e = errors(z)
    b = ok[:-1] & ok[1:]
    a = e[:-1][b] - model["mean"]
    y = e[1:][b] - model["mean"]
    scores = {}
    for mode in ["white", "spatial", "ar"]:
        cov = np.array(model["cov"])
        rho = model["phi"] if mode == "ar" else 0
        if mode == "white":
            cov = np.diag(np.diag(cov))
        L = np.linalg.cholesky((1 - rho**2) * cov)
        r = np.linalg.solve(L, (y - rho * a).T)
        nll = (
            np.log(np.diag(L)).sum() + 0.5 * (r * r).sum(0) + 6 * np.log(2 * np.pi)
        ) / 12
        scores[mode] = np.mean(nll) if len(nll) else np.nan
    return b.sum(), scores


def report(clips, model, action):
    err = []
    swap = []
    still = []
    dis = []
    scores = []
    pairs = []
    frames = 0
    for z in clips:
        frames += len(z["truth"])
        g = z["truth"]
        p = z["pose"]
        vis = z["visible"]
        err.extend(np.linalg.norm(g - p, axis=2)[vis])
        swap.extend(np.linalg.norm(g - p[:, [1, 0, 3, 2, 5, 4]], axis=2)[vis])
        b = vis[:-1] & vis[1:] & np.isfinite(z["flow"]).all(-1)
        still.extend(np.linalg.norm(np.diff(g, axis=0), axis=-1)[b])
        dis.extend(np.linalg.norm(np.diff(g, axis=0) - z["flow"], axis=-1)[b])
        k, v = score(z, model)
        if k > 0:
            scores.append(v)
            pairs.append(k)
    er = np.asarray(err)
    d = pd.DataFrame(scores)
    return dict(
        action=action,
        videos=len(clips),
        frames=frames,
        visible=len(er),
        detected=int(np.isfinite(er).sum()),
        pck05=float((er <= 0.05).mean()),
        median=np.nanmedian(er),
        swapped=np.nanmedian(swap),
        flow_sites=len(dis),
        flow=np.median(dis),
        still=np.median(still),
        scored_clips=len(d),
        pairs=sum(pairs),
        **d.mean().to_dict(),
        wins=int((d["ar"] < d["white"]).sum()),
    )


def main(root, out):
    trainset = read(root / "penn_train")
    test = read(root / "penn")
    assert len(trainset) == 60 and len(test) == 104
    assert not (
        {f.stem for f in (root / "penn_train").glob("*.res")}
        & {f.stem for f in (root / "penn").glob("*.res")}
    )
    model = train(trainset)
    out.mkdir(parents=True, exist_ok=True)
    (out / "observation.json").write_text(json.dumps(model, indent=2))
    data = [report(test, model, "all")] + [
        report([z for z in test if z["action"] == a], model, a)
        for a in sorted(set(str(z["action"]) for z in test))
    ]
    df = pd.DataFrame(data)
    df.to_csv(out / "penn.csv", index=False)
    print({k: v for k, v in model.items() if k not in ["mean", "cov"]})
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("--out", type=Path, default=Path("benchmark"))
    b = a.parse_args()
    main(b.root, b.out)
