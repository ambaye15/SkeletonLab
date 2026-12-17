"""Freeze estimators before evaluating 72 held-out movements. Each unit includes all its views."""

import numpy as np, pandas as pd, torch
from .fit import infer, D, METHODS, persistence
from .observe import VIEWS
from transfer.components import decompose


def correlate(a, b):
    a, b = [x - x.mean(1, keepdims=True) for x in (a, b)]
    return (a * b).sum(1) / np.maximum(
        1.0e-14, np.sqrt((a * a).sum(1) * (b * b).sum(1))
    )


def peak(z):
    # Frequency of the intensity trace, generally different from limb cycle frequency.
    return (np.abs(np.fft.rfft(z, axis=1))[:, 1:].argmax(1) + 1) * 12 / 59


def life(z):
    return persistence(torch.from_numpy(z.copy())).numpy()


def records(y, p):
    a, b = y[:, :, 0].astype("d"), p[:, :, 0].astype("d")
    d = b - a
    ref = a.std(1)
    return dict(
        mae=np.abs(d).mean(1),
        p95=np.percentile(abs(d), 95, axis=1),
        bias=d.mean(1),
        bout=np.abs(np.median(a, axis=1) - np.median(b, axis=1)),
        sd_error=abs(ref - b.std(1)),
        reference_sd=ref,
        estimate_sd=b.std(1),
        correlation=correlate(a, b),
        gain=correlate(a, b) * b.std(1) / ref,
        coord=abs(
            correlate(y[:, :, 1], y[:, :, 2]) - correlate(p[:, :, 1], p[:, :, 2])
        ),
        freq_error=abs(peak(a) - peak(b)),
        match=(peak(a) == peak(b)).astype(float),
        h1_error=abs(life(b) - life(a)),
        h1_reference=life(a),
        h1_estimate=life(b),
        change_error=abs(np.diff(d, axis=1)).mean(1),
        side_error=np.mean(abs(p[:, :, 1:] - y[:, :, 1:]), (1, 2)),
    )


def run():
    torch.set_num_threads(1)
    d = np.load(D / "measurements.npz")
    x = d["x"][168:]
    y = d["y"][168:]
    assert len(x) == 72 and np.isfinite(x).all() and np.isnan(d["x"][:168, 3]).all()
    m = pd.read_csv(D / "physical.csv").iloc[168:].copy()
    assert m.passed.all() and m.seed.nunique() == len(m) and (m.split == "test").all()
    c = pd.read_csv(D / "cameras.csv")
    m = m.merge(c, on="id")
    s = np.load(D / "static.npz")["x"][12:]
    tabs = []
    static = []
    panel = []
    traces = {"truth": y}
    for kind in ["raw", *METHODS]:
        P = infer(x.reshape(-1, 59, 54), kind).reshape(-1, 4, 59, 3)
        traces[kind] = P
        Z = infer(s.reshape(-1, 59, 54), kind).reshape(-1, 3, 59, 3)
        for q, v in enumerate(VIEWS):
            z = m[["id", "task", "style", "seed", "yaw"]].copy()
            z = z.assign(method=kind, view=v, **records(y, P[:, q]))
            tabs.append(z)
            if q < 3:
                for i, j in enumerate(Z[:, q, :, 0]):
                    static.append(
                        dict(
                            id=168 + i,
                            view=v,
                            method=kind,
                            mean=j.mean(),
                            p95=np.percentile(j, 95),
                        )
                    )
        for i in range(len(y)):
            for k in [3, 4]:
                panel.append(
                    dict(
                        id=i + 168,
                        task=m.task[i],
                        method=kind,
                        **decompose(y[i, :, 0], P[i, :k, :, 0]),
                    )
                )
    np.savez_compressed(D / "test_traces.npz", **traces)
    df = pd.concat(tabs, ignore_index=True)
    df.to_csv(D / "test_scores.csv", index=False)
    pd.DataFrame(static).to_csv(D / "negative_controls.csv", index=False)
    pd.DataFrame(panel).to_csv(D / "separation.csv", index=False)
    rng = np.random.default_rng(725)
    idx = np.arange(72)
    boot = np.hstack([rng.choice(idx[u::3], size=(10000, 24)) for u in range(3)])
    C = [
        "mae",
        "sd_error",
        "correlation",
        "freq_error",
        "coord",
        "h1_error",
        "bout",
        "gain",
        "match",
        "side_error",
        "change_error",
    ]
    summaries = []
    diffs = []
    for name, views in [("primary", VIEWS[:3]), ("all", VIEWS)] + [
        (i, [i]) for i in VIEWS
    ]:
        h = df[df.view.isin(views)]
        for task in ["all", "flap", "rock", "both"]:
            g = h if task == "all" else h[h.task == task]
            b = g.groupby("method")[C].mean()
            for k, row in b.iterrows():
                summaries.append(dict(views=name, task=task, method=k, **row.to_dict()))
        stats = h.groupby(["method", "id"])[C].mean()
        for a, b in [
            ("joint", "raw"),
            ("accuracy", "raw"),
            ("joint", "accuracy"),
            ("joint", "no_loop"),
        ]:
            z = stats.loc[a] - stats.loc[b]
            draws = z.to_numpy()[boot].mean(1)
            for j, metric in enumerate(C):
                lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
                diffs.append(
                    dict(
                        views=name,
                        metric=metric,
                        model=a,
                        baseline=b,
                        delta=z[metric].mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    pd.DataFrame(diffs).to_csv(D / "contrasts.csv", index=False)
    results = pd.DataFrame(summaries)
    results.to_csv(D / "summary.csv", index=False)
    print(
        results[(results["views"].isin(["primary", "unseen"]))].to_string(
            index=False, float_format=lambda z: "%.5f" % z
        )
    )
    print(pd.DataFrame(static).groupby(["method", "view"])[["mean", "p95"]].mean())


if __name__ == "__main__":
    run()
