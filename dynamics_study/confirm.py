"""No tuning on the second sample. Scores are reported even on flagged inputs."""

import json
import numpy as np, pandas as pd, torch
from .fit import D, infer, ensemble
from .extension import FOLLOW
from .evaluate import records
from transfer.components import decompose
from transfer.support import flag


def predict(x):
    flat = x.reshape(-1, 59, 54)
    z = {
        m: infer(flat, m).reshape(*x.shape[:-1], 3)
        for m in ["raw", "accuracy", "no_loop", "joint", "broad"]
    }
    flags = pd.DataFrame([flag(clip) for clip in flat])
    w = flags.warn.to_numpy().reshape(x.shape[:2])
    z["switch"] = np.where(w[..., None, None], z["broad"], z["joint"])
    return z, flags


def main():
    torch.set_num_threads(1)
    a = np.load(D / "confirm.npz")
    x, y = a["x"], a["y"]
    params = pd.read_csv(D / "confirm.csv")
    assert params.id.tolist() == list(range(240, 312)) and params.passed.all()
    assert len(set(params.seed) & set(pd.read_csv(D / "physical.csv").seed)) == 0
    models, flags = predict(x)
    flags["id"] = params.id.to_numpy().repeat(len(FOLLOW))
    flags["view"] = np.tile(FOLLOW, 72)
    flags["missing"] = a["miss"].sum(-1).ravel()
    flags.to_csv(D / "confirm_support.csv", index=False)
    np.savez_compressed(D / "confirm_traces.npz", truth=y, **models)
    neg, _ = predict(a["zero"])
    rows = []
    stats = []
    blank = []
    for kind, z in models.items():
        for q, name in enumerate(FOLLOW):
            rows.append(
                params[["id", "task", "style", "seed", "yaw"]].assign(
                    view=name, method=kind, **records(y, z[:, q])
                )
            )
            for i, t in enumerate(neg[kind][:, q, :, 0]):
                blank.append(
                    dict(
                        id=i + 240,
                        view=name,
                        method=kind,
                        mean=t.mean(),
                        p95=np.percentile(t, 95),
                    )
                )
        for i in range(len(x)):
            stats.append(
                dict(
                    id=240 + i,
                    method=kind,
                    task=params.task[i],
                    **decompose(y[i, :, 0], z[i, :, :, 0]),
                )
            )
    pd.DataFrame(stats).to_csv(D / "confirm_separation.csv", index=False)
    pd.DataFrame(blank).to_csv(D / "confirm_static.csv", index=False)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(D / "confirm_scores.csv", index=False)
    metrics = [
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
    rng = np.random.default_rng(911)
    boot = np.hstack(
        [rng.choice(np.arange(q, 72, 3), size=(10000, 24)) for q in range(3)]
    )
    summaries = []
    ci = []
    for name, views in [("primary", FOLLOW[:3]), ("all", FOLLOW)] + [
        (q, [q]) for q in FOLLOW
    ]:
        h = df[df.view.isin(views)]
        for task in ("all", "flap", "rock", "both"):
            b = h if task == "all" else h[h.task == task]
            for k, row in b.groupby("method")[metrics].mean().iterrows():
                summaries.append(dict(views=name, task=task, method=k, **row.to_dict()))
        M = h.groupby(["method", "id"])[metrics].mean()
        for method, base in [
            ("switch", "raw"),
            ("switch", "joint"),
            ("broad", "raw"),
            ("joint", "raw"),
            ("broad", "joint"),
            ("joint", "accuracy"),
            ("joint", "no_loop"),
        ]:
            v = (M.loc[method] - M.loc[base]).to_numpy()
            vals = v[boot].mean(1)
            for j, m in enumerate(metrics):
                lo, hi = np.percentile(vals[:, j], [2.5, 97.5])
                ci.append(
                    dict(
                        views=name,
                        model=method,
                        baseline=base,
                        metric=m,
                        delta=v[:, j].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(ci).to_csv(D / "confirm_contrasts.csv", index=False)
    z = pd.DataFrame(summaries)
    z.to_csv(D / "confirm_summary.csv", index=False)
    print(
        z[
            (z.task == "all") & (z.method.isin(["raw", "joint", "broad", "switch"]))
        ].to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )
    print(flags.groupby("view")[["warn", "missing"]].sum())
    print("Negative support interpolations", a["negmiss"].sum())
    print(
        pd.DataFrame(blank)
        .pivot_table(index="method", columns="view", values="mean")
        .round(5)
    )


if __name__ == "__main__":
    main()
