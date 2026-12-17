"""Orthogonal finite-panel decomposition of movement measurement error."""

import numpy as np
import pandas as pd


def decompose(reference, estimates):
    """Rows are matched observations of one reference trajectory.

    The returned four mean-square components sum exactly to MSE, even for
    correlated or deterministic perturbations. No independent observation
    assumption is required. A zero-variance reference has undefined gain.
    """
    y = np.asarray(reference, dtype=np.float64)
    f = np.asarray(estimates, dtype=np.float64)
    if not (f.ndim == 2 and y.shape == (f.shape[1],) and f.size > 0):
        raise ValueError("Expected a T-vector and a nonempty K by T panel")
    if not np.isfinite(y).all() or not np.isfinite(f).all():
        raise ValueError("A complete, finite panel is required")
    mean_trace = f.mean(axis=0)
    reference_ac = y - y.mean()
    estimate_ac = mean_trace - mean_trace.mean()
    power = np.mean(reference_ac**2)
    static = np.ptp(y) == 0
    gain = 0.0 if static else np.mean(reference_ac * estimate_ac) / power
    offset = (mean_trace.mean() - y.mean()) ** 2
    attenuation = (gain - 1.0) ** 2 * power if not static else 0.0
    distortion = np.mean((estimate_ac - gain * reference_ac) ** 2)
    dispersion = np.mean((f - mean_trace) ** 2)
    mse = np.mean((f - y) ** 2)
    np.testing.assert_allclose(
        offset + attenuation + distortion + dispersion, mse, rtol=1e-10, atol=1e-14
    )
    return {
        "repeats": len(f),
        "reference_power": power if not static else 0.0,
        "gain": gain if not static else np.nan,
        "offset_mse": offset,
        "gain_mse": attenuation,
        "shape_mse": distortion,
        "repeat_mse": dispersion,
        "mse": mse,
    }


def panels(traces):
    """Summarize every matched scene, frozen status and observation condition."""
    rows = []
    cols = ["scene", "frozen", "mode"]
    models = [
        k for k in traces.columns if k not in [*cols, "seed", "frame_24hz", "truth"]
    ]
    for key, g in traces.groupby(cols):
        values = g.pivot(index="seed", columns="frame_24hz", values=["truth", *models])
        y = values["truth"].to_numpy(dtype=float)
        if not np.all(y[0] == y):
            raise ValueError("Reference changes across nominal replicates")
        for model in models:
            rows.append(
                {
                    **dict(zip(cols, key, strict=True)),
                    "method": model,
                    **decompose(y[0], values[model].to_numpy(dtype=float)),
                }
            )
    return pd.DataFrame(rows)
