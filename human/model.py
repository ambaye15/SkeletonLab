"""A marked renewal process. The observations are labels and a spectral proxy."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

TASKS = ("flap", "rock", "both")
RATE = "rock_proxy_hz"
LOW, HIGH = 0.56, 1.04
DEFAULT = Path(__file__).with_name("prior.json")


def load_model(path=DEFAULT):
    p = json.loads(Path(path).read_text())
    if p["schema"] != 1 or tuple(p["tasks"]) != TASKS:
        raise ValueError("Unsupported sequence model")
    return p


def encode(key, x):
    if key == RATE:
        return logit((x - LOW) / (HIGH - LOW))
    return np.log(x + (0.1 if key.startswith("gap") else 0.0))


def decode(key, z):
    if key == RATE:
        return LOW + (HIGH - LOW) * expit(z)
    if key.startswith("gap"):
        return np.maximum(0.0, np.exp(z) - 0.1)
    return np.exp(z)


class Filter:
    """Integrate out a constant intercept and stationary AR(1) session drift.

    The time index counts events, including those bearing other labels.
    Each reset starts a fresh recording. A missing observation skips the
    update and the next forecast propagates over the entire elapsed lag.
    """

    def __init__(self, params):
        self.p = params
        self.a = self.s = self.cross = 0.0
        self.va = params["person"]
        self.vs = params["drift"]
        self.last = None

    def forecast(self, i):
        if self.last is not None:
            if i <= self.last:
                raise ValueError("Each forecast must advance the event index")
            r = self.p["rho"] ** (i - self.last)
            self.s *= r
            self.vs = r**2 * self.vs + (1 - r**2) * self.p["drift"]
            self.cross *= r
        self.last = i
        self.mean = self.p["mean"] + self.a + self.s
        self.var = self.va + self.vs + 2 * self.cross + self.p["white"]
        return self.mean, self.var**0.5

    def observe(self, z):
        u, v = self.va + self.cross, self.vs + self.cross
        innovation = (z - self.mean) / self.var
        self.a += u * innovation
        self.s += v * innovation
        self.va -= u * u / self.var
        self.vs -= v * v / self.var
        self.cross -= u * v / self.var


def schedule(n=8, seed=42, first=None, model=None):
    """Draw one synthetic recording. All times are seconds relative to the first bout.

    A prior for the observable rock spectrum supplies a *candidate* drive
    frequency. The actuator response is intentionally measured separately.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if first is not None and first not in TASKS:
        raise ValueError("Unknown first behavior")
    p = load_model() if model is None else model
    timing, physical = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    filters = {k: Filter(v) for k, v in p["channels"].items()}
    rows = {k: timing.dirichlet(v) for k, v in p["alpha"].items()}
    arms = float(physical.uniform(0.92, 1.06))
    breadth = float(physical.uniform(0.94, 1.06))
    events = []
    end, prev = 0.0, None

    def sample_observable(key, i):
        f = filters[key]
        z = timing.normal(*f.forecast(i))
        f.observe(z)
        return float(decode(key, z))

    for i in range(n):
        if i == 0 and first is not None:
            task = first
        else:
            probs = rows[prev] if i else p["initial"]
            task = str(timing.choice(TASKS, p=probs))
        gap = (
            sample_observable("gap_same" if prev == task else "gap_switch", i)
            if i
            else None
        )
        d = sample_observable(task, i)
        start = end + (gap or 0.0)
        end = start + d
        # Preserve the event duration in the schedule. Simulate isolated windows
        # on the dynamics grid, excluding very long tails and padding short bouts.
        sec = round(min(20.0, max(2.5, d)) * 500) / 500
        events.append(
            {
                "index": i,
                "task": task,
                "start_s": start,
                "end_s": end,
                "duration_s": d,
                "gap_before_s": gap,
                "rock_proxy_hz": sample_observable(RATE, i) if task == "rock" else None,
                "simulation_s": sec,
                "window": "padded" if d < 2.5 else "capped" if d > 20 else "grid",
                "arms": arms,
                "breadth": breadth,
                "motor_seed": int(physical.integers(0, 2**30)),
            }
        )
        prev = task
    return events


class OnlineSession:
    """One causal state per recording. Only prior labeled events may be observed."""

    def __init__(self, model=None):
        self.model = load_model() if model is None else model
        self.alpha = {
            k: np.array(a, dtype=float) for k, a in self.model["alpha"].items()
        }
        self.filters = {k: Filter(p) for k, p in self.model["channels"].items()}
        self.index = 0
        self.prev = None

    def probabilities(self):
        if self.prev is None:
            return np.array(self.model["initial"], dtype=float)
        a = self.alpha[self.prev]
        return a / a.sum()

    def quantiles(self, key, probs):
        from copy import copy

        from scipy.special import ndtri

        p = np.asarray(probs)
        if not np.isfinite(p).all() or ((p <= 0) | (p >= 1)).any():
            raise ValueError("Use probabilities strictly between zero and one")
        mu, sd = copy(self.filters[key]).forecast(self.index)
        return decode(key, mu + sd * ndtri(p))

    def predict(self, probs=(0.05, 0.5, 0.95)):
        """Next-task probabilities and conditional timing quantiles by task."""
        result = {}
        for task, p in zip(TASKS, self.probabilities()):
            item = {
                "probability": float(p),
                "duration_s": self.quantiles(task, probs).tolist(),
            }
            if self.prev is not None:
                gap = "gap_same" if self.prev == task else "gap_switch"
                item["gap_before_s"] = self.quantiles(gap, probs).tolist()
            if task == "rock":
                item[RATE] = self.quantiles(RATE, probs).tolist()
            result[task] = item
        return result

    def observe(self, task, duration_s, gap_before_s=None, rock_proxy_hz=None):
        """Accept one completed event. Omit unavailable measurements."""
        if task not in TASKS or not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Expected a known task and positive finite duration")
        values = {task: duration_s}
        if gap_before_s is not None:
            if self.prev is None or not np.isfinite(gap_before_s) or gap_before_s < 0:
                raise ValueError("A nonnegative finite gap requires a previous event")
            values["gap_same" if self.prev == task else "gap_switch"] = gap_before_s
        if rock_proxy_hz is not None:
            if task != "rock" or not LOW < rock_proxy_hz < HIGH:
                raise ValueError(
                    "Rate must refer to rock and lie inside the fitted band"
                )
            values[RATE] = rock_proxy_hz
        for k, x in values.items():
            self.filters[k].forecast(self.index)
            self.filters[k].observe(encode(k, x))
        if self.prev is not None:
            self.alpha[self.prev][TASKS.index(task)] += 1
        self.prev = task
        self.index += 1
