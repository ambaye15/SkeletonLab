"""Offline temporal calibration. Targets generated in the original camera. No test-time reference information."""

from pathlib import Path
from functools import lru_cache
import json, copy, os
import numpy as np, pandas as pd
import torch
from torch import nn
from .topo import persistence

D = Path(__file__).resolve().parent.parent / "study_v2"
METHODS = ["accuracy", "joint", "no_loop"]
SEEDS = [202, 303, 404]


class Calibrator(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.register_buffer("mu", torch.zeros(k))
        self.register_buffer("sd", torch.ones(k))
        self.lin = nn.Sequential(
            nn.Linear(k, 40), nn.SiLU(), nn.Linear(40, 36), nn.SiLU()
        )
        self.conv = nn.Sequential(
            nn.Conv1d(36, 36, 5, padding=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(36, 36, 3, padding=2, dilation=2, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.out = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x):
        h = self.lin(((x - self.mu) / self.sd).clamp(-5, 5))
        g = self.conv(h.transpose(1, 2)).transpose(1, 2)
        z = self.out(torch.cat([h, g], -1))
        # A positive correction with a DIS offset. This can still respond spuriously to observation noise.
        u = torch.log(x[:, :, :3].clamp_min(0) / 0.04 + 0.05)
        return 0.04 * (nn.functional.softplus(u + z) * 1.54)


def corr(p):
    c = p - p.mean(1, keepdim=True)
    return (c[:, :, 1] * c[:, :, 2]).mean(1) / torch.sqrt(
        (c[:, :, 1].square().mean(1) + 1.0e-6) * (c[:, :, 2].square().mean(1) + 1.0e-6)
    )


def spectrum(p):
    t = p[:, :, 0]
    z = torch.fft.rfft(t - t.mean(1, keepdim=True), dim=1).abs()[:, 1:]
    return nn.functional.normalize(z, dim=1, eps=0.04)


def terms(p, y, ph, kind, views=3):
    # The primary and both image-half targets share units. Weight smaller motions as well.
    def mae(q):
        return q.abs().mean()

    s = (0.026 + y.mean(1, keepdim=True)).detach()
    a = mae((p - y) / s) + 0.4 * mae(p - y) / 0.08
    if kind == "accuracy":
        return a
    std = mae((p.std(1) - y.std(1)) / s[:, 0])
    delta = mae(((p - y).diff(dim=1)) / s)
    spec = torch.linalg.vector_norm(spectrum(p) - spectrum(y), dim=1).mean()
    coord = mae(corr(p) - corr(y))
    pair = p.reshape(-1, views, 59, 3)
    cons = mae((pair - pair.mean(1, keepdim=True)) / s[::views, None])
    loss = a + 0.50 * std + 0.18 * delta + 0.14 * spec + 0.15 * coord + 0.18 * cons
    if kind == "joint":
        loss = loss + 0.38 * mae((persistence(p[:, :, 0]) - ph) / s[:, 0, 0])
    return loss


def data():
    d = np.load(D / "measurements.npz")
    x = torch.from_numpy(d["x"])
    y = torch.from_numpy(d["y"])
    static = torch.from_numpy(np.load(D / "static.npz")["x"])
    return x, y, static


def train(kind, seed, x, y, static, epochs=64):
    torch.manual_seed(seed)
    net = Calibrator(x.size(-1))
    xt = torch.cat([x[:132, :3], static[:12]])
    yt = torch.cat([y[:132], torch.zeros_like(y[:12])])
    net.mu.copy_(xt.mean((0, 1, 2)))
    net.sd.copy_(xt.std((0, 1, 2)).clamp_min(1.0e-5))
    xv = x[132:168, :3].flatten(0, 1)
    yv = y[132:168].repeat_interleave(3, dim=0)
    lt = persistence(yt[:, :, 0])
    lv = persistence(yv[:, :, 0])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    best = float("inf")
    history = []
    for e in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt)).split(18):
            X = xt[idx].flatten(0, 1)
            Y = yt[idx].repeat_interleave(3, dim=0)
            loss = terms(net(X), Y, lt[idx].repeat_interleave(3), kind)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        sched.step()
        if e % 2 != 1:
            continue
        net.eval()
        with torch.inference_mode():
            p = net(xv)
            score = terms(p, yv, lv, kind).item()
            history.append(
                dict(
                    method=kind,
                    seed=seed,
                    epoch=e + 1,
                    objective=score,
                    mae=(p[:, :, 0] - yv[:, :, 0]).abs().mean().item(),
                )
            )
            if score < best:
                best = score
                state = copy.deepcopy(net.state_dict())
                ep = e + 1
    print(kind, seed, "selected", ep, "validation objective", best, flush=True)
    return state, history


@lru_cache(None)
def ensemble(kind):
    if kind not in [*METHODS, "broad"]:
        raise ValueError(kind)
    nets = []
    with np.load(D / (kind + ".npz")) as weights:
        for i in SEEDS:
            if kind == "broad":
                from .refit import Broad

                net = Broad(54)
            else:
                net = Calibrator(54)
            net.load_state_dict(
                {k: torch.from_numpy(weights[f"{i}_{k}"]) for k in net.state_dict()}
            )
            nets.append(net.eval())
    return nets


def infer(features, kind="joint"):
    x = torch.as_tensor(features, dtype=torch.float32)
    if (
        x.ndim not in (2, 3)
        or x.shape[-1] != 54
        or x.shape[-2] < 2
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected finite array (...,T,54), T >= 2")
    if kind == "raw":
        return x[..., :3].numpy()
    with torch.inference_mode():
        unbatched = x.ndim == 2
        z = torch.stack([m(x[None] if unbatched else x) for m in ensemble(kind)]).mean(
            0
        )
        return (z[0] if unbatched else z).numpy()


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, y, s = data()

    def run(kind):
        states = {}
        hist = []
        for seed in SEEDS:
            state, h = train(kind, seed, x, y, s)
            states.update({f"{seed}_{k}": v.numpy() for k, v in state.items()})
            hist.extend(h)
        np.savez_compressed(D / (kind + ".npz"), **states)
        pd.DataFrame(hist).to_csv(D / (kind + "_training.csv"), index=False)

    # Run independent processes for independent random streams.
    import multiprocessing as mp

    if os.name == "posix" and "fork" in mp.get_all_start_methods():
        procs = [mp.get_context("fork").Process(target=run, args=(k,)) for k in METHODS]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            assert p.exitcode == 0
    else:
        for k in METHODS:
            run(k)
