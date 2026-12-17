"""Train local gates on examples from whole independent training trajectories."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .flow import ROOT, K, blend


def load(root, indices, thin=1):
    arrays = {s: [] for s in "xcyh"}
    for i in indices:
        with np.load(root / "dense" / f"{i:03d}.npz") as a:
            for s, v in arrays.items():
                v.append(a[s][::thin].copy())
    return [torch.from_numpy(np.concatenate(v)) for v in arrays.values()]


def network():
    return nn.Sequential(
        nn.Linear(38, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, K + 1)
    )


def apply(net, x, c):
    z = net(x)
    p = z[:, :K].softmax(-1)
    return 2 * z[:, K:].sigmoid() * (p.unsqueeze(-1) * c).sum(1)


def export(net, mu, sd):
    out = {"mu": mu.numpy(), "sd": sd.numpy()}
    for i in [0, 2, 4]:
        out.update(
            {
                f"W{i}": net[i].weight.detach().numpy().T.copy(),
                f"b{i}": net[i].bias.detach().numpy().copy(),
            }
        )
    return out


def train(root):
    torch.set_num_threads(1)
    torch.manual_seed(4071)
    x, c, y, h = load(root, range(132))
    xv, cv, yv, hv = load(root, range(132, 168), 5)
    mu = x.mean(0)
    sd = x.std(0).clamp_min(1e-5)
    x = ((x - mu) / sd).clamp_(-5, 5)
    val = ((xv - mu) / sd).clamp_(-5, 5)
    v = y.norm(dim=-1)
    vv = yv.norm(dim=-1)
    fast = (v > 2) & h[:, 2].bool()
    vf = (vv > 2) & hv[:, 2].bool()
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.005)
    epochs = 20
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0005)
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for ix in torch.randperm(len(x)).split(4096):
            p = apply(net, x[ix], c[ix])
            # Weight fast visible hands more heavily, without passing masks for hands to inference.
            w = 1.0 + 3.0 * fast[ix].float()
            err = (p - y[ix]).square().sum(-1)
            loss = (w * torch.sqrt(err + 0.0016)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        with torch.no_grad():
            q = apply(net, val, cv)
            e = (q - yv).norm(dim=-1)
            score = (e * (1.0 + 3.0 * vf.float())).mean().item()
            history.append(
                dict(
                    epoch=epoch,
                    objective=score,
                    epe=float(e.mean()),
                    fast=float(e[vf].mean()),
                    gain=float(q[vf].norm(dim=-1).sum() / vv[vf].sum()),
                )
            )
            if score < best:
                best = score
                state = export(net, mu, sd)
                np.testing.assert_allclose(
                    blend(xv[:1000].numpy(), cv[:1000].numpy(), state),
                    q[:1000].numpy(),
                    rtol=2e-5,
                    atol=2e-5,
                )
        print(history[-1], flush=True)
    np.savez_compressed(ROOT / "weights.npz", **state)
    pd.DataFrame(history).to_csv(ROOT / "validation.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
