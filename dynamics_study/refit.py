"""A second development round. Only the original training and tuning motions enter optimization."""

import copy
import numpy as np, pandas as pd, torch
from torch import nn
from .fit import Calibrator, SEEDS, terms, D, data, persistence


class Broad(Calibrator):
    """Allow the correction to ignore the DIS speed when edges move across a foreground mask."""

    def __init__(self, k):
        super().__init__(k)
        self.gate = nn.Linear(72, 3)

    def forward(self, x):
        h = self.lin(((x - self.mu) / self.sd).clamp(-5, 5))
        g = self.conv(h.transpose(1, 2)).transpose(1, 2)
        z = torch.cat([h, g], -1)
        skip = torch.sigmoid(self.gate(z))
        u = torch.log(x[:, :, :3].clamp_min(0) / 0.04 + 0.05)
        return 0.057 * nn.functional.softplus(skip * u + self.out(z))


def train(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y, s = data()
    d = np.load(D / "augmentation.npz")
    assert np.allclose(y[:168], d["y"])
    x = torch.cat([x[:168, :3], torch.tensor(d["x"])], 1)
    s = torch.cat([s[:12], torch.tensor(d["zero"])], 1)
    X = torch.cat([x[:132], s])
    Y = torch.cat([y[:132], torch.zeros_like(y[:12])])
    xt = x[132:].flatten(0, 1)
    yt = y[132:168].repeat_interleave(5, dim=0)
    ph = persistence(Y[:, :, 0])
    pv = persistence(yt[:, :, 0])
    model = Broad(54)
    model.mu.copy_(X.mean((0, 1, 2)))
    model.sd.copy_(X.std((0, 1, 2)).clamp_min(1.0e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80, eta_min=0.00015)
    rows = []
    best = np.inf
    for e in range(80):
        for j in torch.randperm(len(X)).split(18):
            p = model(X[j].flatten(0, 1))
            loss = terms(
                p,
                Y[j].repeat_interleave(5, dim=0),
                ph[j].repeat_interleave(5),
                "joint",
                5,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        schedule.step()
        if e % 2 == 1:
            with torch.inference_mode():
                q = model(xt)
                v = terms(q, yt, pv, "joint", 5).item()
                rows.append(
                    dict(
                        seed=seed,
                        epoch=e + 1,
                        objective=v,
                        mae=(q[:, :, 0] - yt[:, :, 0]).abs().mean().item(),
                    )
                )
                if v < best:
                    best = v
                    state = copy.deepcopy(model.state_dict())
                    at = e + 1
    print("broad", seed, at, best, flush=True)
    return {f"{seed}_{k}": v.numpy() for k, v in state.items()}, rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    out = {}
    log = []
    with ProcessPoolExecutor(3) as pool:
        for weights, stats in pool.map(train, SEEDS):
            out.update(weights)
            log += stats
    np.savez_compressed(D / "broad.npz", **out)
    pd.DataFrame(log).to_csv(D / "broad_training.csv", index=False)
