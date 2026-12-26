"""Optional PyTorch implementation of the original CPU training workflow."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import _features, load_state, simulation


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv1 = nn.Conv1d(inputs, outputs, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(outputs)
        self.relu = nn.GELU()
        self.conv2 = nn.Conv1d(outputs, outputs, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(outputs)
        self.shortcut = nn.Sequential(nn.Conv1d(inputs, outputs, 1), nn.BatchNorm1d(outputs))

    def forward(self, x):
        a = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(a)) + self.shortcut(x))


class MSTNetPro(nn.Module):
    """Three Transformer layers and a residual spectral CNN with optional coupling."""

    def __init__(self, mode="pro"):
        super().__init__()
        if mode not in ("base", "cross", "gate", "pro"):
            raise ValueError("mode must be base, cross, gate or pro.")
        self.mode = mode
        self.embedding_trans = nn.Linear(1, 128)
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, 128))
        self.trans_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=0.2, batch_first=True)
            for _ in range(3)
        )
        self.trans_pool = nn.Sequential(nn.Linear(128, 1), nn.Softmax(dim=1))
        self.cnn_encoder = nn.Sequential(
            ResidualBlock(1, 32), nn.MaxPool1d(2),
            ResidualBlock(32, 64), nn.MaxPool1d(2),
            ResidualBlock(64, 128), nn.AdaptiveAvgPool1d(1)
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if mode != "base":
            self.gate = nn.Sequential(nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 128))
            self.bridge = nn.Linear(32, 128, bias=False)
            self.skip = nn.Linear(160, 128, bias=False)
            for layer in (self.gate[-1], self.bridge, self.skip):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        h = self.cnn_encoder[0](x.unsqueeze(1)).transpose(1, 2)
        t = self.embedding_trans(x.unsqueeze(-1)) + self.pos_embed
        if self.mode in ("cross", "pro"):
            t = t + self.bridge(h)
        for layer in self.trans_layers:
            t = layer(t)
        att = self.trans_pool(t)
        a = (t * att).sum(1)
        c = h.transpose(1, 2)
        for layer in list(self.cnn_encoder)[1:]:
            c = layer(c)
        c = c.squeeze(-1)
        if self.mode in ("cross", "pro"):
            c = c + self.skip(torch.cat([(h * att).sum(1), t.mean(1)], 1))
        if self.mode in ("gate", "pro"):
            gate = self.gate(torch.cat([a, c], 1)).tanh()
            a, c = a * (1 + gate), c * (1 - gate)
        return self.fusion_head(torch.cat([a, c], 1))


NORM = ("x_mean", "x_scale", "y_mean", "y_scale")
REGIMES = {
    "original_huber": ("huber", 0.015, 0.1, 0.01),
    "clean_mse": ("mse", 0., 0., 0.001),
    "mild_mse": ("mse", 0.01, 0., 0.001),
}


def torch_model(state, mode="pro", seed=3407):
    """Load a numerical state, initializing new connections only for a base state."""
    torch.manual_seed(seed)
    m = MSTNetPro(mode)
    weights = {k: torch.tensor(v) for k, v in state.items() if k not in NORM}
    # Only the extra fusion layers may be absent after simulation pretraining.
    if "bridge.weight" not in state and mode != "base":
        for k, value in m.state_dict().items():
            if k.startswith(("bridge.", "skip.", "gate.")):
                weights[k] = value
    m.load_state_dict(weights, strict=True)
    return m.eval()


def _data(X, y):
    x = _features(X)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if len(x) < 2 or len(y) != len(x) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Use at least two paired spectra and finite, non-negative LAI values.")
    return x, y


def _tensors(x, y, state):
    return (torch.tensor((x-state["x_mean"])/state["x_scale"], dtype=torch.float32),
            torch.tensor((y-state["y_mean"])/state["y_scale"], dtype=torch.float32))


def _export(net, norm):
    weights = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    return dict(weights, **{k: np.array(norm[k]) for k in NORM})


def _fit(net, x, y, seed, epochs, lr, regime, val=None, pre=False):
    if epochs < 1 or lr <= 0 or not np.isfinite(lr):
        raise ValueError("Use a positive learning rate and epoch count.")
    loss, noise, mask, decay = REGIMES[regime]
    torch.manual_seed(seed)
    g = None if pre else torch.Generator().manual_seed(seed)
    if pre:
        noise = 0.03
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6)
    criterion = nn.HuberLoss() if loss == "huber" else nn.MSELoss()
    best, best_epoch = float("inf"), 0
    for epoch in range(1, epochs+1):
        net.train()
        batches = list(torch.randperm(len(x), generator=g).split(128 if pre else 16))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for batch in batches:
            z = x[batch]
            if noise:
                take = torch.rand(len(z), 1, generator=g) > 0.5
                z = torch.where(take, z + torch.randn(z.shape, generator=g)*noise,
                                z * (1 + torch.randn(z.shape, generator=g)*noise*0.5))
            if mask:
                which = torch.rand(len(z), generator=g) < mask
                col = torch.randint(5, (len(z),), generator=g)
                z[torch.arange(len(z))[which], col[which]] = 0
            optimizer.zero_grad()
            loss_value = criterion(net(z), y[batch])
            loss_value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        if val is not None:
            net.eval()
            with torch.no_grad():
                err = float(((net(val[0])-val[1])**2).mean().sqrt())
            if err < best:
                best, best_epoch = err, epoch
            if epoch >= 50 and epoch-best_epoch > 50:
                break
    return best, best_epoch


def pretrain(X=None, y=None, seed=3407, epochs=60):
    """Pretrain the base network on simulations and retain its standardization."""
    if X is None and y is None:
        X, y = simulation()
    x, y = _data(X, y)
    norm = dict(x_mean=x.mean(0), x_scale=x.std(0), y_mean=y.mean(), y_scale=y.std())
    if (norm["x_scale"] < 1e-10).any() or norm["y_scale"] < 1e-10:
        raise ValueError("Training data must vary in all bands and LAI.")
    torch.manual_seed(seed)
    net = MSTNetPro("base")
    tx, ty = _tensors(x, y, norm)
    _fit(net, tx, ty, seed, epochs, 0.001, "original_huber", pre=True)
    return _export(net, norm)


def finetune(X, y, initial=None, seed=3407, epochs=50, lr=0.0003, regime="original_huber", mode="pro"):
    """Refit all trainable parameters on calibration observations only."""
    if initial is None:
        initial = load_state("pretrained", seed)
    x, y = _data(X, y)
    net = torch_model(initial, mode, seed)
    tx, ty = _tensors(x, y, initial)
    _fit(net, tx, ty, seed+20000, epochs, lr, regime)
    return _export(net, initial)


def select_and_refit(X, y, validation, initial=None, seed=3407, max_epochs=300, mode="pro"):
    """Select six base-network settings internally, then refit on all calibration rows.

    validation is a Boolean vector over calibration records. External test rows
    must be excluded before calling this function.
    """
    if initial is None:
        initial = load_state("pretrained", seed)
    x, y = _data(X, y)
    v = np.asarray(validation)
    if v.dtype.kind != "b" or v.shape != (len(x),) or not v.any() or (~v).sum() < 2:
        raise ValueError("Use a Boolean mask with validation and at least two fitting rows.")
    tx, ty = _tensors(x, y, initial)
    candidates = []
    for lr in (0.00008, 0.0003):
        for regime in REGIMES:
            net = torch_model(initial, "base", seed)
            err, epoch = _fit(net, tx[~v], ty[~v], seed+10000, max_epochs,
                              lr, regime, val=(tx[v], ty[v]))
            candidates.append((err, dict(epochs=epoch, lr=lr, regime=regime)))
    _, winner = min(candidates, key=lambda item: item[0])
    return finetune(x, y, initial, seed, mode=mode, **winner), winner


def save_state(path, state):
    """Write model tensors and four normalization arrays, excluding training records."""
    net = torch_model(state, "pro" if "bridge.weight" in state else "base")
    np.savez_compressed(Path(path), **_export(net, state))

