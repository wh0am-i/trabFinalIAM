"""Locally initialized numerical embeddings, causal convolutions and metric learning."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F


class Embedded(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(inputs, 8) * .4)
        self.net = nn.Sequential(nn.Linear(inputs * 17, width), nn.LayerNorm(width), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x):
        phase = x[:, :, None] * self.freq
        return self.net(torch.cat([x, phase.sin().flatten(1), phase.cos().flatten(1)], 1))[:, 0]


class CausalNet(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv1d(inputs, width, 3), nn.Conv1d(width, width, 3, dilation=2),
                                     nn.Conv1d(width, width, 3, dilation=4)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = x.transpose(1, 2)
        for layer in self.layers:
            h = self.dropout(F.silu(layer(F.pad(h, (2 * layer.dilation[0], 0)))))
        return self.head(h[:, :, -1])[:, 0]


@dataclass
class NetPrediction:
    net: nn.Module
    location: float
    scale: float
    cls: bool

    def predict(self, x):
        chunks = []
        with torch.inference_mode():
            for block in np.array_split(x, max(1, (len(x) + 511) // 512)):
                prediction = self.net(torch.as_tensor(block, dtype=torch.float32))
                chunks.append((prediction.sigmoid() if self.cls else prediction).numpy())
        return np.concatenate(chunks) * self.scale + self.location


@dataclass
class MetricPrediction:
    transform: np.ndarray
    tree: object
    targets: np.ndarray
    neighbors: int
    temperature: float

    def predict(self, x):
        dist, idx = self.tree.query(x @ self.transform, k=self.neighbors)
        diff = dist * dist - dist[:, :1] ** 2
        weights = np.exp(-diff / self.temperature)
        return np.einsum("nk,nk->n", weights, self.targets[idx]) / weights.sum(1)


def fit_special(task, x, y, spec, cfg, seed):
    torch.manual_seed(seed)
    device = cfg["device"]
    cls = task == "occupancy"
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    location, scale = (0., 1.) if cls else (float(y.mean()), max(1e-6, float(y.std())))
    yt = torch.as_tensor((y-location)/scale, dtype=torch.float32, device=device)
    if spec["model"] == "nca":
        return fit_metric(xt, yt, x, y, spec, cfg, cls)
    module = CausalNet if spec["model"] == "tcn" else Embedded
    net = module(x.shape[-1], spec["width"], spec["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=spec["decay"], fused=device=="cuda")
    for _ in range(spec["epochs"]):
        for ix in torch.randperm(len(xt), device=device).split(cfg["batch"]):
            pred = net(xt[ix])
            target = yt[ix]
            loss = F.binary_cross_entropy_with_logits(pred, target) if cls else F.smooth_l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return NetPrediction(net.cpu().eval(), location, scale, cls)


def fit_metric(xt, yt, x, y, spec, cfg, cls):
    # Stochastic support is drawn strictly from the fold's train rows.
    device = xt.device
    dim = xt.shape[1]
    diagonal = nn.Parameter(torch.zeros(dim, device=device))
    cross = nn.Parameter(torch.zeros(dim, dim, device=device))
    opt = torch.optim.AdamW([diagonal, cross], lr=spec["lr"])
    batch = max(64, min(384, cfg["batch"]))
    temp = spec.get("temperature", .08)
    def transform():
        return torch.diag(diagonal.clamp(-3, 3).exp()) + cross * .35
    for _ in range(spec["epochs"]):
        for query in torch.randperm(len(xt), device=device).split(batch):
            support = torch.randperm(len(xt), device=device)[:min(1400, len(xt))]
            mapping = transform()
            distance = torch.cdist(xt[query] @ mapping, xt[support] @ mapping).square()
            logits = (-distance / temp).masked_fill(query[:, None] == support, -float("inf"))
            pred = logits.softmax(dim=1) @ yt[support]
            error = F.binary_cross_entropy(pred.clamp(1e-5, 1-1e-5), yt[query]) if cls else F.smooth_l1_loss(pred, yt[query])
            opt.zero_grad()
            (error + .0005 * cross.square().mean()).backward()
            opt.step()
    weights = transform().detach().cpu().numpy()
    return MetricPrediction(weights, cKDTree(x @ weights), y, min(spec["neighbors"], len(y)), temp)
