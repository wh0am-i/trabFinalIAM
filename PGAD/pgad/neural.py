import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SplineLayer(nn.Module):
    """Learnable first-order B-splines per edge plus a SiLU base function."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-3, 3, 9))
        self.coeff = nn.Parameter(torch.randn(outputs, inputs, 9) * 0.015)
        self.base = nn.Linear(inputs, outputs)

    def forward(self, x):
        basis = (1 - (x.unsqueeze(-1) - self.knots).abs() / 0.75).relu()
        return self.base(F.silu(x)) + torch.einsum("bik,oik->bo", basis, self.coeff)


class Backbone(nn.Module):
    def __init__(self, kind, d, width, dropout, task):
        super().__init__()
        self.kind = kind

        def block(inputs):
            return nn.Sequential(
                nn.Linear(inputs, width),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width, width),
            )

        if kind in {"gru", "lnn"}:
            if kind == "gru":
                self.recurrent = nn.GRU(d, width, batch_first=True)
            else:
                from ncps.torch import CfC

                self.recurrent = CfC(d, width, batch_first=True)
        elif kind == "rbf":
            self.centers = nn.Parameter(torch.randn(width, d))
            self.log_scale = nn.Parameter(torch.zeros(width))
        elif kind == "kan":
            self.spline = nn.Sequential(
                SplineLayer(d, width), SplineLayer(width, width)
            )
        elif kind == "moe":
            self.groups = (
                ([0, 1, 4], [2], [3])
                if task == "occupancy"
                else ([0, 2, 3], [1], [0, 1])
            )
            self.experts = nn.ModuleList([block(len(g)) for g in self.groups])
            self.gate = nn.Sequential(
                nn.Linear(d, width), nn.Tanh(), nn.Linear(width, len(self.groups))
            )
        elif kind == "tabm":
            from tabm import TabM

            self.tabm = TabM.make(
                n_num_features=d,
                d_out=1,
                d_block=width,
                n_blocks=2,
                k=8,
                dropout=dropout,
            )
        else:
            self.input = nn.Linear(d, width)
            self.block = block(width)
        self.head = nn.Linear(width, 1)
        self.aux = nn.Linear(width, 1)

    def forward(self, x):
        if self.kind in {"gru", "lnn"}:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            h = self.recurrent(x)[0][:, -1]
        elif self.kind == "rbf":
            dist = (x[:, None, :] - self.centers).square().mean(-1)
            h = (-dist * self.log_scale.clamp(-5, 5).exp()).exp()
        elif self.kind == "kan":
            h = self.spline(x)
        elif self.kind == "moe":
            values = torch.stack(
                [net(x[:, idx]) for net, idx in zip(self.experts, self.groups)], 1
            )
            h = (self.gate(x).softmax(1).unsqueeze(-1) * values).sum(1)
        elif self.kind == "tabm":
            heads = self.tabm(x).squeeze(-1)
            return heads, None
        else:
            h = F.silu(self.input(x))
            residual = self.block(h)
            h = F.silu(residual + h if self.kind == "residual" else residual)
        return self.head(h), self.aux(h)


class Neural:
    def __init__(self, task, kind, spec):
        self.task, self.kind, self.spec = task, kind, spec

    def fit(self, x, y, aux, cfg, seed, soft=None):
        torch.manual_seed(seed)
        device = cfg["device"]
        s = self.spec
        self.net = Backbone(
            self.kind, x.shape[-1], s["width"], s["dropout"], self.task
        ).to(device)
        self.trend = None
        if self.kind == "hybrid":
            # Physical features follow raw sensors; linear semiempirical component in MW.
            self.trend = Ridge(alpha=s["alpha"]).fit(x, y)
            y = y - self.trend.predict(x)
        cls = self.task == "occupancy"
        self.mu, self.scale = (
            (0.0, 1.0) if cls else (float(y.mean()), max(float(y.std()), 1e-6))
        )
        tensors = [
            x,
            (y - self.mu) / self.scale,
            (aux - aux.mean()) / max(aux.std(), 1e-8),
        ]
        if soft is not None:
            tensors.append((soft - self.mu) / self.scale)
        data = [torch.as_tensor(t, dtype=torch.float32) for t in tensors]
        # These tabular folds generally fit on the GPU. Bound the extra allocation
        # and retain streamed batches for larger sets or explicit loader workers.
        resident = (
            device == "cuda"
            and cfg["loader_workers"] == 0
            and sum(t.nbytes for t in data) <= 64 * 1024**2
        )
        if resident:
            device_data = [t.to(device) for t in data]
        else:
            loader = DataLoader(
                TensorDataset(*data),
                batch_size=cfg["batch"],
                shuffle=True,
                num_workers=cfg["loader_workers"],
                pin_memory=device == "cuda",
            )
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=s["lr"], weight_decay=s["decay"],
            fused=True if device == "cuda" else None,
        )

        def batches():
            if resident:
                permutation = torch.randperm(len(x), device=device)
                for indices in permutation.split(cfg["batch"]):
                    yield [tensor[indices] for tensor in device_data]
            else:
                for batch in loader:
                    yield [tensor.to(device, non_blocking=True) for tensor in batch]

        def loss(logit, target, soft_label=False):
            target = target[:, None].expand_as(logit)
            if cls:
                term = F.binary_cross_entropy_with_logits(
                    logit, target, reduction="none"
                )
                if s["loss"] == "focal" and not soft_label:
                    term = term * (1 - (-term).exp()).square()
                return term.mean()
            if s["loss"] == "huber":
                return F.smooth_l1_loss(logit, target)
            return F.mse_loss(logit, target)

        for _ in range(s["epochs"]):
            for xb, yb, ab, *teacher in batches():
                output, pred_aux = self.net(xb)
                objective = loss(output, yb)
                if teacher:
                    mask = torch.isfinite(teacher[0])
                    if mask.any():
                        objective = objective + s["soft_weight"] * loss(
                            output[mask], teacher[0][mask], True
                        )
                if s["physics_weight"] and pred_aux is not None:
                    objective = objective + s["physics_weight"] * F.mse_loss(
                        pred_aux[:, 0], ab
                    )
                optimizer.zero_grad()
                objective.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5)
                optimizer.step()
        self.net.cpu().eval()
        return self

    def predict(self, x):
        with torch.inference_mode():
            chunks = []
            for block in np.array_split(x, max(1, int(np.ceil(len(x) / 512)))):
                heads = self.net(torch.as_tensor(block, dtype=torch.float32))[0]
                if self.task == "occupancy":
                    heads = heads.sigmoid()
                chunks.append(heads.mean(1).numpy())
        pred = np.concatenate(chunks) * self.scale + self.mu
        return pred if self.trend is None else pred + self.trend.predict(x)
