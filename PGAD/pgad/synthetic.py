"""Fold-local synthesis in sensor space. Only synthetic rows occupy the cache."""

import hashlib
import importlib.metadata as md
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors

from .data import COLS, TARGET, digest
from .io import atomic, key, save_json

METHODS = {
    "noise",
    "local",
    "smote",
    "mixup",
    "copula",
    "ctgan",
    "tvae",
    "diffusion",
    "physics",
    "hard",
}
RATIOS = [0, 0.1, 0.25, 0.5, 1, 2, 5, 10]


def diffuse(values, n, rng, cfg):
    import torch
    from torch import nn

    device = cfg["device"]
    steps = cfg["diffusion_steps"]
    center, scale = values.mean(0), values.std(0).clip(1e-6)
    data = torch.as_tensor(
        (values - center) / scale, device=device, dtype=torch.float32
    )
    # Cosine cumulative noise schedule. The last sample is nearly pure noise.
    grid = torch.linspace(0, 1, steps + 1, device=device)
    curve = torch.cos((grid + 0.008) / 1.008 * np.pi / 2).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(0.0001, 0.999)
    alpha = 1 - beta
    abar = alpha.cumprod(0)
    net = nn.Sequential(
        nn.Linear(values.shape[1] + 1, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, values.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(cfg["gen_epochs"]):
        for rows in torch.randperm(len(data), device=device).split(cfg["batch"]):
            clean = data[rows]
            t = torch.randint(steps, (len(rows),), device=device)
            eps = torch.randn_like(clean)
            noisy = abar[t, None].sqrt() * clean + (1 - abar[t, None]).sqrt() * eps
            pred = net(torch.cat([noisy, t[:, None] / steps], 1))
            opt.zero_grad()
            (pred - eps).square().mean().backward()
            opt.step()
    parts = []
    with torch.no_grad():
        for start in range(0, n, cfg["batch"]):
            x = torch.randn(
                min(cfg["batch"], n - start), values.shape[1], device=device
            )
            for t in reversed(range(steps)):
                eps = net(torch.cat((x, torch.full_like(x[:, :1], t / steps)), 1))
                clean = ((x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()).clamp(-5, 5)
                prev = abar[t - 1] if t else x.new_tensor(1.0)
                x = (
                    prev.sqrt() * beta[t] * clean + alpha[t].sqrt() * (1 - prev) * x
                ) / (1 - abar[t])
                if t:
                    x += (
                        beta[t] * (1 - prev) / (1 - abar[t])
                    ).sqrt() * torch.randn_like(x)
            parts.append(x.cpu().numpy())
    return np.concatenate(parts) * scale + center


def generative(method, values, n, rng, cfg):
    if method == "copula":
        z = norm.ppf((rankdata(values, axis=0) - 0.5) / len(values))
        cov = np.atleast_2d(np.cov(z.T)) if len(z) > 1 else np.eye(z.shape[1])
        draw = rng.multivariate_normal(np.zeros(z.shape[1]), cov, n)
        return np.column_stack(
            [np.quantile(values[:, i], norm.cdf(draw[:, i])) for i in range(z.shape[1])]
        )
    import torch

    torch.manual_seed(int(rng.integers(2**31)))
    if method == "diffusion":
        return diffuse(values, n, rng, cfg)
    from ctgan import CTGAN, TVAE

    cls = CTGAN if method == "ctgan" else TVAE
    size = max(10, cfg["batch"] // 10 * 10)
    args = dict(epochs=cfg["gen_epochs"], batch_size=size, embedding_dim=32)
    api = inspect.signature(cls).parameters
    if "enable_gpu" in api:
        args["enable_gpu"] = cfg["device"] == "cuda"
    else:
        args["cuda"] = cfg["device"] == "cuda"
    if method == "ctgan":
        args.update(generator_dim=(64, 64), discriminator_dim=(64, 64))
    else:
        args.update(compress_dims=(64, 64), decompress_dims=(64, 64))
    model = cls(**args)
    model.set_random_state(int(rng.integers(2**31)))
    model.fit(values.copy())
    return model.sample(n)


def generate(task, method, raw, y, n, rng, cfg):
    cls = task == "occupancy"
    if method not in METHODS or (method == "smote" and not cls):
        raise ValueError(f"Unsupported {task}/{method}")
    if method in {"copula", "diffusion", "ctgan", "tvae"}:
        labels = rng.choice(y, n) if cls else np.zeros(n)
        chunks = []
        for label in np.unique(labels):
            values = raw[y == label] if cls else np.column_stack((raw, y))
            count = int((labels == label).sum())
            draw = generative(method, values, count, rng, cfg).clip(
                values.min(0), values.max(0)
            )
            chunks.append(
                np.column_stack((draw, np.full(count, label))) if cls else draw
            )
        return np.concatenate(chunks)
    weights = None
    if method == "hard":
        proxy = ExtraTreesRegressor(
            n_estimators=48,
            bootstrap=True,
            oob_score=True,
            min_samples_leaf=3,
            n_jobs=cfg["workers"],
            random_state=int(rng.integers(2**31)),
        ).fit(raw, y)
        err = abs(y - proxy.oob_prediction_) + 1e-6
        weights = err / err.sum()
    ids = rng.choice(len(y), n, p=weights)
    if method == "smote":
        labels, counts = np.unique(y, return_counts=True)
        ids = rng.choice(np.flatnonzero(y == labels[counts.argmin()]), n)
    if method == "noise":
        cov = np.atleast_2d(np.cov(raw.T))
        sensors = (
            raw[ids]
            + rng.multivariate_normal(np.zeros(raw.shape[1]), cov, n) * cfg["noise"]
        )
        return np.column_stack((sensors.clip(raw.min(0), raw.max(0)), y[ids]))
    neighbors = np.empty_like(ids)
    if cls:
        groups = y
    elif method == "mixup":
        groups = np.digitize(raw[:, 0], np.quantile(raw[:, 0], [0.25, 0.5, 0.75]))
    else:
        groups = np.zeros(len(y), dtype=int)
    for label in np.unique(groups[ids]):
        mask = groups[ids] == label
        pool = np.flatnonzero(groups == label)
        if method == "mixup":
            neighbors[mask] = rng.choice(pool, mask.sum())
        else:
            scale = raw[pool].std(0).clip(1e-8)
            nn = NearestNeighbors(n_neighbors=min(6, len(pool))).fit(raw[pool] / scale)
            near = nn.kneighbors(raw[ids[mask]] / scale, return_distance=False)
            cols = rng.integers(int(len(pool) > 1), near.shape[1], len(near))
            neighbors[mask] = pool[near[np.arange(len(near)), cols]]
    a = rng.uniform(size=(n, 1)) if method == "smote" else rng.beta(0.6, 0.6, (n, 1))
    joint = np.column_stack((raw, y))
    result = a * joint[ids] + (1 - a) * joint[neighbors]
    if cls:
        result[:, -1] = y[ids]
    if method == "physics":
        # Interpolate within neighborhoods in a physical coordinate as well.
        if cls:

            def vapor(x):
                return (
                    x[:, 1]
                    / 100
                    * 610.94
                    * np.exp(17.625 * x[:, 0] / (243.04 + x[:, 0]))
                )

            p = vapor(raw) * (1 + 0.621945 / raw[:, 4])
            ambient = a[:, 0] * p[ids] + (1 - a[:, 0]) * p[neighbors]
            e = vapor(result)
            result[:, 4] = 0.621945 * e / (ambient - e)
        else:
            # Local density-power slope estimated solely in training. Keep PE in local support.
            from .features import physical

            rho = physical(task, raw)[:, 0]
            r = physical(task, result[:, :-1])[:, 0]
            diff = rho[neighbors] - rho[ids]
            w = np.divide(
                r - rho[ids], diff, out=(1 - a[:, 0]).copy(), where=abs(diff) > 1e-6
            )
            result[:, -1] = y[ids] + w.clip(0, 1) * (y[neighbors] - y[ids])
    return result


def augment(task, frame, spec, cfg, seed, cache):
    ratio = float(spec["ratio"])
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Synthetic ratio must be finite and nonnegative")
    n = round(len(frame) * ratio)
    if not n:
        return frame
    methods = spec["method"].split("+")
    if spec["view"] in {"sequence", "temporal"}:
        raise ValueError("Row synthesis requires an instantaneous view")
    raw = frame[COLS[task]].to_numpy()
    y = frame[TARGET[task]].to_numpy()
    versions = {p: md.version(p) for p in ["numpy", "scipy", "scikit-learn", "torch"]}
    if set(methods) & {"ctgan", "tvae"}:
        versions["ctgan"] = md.version("ctgan")
    meta = dict(
        task=task,
        training_hash=digest(frame),
        source=cfg["source"],
        train_rows=len(frame),
        methods=methods,
        ratio=ratio,
        seed=seed,
        versions=versions,
        code=hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("features.py").read_bytes()
        ).hexdigest(),
        generator={
            k: cfg[k]
            for k in (
                "device",
                "gen_epochs",
                "batch",
                "noise",
                "diffusion_steps",
                "workers",
            )
        },
    )
    name = key(meta)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (name + ".npz")
    with FileLock(str(path) + ".lock"):
        if not path.exists() or not path.with_suffix(".json").exists():
            rng = np.random.default_rng(seed)
            pieces = []
            for i, method in enumerate(methods):
                size = n // len(methods) + int(i < n % len(methods))
                if size:
                    pieces.append(generate(task, method, raw, y, size, rng, cfg))
            values = np.concatenate(pieces)
            if values.shape != (n, raw.shape[1] + 1) or not np.isfinite(values).all():
                raise ValueError("Invalid generated dataset")
            with atomic(path) as out:
                np.savez_compressed(
                    out, values=values, training_rows=frame.index.to_numpy()
                )
            save_json(path.with_suffix(".json"), dict(meta, id=name, synthetic_rows=n))
        with np.load(path) as file:
            extra = pd.DataFrame(file["values"], columns=COLS[task] + [TARGET[task]])
    return pd.concat([frame, extra], ignore_index=True)
