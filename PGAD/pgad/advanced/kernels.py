"""Anisotropic two-scale kernel ridge with optional CUDA fitting."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


class KernelRidge:
    def __init__(self, spec, device):
        self.spec = spec
        self.device = device

    def covariance(self, distance, exp, sqrt):
        s = self.spec
        radius = sqrt(distance) / s["length"]
        if s["kernel"] == "matern32":
            local = (1 + radius) * exp(-radius)
        else:
            local = exp(-0.5 * radius**2)
        broad = exp(-distance / (2 * s["broad_length"] ** 2))
        return local + s["broad_weight"] * broad

    def fit(self, x, y):
        self.x = np.asarray(x * self.spec["metric"], dtype=np.float32)
        if self.device == "cuda":
            import torch

            with torch.no_grad():
                tx = torch.as_tensor(self.x, device="cuda")
                distance = torch.cdist(tx, tx).square_()
                matrix = self.covariance(distance, torch.exp, torch.sqrt)
                matrix.diagonal().fill_(1 + self.spec["broad_weight"] + self.spec["nugget"])
                rhs = torch.as_tensor(y, dtype=tx.dtype, device=tx.device).unsqueeze(1)
                self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))[:, 0].cpu().numpy()
        else:
            distance = cdist(self.x, self.x, "sqeuclidean").astype(np.float32)
            matrix = self.covariance(distance, np.exp, np.sqrt)
            matrix.flat[::len(x) + 1] += self.spec["nugget"]
            self.coef = cho_solve(cho_factor(matrix, check_finite=False), y, check_finite=False)
        self.device = "cpu"
        return self

    def predict(self, x):
        x = x * self.spec["metric"]
        return np.concatenate([self.covariance(cdist(block, self.x, "sqeuclidean"),
                                               np.exp, np.sqrt) @ self.coef
                               for block in np.array_split(x, max(1, (len(x) + 127) // 128))])
