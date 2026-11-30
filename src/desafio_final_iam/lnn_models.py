"""Redes Neurais em PyTorch (CUDA) compatíveis com Scikit-Learn:
- TorchMLPClassifier / TorchMLPRegressor (MLP moderna com BatchNorm, Dropout, SiLU/GELU/ReLU e CosineAnnealingLR)
- LNNClassifier / LNNRegressor (Liquid Neural Network via `ncps.torch.CfC` com `AutoNCP` ou `FullyConnected` + projeção)

Usa batching direto em GPU (tensor slicing) para máxima velocidade na GTX 1650 durante o Optuna.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from ncps.torch import CfC
from ncps.wirings import AutoNCP
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    return nn.ReLU()


class _MLPNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        activation: str = "silu",
        dropout: float = 0.1,
        use_batchnorm: bool = True,
        output_dim: int = 1,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(_get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_d = h
        layers.append(nn.Linear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CfCNet(nn.Module):
    """Liquid Neural Network (CfC) com escolha de wiring (AutoNCP ou FullyConnected + readout)."""

    def __init__(
        self,
        input_dim: int,
        units: int,
        wiring_type: str = "autoncp",
        backbone_layers: int = 1,
        backbone_dropout: float = 0.0,
        output_dim: int = 1,
    ):
        super().__init__()
        self.wiring_type = wiring_type
        if wiring_type == "autoncp":
            # Usa AutoNCP com múltiplos neurônios motores + cabeça linear para maior expressividade
            motor_dim = min(8, max(2, units // 4))
            safe_units = max(int(units), motor_dim + 6)
            wiring = AutoNCP(safe_units, motor_dim)
            self.cfc = CfC(input_dim, wiring, batch_first=True)
            self.head = nn.Linear(motor_dim, output_dim)
        else:
            self.cfc = CfC(
                input_dim,
                int(units),
                batch_first=True,
                backbone_layers=int(backbone_layers),
                backbone_dropout=float(backbone_dropout),
            )
            self.head = nn.Linear(int(units), output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        out, _ = self.cfc(x)
        return self.head(out[:, -1, :])


def _train_gpu_loop(
    model: nn.Module,
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    criterion: nn.Module,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> list[float]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    X_t = torch.from_numpy(X_arr).to(device)
    y_t = torch.from_numpy(y_arr).unsqueeze(1).to(device)
    n = X_t.shape[0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    loss_curve: list[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 2:
                continue
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        loss_curve.append(epoch_loss / max(n_batches, 1))
    return loss_curve


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """MLP em PyTorch (CUDA) com BatchNorm, Dropout e CosineAnnealingLR."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        activation: str = "silu",
        dropout: float = 0.1,
        use_batchnorm: bool = True,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        batch_size: int = 256,
        use_pos_weight: bool = False,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.use_pos_weight = use_pos_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPClassifier":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X_arr.shape[1]
        self.device_ = _get_device()

        self.model_ = _MLPNet(
            self.n_features_in_,
            tuple(self.hidden_dims),
            activation=self.activation,
            dropout=self.dropout,
            use_batchnorm=self.use_batchnorm,
            output_dim=1,
        ).to(self.device_)

        if self.use_pos_weight:
            pos = float(np.sum(y_arr == 1))
            neg = float(np.sum(y_arr == 0))
            pw = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=self.device_)
            criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            criterion = nn.BCEWithLogitsLoss()

        self.loss_curve_ = _train_gpu_loop(
            self.model_,
            X_arr,
            y_arr,
            criterion,
            self.lr,
            self.weight_decay,
            self.epochs,
            self.batch_size,
            self.device_,
            self.random_state,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device_)
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(X_t).squeeze(-1)).cpu().numpy()
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """MLP Regressora em PyTorch (CUDA) com padronização interna do alvo."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        activation: str = "silu",
        dropout: float = 0.05,
        use_batchnorm: bool = True,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        epochs: int = 60,
        batch_size: int = 256,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPRegressor":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.n_features_in_ = X_arr.shape[1]
        self.y_mean_ = float(np.mean(y_arr))
        self.y_std_ = float(np.std(y_arr)) + 1e-8
        y_scaled = ((y_arr - self.y_mean_) / self.y_std_).astype(np.float32)
        self.device_ = _get_device()

        self.model_ = _MLPNet(
            self.n_features_in_,
            tuple(self.hidden_dims),
            activation=self.activation,
            dropout=self.dropout,
            use_batchnorm=self.use_batchnorm,
            output_dim=1,
        ).to(self.device_)

        self.loss_curve_ = _train_gpu_loop(
            self.model_,
            X_arr,
            y_scaled,
            nn.MSELoss(),
            self.lr,
            self.weight_decay,
            self.epochs,
            self.batch_size,
            self.device_,
            self.random_state,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device_)
        with torch.no_grad():
            preds_scaled = self.model_(X_t).squeeze(-1).cpu().numpy()
        return preds_scaled * self.y_std_ + self.y_mean_


class LNNClassifier(BaseEstimator, ClassifierMixin):
    """Classificador binário baseado em Liquid Neural Network (CfC + AutoNCP/FullyConnected)."""

    def __init__(
        self,
        units: int = 32,
        wiring_type: str = "autoncp",
        backbone_layers: int = 1,
        backbone_dropout: float = 0.0,
        lr: float = 4e-3,
        epochs: int = 40,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        use_pos_weight: bool = False,
        random_state: int = 42,
    ):
        self.units = units
        self.wiring_type = wiring_type
        self.backbone_layers = backbone_layers
        self.backbone_dropout = backbone_dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.use_pos_weight = use_pos_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LNNClassifier":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X_arr.shape[1]
        self.device_ = _get_device()

        self.model_ = _CfCNet(
            self.n_features_in_,
            self.units,
            wiring_type=self.wiring_type,
            backbone_layers=self.backbone_layers,
            backbone_dropout=self.backbone_dropout,
            output_dim=1,
        ).to(self.device_)

        if self.use_pos_weight:
            pos = float(np.sum(y_arr == 1))
            neg = float(np.sum(y_arr == 0))
            pw = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=self.device_)
            criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            criterion = nn.BCEWithLogitsLoss()

        self.loss_curve_ = _train_gpu_loop(
            self.model_,
            X_arr,
            y_arr,
            criterion,
            self.lr,
            self.weight_decay,
            self.epochs,
            self.batch_size,
            self.device_,
            self.random_state,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device_)
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(X_t).squeeze(-1)).cpu().numpy()
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class LNNRegressor(BaseEstimator, RegressorMixin):
    """Regressor baseado em Liquid Neural Network (CfC + AutoNCP/FullyConnected)."""

    def __init__(
        self,
        units: int = 48,
        wiring_type: str = "fully_connected",
        backbone_layers: int = 2,
        backbone_dropout: float = 0.0,
        lr: float = 4e-3,
        epochs: int = 60,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ):
        self.units = units
        self.wiring_type = wiring_type
        self.backbone_layers = backbone_layers
        self.backbone_dropout = backbone_dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LNNRegressor":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.n_features_in_ = X_arr.shape[1]
        self.y_mean_ = float(np.mean(y_arr))
        self.y_std_ = float(np.std(y_arr)) + 1e-8
        y_scaled = ((y_arr - self.y_mean_) / self.y_std_).astype(np.float32)
        self.device_ = _get_device()

        self.model_ = _CfCNet(
            self.n_features_in_,
            self.units,
            wiring_type=self.wiring_type,
            backbone_layers=self.backbone_layers,
            backbone_dropout=self.backbone_dropout,
            output_dim=1,
        ).to(self.device_)

        self.loss_curve_ = _train_gpu_loop(
            self.model_,
            X_arr,
            y_scaled,
            nn.MSELoss(),
            self.lr,
            self.weight_decay,
            self.epochs,
            self.batch_size,
            self.device_,
            self.random_state,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device_)
        with torch.no_grad():
            preds_scaled = self.model_(X_t).squeeze(-1).cpu().numpy()
        return preds_scaled * self.y_std_ + self.y_mean_
