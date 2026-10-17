"""Modelo temporal de arremesso: 1D-CNN sobre a janela de pose (T, C).

Complementa o GBM, que vê a janela resumida em 36 estatísticas: aqui a rede
vê a forma do movimento frame a frame (set point -> extensão -> salto).
Entrada: temporal_features.window_tensor. Treino: scripts/shooting_temporal.py.
"""

from __future__ import annotations

import io
import numpy as np

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..core.coco_skeleton import (
    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
)
from .temporal_features import CHANNELS

_LR_PAIRS = [(L_SHOULDER, R_SHOULDER), (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST),
             (L_HIP, R_HIP), (L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE)]


def mirror_permutation(extra_channels: Sequence[str] = ()) -> tuple:
    """(permutação de canais, sinais) que espelham a pose: esquerda <-> direita, x -> -x."""
    names = list(CHANNELS) + list(extra_channels)
    index = {name: i for i, name in enumerate(names)}
    perm = list(range(len(names)))
    swap = {}
    for a, b in _LR_PAIRS:
        for suffix in ("x", "y", "conf"):
            swap[f"kp{a}_{suffix}"], swap[f"kp{b}_{suffix}"] = f"kp{b}_{suffix}", f"kp{a}_{suffix}"
    for stem in ("wrist_rel", "elbow", "knee"):
        swap[f"{stem}_l"], swap[f"{stem}_r"] = f"{stem}_r", f"{stem}_l"
    for name, other in swap.items():
        perm[index[name]] = index[other]
    sign = np.array([-1.0 if (n.endswith("_x") or n in ("body_dx", "ball_dx")) else 1.0 for n in names],
                    dtype=np.float32)
    return np.array(perm), sign


@dataclass
class TemporalConfig:
    hidden: int = 64
    dropout: float = 0.3
    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-3
    mirror: bool = True
    pos_weight: Optional[float] = None    # None = negativos/positivos (balanceado)
    extra_channels: List[str] = field(default_factory=list)   # canais depois de CHANNELS (ex.: BALL_CHANNELS)


def _build_net(n_channels: int, cfg: TemporalConfig):
    import torch
    import torch.nn as nn

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            h = cfg.hidden

            def block(cin, cout, k, d):
                return nn.Sequential(nn.Conv1d(cin, cout, k, padding=d * (k - 1) // 2, dilation=d),
                                     nn.BatchNorm1d(cout), nn.ReLU())

            self.convs = nn.Sequential(block(n_channels, h, 5, 1), block(h, h, 5, 2), block(h, h, 3, 4))
            self.head = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(h, 1))

        def forward(self, x):                      # x: (B, T, C)
            z = self.convs(x.transpose(1, 2))      # (B, h, T)
            pooled = [z.max(dim=2).values, z.mean(dim=2), z[:, :, -1]]   # o fim da janela é o "agora"
            return self.head(torch.cat(pooled, dim=1)).squeeze(1)

    return TemporalCNN()


@dataclass
class TemporalShootingModel:
    """Rede + normalização dos canais. Picklável (estado em bytes), como o GBM no bundle."""
    config: TemporalConfig = field(default_factory=TemporalConfig)
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    state: Optional[bytes] = None
    history: List[float] = field(default_factory=list)
    _net: Any = field(default=None, repr=False, compare=False)

    def __getstate__(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_net"} | {"_net": None}

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0, device: Optional[str] = None) -> "TemporalShootingModel":
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = self.config
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(axis=0).astype(np.float32)
        self.std = (flat.std(axis=0) + 1e-3).astype(np.float32)

        net = _build_net(X.shape[-1], cfg).to(device)
        pos = max(int(y.sum()), 1)
        pos_weight = cfg.pos_weight if cfg.pos_weight is not None else (len(y) - pos) / pos
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * (
            (len(y) + cfg.batch_size - 1) // cfg.batch_size))
        Xn = torch.tensor((X - self.mean) / self.std, dtype=torch.float32, device=device)
        yt = torch.tensor(y, dtype=torch.float32, device=device)
        if X.shape[-1] != len(CHANNELS) + len(cfg.extra_channels):
            raise ValueError(f"X tem {X.shape[-1]} canais; esperado {len(CHANNELS)} + extra_channels")
        perm_idx, sign = mirror_permutation(cfg.extra_channels)
        perm_t = torch.tensor(perm_idx, device=device)
        # o espelho atua sobre os valores crus: x -> -x vira, já normalizado, (-x - m)/s
        mirror_scale = torch.tensor(sign[perm_idx], device=device)
        mean_t, std_t = torch.tensor(self.mean, device=device), torch.tensor(self.std, device=device)

        net.train()
        self.history = []
        for _ in range(cfg.epochs):
            order = torch.tensor(rng.permutation(len(y)), device=device)
            total = 0.0
            for start in range(0, len(y), cfg.batch_size):
                idx = order[start:start + cfg.batch_size]
                xb = Xn[idx]
                if cfg.mirror:
                    flip = torch.rand(len(idx), device=device) < 0.5
                    raw = xb[flip] * std_t + mean_t
                    xb = xb.clone()
                    xb[flip] = (raw[..., perm_t] * mirror_scale - mean_t) / std_t
                loss = loss_fn(net(xb), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.detach()) * len(idx)
            self.history.append(total / len(y))

        buffer = io.BytesIO()
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, buffer)
        self.state = buffer.getvalue()
        self._net = net.eval()
        return self

    def _network(self, device: str):
        import torch

        if self._net is None:
            net = _build_net(len(self.mean), self.config)
            net.load_state_dict(torch.load(io.BytesIO(self.state), map_location="cpu"))
            self._net = net.eval()
        return self._net.to(device)

    def predict_proba(self, X: np.ndarray, batch_size: int = 4096, device: Optional[str] = None) -> np.ndarray:
        """(N, T, C) -> (N, 2), como o sklearn."""
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = self._network(device)
        out = np.empty(len(X), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(X), batch_size):
                xb = torch.tensor((X[start:start + batch_size] - self.mean) / self.std, dtype=torch.float32,
                                  device=device)
                out[start:start + batch_size] = torch.sigmoid(net(xb)).cpu().numpy()
        return np.stack([1.0 - out, out], axis=1)


@dataclass
class BlendedShootingModel:
    """Média das probabilidades do GBM (features agregadas) e da CNN (janela inteira).

    Vai no ShootingModelBundle no lugar do GBM; o LearnedShootingClassifier
    vê `uses_sequence` e passa também o tensor da janela (window_tensor).
    """
    gbm: Any
    cnn: TemporalShootingModel
    blend: float = 0.5                 # peso do GBM
    channels: List[str] = field(default_factory=lambda: list(CHANNELS))

    uses_sequence = True

    def predict_proba_window(self, X: np.ndarray, seq: np.ndarray) -> np.ndarray:
        """X (N, n_features) e seq (N, T, C) das mesmas janelas -> (N, 2)."""
        p = (1.0 - self.blend) * self.cnn.predict_proba(seq)[:, 1] + self.blend * self.gbm.predict_proba(X)[:, 1]
        return np.stack([1.0 - p, p], axis=1)
