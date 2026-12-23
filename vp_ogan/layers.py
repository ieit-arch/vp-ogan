"""Core optical non-unitary layers and Adam optimizer.

Implements:
- `AdamOptimizer`: exact PyTorch Adam optimizer
- `RealImagVPScalingLayer`: exact Paper Eq. (3) zero-mean centered log-scale unimodular modulation
- `RealImagBiasLayer`: Softsign-bounded complex bias
- `RealImagTanhLayer`: componentwise split-complex tanh
"""

from __future__ import annotations

import numpy as np


class AdamOptimizer:
    """Standard Adam optimizer matching PyTorch `torch.optim.Adam`."""

    def __init__(
        self,
        params: list[tuple[np.ndarray, np.ndarray]],
        lr: float = 1e-4,
        beta1: float = 0.5,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params = params
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]

    def step(self) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (p, g) in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self) -> None:
        for _, g in self.params:
            g.fill(0.0)


class RealImagVPScalingLayer:
    """Constrained log-scale volume-preserving (VP) scaling matching Paper Eq. (3).

    When `mode="zero_mean"` (default), maintains `log_scale` of length `2 * dim`:
      s_tilde = s_max * tanh(s / s_max)
      s_hat   = s_tilde - mean(s_tilde)
      gains   = exp(s_hat)
    guaranteeing sum(s_hat) == 0, prod(gains) == 1, and |s_hat_k| <= 2 * s_max
    for every channel k (Proposition 2).
    """

    def __init__(
        self,
        dim: int,
        rng: np.random.Generator | None = None,
        trainable: bool = True,
        max_log_scale: float = 2.5,
        mode: str = "zero_mean",
    ) -> None:
        self.dim = int(dim)
        self.trainable = bool(trainable)
        self.max_log_scale = float(max_log_scale)
        self.mode = str(mode)
        if self.mode not in ("zero_mean", "last_derived"):
            raise ValueError(f"Unsupported mode '{self.mode}'")
        r = rng if rng is not None else np.random.default_rng()
        n_params = 2 * self.dim if self.mode == "zero_mean" else 2 * self.dim - 1
        self.log_scale = r.normal(0.0, 0.1, size=(n_params,)).astype(np.float64)
        self.g_log_scale = np.zeros_like(self.log_scale)

        self._last_field: np.ndarray | None = None
        self._last_gains: np.ndarray | None = None
        self._last_sech2: np.ndarray | None = None

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.log_scale, self.g_log_scale)] if self.trainable else []

    @property
    def full_log_scale(self) -> np.ndarray:
        bounded = self.max_log_scale * np.tanh(self.log_scale / self.max_log_scale)
        if self.mode == "zero_mean":
            return bounded - np.mean(bounded)
        last = -np.sum(bounded, keepdims=True)
        return np.concatenate([bounded, last], axis=0)

    @property
    def gains(self) -> np.ndarray:
        return np.exp(self.full_log_scale)

    def forward(self, field: np.ndarray) -> np.ndarray:
        self._last_field = field.copy()
        s_raw = self.log_scale / self.max_log_scale
        th = np.tanh(s_raw)
        self._last_sech2 = 1.0 - th * th
        bounded = self.max_log_scale * th
        if self.mode == "zero_mean":
            full_log = bounded - np.mean(bounded)
        else:
            last = -np.sum(bounded, keepdims=True)
            full_log = np.concatenate([bounded, last], axis=0)
        gains = np.exp(full_log)
        self._last_gains = gains

        g_re = gains[: self.dim]
        g_im = gains[self.dim :]
        return (field.real * g_re) + 1j * (field.imag * g_im)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._last_field is not None and self._last_gains is not None and self._last_sech2 is not None
        gains = self._last_gains
        g_re = gains[: self.dim]
        g_im = gains[self.dim :]

        if self.trainable:
            dl_dfull_re = np.sum(grad_out.real * self._last_field.real * g_re, axis=0)
            dl_dfull_im = np.sum(grad_out.imag * self._last_field.imag * g_im, axis=0)
            dl_dfull = np.concatenate([dl_dfull_re, dl_dfull_im], axis=0)
            if self.mode == "zero_mean":
                dl_dbounded = dl_dfull - np.mean(dl_dfull)
            else:
                dl_dbounded = dl_dfull[:-1] - dl_dfull[-1]
            self.g_log_scale += dl_dbounded * self._last_sech2

        return (grad_out.real * g_re) + 1j * (grad_out.imag * g_im)


class RealImagBiasLayer:
    """Softsign-bounded complex bias layer: bias_max * b / (1 + |b|)."""

    def __init__(self, dim: int, trainable: bool = True, bias_max: float = 1.0) -> None:
        self.dim = int(dim)
        self.trainable = bool(trainable)
        self.bias_max = float(bias_max)
        self.real_bias = np.zeros(dim, dtype=np.float64)
        self.imag_bias = np.zeros(dim, dtype=np.float64)
        self.g_real_bias = np.zeros(dim, dtype=np.float64)
        self.g_imag_bias = np.zeros(dim, dtype=np.float64)

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        if not self.trainable:
            return []
        return [
            (self.real_bias, self.g_real_bias),
            (self.imag_bias, self.g_imag_bias),
        ]

    def forward(self, field: np.ndarray) -> np.ndarray:
        rb = self.bias_max * (self.real_bias / (1.0 + np.abs(self.real_bias)))
        ib = self.bias_max * (self.imag_bias / (1.0 + np.abs(self.imag_bias)))
        return (field.real + rb) + 1j * (field.imag + ib)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self.trainable:
            drb = self.bias_max / ((1.0 + np.abs(self.real_bias)) ** 2)
            dib = self.bias_max / ((1.0 + np.abs(self.imag_bias)) ** 2)
            self.g_real_bias += np.sum(grad_out.real, axis=0) * drb
            self.g_imag_bias += np.sum(grad_out.imag, axis=0) * dib
        return grad_out


class RealImagTanhLayer:
    """Componentwise split-complex tanh nonlinearity."""

    def __init__(self) -> None:
        self._last_re: np.ndarray | None = None
        self._last_im: np.ndarray | None = None

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []

    def forward(self, field: np.ndarray) -> np.ndarray:
        tr = np.tanh(field.real)
        ti = np.tanh(field.imag)
        self._last_re = tr
        self._last_im = ti
        return tr + 1j * ti

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._last_re is not None and self._last_im is not None
        sech2_re = 1.0 - self._last_re * self._last_re
        sech2_im = 1.0 - self._last_im * self._last_im
        return (grad_out.real * sech2_re) + 1j * (grad_out.imag * sech2_im)
