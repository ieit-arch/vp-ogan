"""O(log2 N)-depth differentiable Butterfly MZI unitary mesh (|det U| === 1)."""

from __future__ import annotations

import math
import numpy as np


class ButterflyUnitaryLayer:
    """Exact differentiable O(log2 N)-depth Butterfly MZI unitary mesh (|det U| === 1).

    Supports beamsplitter split-angle deviations (`bs_error`) while preserving exact
    lossless 2x2 unitarity and analytical Wirtinger backpropagation.
    """

    def __init__(
        self,
        dim: int,
        rng: np.random.Generator | None = None,
        bs_error: float = 0.0,
    ) -> None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"dim must be a positive power of 2, got {dim}")
        self.dim = int(dim)
        self.units = self.dim
        self.num_stages = int(round(math.log2(dim)))
        self.num_layers = self.num_stages
        self.n_pairs = dim // 2
        self.rng = rng if rng is not None else np.random.default_rng()
        self.bs_error = float(bs_error)

        self.stage_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for s in range(self.num_stages):
            stride = 1 << s
            block = stride << 1
            a_list, b_list = [], []
            for base in range(0, dim, block):
                for offset in range(stride):
                    a_list.append(base + offset)
                    b_list.append(base + offset + stride)
            self.stage_pairs.append((np.array(a_list, dtype=np.int64), np.array(b_list, dtype=np.int64)))

        self.theta = self.rng.uniform(0.0, 2.0 * math.pi, size=(self.num_stages, self.n_pairs))
        self.phi = self.rng.uniform(0.0, 2.0 * math.pi, size=(self.num_stages, self.n_pairs))
        self.gamma = self.rng.uniform(0.0, 2.0 * math.pi, size=(dim,))

        self.g_theta = np.zeros_like(self.theta)
        self.g_phi = np.zeros_like(self.phi)
        self.g_gamma = np.zeros_like(self.gamma)

        self.bs_offset = np.zeros((self.num_stages, self.n_pairs), dtype=np.float64)
        self.set_bs_error(self.bs_error, self.rng)

        self._cache: list[tuple[np.ndarray, np.ndarray]] = []
        self._before_gamma: np.ndarray | None = None

    def set_bs_error(self, bs_error: float, rng: np.random.Generator | None = None) -> None:
        self.bs_error = float(bs_error)
        r = rng if rng is not None else self.rng
        if self.bs_error > 0.0:
            self.bs_offset = r.standard_normal((self.num_stages, self.n_pairs)) * self.bs_error
        else:
            self.bs_offset = np.zeros((self.num_stages, self.n_pairs), dtype=np.float64)

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (self.theta, self.g_theta),
            (self.phi, self.g_phi),
            (self.gamma, self.g_gamma),
        ]

    def _stage_matrix_entries(
        self, s: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        alpha = (math.pi / 4.0) + self.bs_offset[s]
        c_bs = np.cos(alpha)[None, :]
        s_bs = np.sin(alpha)[None, :]
        e_th = np.exp(1j * self.theta[s])[None, :]
        e_ph = np.exp(1j * self.phi[s])[None, :]

        # Lossless 2x2 MZI primitive (matches RMTorch when c_bs=s_bs=1/sqrt(2) up to global phase convention,
        # strictly unitary for arbitrary beamsplitter deviation alpha):
        # T_11 = e^{i phi} (c^2 e^{i theta} - s^2)
        # T_12 = i c s e^{i phi} (e^{i theta} + 1)
        # T_21 = i c s (e^{i theta} + 1)
        # T_22 = c^2 - s^2 e^{i theta}
        t11 = e_ph * (c_bs * c_bs * e_th - s_bs * s_bs)
        t12 = 1j * c_bs * s_bs * e_ph * (e_th + 1.0)
        t21 = 1j * c_bs * s_bs * (e_th + 1.0)
        t22 = c_bs * c_bs - s_bs * s_bs * e_th
        return t11, t12, t21, t22, c_bs, s_bs, e_th, e_ph, alpha, np.empty(0)

    def forward(self, field: np.ndarray) -> np.ndarray:
        x = field.astype(np.complex128, copy=True)
        self._cache = []
        for s in range(self.num_stages):
            ia, ib = self.stage_pairs[s]
            xa = x[:, ia].copy()
            xb = x[:, ib].copy()
            self._cache.append((xa, xb))

            t11, t12, t21, t22, *_ = self._stage_matrix_entries(s)
            ya = xa * t11 + xb * t21
            yb = xa * t12 + xb * t22
            x[:, ia] = ya
            x[:, ib] = yb

        self._before_gamma = x.copy()
        return x * np.exp(1j * self.gamma)[None, :]

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._before_gamma is not None
        eg = np.exp(1j * self.gamma)[None, :]
        y = self._before_gamma * eg
        self.g_gamma += np.sum(np.real(np.conj(grad_out) * (1j * y)), axis=0)
        g = grad_out * np.conj(eg)

        for s in reversed(range(self.num_stages)):
            ia, ib = self.stage_pairs[s]
            xa, xb = self._cache[s]
            ga = g[:, ia].copy()
            gb = g[:, ib].copy()

            t11, t12, t21, t22, c_bs, s_bs, e_th, e_ph, _, _ = self._stage_matrix_entries(s)

            dt11_dth = 1j * c_bs * c_bs * e_ph * e_th
            dt12_dth = -c_bs * s_bs * e_ph * e_th
            dt21_dth = -c_bs * s_bs * e_th
            dt22_dth = -1j * s_bs * s_bs * e_th

            dya_dth = xa * dt11_dth + xb * dt21_dth
            dyb_dth = xa * dt12_dth + xb * dt22_dth
            self.g_theta[s] += np.sum(np.real(np.conj(ga) * dya_dth + np.conj(gb) * dyb_dth), axis=0)

            dya_dphi = xa * (1j * t11)
            dyb_dphi = xa * (1j * t12)
            self.g_phi[s] += np.sum(np.real(np.conj(ga) * dya_dphi + np.conj(gb) * dyb_dphi), axis=0)

            g[:, ia] = ga * np.conj(t11) + gb * np.conj(t12)
            g[:, ib] = ga * np.conj(t21) + gb * np.conj(t22)

        return g

    def unitary_matrix(self) -> np.ndarray:
        """Return U under row-vector forward convention (V_out = V_in @ U)."""
        return self.forward(np.eye(self.dim, dtype=np.complex128))

    def jacobian_matrix(self) -> np.ndarray:
        """Return J = U^T for column-vector Jacobian multiplication (y = J @ x)."""
        return self.unitary_matrix().T
