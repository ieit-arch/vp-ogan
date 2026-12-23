"""Generator and Discriminator architectures for VP-OGAN and digital baselines.

Includes:
- `VPOGANGenerator`: Full-depth Clements (`NeurophoxRMTorch`) or `ButterflyUnitaryLayer`
  meshes (NO frozen `U_base`), `RealImagVPScalingLayer`, `RealImagBiasLayer`,
  `RealImagTanhLayer`, zero-padded latent injection, and exact `jacobian_matrix()` SVD.
- `MLPGenerator`: Classical LeakyReLU MLP with optional exact orthogonal regularization.
- `Discriminator`: 2-hidden-layer LeakyReLU MLP with exact Spectral Normalization
  pullback (including d_sigma/dW term) and exact analytical R1 gradient penalty.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .butterfly import ButterflyUnitaryLayer
from .layers import (
    RealImagBiasLayer,
    RealImagTanhLayer,
    RealImagVPScalingLayer,
)
from .neurophox_rm import NeurophoxRMTorch


class VPOGANGenerator:
    """Volume-Preserving Optical GAN Generator with full-depth Clements or Butterfly meshes."""

    def __init__(
        self,
        latent_dim: int = 4,
        optical_dim: int = 32,
        output_dim: int = 2,
        layers: int = 4,
        mesh_type: str = "clements",
        num_mzi_layers: int | None = None,
        input_scale_init: float = 10.0,
        input_scale_trainable: bool = True,
        vp_scale_trainable: bool = True,
        max_log_scale: float = 2.5,
        bias_trainable: bool = True,
        bias_max: float = 1.0,
        final_vp: bool = True,
        final_bias: bool = False,
        final_activation: bool = False,
        readout_mode: str = "intensity",
        output_activation: str = "none",
        use_out_bias: bool = False,
        out_bias_init: float = -1.5,
        use_out_affine: bool = False,
        out_scale_init: float = 0.5,
        out_shift_init: float = 0.2,
        bs_error: float = 0.0,
        thermal_xtalk: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.optical_dim = int(optical_dim)
        self.output_dim = int(output_dim)
        self.layers = int(layers)
        self.mesh_type = str(mesh_type).lower()
        self.readout_mode = str(readout_mode).lower()
        self.output_activation = str(output_activation).lower()
        self.input_scale_trainable = bool(input_scale_trainable)
        self.use_out_bias = bool(use_out_bias)
        self.use_out_affine = bool(use_out_affine)
        self.rng = np.random.default_rng(seed)

        if self.latent_dim > self.optical_dim:
            raise ValueError(f"latent_dim ({self.latent_dim}) cannot exceed optical_dim ({self.optical_dim})")
        if self.readout_mode not in ("intensity", "balanced"):
            raise ValueError(f"Unsupported readout_mode '{self.readout_mode}'")
        if self.readout_mode == "balanced" and self.optical_dim < 2 * self.output_dim:
            raise ValueError("balanced readout requires optical_dim >= 2 * output_dim")
        if self.output_activation not in ("none", "sigmoid", "clamp"):
            raise ValueError(f"Unsupported output_activation '{self.output_activation}'")
        if self.mesh_type not in ("clements", "butterfly"):
            raise ValueError(f"Unsupported mesh_type '{self.mesh_type}'")

        self.input_scale = np.array([float(input_scale_init)], dtype=np.float64)
        self.g_input_scale = np.zeros_like(self.input_scale)

        self.out_bias = np.full(self.output_dim, float(out_bias_init), dtype=np.float64)
        self.g_out_bias = np.zeros_like(self.out_bias)

        self.out_scale = np.full(self.output_dim, float(out_scale_init), dtype=np.float64)
        self.out_shift = np.full(self.output_dim, float(out_shift_init), dtype=np.float64)
        self.g_out_scale = np.zeros_like(self.out_scale)
        self.g_out_shift = np.zeros_like(self.out_shift)

        self.mesh_layers: list[NeurophoxRMTorch | ButterflyUnitaryLayer] = []
        self.vp_layers: list[RealImagVPScalingLayer] = []
        self.bias_layers: list[RealImagBiasLayer] = []
        self.tanh_layers: list[RealImagTanhLayer] = []
        self.modules: list[Any] = []

        for i in range(self.layers):
            if self.mesh_type == "clements":
                mesh: NeurophoxRMTorch | ButterflyUnitaryLayer = NeurophoxRMTorch(
                    units=self.optical_dim,
                    num_layers=num_mzi_layers,
                    bs_error=bs_error,
                    thermal_xtalk=thermal_xtalk,
                    rng=self.rng,
                )
            else:
                mesh = ButterflyUnitaryLayer(
                    dim=self.optical_dim,
                    rng=self.rng,
                    bs_error=bs_error,
                )
            self.mesh_layers.append(mesh)
            self.modules.append(mesh)

            if i < self.layers - 1:
                vp = RealImagVPScalingLayer(
                    self.optical_dim,
                    self.rng,
                    trainable=vp_scale_trainable,
                    max_log_scale=max_log_scale,
                )
                if not vp_scale_trainable:
                    vp.log_scale.fill(0.0)
                bias = RealImagBiasLayer(
                    self.optical_dim,
                    trainable=bias_trainable,
                    bias_max=bias_max,
                )
                th = RealImagTanhLayer()
                self.vp_layers.append(vp)
                self.bias_layers.append(bias)
                self.tanh_layers.append(th)
                self.modules.extend([vp, bias, th])
            else:
                if final_vp:
                    vp = RealImagVPScalingLayer(
                        self.optical_dim,
                        self.rng,
                        trainable=vp_scale_trainable,
                        max_log_scale=max_log_scale,
                    )
                    if not vp_scale_trainable:
                        vp.log_scale.fill(0.0)
                    self.vp_layers.append(vp)
                    self.modules.append(vp)
                if final_bias:
                    bias = RealImagBiasLayer(
                        self.optical_dim,
                        trainable=bias_trainable,
                        bias_max=bias_max,
                    )
                    self.bias_layers.append(bias)
                    self.modules.append(bias)
                if final_activation:
                    th = RealImagTanhLayer()
                    self.tanh_layers.append(th)
                    self.modules.append(th)

        self._last_noise: np.ndarray | None = None
        self._last_field: np.ndarray | None = None
        self._last_raw: np.ndarray | None = None
        self._last_pre_act: np.ndarray | None = None
        self._last_sig: np.ndarray | None = None

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        params: list[tuple[np.ndarray, np.ndarray]] = []
        if self.input_scale_trainable:
            params.append((self.input_scale, self.g_input_scale))
        if self.use_out_bias:
            params.append((self.out_bias, self.g_out_bias))
        if self.use_out_affine:
            params.append((self.out_scale, self.g_out_scale))
            params.append((self.out_shift, self.g_out_shift))
        for mod in self.modules:
            params.extend(mod.parameters())
        return params

    def forward_trunk(self, padded_complex: np.ndarray) -> np.ndarray:
        field = padded_complex
        for mod in self.modules:
            field = mod.forward(field)
        return field

    def _apply_readout(self, field: np.ndarray) -> np.ndarray:
        intensity = field.real * field.real + field.imag * field.imag
        if self.readout_mode == "balanced":
            raw = intensity[:, : self.output_dim] - intensity[:, self.output_dim : 2 * self.output_dim]
        else:
            raw = intensity[:, : self.output_dim]
        self._last_raw = raw

        pre_act = raw
        if self.use_out_affine:
            pre_act = pre_act * self.out_scale + self.out_shift
        if self.use_out_bias:
            pre_act = pre_act + self.out_bias
        self._last_pre_act = pre_act

        if self.output_activation == "sigmoid":
            sig = 1.0 / (1.0 + np.exp(-np.clip(pre_act, -30.0, 30.0)))
            self._last_sig = sig
            return sig
        if self.output_activation == "clamp":
            return np.clip(pre_act, 0.0, 1.0)
        return pre_act

    def forward(self, noise: np.ndarray) -> np.ndarray:
        self._last_noise = noise.copy()
        bsz, d = noise.shape
        padded = np.zeros((bsz, self.optical_dim), dtype=np.complex128)
        eff_scale = float(np.clip(self.input_scale[0], 0.5, 50.0))
        padded[:, :d] = noise * eff_scale

        field = self.forward_trunk(padded)
        self._last_field = field
        return self._apply_readout(field)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._last_noise is not None and self._last_field is not None
        assert self._last_raw is not None and self._last_pre_act is not None

        if self.output_activation == "sigmoid":
            assert self._last_sig is not None
            g_pre = grad_out * self._last_sig * (1.0 - self._last_sig)
        elif self.output_activation == "clamp":
            mask = (self._last_pre_act >= 0.0) & (self._last_pre_act <= 1.0)
            g_pre = grad_out * mask
        else:
            g_pre = grad_out

        if self.use_out_bias:
            self.g_out_bias += np.sum(g_pre, axis=0)

        if self.use_out_affine:
            base = self._last_raw
            self.g_out_scale += np.sum(g_pre * base, axis=0)
            self.g_out_shift += np.sum(g_pre, axis=0)
            g_raw = g_pre * self.out_scale
        else:
            g_raw = g_pre

        field = self._last_field
        g_field = np.zeros_like(field)
        if self.readout_mode == "balanced":
            g_field[:, : self.output_dim] = 2.0 * g_raw * field[:, : self.output_dim]
            g_field[:, self.output_dim : 2 * self.output_dim] = (
                -2.0 * g_raw * field[:, self.output_dim : 2 * self.output_dim]
            )
        else:
            g_field[:, : self.output_dim] = 2.0 * g_raw * field[:, : self.output_dim]

        for mod in reversed(self.modules):
            g_field = mod.backward(g_field)

        d = self._last_noise.shape[1]
        in_range = 0.5 <= self.input_scale[0] <= 50.0
        if self.input_scale_trainable and in_range:
            self.g_input_scale[0] += float(np.sum(g_field[:, :d].real * self._last_noise))
        eff_scale = float(np.clip(self.input_scale[0], 0.5, 50.0))
        return g_field[:, :d].real * eff_scale

    def compute_trunk_sv(self, z_probe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute linear trunk singular values and mean per-sample nonlinear trunk singular values."""
        details = self.compute_trunk_sv_detailed(z_probe)
        return details["sv_lin"], details["sv_full_mean"]

    def compute_trunk_sv_detailed(self, z_probe: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact per-sample nonlinear trunk and embedded submanifold Jacobian singular values."""
        _ = self.forward(z_probe)
        bsz, dz = z_probe.shape
        dim2 = 2 * self.optical_dim
        m_linear = np.eye(dim2, dtype=np.float64)
        m_full = np.broadcast_to(np.eye(dim2, dtype=np.float64), (bsz, dim2, dim2)).copy()

        for mod in self.modules:
            if isinstance(mod, (NeurophoxRMTorch, ButterflyUnitaryLayer)):
                j = mod.jacobian_matrix()
                u_r = np.block([[j.real, -j.imag], [j.imag, j.real]])
                m_linear = u_r @ m_linear
                m_full = np.einsum("ij,bjk->bik", u_r, m_full)
            elif isinstance(mod, RealImagVPScalingLayer):
                gains = mod.gains
                m_linear = gains[:, None] * m_linear
                m_full = gains[None, :, None] * m_full
            elif isinstance(mod, RealImagTanhLayer):
                assert mod._last_re is not None and mod._last_im is not None
                sech2 = np.concatenate([1.0 - mod._last_re ** 2, 1.0 - mod._last_im ** 2], axis=1)
                m_full = sech2[:, :, None] * m_full

        sv_lin = np.linalg.svd(m_linear, compute_uv=False)
        sv_full_all = np.linalg.svd(m_full, compute_uv=False)
        eff_scale = float(np.clip(self.input_scale[0], 0.5, 50.0))
        j_sub = eff_scale * m_full[:, :, :dz]
        sv_sub_all = np.linalg.svd(j_sub, compute_uv=False)
        return {
            "sv_lin": sv_lin,
            "sv_full_mean": np.mean(sv_full_all, axis=0),
            "sv_full_std": np.std(sv_full_all, axis=0),
            "sv_sub_mean": np.mean(sv_sub_all, axis=0),
            "sv_sub_std": np.std(sv_sub_all, axis=0),
        }


class MLPGenerator:
    """Classical Multi-Layer Perceptron Generator with optional Orthogonal Regularization."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 32,
        num_hidden_layers: int = 4,
        output_dim: int = 2,
        negative_slope: float = 0.01,
        ortho_reg_beta: float = 0.0,
        output_activation: str = "none",
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.output_dim = int(output_dim)
        self.negative_slope = float(negative_slope)
        self.ortho_reg_beta = float(ortho_reg_beta)
        self.output_activation = str(output_activation).lower()
        if self.output_activation not in ("none", "sigmoid"):
            raise ValueError(f"Unsupported output_activation '{self.output_activation}'")
        self.rng = np.random.default_rng(seed)

        dims = [self.input_dim] + [self.hidden_dim] * self.num_hidden_layers + [self.output_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.g_weights: list[np.ndarray] = []
        self.g_biases: list[np.ndarray] = []

        for i in range(len(dims) - 1):
            bound = 1.0 / math.sqrt(dims[i])
            w = self.rng.uniform(-bound, bound, size=(dims[i], dims[i + 1])).astype(np.float64)
            b = self.rng.uniform(-bound, bound, size=(dims[i + 1],)).astype(np.float64)
            self.weights.append(w)
            self.biases.append(b)
            self.g_weights.append(np.zeros_like(w))
            self.g_biases.append(np.zeros_like(b))

        self._acts: list[np.ndarray] = []
        self._masks: list[np.ndarray] = []
        self._last_sig: np.ndarray | None = None

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        params: list[tuple[np.ndarray, np.ndarray]] = []
        for w, gw, b, gb in zip(self.weights, self.g_weights, self.biases, self.g_biases):
            params.append((w, gw))
            params.append((b, gb))
        return params

    def forward(self, noise: np.ndarray) -> np.ndarray:
        self._acts = [noise.copy()]
        self._masks = []
        h = noise
        for i in range(self.num_hidden_layers):
            u = h @ self.weights[i] + self.biases[i]
            mask = np.where(u >= 0.0, 1.0, self.negative_slope)
            h = u * mask
            self._masks.append(mask)
            self._acts.append(h)
        raw = h @ self.weights[-1] + self.biases[-1]
        if self.output_activation == "sigmoid":
            sig = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
            self._last_sig = sig
            return sig
        return raw

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self.output_activation == "sigmoid":
            assert self._last_sig is not None
            g = grad_out * self._last_sig * (1.0 - self._last_sig)
        else:
            g = grad_out

        self.g_weights[-1] += self._acts[-1].T @ g
        self.g_biases[-1] += np.sum(g, axis=0)
        g = g @ self.weights[-1].T

        for i in range(self.num_hidden_layers - 1, -1, -1):
            g = g * self._masks[i]
            self.g_weights[i] += self._acts[i].T @ g
            self.g_biases[i] += np.sum(g, axis=0)
            if self.ortho_reg_beta > 0.0 and self.weights[i].shape[0] == self.weights[i].shape[1]:
                w = self.weights[i]
                eye = np.eye(w.shape[0], dtype=np.float64)
                self.g_weights[i] += 4.0 * self.ortho_reg_beta * (w @ (w.T @ w - eye))
            g = g @ self.weights[i].T
        return g

    def compute_trunk_sv(self, z_probe: np.ndarray) -> np.ndarray:
        """Compute mean per-sample hidden-trunk singular values across square hidden layers."""
        return self.compute_trunk_sv_detailed(z_probe)["sv_trunk_mean"]

    def compute_trunk_sv_detailed(self, z_probe: np.ndarray) -> dict[str, np.ndarray]:
        """Compute per-sample hidden-trunk and latent-to-hidden Jacobian singular values."""
        _ = self.forward(z_probe)
        bsz = z_probe.shape[0]
        h = self.hidden_dim
        m_prod = np.broadcast_to(np.eye(h, dtype=np.float64), (bsz, h, h)).copy()
        j_sub = self._masks[0][:, :, None] * self.weights[0].T[None, :, :]
        for i in range(1, self.num_hidden_layers):
            wt = self.weights[i].T
            m_prod = self._masks[i][:, :, None] * np.einsum("ij,bjk->bik", wt, m_prod)
            j_sub = self._masks[i][:, :, None] * np.einsum("ij,bjk->bik", wt, j_sub)
        sv_all = np.linalg.svd(m_prod, compute_uv=False)
        sv_sub_all = np.linalg.svd(j_sub, compute_uv=False)
        return {
            "sv_trunk_mean": np.mean(sv_all, axis=0),
            "sv_trunk_std": np.std(sv_all, axis=0),
            "sv_sub_mean": np.mean(sv_sub_all, axis=0),
        }


class Discriminator:
    """2-Hidden-Layer LeakyReLU Discriminator with exact Spectral Norm and analytical R1."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        negative_slope: float = 0.01,
        spectral_norm: bool = False,
        seed: int = 100,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.negative_slope = float(negative_slope)
        self.spectral_norm = bool(spectral_norm)
        self.rng = np.random.default_rng(seed)

        b1 = 1.0 / math.sqrt(input_dim)
        b2 = 1.0 / math.sqrt(hidden_dim)
        self.w1 = self.rng.uniform(-b1, b1, size=(input_dim, hidden_dim)).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = self.rng.uniform(-b2, b2, size=(hidden_dim, hidden_dim)).astype(np.float64)
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.w3 = self.rng.uniform(-b2, b2, size=(hidden_dim, 1)).astype(np.float64)
        self.b3 = np.zeros(1, dtype=np.float64)

        self.gw1 = np.zeros_like(self.w1)
        self.gb1 = np.zeros_like(self.b1)
        self.gw2 = np.zeros_like(self.w2)
        self.gb2 = np.zeros_like(self.b2)
        self.gw3 = np.zeros_like(self.w3)
        self.gb3 = np.zeros_like(self.b3)

        self.u1 = self.rng.standard_normal((input_dim, 1))
        self.u1 /= np.linalg.norm(self.u1) + 1e-12
        self.u2 = self.rng.standard_normal((hidden_dim, 1))
        self.u2 /= np.linalg.norm(self.u2) + 1e-12
        self.u3 = self.rng.standard_normal((hidden_dim, 1))
        self.u3 /= np.linalg.norm(self.u3) + 1e-12

        self._v1 = np.zeros((hidden_dim, 1), dtype=np.float64)
        self._v2 = np.zeros((hidden_dim, 1), dtype=np.float64)
        self._v3 = np.zeros((1, 1), dtype=np.float64)
        self._s1 = 1.0
        self._s2 = 1.0
        self._s3 = 1.0
        self._w1_eff: np.ndarray = self.w1
        self._w2_eff: np.ndarray = self.w2
        self._w3_eff: np.ndarray = self.w3

        self._x: np.ndarray | None = None
        self._h1: np.ndarray | None = None
        self._m1: np.ndarray | None = None
        self._h2: np.ndarray | None = None
        self._m2: np.ndarray | None = None

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (self.w1, self.gw1),
            (self.b1, self.gb1),
            (self.w2, self.gw2),
            (self.b2, self.gb2),
            (self.w3, self.gw3),
            (self.b3, self.gb3),
        ]

    def _apply_sn(
        self,
        w: np.ndarray,
        u: np.ndarray,
        update_power_iter: bool = True,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        if not self.spectral_norm:
            return w, 1.0, np.empty((0, 0), dtype=np.float64)
        v = w.T @ u
        v /= np.linalg.norm(v) + 1e-12
        if update_power_iter:
            u_new = w @ v
            u_new /= np.linalg.norm(u_new) + 1e-12
            u[:] = u_new
        sigma = float((u.T @ w @ v).item())
        if abs(sigma) < 1e-6:
            sigma = 1e-6 if sigma >= 0 else -1e-6
        return w / sigma, sigma, v

    def _sn_pullback(
        self,
        g_eff: np.ndarray,
        w_eff: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        sigma: float,
    ) -> np.ndarray:
        if not self.spectral_norm:
            return g_eff
        proj = float(np.sum(g_eff * w_eff))
        return (g_eff - proj * (u @ v.T)) / sigma

    def forward(self, x: np.ndarray, update_sn: bool = True) -> np.ndarray:
        self._x = x.copy()
        self._w1_eff, self._s1, self._v1 = self._apply_sn(self.w1, self.u1, update_power_iter=update_sn)
        self._w2_eff, self._s2, self._v2 = self._apply_sn(self.w2, self.u2, update_power_iter=update_sn)
        self._w3_eff, self._s3, self._v3 = self._apply_sn(self.w3, self.u3, update_power_iter=update_sn)

        u1 = x @ self._w1_eff + self.b1
        m1 = np.where(u1 >= 0.0, 1.0, self.negative_slope)
        h1 = u1 * m1

        u2 = h1 @ self._w2_eff + self.b2
        m2 = np.where(u2 >= 0.0, 1.0, self.negative_slope)
        h2 = u2 * m2

        logits = h2 @ self._w3_eff + self.b3
        self._h1, self._m1, self._h2, self._m2 = h1, m1, h2, m2
        return logits

    def backward(self, grad_logits: np.ndarray, accumulate_params: bool = True) -> np.ndarray:
        assert (
            self._x is not None
            and self._h1 is not None
            and self._m1 is not None
            and self._h2 is not None
            and self._m2 is not None
        )
        if accumulate_params:
            g3_eff = self._h2.T @ grad_logits
            self.gw3 += self._sn_pullback(g3_eff, self._w3_eff, self.u3, self._v3, self._s3)
            self.gb3 += np.sum(grad_logits, axis=0)

        gh2 = grad_logits @ self._w3_eff.T
        gu2 = gh2 * self._m2

        if accumulate_params:
            g2_eff = self._h1.T @ gu2
            self.gw2 += self._sn_pullback(g2_eff, self._w2_eff, self.u2, self._v2, self._s2)
            self.gb2 += np.sum(gu2, axis=0)

        gh1 = gu2 @ self._w2_eff.T
        gu1 = gh1 * self._m1

        if accumulate_params:
            g1_eff = self._x.T @ gu1
            self.gw1 += self._sn_pullback(g1_eff, self._w1_eff, self.u1, self._v1, self._s1)
            self.gb1 += np.sum(gu1, axis=0)

        return gu1 @ self._w1_eff.T

    def _compute_input_grad(
        self, x_in: np.ndarray, update_sn: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward x_in and return (dx, q1, q2) for analytical gradient penalties."""
        _ = self.forward(x_in, update_sn=update_sn)
        assert self._m1 is not None and self._m2 is not None
        q2 = self._m2 * self._w3_eff.T
        q1 = self._m1 * (q2 @ self._w2_eff.T)
        dx = q1 @ self._w1_eff.T
        return dx, q1, q2

    def _backprop_input_grad(self, g_dx: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> None:
        """Backpropagate gradient w.r.t. input gradient dx into discriminator weights."""
        assert self._m1 is not None and self._m2 is not None
        g1_eff = g_dx.T @ q1
        self.gw1 += self._sn_pullback(g1_eff, self._w1_eff, self.u1, self._v1, self._s1)

        g_q1 = g_dx @ self._w1_eff
        g_p1 = g_q1 * self._m1
        g2_eff = g_p1.T @ q2
        self.gw2 += self._sn_pullback(g2_eff, self._w2_eff, self.u2, self._v2, self._s2)

        g_q2 = g_p1 @ self._w2_eff
        g_w3_row = np.sum(g_q2 * self._m2, axis=0)[:, None]
        self.gw3 += self._sn_pullback(g_w3_row, self._w3_eff, self.u3, self._v3, self._s3)

    def add_r1_gradient_penalty(self, x_real: np.ndarray, r1_gamma: float, update_sn: bool = False) -> float:
        """Compute exact analytical R1 penalty (gamma/2) * E[||grad_x D(x_real)||^2] and its parameter gradients."""
        if r1_gamma <= 0.0:
            return 0.0
        bsz = x_real.shape[0]
        dx, q1, q2 = self._compute_input_grad(x_real, update_sn=update_sn)
        r1_val = 0.5 * r1_gamma * float(np.mean(np.sum(dx * dx, axis=1)))
        self._backprop_input_grad((r1_gamma / float(bsz)) * dx, q1, q2)
        return r1_val

    def add_wgan_gp_penalty(
        self,
        x_real: np.ndarray,
        x_fake: np.ndarray,
        lambda_gp: float = 10.0,
        rng: np.random.Generator | None = None,
        eps_interp: np.ndarray | None = None,
        update_sn: bool = False,
    ) -> float:
        """Compute exact analytical WGAN-GP penalty lambda * E[(||grad_x D(x_hat)||_2 - 1)^2]."""
        if lambda_gp <= 0.0:
            return 0.0
        bsz = x_real.shape[0]
        if eps_interp is None:
            r = rng if rng is not None else self.rng
            eps_interp = r.uniform(0.0, 1.0, size=(bsz, 1))
        x_hat = eps_interp * x_real + (1.0 - eps_interp) * x_fake
        dx, q1, q2 = self._compute_input_grad(x_hat, update_sn=update_sn)

        norms = np.sqrt(np.sum(dx * dx, axis=1, keepdims=True) + 1e-24)
        gp_val = float(lambda_gp * np.mean((norms - 1.0) ** 2))
        g_dx = (2.0 * lambda_gp / float(bsz)) * (1.0 - 1.0 / norms) * dx
        self._backprop_input_grad(g_dx, q1, q2)
        return gp_val


def wasserstein_linear_forward_backward(logits: np.ndarray, sign: float) -> tuple[float, np.ndarray]:
    """Wasserstein critic/generator linear loss sign * E[logits] and gradient w.r.t. logits."""
    loss = float(sign * np.mean(logits))
    grad = np.full_like(logits, float(sign) / float(logits.shape[0]))
    return loss, grad


def bce_with_logits_forward_backward(logits: np.ndarray, target: float) -> tuple[float, np.ndarray]:
    """Numerically stable BCEWithLogitsLoss forward and gradient w.r.t. logits."""
    c_logits = np.clip(logits, -50.0, 50.0)
    prob = np.where(
        logits >= 0.0,
        1.0 / (1.0 + np.exp(-c_logits)),
        np.exp(c_logits) / (1.0 + np.exp(c_logits)),
    )
    loss_elem = np.maximum(logits, 0.0) - logits * target + np.log1p(np.exp(-np.abs(logits)))
    loss = float(np.mean(loss_elem))
    grad = (prob - target) / float(logits.shape[0])
    return loss, grad


def compute_io_jacobian_svd(
    generator: VPOGANGenerator | MLPGenerator,
    z_batch: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute per-sample input-output Jacobian singular values via central finite differences."""
    bsz, dz = z_batch.shape
    base = generator.forward(z_batch)
    dx = base.shape[1]
    jac = np.zeros((bsz, dx, dz), dtype=np.float64)
    for k in range(dz):
        zp = z_batch.copy()
        zm = z_batch.copy()
        zp[:, k] += eps
        zm[:, k] -= eps
        jac[:, :, k] = (generator.forward(zp) - generator.forward(zm)) / (2.0 * eps)
    return np.linalg.svd(jac, compute_uv=False)
