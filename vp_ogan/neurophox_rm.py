"""Bit-for-bit faithful NumPy/BLAS implementation of neurophox.torch.layers.RMTorch.

Supports arbitrary even and odd waveguide counts `units >= 2`, arbitrary depth
`num_layers` (defaulting to full-depth Clements mesh `num_layers = units`), and
beamsplitter error `bs_error` with exact analytical Wirtinger backpropagation.
"""

from __future__ import annotations

import numpy as np


def _apply_adjacent_xtalk(arr: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return arr
    out = arr.copy()
    if arr.ndim == 2 and arr.shape[1] > 1:
        out[:, 1:] += alpha * arr[:, :-1]
        out[:, :-1] += alpha * arr[:, 1:]
    elif arr.ndim == 1 and arr.size > 1:
        out[1:] += alpha * arr[:-1]
        out[:-1] += alpha * arr[1:]
    return out


def grid_permutation(units: int, num_layers: int) -> np.ndarray:
    ordered_idx = np.arange(units)
    split_num_layers = (num_layers - num_layers // 2, num_layers // 2)
    left_shift = np.roll(ordered_idx, -1, axis=0)
    right_shift = np.roll(ordered_idx, 1, axis=0)
    permuted_indices = np.zeros((num_layers, units), dtype=np.int32)
    permuted_indices[::2] = np.ones((split_num_layers[0], 1), dtype=np.int32) @ left_shift[np.newaxis, :]
    permuted_indices[1::2] = np.ones((split_num_layers[1], 1), dtype=np.int32) @ right_shift[np.newaxis, :]
    if num_layers % 2:
        return np.vstack((ordered_idx.astype(np.int32), permuted_indices[:-1], ordered_idx.astype(np.int32)))
    return np.vstack((ordered_idx.astype(np.int32), permuted_indices))


def inverse_permutation(permuted_indices: np.ndarray) -> np.ndarray:
    inv = np.zeros_like(permuted_indices)
    inv[permuted_indices] = np.arange(len(permuted_indices))
    return inv


def pairwise_off_diag_permutation(units: int) -> np.ndarray:
    ordered_idx = np.arange(units)
    perm_idx = np.zeros_like(ordered_idx)
    if units % 2:
        perm_idx[:-1][::2] = ordered_idx[1::2]
        perm_idx[1::2] = ordered_idx[:-1][::2]
        perm_idx[-1] = ordered_idx[-1]
    else:
        perm_idx[::2] = ordered_idx[1::2]
        perm_idx[1::2] = ordered_idx[::2]
    return perm_idx.astype(np.int32)


def to_stripe_array(param: np.ndarray, units: int) -> np.ndarray:
    num_layers = param.shape[0]
    stripe = np.zeros((units, num_layers), dtype=np.float64)
    if units % 2:
        stripe[:-1][::2] = param.T
    else:
        stripe[::2] = param.T
    return stripe


def get_haar_diagonal_sequence(diagonal_length: int, parity_odd: bool = False) -> np.ndarray:
    odd_nums = list(diagonal_length + 1 - np.flip(np.arange(1, diagonal_length + 1, 2), axis=0))
    even_nums = list(diagonal_length + 1 - np.arange(2, 2 * (diagonal_length - len(odd_nums)) + 1, 2))
    nums = np.asarray(odd_nums + even_nums)
    return nums[::-1] if parity_odd else nums


def get_alpha_checkerboard(units: int, num_layers: int, flipud: bool = False) -> np.ndarray:
    if units < num_layers:
        raise ValueError("Require units >= num_layers!")
    alpha_checkerboard = np.zeros((units - 1, num_layers))
    seq = [get_haar_diagonal_sequence(i, bool(num_layers % 2)) for i in range(1, num_layers + 1)]
    for i in range(units - 1):
        for j in range(num_layers):
            if (i + j) % 2 == 0:
                if i < num_layers and j > i:
                    dl = num_layers - abs(i - j)
                elif i > units - num_layers and j < i - units + num_layers:
                    dl = num_layers - abs(i - j - units + num_layers) - int(units == num_layers)
                else:
                    dl = num_layers - int(units == num_layers)
                alpha_checkerboard[i, j] = 1 if dl == 1 else seq[int(dl) - 1][min(i, j)]
    if units != num_layers:
        alpha_checkerboard = (alpha_checkerboard + np.flipud(alpha_checkerboard)) / 2
    return np.flipud(alpha_checkerboard) if flipud else alpha_checkerboard


def get_alpha_checkerboard_general(units: int, num_layers: int) -> np.ndarray:
    alpha_checkerboards = [
        get_alpha_checkerboard(units, units, flipud=bool(n % 2 and units % 2))
        for n in range(num_layers // units)
    ]
    extra_layers = num_layers - (num_layers // units) * units
    if extra_layers > 0:
        alpha_checkerboards.append(get_alpha_checkerboard(units, extra_layers))
    return np.hstack(alpha_checkerboards)


def get_haar_theta(units: int, num_layers: int, rng: np.random.Generator) -> np.ndarray:
    ac = get_alpha_checkerboard_general(units, num_layers)
    theta_0_root = 2 * ac.T[::2, ::2]
    theta_1_root = 2 * ac.T[1::2, 1::2]
    theta_0_init = np.pi - 2 * np.arcsin(rng.random(theta_0_root.shape) ** (1.0 / theta_0_root))
    theta_1_init = np.pi - 2 * np.arcsin(rng.random(theta_1_root.shape) ** (1.0 / theta_1_root))
    theta = np.zeros((num_layers, units // 2), dtype=np.float64)
    theta[::2, :] = theta_0_init
    if units % 2:
        theta[1::2, :] = theta_1_init
    else:
        theta[1::2, :-1] = theta_1_init
    return theta


class NeurophoxRMTorch:
    """Exact Rectangular Clements Mesh (`RMTorch`) in BLOCH basis with vectorized backward pass."""

    def __init__(
        self,
        units: int,
        num_layers: int | None = None,
        bs_error: float = 0.0,
        thermal_xtalk: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.units = int(units)
        if self.units < 2:
            raise ValueError(f"units must be >= 2, got {self.units}")
        self.num_layers = int(num_layers) if num_layers is not None else int(units)
        self.bs_error = float(bs_error)
        self.thermal_xtalk = float(thermal_xtalk)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.mask = np.ones((self.num_layers, self.units // 2), dtype=np.float64)
        if self.units % 2 == 0:
            self.mask[1::2, -1] = 0.0

        self.theta = get_haar_theta(self.units, self.num_layers, self.rng) * self.mask
        self.phi = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.num_layers, self.units // 2)) * self.mask
        self.gamma = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.units,))

        self.g_theta = np.zeros_like(self.theta)
        self.g_phi = np.zeros_like(self.phi)
        self.g_gamma = np.zeros_like(self.gamma)

        self.set_bs_error(self.bs_error, self.rng)

        self.perm_idx = grid_permutation(self.units, self.num_layers)
        self.inv_perm_idx = np.array([inverse_permutation(p) for p in self.perm_idx])
        self.pair_perm = pairwise_off_diag_permutation(self.units)

        self.fwd_p1 = np.array([self.perm_idx[l + 1] for l in range(self.num_layers)])
        self.fwd_p2 = np.array([self.pair_perm[self.perm_idx[l + 1]] for l in range(self.num_layers)])
        self.bwd_p1 = np.array([self.inv_perm_idx[l + 1] for l in range(self.num_layers)])
        self.bwd_p2 = np.array([self.inv_perm_idx[l + 1][self.pair_perm] for l in range(self.num_layers)])

        self._ipsl: np.ndarray | None = None
        self._epsl: np.ndarray | None = None
        self._gam_psl: np.ndarray | None = None
        self._s11: np.ndarray | None = None
        self._s22_unrolled: np.ndarray | None = None
        self._s22: np.ndarray | None = None
        self._s12_unrolled: np.ndarray | None = None
        self._s12: np.ndarray | None = None
        self._s21: np.ndarray | None = None
        self._diag_layers: np.ndarray | None = None
        self._off_diag_layers: np.ndarray | None = None
        self._inputs: np.ndarray | None = None
        self._u_cache: list[np.ndarray] = []

    def set_bs_error(self, bs_error: float, rng: np.random.Generator | None = None) -> None:
        """Update beamsplitter split-ratio error tensors across all MZI stages."""
        self.bs_error = float(bs_error)
        r = rng if rng is not None else self.rng
        e_l = r.standard_normal((self.num_layers, self.units // 2)) * self.bs_error * self.mask
        e_r = e_l
        self.cc = 2.0 * to_stripe_array(np.cos(np.pi / 4.0 + e_l) * np.cos(np.pi / 4.0 + e_r), self.units)
        self.cs = 2.0 * to_stripe_array(np.cos(np.pi / 4.0 + e_l) * np.sin(np.pi / 4.0 + e_r), self.units)
        self.sc = 2.0 * to_stripe_array(np.sin(np.pi / 4.0 + e_l) * np.cos(np.pi / 4.0 + e_r), self.units)
        self.ss = 2.0 * to_stripe_array(np.sin(np.pi / 4.0 + e_l) * np.sin(np.pi / 4.0 + e_r), self.units)

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (self.theta, self.g_theta),
            (self.phi, self.g_phi),
            (self.gamma, self.g_gamma),
        ]

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        if self.thermal_xtalk > 0.0:
            th_eff = _apply_adjacent_xtalk(self.theta * self.mask, self.thermal_xtalk) * self.mask
            ph_eff = _apply_adjacent_xtalk(self.phi * self.mask, self.thermal_xtalk) * self.mask
            ga_eff = _apply_adjacent_xtalk(self.gamma, self.thermal_xtalk)
        else:
            th_eff = self.theta * self.mask
            ph_eff = self.phi * self.mask
            ga_eff = self.gamma
        th_masked = th_eff + (1.0 - self.mask) * np.pi
        ph_masked = ph_eff + (1.0 - self.mask) * np.pi
        th_sm = np.zeros((self.units, self.num_layers), dtype=np.float64)
        external_shifts = np.zeros((self.units, self.num_layers), dtype=np.float64)
        if self.units % 2:
            th_sm[:-1:2] = th_masked.T
            external_shifts[:-1:2] = ph_masked.T
        else:
            th_sm[::2] = th_masked.T
            external_shifts[::2] = ph_masked.T

        internal_shifts = 0.5 * th_sm - 0.5 * np.roll(th_sm, 1, axis=0)
        self._ipsl = np.exp(1j * internal_shifts)
        self._epsl = np.exp(1j * external_shifts)
        self._gam_psl = np.exp(1j * ga_eff)

        ipsl = self._ipsl
        epsl = self._epsl
        ipsl_m1 = np.roll(ipsl, -1, axis=0)

        self._s11 = self.cc * ipsl - self.ss * ipsl_m1
        self._s22_unrolled = -self.ss * ipsl + self.cc * ipsl_m1
        self._s22 = np.roll(self._s22_unrolled, 1, axis=0)
        self._s12_unrolled = 1j * (self.cs * ipsl + self.sc * ipsl_m1)
        self._s12 = np.roll(self._s12_unrolled, 1, axis=0)
        self._s21 = 1j * (self.sc * ipsl + self.cs * ipsl_m1)

        diag_mat = epsl * (self._s11 + self._s22) * 0.5
        off_diag_mat = np.roll(epsl, 1, axis=0) * (self._s21 + self._s12) * 0.5
        if self.units % 2:
            diag_mat[-1, :] = 1.0

        self._diag_layers = np.ascontiguousarray(diag_mat.T)
        self._off_diag_layers = np.ascontiguousarray(off_diag_mat.T)
        self._inputs = inputs
        out = inputs * self._gam_psl
        self._u_cache = [None] * self.num_layers  # type: ignore[list-item]
        for l in range(self.num_layers):
            self._u_cache[l] = out
            p1 = self.fwd_p1[l]
            p2 = self.fwd_p2[l]
            out = out[:, p1] * self._diag_layers[l, p1] + out[:, p2] * self._off_diag_layers[l, p2]
        return out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._diag_layers is not None and self._off_diag_layers is not None
        assert self._inputs is not None and self._gam_psl is not None
        assert self._ipsl is not None and self._epsl is not None
        assert self._s11 is not None and self._s22 is not None and self._s12 is not None and self._s21 is not None

        g_diag_layers = np.empty_like(self._diag_layers)
        g_off_diag_layers = np.empty_like(self._off_diag_layers)
        g = grad_out
        for l in range(self.num_layers - 1, -1, -1):
            gw = g[:, self.bwd_p1[l]]
            gw_pair = g[:, self.bwd_p2[l]]
            u_conj = np.conj(self._u_cache[l])
            g_diag_layers[l] = np.sum(gw * u_conj, axis=0)
            g_off_diag_layers[l] = np.sum(gw_pair * u_conj, axis=0)
            g = gw * np.conj(self._diag_layers[l]) + gw_pair * np.conj(self._off_diag_layers[l])

        y0 = self._inputs * self._gam_psl
        g_gamma_eff = np.sum(np.real(np.conj(g) * (1j * y0)), axis=0)
        g_in = g * np.conj(self._gam_psl)

        g_diag = g_diag_layers.T
        if self.units % 2:
            g_diag = g_diag.copy()
            g_diag[-1, :] = 0.0
        g_off = g_off_diag_layers.T
        epsl = self._epsl
        epsl_p1 = np.roll(epsl, 1, axis=0)

        d_epsl = g_diag * np.conj((self._s11 + self._s22) * 0.5) + np.roll(
            g_off * np.conj((self._s21 + self._s12) * 0.5), -1, axis=0
        )
        g_ext_shifts = np.real(d_epsl * np.conj(1j * epsl))
        if self.units % 2:
            g_phi_eff = g_ext_shifts[:-1:2].T * self.mask
        else:
            g_phi_eff = g_ext_shifts[::2].T * self.mask

        g_s11 = 0.5 * g_diag * np.conj(epsl)
        g_s21 = 0.5 * g_off * np.conj(epsl_p1)
        g_s22_unr = np.roll(g_s11, -1, axis=0)
        g_s12_unr = np.roll(g_s21, -1, axis=0)

        d_ipsl = (
            g_s11 * self.cc
            - g_s22_unr * self.ss
            + g_s12_unr * np.conj(1j * self.cs)
            + g_s21 * np.conj(1j * self.sc)
        )
        d_ipsl_m1 = (
            -g_s11 * self.ss
            + g_s22_unr * self.cc
            + g_s12_unr * np.conj(1j * self.sc)
            + g_s21 * np.conj(1j * self.cs)
        )
        d_ipsl_total = d_ipsl + np.roll(d_ipsl_m1, 1, axis=0)
        g_int_shifts = np.real(d_ipsl_total * np.conj(1j * self._ipsl))
        g_th_sm = 0.5 * (g_int_shifts - np.roll(g_int_shifts, -1, axis=0))
        if self.units % 2:
            g_theta_eff = g_th_sm[:-1:2].T * self.mask
        else:
            g_theta_eff = g_th_sm[::2].T * self.mask

        if self.thermal_xtalk > 0.0:
            self.g_gamma += _apply_adjacent_xtalk(g_gamma_eff, self.thermal_xtalk)
            self.g_phi += _apply_adjacent_xtalk(g_phi_eff, self.thermal_xtalk) * self.mask
            self.g_theta += _apply_adjacent_xtalk(g_theta_eff, self.thermal_xtalk) * self.mask
        else:
            self.g_gamma += g_gamma_eff
            self.g_phi += g_phi_eff
            self.g_theta += g_theta_eff
        return g_in

    def unitary_matrix(self) -> np.ndarray:
        """Return U under row-vector forward convention (V_out = V_in @ U)."""
        return self.forward(np.eye(self.units, dtype=np.complex128))

    def jacobian_matrix(self) -> np.ndarray:
        """Return J = U^T for column-vector Jacobian multiplication (y = J @ x)."""
        return self.unitary_matrix().T
