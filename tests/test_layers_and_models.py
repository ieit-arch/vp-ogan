"""Finite-difference gradient, hardware-link, and YAML config tests for vp_ogan."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vp_ogan.butterfly import ButterflyUnitaryLayer
from vp_ogan.hardware import compute_ppa_table, physical_forward_full_link
from vp_ogan.layers import RealImagBiasLayer, RealImagTanhLayer, RealImagVPScalingLayer
from vp_ogan.metrics import compute_knn_precision_recall
from vp_ogan.models import (
    Discriminator,
    MLPGenerator,
    VPOGANGenerator,
    wasserstein_linear_forward_backward,
)
from vp_ogan.neurophox_rm import NeurophoxRMTorch


def _check_complex_layer_grads(layer: Any, shape: tuple[int, int], rng: np.random.Generator) -> None:
    eps = 1e-6
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def loss_fn(inp: np.ndarray) -> float:
        return float(np.real(np.sum(np.conj(w) * layer.forward(inp))))

    for _, g in layer.parameters():
        g.fill(0.0)
    _ = layer.forward(x)
    g_in = layer.backward(w)

    num_gin = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        dr = (loss_fn(xp) - loss_fn(xm)) / (2.0 * eps)
        xp = x.copy(); xp[idx] += 1j * eps
        xm = x.copy(); xm[idx] -= 1j * eps
        di = (loss_fn(xp) - loss_fn(xm)) / (2.0 * eps)
        num_gin[idx] = dr + 1j * di
    assert np.max(np.abs(g_in - num_gin)) < 1e-6

    for p, g in layer.parameters():
        g_copy = g.copy()
        for fi in np.linspace(0, p.size - 1, min(p.size, 15), dtype=int):
            idx = np.unravel_index(fi, p.shape)
            orig = p[idx]
            p[idx] = orig + eps
            lp = loss_fn(x)
            p[idx] = orig - eps
            lm = loss_fn(x)
            p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            assert abs(g_copy[idx] - num_g) < 1e-6


def test_vp_scaling_conservation_bounds_and_grad() -> None:
    rng = np.random.default_rng(1)
    vp = RealImagVPScalingLayer(dim=8, rng=rng, trainable=True, max_log_scale=2.5)
    # Drive log_scale to extreme values and verify Paper Eq. (3) bounds hold strictly
    vp.log_scale = rng.uniform(-50.0, 50.0, size=vp.log_scale.shape)
    s_hat = vp.full_log_scale
    gains = vp.gains
    assert abs(float(np.sum(s_hat))) < 1e-13
    assert abs(float(np.prod(gains)) - 1.0) < 1e-12
    assert float(np.max(np.abs(s_hat))) <= 2.0 * vp.max_log_scale + 1e-12

    vp_grad = RealImagVPScalingLayer(dim=6, rng=rng, trainable=True, max_log_scale=2.5)
    _check_complex_layer_grads(vp_grad, (3, 6), rng)


def test_bias_tanh_butterfly_and_clements_grads() -> None:
    rng = np.random.default_rng(2)
    bias = RealImagBiasLayer(dim=6, trainable=True, bias_max=1.5)
    bias.real_bias[:] = rng.normal(0.0, 0.5, size=6)
    bias.imag_bias[:] = rng.normal(0.0, 0.5, size=6)
    _check_complex_layer_grads(bias, (3, 6), rng)
    _check_complex_layer_grads(RealImagTanhLayer(), (3, 6), rng)
    _check_complex_layer_grads(ButterflyUnitaryLayer(8, rng=rng, bs_error=0.0), (3, 8), rng)
    _check_complex_layer_grads(ButterflyUnitaryLayer(8, rng=rng, bs_error=0.05), (3, 8), rng)
    _check_complex_layer_grads(NeurophoxRMTorch(7, num_layers=7, bs_error=0.05, rng=rng), (3, 7), rng)


@pytest.mark.parametrize("mesh_type", ["clements", "butterfly"])
@pytest.mark.parametrize("readout_mode,out_act", [("intensity", "none"), ("balanced", "sigmoid"), ("intensity", "clamp")])
def test_vp_ogan_generator_grads(mesh_type: str, readout_mode: str, out_act: str) -> None:
    rng = np.random.default_rng(3)
    gen = VPOGANGenerator(
        latent_dim=4,
        optical_dim=8,
        output_dim=2,
        layers=2,
        mesh_type=mesh_type,
        readout_mode=readout_mode,
        output_activation=out_act,
        use_out_bias=(out_act == "sigmoid"),
        final_bias=True,
        seed=17,
    )
    z = rng.uniform(-1.5, 1.5, size=(4, 4))
    w = rng.standard_normal((4, 2))
    eps = 1e-6

    for _, g in gen.parameters():
        g.fill(0.0)
    _ = gen.forward(z)
    gz = gen.backward(w)

    num_gz = np.zeros_like(z)
    for idx in np.ndindex(z.shape):
        zp = z.copy(); zp[idx] += eps
        zm = z.copy(); zm[idx] -= eps
        num_gz[idx] = np.sum(w * (gen.forward(zp) - gen.forward(zm))) / (2.0 * eps)
    assert np.max(np.abs(gz - num_gz)) < 1e-5

    for p, g in gen.parameters():
        g_copy = g.copy()
        for fi in np.linspace(0, p.size - 1, min(p.size, 8), dtype=int):
            idx = np.unravel_index(fi, p.shape)
            orig = p[idx]
            p[idx] = orig + eps
            lp = float(np.sum(w * gen.forward(z)))
            p[idx] = orig - eps
            lm = float(np.sum(w * gen.forward(z)))
            p[idx] = orig
            assert abs(g_copy[idx] - (lp - lm) / (2.0 * eps)) < 1e-5


def test_mlp_generator_ortho_reg_grad() -> None:
    rng = np.random.default_rng(5)
    mlp = MLPGenerator(
        input_dim=4,
        hidden_dim=6,
        num_hidden_layers=3,
        output_dim=2,
        ortho_reg_beta=0.1,
        output_activation="sigmoid",
        seed=9,
    )
    z = rng.standard_normal((4, 4))
    w = rng.standard_normal((4, 2))
    eps = 1e-6

    for _, g in mlp.parameters():
        g.fill(0.0)
    _ = mlp.forward(z)
    _ = mlp.backward(w)

    def total_loss() -> float:
        val = float(np.sum(w * mlp.forward(z)))
        for wm in mlp.weights[:-1]:
            if wm.shape[0] == wm.shape[1]:
                diff = wm.T @ wm - np.eye(wm.shape[0])
                val += 0.1 * float(np.sum(diff * diff))
        return val

    for p, g in mlp.parameters():
        g_copy = g.copy()
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + eps
            lp = total_loss()
            p[idx] = orig - eps
            lm = total_loss()
            p[idx] = orig
            assert abs(g_copy[idx] - (lp - lm) / (2.0 * eps)) < 1e-5


@pytest.mark.parametrize("spectral_norm,r1_gamma", [(False, 2.5), (True, 0.0), (True, 2.5)])
def test_discriminator_exact_sn_and_r1_grads(spectral_norm: bool, r1_gamma: float) -> None:
    rng = np.random.default_rng(7)
    disc = Discriminator(input_dim=4, hidden_dim=8, spectral_norm=spectral_norm, seed=13)
    x = rng.standard_normal((5, 4))
    w = rng.standard_normal((5, 1))
    eps = 1e-6

    # Warm up power iteration once, then hold u fixed for finite-diff check (matching PyTorch autograd)
    _ = disc.forward(x, update_sn=True)

    for _, g in disc.parameters():
        g.fill(0.0)
    _ = disc.forward(x, update_sn=False)
    _ = disc.backward(w, accumulate_params=True)
    if r1_gamma > 0.0:
        _ = disc.add_r1_gradient_penalty(x, r1_gamma, update_sn=False)

    def loss_fn() -> float:
        val = float(np.sum(w * disc.forward(x, update_sn=False)))
        if r1_gamma > 0.0:
            q2 = disc._m2 * disc._w3_eff.T
            q1 = disc._m1 * (q2 @ disc._w2_eff.T)
            dx = q1 @ disc._w1_eff.T
            val += 0.5 * r1_gamma * float(np.mean(np.sum(dx * dx, axis=1)))
        return val

    for p, g in disc.parameters():
        g_copy = g.copy()
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + eps
            lp = loss_fn()
            p[idx] = orig - eps
            lm = loss_fn()
            p[idx] = orig
            assert abs(g_copy[idx] - (lp - lm) / (2.0 * eps)) < 1e-5


@pytest.mark.parametrize("mesh_type", ["clements", "butterfly"])
def test_hardware_full_link_restores_params_and_clean_limit(mesh_type: str) -> None:
    rng = np.random.default_rng(19)
    gen = VPOGANGenerator(latent_dim=4, optical_dim=8, output_dim=2, layers=2, mesh_type=mesh_type, seed=21)
    z = rng.standard_normal((16, 4))

    orig_snapshots = [p.copy() for p, _ in gen.parameters()]
    clean_out = gen.forward(z)

    # Zero-noise FP64 limit without O-E-O noise must match clean forward exactly
    ideal_hw_out = physical_forward_full_link(
        gen,
        z,
        phase_bits=None,
        vp_bits=None,
        in_dac_bits=None,
        bs_error=0.0,
        phase_noise_std=0.0,
        thermal_xtalk=0.0,
        adc_bits=None,
        include_oeo_noise=False,
        rng=np.random.default_rng(0),
    )
    assert np.max(np.abs(ideal_hw_out - clean_out)) < 1e-12

    # Perturbed hardware call must change output AND restore all original parameters
    noisy_hw_out = physical_forward_full_link(
        gen,
        z,
        phase_bits=6,
        vp_bits=6,
        in_dac_bits=6,
        bs_error=0.02,
        phase_noise_std=0.02,
        thermal_xtalk=0.02,
        adc_bits=8,
        include_oeo_noise=True,
        rng=np.random.default_rng(1),
    )
    assert np.max(np.abs(noisy_hw_out - clean_out)) > 1e-4

    for orig, (cur, _) in zip(orig_snapshots, gen.parameters()):
        assert np.array_equal(orig, cur)


def test_all_configs_use_latent_dim_4_and_full_depth() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    expected = {"mog_8.yaml", "mog_25.yaml", "mnist_8x8.yaml", "mnist_16x16.yaml"}
    found = {p.name for p in cfg_dir.glob("*.yaml")}
    assert expected.issubset(found)

    for name in expected:
        cfg = yaml.safe_load((cfg_dir / name).read_text())
        assert cfg["latent"]["dim"] == 4, f"{name} latent.dim must be 4"
        assert cfg["latent"]["distribution"] == "normal", f"{name} latent.distribution must be normal"
        g = cfg["generator"]
        if g["mesh_type"] == "clements":
            assert g["num_mzi_layers"] == g["optical_dim"], f"{name} Clements must be full depth"


def test_rmtorch_in_situ_bs_and_xtalk_gradient() -> None:
    rng = np.random.default_rng(123)
    layer = NeurophoxRMTorch(units=6, num_layers=6, bs_error=0.015, thermal_xtalk=0.005, rng=rng)
    _check_complex_layer_grads(layer, (3, 6), rng)


@pytest.mark.parametrize("spectral_norm", [False, True])
def test_discriminator_wgan_gp_grads(spectral_norm: bool) -> None:
    rng = np.random.default_rng(31)
    disc = Discriminator(input_dim=4, hidden_dim=8, spectral_norm=spectral_norm, seed=17)
    x_real = rng.standard_normal((5, 4))
    x_fake = rng.standard_normal((5, 4))
    eps_interp = rng.uniform(0.05, 0.95, size=(5, 1))
    lambda_gp = 10.0
    eps = 1e-6

    # Warm up power iteration once if SN is enabled, then hold u fixed during finite-diff check
    _ = disc.forward(x_real, update_sn=True)

    for _, g in disc.parameters():
        g.fill(0.0)
    _, grad_r = wasserstein_linear_forward_backward(disc.forward(x_real, update_sn=False), -1.0)
    disc.backward(grad_r, accumulate_params=True)
    _, grad_f = wasserstein_linear_forward_backward(disc.forward(x_fake, update_sn=False), +1.0)
    disc.backward(grad_f, accumulate_params=True)
    _ = disc.add_wgan_gp_penalty(
        x_real,
        x_fake,
        lambda_gp=lambda_gp,
        eps_interp=eps_interp,
        update_sn=False,
    )

    x_hat = eps_interp * x_real + (1.0 - eps_interp) * x_fake

    def total_loss() -> float:
        l_real = -float(np.mean(disc.forward(x_real, update_sn=False)))
        l_fake = float(np.mean(disc.forward(x_fake, update_sn=False)))
        _ = disc.forward(x_hat, update_sn=False)
        q2 = disc._m2 * disc._w3_eff.T
        q1 = disc._m1 * (q2 @ disc._w2_eff.T)
        dx = q1 @ disc._w1_eff.T
        norms = np.sqrt(np.sum(dx * dx, axis=1) + 1e-24)
        l_gp = lambda_gp * float(np.mean((norms - 1.0) ** 2))
        return l_real + l_fake + l_gp

    for p, g in disc.parameters():
        g_copy = g.copy()
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + eps
            lp = total_loss()
            p[idx] = orig - eps
            lm = total_loss()
            p[idx] = orig
            assert abs(g_copy[idx] - (lp - lm) / (2.0 * eps)) < 1e-5


def test_per_sample_trunk_sv_matches_finite_diff() -> None:
    rng = np.random.default_rng(43)
    z_probe = rng.uniform(-1.2, 1.2, size=(6, 4))
    eps = 1e-6

    # VPOGANGenerator trunk SV check
    vp = VPOGANGenerator(
        latent_dim=4,
        optical_dim=6,
        output_dim=2,
        layers=3,
        mesh_type="clements",
        final_vp=True,
        final_bias=True,
        final_activation=False,
        seed=11,
    )
    _, sv_full_mean = vp.compute_trunk_sv(z_probe)
    details_vp = vp.compute_trunk_sv_detailed(z_probe)
    assert np.allclose(sv_full_mean, details_vp["sv_full_mean"])

    # Finite-difference Jacobian of forward_trunk w.r.t. realified x^(0) in R^{2N}
    dim2 = 2 * vp.optical_dim
    x0_r = rng.normal(0.0, 0.2, size=(6, dim2))
    # Match forward() activations at x0_r by calling forward_trunk on complexified x0_r
    x0_c = x0_r[:, : vp.optical_dim] + 1j * x0_r[:, vp.optical_dim :]
    _ = vp.forward_trunk(x0_c)
    # Recompute exact per-sample trunk matrix via forward_trunk finite differences at z_probe injection
    x0_inj = np.zeros((6, vp.optical_dim), dtype=np.complex128)
    eff_scale = float(np.clip(vp.input_scale[0], 0.5, 50.0))
    x0_inj[:, :4] = z_probe * eff_scale
    sv_fd_trunk = []
    for b in range(6):
        jac_b = np.zeros((dim2, dim2), dtype=np.float64)
        xb = x0_inj[b : b + 1]
        for k in range(dim2):
            delta = np.zeros((1, vp.optical_dim), dtype=np.complex128)
            if k < vp.optical_dim:
                delta[0, k] = eps
            else:
                delta[0, k - vp.optical_dim] = 1j * eps
            yp = vp.forward_trunk(xb + delta)[0]
            ym = vp.forward_trunk(xb - delta)[0]
            yp_r = np.concatenate([yp.real, yp.imag])
            ym_r = np.concatenate([ym.real, ym.imag])
            jac_b[:, k] = (yp_r - ym_r) / (2.0 * eps)
        sv_fd_trunk.append(np.linalg.svd(jac_b, compute_uv=False))
    assert np.max(np.abs(sv_full_mean - np.mean(sv_fd_trunk, axis=0))) < 1e-5

    # Submanifold Jacobian check d(trunk)/dz
    sv_fd_sub = []
    for b in range(6):
        jac_sub = np.zeros((dim2, 4), dtype=np.float64)
        zb = z_probe[b : b + 1]
        for k in range(4):
            zp = zb.copy(); zp[0, k] += eps
            zm = zb.copy(); zm[0, k] -= eps
            xp = np.zeros((1, vp.optical_dim), dtype=np.complex128); xp[:, :4] = zp * eff_scale
            xm = np.zeros((1, vp.optical_dim), dtype=np.complex128); xm[:, :4] = zm * eff_scale
            yp = vp.forward_trunk(xp)[0]
            ym = vp.forward_trunk(xm)[0]
            yp_r = np.concatenate([yp.real, yp.imag])
            ym_r = np.concatenate([ym.real, ym.imag])
            jac_sub[:, k] = (yp_r - ym_r) / (2.0 * eps)
        sv_fd_sub.append(np.linalg.svd(jac_sub, compute_uv=False))
    assert np.max(np.abs(details_vp["sv_sub_mean"] - np.mean(sv_fd_sub, axis=0))) < 1e-5

    # MLPGenerator trunk SV check (layers 1..L-1)
    mlp = MLPGenerator(input_dim=4, hidden_dim=6, num_hidden_layers=3, output_dim=2, seed=19)
    sv_mlp_mean = mlp.compute_trunk_sv(z_probe)
    details_mlp = mlp.compute_trunk_sv_detailed(z_probe)
    assert np.allclose(sv_mlp_mean, details_mlp["sv_trunk_mean"])

    def mlp_from_h0(h0: np.ndarray) -> np.ndarray:
        h = h0
        for i in range(1, mlp.num_hidden_layers):
            u = h @ mlp.weights[i] + mlp.biases[i]
            h = np.where(u >= 0.0, u, mlp.negative_slope * u)
        return h

    _ = mlp.forward(z_probe)
    h0_batch = mlp._acts[1]
    sv_fd_mlp = []
    for b in range(6):
        jac_m = np.zeros((6, 6), dtype=np.float64)
        hb = h0_batch[b : b + 1]
        for k in range(6):
            hp = hb.copy(); hp[0, k] += eps
            hm = hb.copy(); hm[0, k] -= eps
            jac_m[:, k] = (mlp_from_h0(hp)[0] - mlp_from_h0(hm)[0]) / (2.0 * eps)
        sv_fd_mlp.append(np.linalg.svd(jac_m, compute_uv=False))
    assert np.max(np.abs(sv_mlp_mean - np.mean(sv_fd_mlp, axis=0))) < 1e-5


def test_knn_precision_recall_and_ppa_table() -> None:
    rng = np.random.default_rng(71)
    x_real = rng.standard_normal((40, 8))
    p_id, r_id = compute_knn_precision_recall(x_real, x_real + 1e-6, k=5)
    assert abs(p_id - 1.0) < 1e-12
    assert abs(r_id - 1.0) < 1e-12

    # Collapsed cluster near first real point should have low recall
    x_coll = x_real[:1] + rng.normal(0.0, 1e-3, size=(40, 8))
    _, r_coll = compute_knn_precision_recall(x_real, x_coll, k=5)
    assert r_coll < 0.05

    ppa = compute_ppa_table(latent_dim=4)
    assert len(ppa) == 3
    required_keys = {
        "mzi_per_layer_clements",
        "mzi_per_layer_butterfly",
        "vp_area_overhead_pct",
        "eo_input_reduction_x",
        "eo_input_reduction_vs_real_x",
        "eo_input_reduction_vs_iq_x",
        "il_clements_010_db",
        "il_clements_023_db",
        "il_butterfly_010_db",
        "il_butterfly_023_db",
        "il_butterfly_023_planar_xing_db",
        "area_clements_to_mm2",
        "area_butterfly_to_mm2",
        "area_oeo_periph_mm2",
        "power_clements_to_static_w",
        "power_butterfly_to_static_w",
        "power_pcm_static_w",
        "power_coherent_oeo_w",
        "energy_per_sample_bfly_pcm_pj",
        "latency_clements_ps",
        "latency_butterfly_ps",
        "latency_e2e_clements_ps",
        "latency_e2e_butterfly_ps",
    }
    for row in ppa:
        assert required_keys.issubset(row.keys())
    assert ppa[-1]["N"] == 512
    assert ppa[-1]["il_butterfly_023_planar_xing_db"] < 20.0
