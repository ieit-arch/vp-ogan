"""Full-link silicon-photonics hardware simulation and PPA scaling models.

Operates directly on full-depth `NeurophoxRMTorch` (all N stages) or
`ButterflyUnitaryLayer` (all log2(N) stages) with zero unperturbed surrogate `U_base`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .butterfly import ButterflyUnitaryLayer
from .layers import RealImagVPScalingLayer
from .models import VPOGANGenerator
from .neurophox_rm import NeurophoxRMTorch


def quantize_array(arr: np.ndarray, bits: int | None, vmin: float, vmax: float) -> np.ndarray:
    if bits is None:
        return arr
    levels = (1 << int(bits)) - 1
    clipped = np.clip(arr, vmin, vmax)
    q = np.round((clipped - vmin) / (vmax - vmin) * levels) / levels
    return q * (vmax - vmin) + vmin


def apply_thermal_crosstalk(
    phases: np.ndarray,
    alpha: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    if alpha <= 0.0:
        return phases
    out = phases.copy()
    if phases.ndim == 2 and phases.shape[1] > 1:
        out[:, 1:] += alpha * phases[:, :-1]
        out[:, :-1] += alpha * phases[:, 1:]
    elif phases.ndim == 1 and phases.size > 1:
        out[1:] += alpha * phases[:-1]
        out[:-1] += alpha * phases[1:]
    if mask is not None:
        out = out * mask
    return out


def physical_forward_full_link(
    gen: VPOGANGenerator,
    noise: np.ndarray,
    *,
    phase_bits: int | None = None,
    vp_bits: int | None = None,
    in_dac_bits: int | None = None,
    bs_error: float | None = 0.015,
    phase_noise_std: float = 0.015,
    thermal_xtalk: float = 0.005,
    il_per_mzi_db: float = 0.10,
    p_laser_dbm: float = 10.0,
    bandwidth_hz: float = 10e9,
    responsivity: float = 0.85,
    rin_dbc_hz: float = -140.0,
    adc_bits: int | None = 8,
    include_oeo_noise: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Evaluate trained VPOGANGenerator under full-link photonic hardware impairments."""
    if rng is None:
        rng = np.random.default_rng(0)

    q_e = 1.602176634e-19
    k_b = 1.380649e-23
    temp_k = 300.0
    r_load = 50.0
    noise_figure = 2.0

    p_laser_w = 1e-3 * (10.0 ** (p_laser_dbm / 10.0))
    rin_rel_std = math.sqrt((10.0 ** (rin_dbc_hz / 10.0)) * bandwidth_hz) if include_oeo_noise else 0.0

    n_modes = gen.optical_dim
    n_stages = gen.mesh_layers[0].num_layers if gen.mesh_layers else n_modes
    layer_il_db = il_per_mzi_db * n_stages + 1.5
    p_rx_ref_w = p_laser_w * (10.0 ** (-layer_il_db / 10.0))

    i_sig_ref = responsivity * p_rx_ref_w
    var_shot = 2.0 * q_e * i_sig_ref * bandwidth_hz
    var_th = (4.0 * k_b * temp_k * bandwidth_hz * noise_figure) / r_load
    snr_linear = (i_sig_ref ** 2) / max(var_shot + var_th, 1e-30)
    oeo_noise_std = (1.0 / math.sqrt(max(snr_linear, 1e-6))) if include_oeo_noise else 0.0

    z_in = quantize_array(noise, in_dac_bits, -3.5, 3.5)
    if rin_rel_std > 0.0:
        z_in = z_in * (1.0 + rng.normal(0.0, rin_rel_std, size=z_in.shape))
    bsz, d = z_in.shape
    field = np.zeros((bsz, n_modes), dtype=np.complex128)
    eff_scale = float(np.clip(gen.input_scale[0], 0.5, 50.0))
    field[:, :d] = z_in * eff_scale

    orig_rm: list[tuple[Any, ...]] = []
    orig_bf: list[tuple[Any, ...]] = []
    orig_vp: list[tuple[RealImagVPScalingLayer, np.ndarray]] = []

    for mod in gen.modules:
        if isinstance(mod, NeurophoxRMTorch):
            orig_rm.append(
                (
                    mod,
                    mod.theta.copy(),
                    mod.phi.copy(),
                    mod.gamma.copy(),
                    mod.bs_error,
                    mod.thermal_xtalk,
                    mod.cc.copy(),
                    mod.cs.copy(),
                    mod.sc.copy(),
                    mod.ss.copy(),
                )
            )
            mod.thermal_xtalk = 0.0
            th_q = quantize_array(mod.theta % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)
            ph_q = quantize_array(mod.phi % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)
            ga_q = quantize_array(mod.gamma % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)

            th_xt = apply_thermal_crosstalk(th_q, thermal_xtalk, mask=mod.mask)
            ph_xt = apply_thermal_crosstalk(ph_q, thermal_xtalk, mask=mod.mask)
            ga_xt = apply_thermal_crosstalk(ga_q, thermal_xtalk)

            if phase_noise_std > 0.0:
                th_xt = th_xt + rng.normal(0.0, phase_noise_std, size=th_xt.shape) * mod.mask
                ph_xt = ph_xt + rng.normal(0.0, phase_noise_std, size=ph_xt.shape) * mod.mask
                ga_xt = ga_xt + rng.normal(0.0, phase_noise_std, size=ga_xt.shape)

            mod.theta = th_xt
            mod.phi = ph_xt
            mod.gamma = ga_xt
            if bs_error is not None:
                mod.set_bs_error(bs_error, rng=rng)
        elif isinstance(mod, ButterflyUnitaryLayer):
            orig_bf.append(
                (
                    mod,
                    mod.theta.copy(),
                    mod.phi.copy(),
                    mod.gamma.copy(),
                    mod.bs_error,
                    mod.bs_offset.copy(),
                )
            )
            th_q = quantize_array(mod.theta % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)
            ph_q = quantize_array(mod.phi % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)
            ga_q = quantize_array(mod.gamma % (2 * np.pi), phase_bits, 0.0, 2 * np.pi)

            th_xt = apply_thermal_crosstalk(th_q, thermal_xtalk)
            ph_xt = apply_thermal_crosstalk(ph_q, thermal_xtalk)
            ga_xt = apply_thermal_crosstalk(ga_q, thermal_xtalk)

            if phase_noise_std > 0.0:
                th_xt = th_xt + rng.normal(0.0, phase_noise_std, size=th_xt.shape)
                ph_xt = ph_xt + rng.normal(0.0, phase_noise_std, size=ph_xt.shape)
                ga_xt = ga_xt + rng.normal(0.0, phase_noise_std, size=ga_xt.shape)

            mod.theta = th_xt
            mod.phi = ph_xt
            mod.gamma = ga_xt
            if bs_error is not None:
                mod.set_bs_error(bs_error, rng=rng)
        elif isinstance(mod, RealImagVPScalingLayer):
            orig_vp.append((mod, mod.log_scale.copy()))
            mod.log_scale = quantize_array(mod.log_scale, vp_bits, -mod.max_log_scale, mod.max_log_scale)

    try:
        ends_with_vp = isinstance(gen.modules[-1], RealImagVPScalingLayer) if gen.modules else False
        for mod in gen.modules:
            field = mod.forward(field)
            if isinstance(mod, RealImagVPScalingLayer) and include_oeo_noise:
                rms = float(np.sqrt(np.mean(np.abs(field) ** 2)) + 1e-12)
                if oeo_noise_std > 0.0:
                    n_std = rms * oeo_noise_std
                    field = field + (
                        rng.normal(0.0, n_std, size=field.shape)
                        + 1j * rng.normal(0.0, n_std, size=field.shape)
                    )
                if adc_bits is not None:
                    lim = max(4.0 * rms, 1.0)
                    field = quantize_array(field.real, adc_bits, -lim, lim) + 1j * quantize_array(
                        field.imag, adc_bits, -lim, lim
                    )

        if include_oeo_noise and not ends_with_vp:
            rms = float(np.sqrt(np.mean(np.abs(field) ** 2)) + 1e-12)
            if oeo_noise_std > 0.0:
                n_std = rms * oeo_noise_std
                field = field + (
                    rng.normal(0.0, n_std, size=field.shape)
                    + 1j * rng.normal(0.0, n_std, size=field.shape)
                )
            if adc_bits is not None:
                lim = max(4.0 * rms, 1.0)
                field = quantize_array(field.real, adc_bits, -lim, lim) + 1j * quantize_array(
                    field.imag, adc_bits, -lim, lim
                )

        out = gen._apply_readout(field)
    finally:
        for mod, th, ph, ga, bse, nxt, cc, cs, sc, ss in orig_rm:
            mod.theta, mod.phi, mod.gamma, mod.bs_error, mod.thermal_xtalk = th, ph, ga, bse, nxt
            mod.cc, mod.cs, mod.sc, mod.ss = cc, cs, sc, ss
        for mod, th, ph, ga, bse, bso in orig_bf:
            mod.theta, mod.phi, mod.gamma, mod.bs_error, mod.bs_offset = th, ph, ga, bse, bso
        for mod, ls in orig_vp:
            mod.log_scale = ls

    return out


def compute_ppa_table(latent_dim: int = 4) -> list[dict[str, Any]]:
    """Compute closed multi-layer photonic link budget and coherent I/Q O-E-O PPA scaling across N=32, 128, 512."""
    ppa_rows = []
    for n_m, layers_m, task_lbl in [
        (32, 4, "25MoG (N=32, 4L)"),
        (128, 3, "MNIST 8x8 (N=128, 3L)"),
        (512, 3, "MNIST 16x16 (N=512, 3L)"),
    ]:
        log2_n = math.log2(n_m)
        mzi_per_layer_clem = n_m * (n_m - 1) // 2
        mzi_per_layer_bfly = int((n_m // 2) * log2_n)
        ps_clem_total = layers_m * (2 * mzi_per_layer_clem + n_m)
        ps_bfly_total = layers_m * (2 * mzi_per_layer_bfly + n_m)
        vp_per_layer = 2 * n_m
        vp_overhead_pct = 100.0 * vp_per_layer / (2 * mzi_per_layer_clem)
        eo_reduction_vs_real_x = n_m / float(latent_dim)
        eo_reduction_x = (2 * n_m) / float(latent_dim)
        il_clem_010 = 0.10 * n_m + 1.5
        il_clem_023 = 0.23 * n_m + 1.5
        il_bfly_010 = 0.10 * log2_n + 1.5
        il_bfly_023 = 0.23 * log2_n + 1.5
        il_bfly_023_planar_xing = il_bfly_023 + 0.02 * (n_m - 1 - log2_n)

        area_clem_to_mm2 = ps_clem_total * 2000e-6
        area_clem_pcm_mm2 = ps_clem_total * 900e-6
        area_bfly_to_mm2 = ps_bfly_total * 2000e-6
        area_bfly_pcm_mm2 = ps_bfly_total * 900e-6
        area_oeo_periph_mm2 = (latent_dim * 0.004) + ((layers_m - 1) * n_m * 0.008) + (n_m * 0.002)
        area_total_clem_to_mm2 = area_clem_to_mm2 + area_oeo_periph_mm2
        area_total_clem_pcm_mm2 = area_clem_pcm_mm2 + area_oeo_periph_mm2
        area_total_bfly_to_mm2 = area_bfly_to_mm2 + area_oeo_periph_mm2
        area_total_bfly_pcm_mm2 = area_bfly_pcm_mm2 + area_oeo_periph_mm2

        lat_clem_ps = 0.5 * n_m
        lat_bfly_ps = 0.5 * log2_n

        power_clements_to_static_w = ps_clem_total * 0.025
        power_butterfly_to_static_w = ps_bfly_total * 0.025
        power_elec_oeo_w = (latent_dim * 5.0e-3) + ((layers_m - 1) * n_m * 8.0e-3) + (n_m * 2.5e-3)
        power_laser_lo_w = (
            (latent_dim * 1.0e-3) + ((layers_m - 1) * n_m * 0.5e-3) + (layers_m * n_m * 1.0e-3)
        ) / 0.15
        power_coherent_oeo_w = power_elec_oeo_w + power_laser_lo_w
        energy_per_sample_bfly_pcm_pj = power_coherent_oeo_w * 100.0
        latency_e2e_clements_ps = layers_m * lat_clem_ps + (layers_m - 1) * 100.0 + 50.0
        latency_e2e_butterfly_ps = layers_m * lat_bfly_ps + (layers_m - 1) * 100.0 + 50.0

        ppa_rows.append(
            {
                "task": task_lbl,
                "N": n_m,
                "layers": layers_m,
                "mzi_per_layer_clements": mzi_per_layer_clem,
                "mzi_per_layer_butterfly": mzi_per_layer_bfly,
                "ps_total_clements": ps_clem_total,
                "ps_total_butterfly": ps_bfly_total,
                "vp_channels_per_layer": vp_per_layer,
                "vp_area_overhead_pct": round(vp_overhead_pct, 2),
                "eo_input_reduction_vs_real_x": round(eo_reduction_vs_real_x, 1),
                "eo_input_reduction_vs_iq_x": round(eo_reduction_x, 1),
                "eo_input_reduction_x": round(eo_reduction_x, 1),
                "il_clements_010_db": round(il_clem_010, 1),
                "il_clements_023_db": round(il_clem_023, 1),
                "il_butterfly_010_db": round(il_bfly_010, 1),
                "il_butterfly_023_db": round(il_bfly_023, 1),
                "il_butterfly_023_planar_xing_db": round(il_bfly_023_planar_xing, 1),
                "area_clements_to_mm2": round(area_clem_to_mm2, 2),
                "area_clements_pcm_mm2": round(area_clem_pcm_mm2, 2),
                "area_butterfly_to_mm2": round(area_bfly_to_mm2, 2),
                "area_butterfly_pcm_mm2": round(area_bfly_pcm_mm2, 2),
                "area_oeo_periph_mm2": round(area_oeo_periph_mm2, 2),
                "area_total_clem_to_mm2": round(area_total_clem_to_mm2, 2),
                "area_total_clem_pcm_mm2": round(area_total_clem_pcm_mm2, 2),
                "area_total_bfly_to_mm2": round(area_total_bfly_to_mm2, 2),
                "area_total_bfly_pcm_mm2": round(area_total_bfly_pcm_mm2, 2),
                "power_clements_to_static_w": round(power_clements_to_static_w, 2),
                "power_butterfly_to_static_w": round(power_butterfly_to_static_w, 2),
                "power_pcm_static_w": 0.0,
                "power_elec_oeo_w": round(power_elec_oeo_w, 3),
                "power_laser_lo_w": round(power_laser_lo_w, 3),
                "power_coherent_oeo_w": round(power_coherent_oeo_w, 3),
                "energy_per_sample_bfly_pcm_pj": round(energy_per_sample_bfly_pcm_pj, 1),
                "latency_clements_ps": round(lat_clem_ps, 1),
                "latency_butterfly_ps": round(lat_bfly_ps, 1),
                "latency_e2e_clements_ps": round(latency_e2e_clements_ps, 1),
                "latency_e2e_butterfly_ps": round(latency_e2e_butterfly_ps, 1),
            }
        )
    return ppa_rows
