"""Section 3.1 Experimental Suite (Full-Depth Clements, 5-Seed Gaussian Prior):
- 8MoG Main Baseline (B=64, H_D=64, LR=2e-4, matching mog_8.yaml)
- 8MoG CLT Gaussianization Ablation (B=128, H_D=128, LR=4e-4, d_z in {32, 8, 4})
- 25MoG 5x5 Grid Comparison (MLP vs Pure Unitary OGAN w/o VP vs VP-OGAN, d_z=4)
- Per-Sample Exact Jacobian Singular Value Spectrum & RealImagVPScaling Conservation
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vp_ogan.datasets import (
    get_eight_gaussian_centers,
    get_grid_5x5_centers,
    sample_latent,
    sample_mog,
)
from vp_ogan.layers import AdamOptimizer, RealImagVPScalingLayer
from vp_ogan.metrics import evaluate_mog_samples
from vp_ogan.models import (
    Discriminator,
    MLPGenerator,
    VPOGANGenerator,
    bce_with_logits_forward_backward,
    compute_io_jacobian_svd,
)

OUT_DIR = ROOT / "results" / "sec3_1"
FIG_DIR = ROOT / "figures"
DEFAULT_SEEDS = [42, 142, 242, 342, 442]


def _run_single_experiment(cfg: dict[str, Any]) -> dict[str, Any]:
    task = cfg["task"]
    arch = cfg["arch"]
    dz = int(cfg["dz"])
    bsz = int(cfg["bsz"])
    hd = int(cfg["hd"])
    lr = float(cfg["lr"])
    steps = int(cfg["steps"])
    seed = int(cfg["seed"])
    n_eval = int(cfg["n_eval"])
    latent_dist = str(cfg["latent_dist"])
    record_dynamics = bool(cfg.get("record_dynamics", False))
    record_cov = bool(cfg.get("record_cov", False))

    centers, std = get_eight_gaussian_centers() if task == "8mog" else get_grid_5x5_centers()
    rng = np.random.default_rng(seed)

    if arch == "mlp":
        gen: Any = MLPGenerator(
            input_dim=dz,
            hidden_dim=32,
            num_hidden_layers=4,
            output_dim=2,
            negative_slope=0.01,
            seed=seed,
        )
    else:
        odim = int(cfg["odim"])
        mzi_layers = int(cfg.get("mzi_layers", odim))
        gen = VPOGANGenerator(
            latent_dim=dz,
            optical_dim=odim,
            output_dim=2,
            layers=4,
            mesh_type="clements",
            num_mzi_layers=mzi_layers,
            input_scale_init=float(cfg["input_scale"]),
            input_scale_trainable=(dz < odim),
            vp_scale_trainable=bool(cfg.get("vp_trainable", True)),
            max_log_scale=2.5,
            bias_trainable=bool(cfg.get("bias_trainable", True)),
            bias_max=float(cfg.get("bias_max", 1.5)),
            final_vp=True,
            final_bias=bool(cfg.get("bias_trainable", True)),
            final_activation=False,
            readout_mode="intensity",
            output_activation="none",
            seed=seed,
        )

    disc = Discriminator(input_dim=2, hidden_dim=hd, negative_slope=0.01, seed=seed + 100)
    opt_g = AdamOptimizer(gen.parameters(), lr=lr, beta1=0.5, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=lr, beta1=0.5, beta2=0.999)
    milestones = cfg.get("lr_decay_milestones", [0.55, 0.80])
    decay_gamma = float(cfg.get("lr_decay_gamma", 0.5))
    decay_steps = {int(steps * float(m)) for m in milestones if int(steps * float(m)) > 0}

    eval_rng = np.random.default_rng(2026 + seed)
    z_eval = sample_latent(n_eval, dz, latent_dist, eval_rng)
    z_snap = sample_latent(min(2000, n_eval), dz, latent_dist, np.random.default_rng(777))
    z_probe = sample_latent(min(256, n_eval), dz, latent_dist, np.random.default_rng(888))

    snap_steps = sorted({0, steps // 5, (2 * steps) // 5, (3 * steps) // 5, (4 * steps) // 5, steps})
    svd_steps_set = sorted({0, steps // 2, steps})
    cov_steps_set = sorted({0, steps // 4, steps // 2, (3 * steps) // 4, steps})

    snapshots: dict[int, list[list[float]]] = {}
    svd_steps: dict[int, dict[str, Any]] = {}
    cov_curve: dict[int, int] = {}
    loss_history: list[dict[str, float]] = []

    def _record_svd(step_idx: int) -> None:
        io_sv = compute_io_jacobian_svd(gen, z_probe)
        if arch == "mlp":
            d_sv = gen.compute_trunk_sv_detailed(z_probe)
            t_sv = d_sv["sv_trunk_mean"]
            svd_steps[step_idx] = {
                "trunk_sv": t_sv.tolist(),
                "trunk_sigma_min": float(np.min(t_sv)),
                "io_sigma_min": float(np.mean(io_sv[:, -1])),
                "io_sigma_max": float(np.mean(io_sv[:, 0])),
            }
        else:
            d_sv = gen.compute_trunk_sv_detailed(z_probe)
            sv_lin = d_sv["sv_lin"]
            sv_full = d_sv["sv_full_mean"]
            svd_steps[step_idx] = {
                "linear_trunk_sv": sv_lin[:32].tolist(),
                "full_trunk_sv": sv_full[:32].tolist(),
                "trunk_sigma_min": float(np.min(sv_full)),
                "sub_sigma_min": float(np.min(d_sv["sv_sub_mean"])),
                "linear_det_abs": float(np.prod(sv_lin)),
                "io_sigma_min": float(np.mean(io_sv[:, -1])),
                "io_sigma_max": float(np.mean(io_sv[:, 0])),
            }

    t0 = time.perf_counter()
    for step in range(0, steps + 1):
        if record_dynamics and step in snap_steps:
            snapshots[step] = gen.forward(z_snap).tolist()
        if record_dynamics and step in svd_steps_set:
            _record_svd(step)
        if record_cov and step in cov_steps_set:
            ev = evaluate_mog_samples(gen.forward(z_eval), centers, std)
            cov_curve[step] = int(ev["covered_modes"])
        if step == steps:
            break

        if (step + 1) in decay_steps:
            opt_g.lr *= decay_gamma
            opt_d.lr *= decay_gamma

        opt_d.zero_grad()
        xr = sample_mog(centers, std, bsz, rng)
        zf = sample_latent(bsz, dz, latent_dist, rng)
        xf = gen.forward(zf)
        d_lr, gr = bce_with_logits_forward_backward(disc.forward(xr), 1.0)
        disc.backward(0.5 * gr, True)
        d_lf, gf = bce_with_logits_forward_backward(disc.forward(xf), 0.0)
        disc.backward(0.5 * gf, True)
        opt_d.step()

        opt_g.zero_grad()
        zg = sample_latent(bsz, dz, latent_dist, rng)
        xfg = gen.forward(zg)
        g_l, gg = bce_with_logits_forward_backward(disc.forward(xfg), 1.0)
        gen.backward(disc.backward(gg, False))
        opt_g.step()

        if record_dynamics and (step % max(1, steps // 50) == 0 or step == steps - 1):
            loss_history.append({"step": step + 1, "d_loss": 0.5 * (d_lr + d_lf), "g_loss": g_l})

    elapsed = time.perf_counter() - t0
    samples = gen.forward(z_eval)
    metrics = evaluate_mog_samples(samples, centers, std)
    metrics.update(
        {
            "key": cfg["key"],
            "name": cfg["name"],
            "group": cfg["group"],
            "seed": seed,
            "latent_dist": latent_dist,
            "steps": steps,
            "elapsed_s": round(elapsed, 2),
        }
    )

    out: dict[str, Any] = {
        "key": cfg["key"],
        "group": cfg["group"],
        "seed": seed,
        "task": task,
        "metrics": metrics,
        "samples": samples[: min(2500, n_eval)].tolist(),
    }
    if record_dynamics:
        io_sv_final = compute_io_jacobian_svd(gen, z_probe)
        area_factors = np.clip(io_sv_final[:, 0] * io_sv_final[:, 1], 1e-12, None)
        cond = np.log10(np.clip(io_sv_final[:, 0] / np.clip(io_sv_final[:, 1], 1e-12, None), 1.0, None))
        log_vol = np.log10(area_factors)
        out["snapshots"] = snapshots
        out["snap_steps"] = snap_steps
        out["svd_steps"] = svd_steps
        out["loss_history"] = loss_history
        out["log10_cond"] = cond.tolist()
        out["local_area_factors"] = area_factors.tolist()
        out["log10_vol_mean"] = float(np.mean(log_vol))
        if arch != "mlp":
            vp_layers = [m for m in gen.modules if isinstance(m, RealImagVPScalingLayer)]
            all_g = np.concatenate([l.gains for l in vp_layers])
            out["vp_log_sums"] = [float(np.sum(l.full_log_scale)) for l in vp_layers]
            out["vp_gain_products"] = [float(np.prod(l.gains)) for l in vp_layers]
            out["vp_gain_profiles"] = [l.gains.tolist() for l in vp_layers]
            out["vp_db_range"] = float(20.0 * np.log10(np.max(all_g) / max(np.min(all_g), 1e-12)))
    if record_cov:
        out["coverage_curve"] = cov_curve
        out["cov_steps"] = cov_steps_set
    return out


def _normalize_cached_result(res: dict[str, Any]) -> dict[str, Any]:
    for field in ("snapshots", "svd_steps", "coverage_curve"):
        if field in res and isinstance(res[field], dict):
            res[field] = {int(k): v for k, v in res[field].items()}
    return res


def _aggregate_seed_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    ms = [x["metrics"] for x in items]
    fields = [
        ("covered_modes", "covered_modes"),
        ("hq_ratio", "high_quality_ratio_3sigma"),
        ("kl_divergence", "kl_divergence"),
        ("js_divergence", "js_divergence"),
        ("spread", "mean_within_mode_spread"),
    ]
    agg: dict[str, Any] = {
        "key": ms[0]["key"],
        "name": ms[0]["name"],
        "group": ms[0]["group"],
        "n_seeds": len(ms),
        "seeds": [int(m["seed"]) for m in ms],
        "latent_dist": ms[0]["latent_dist"],
        "steps": int(ms[0]["steps"]),
        "per_seed": ms,
    }
    for dst, src in fields:
        vals = np.array([float(m[src]) for m in ms], dtype=np.float64)
        agg[f"{dst}_mean"] = float(np.mean(vals))
        agg[f"{dst}_std"] = float(np.std(vals))
    return agg


def save_summary_and_plot(
    res_by_key_seed: dict[str, list[dict[str, Any]]],
    configs: list[dict[str, Any]],
    seeds: list[int],
    out_dir: Path,
    fig_dir: Path,
    write_summary: bool = True,
) -> None:
    unique_keys: list[str] = []
    seen = set()
    for c in configs:
        if c["key"] not in seen:
            seen.add(c["key"])
            unique_keys.append(c["key"])

    agg_by_key = {k: _aggregate_seed_metrics(res_by_key_seed[k]) for k in unique_keys}
    first_by_key = {k: res_by_key_seed[k][0] for k in unique_keys}

    dyn_mlp = first_by_key["mlp_dz4_h32"]
    dyn_ogan = first_by_key["vp_ogan_dz4_b64"]
    final_step_8 = max(dyn_ogan["svd_steps"].keys())

    if write_summary or not (out_dir / "sec3_1_complete_metrics.json").exists():
        summary = {
            "seeds": seeds,
            "8mog_main_b64": {k: agg_by_key[k] for k in unique_keys if agg_by_key[k]["group"] == "8mog_main"},
            "8mog_clt_b128": {k: agg_by_key[k] for k in unique_keys if agg_by_key[k]["group"] == "8mog_clt"},
            "25mog_results": {k: agg_by_key[k] for k in unique_keys if agg_by_key[k]["group"] == "25mog"},
            "svd_verification": {
                "mlp_step0": dyn_mlp["svd_steps"][0],
                "mlp_final": dyn_mlp["svd_steps"][final_step_8],
                "vp_ogan_step0": dyn_ogan["svd_steps"][0],
                "vp_ogan_final": dyn_ogan["svd_steps"][final_step_8],
                "vp_log_sums": dyn_ogan["vp_log_sums"],
                "vp_gain_products": dyn_ogan["vp_gain_products"],
                "vp_db_range": dyn_ogan["vp_db_range"],
                "mlp_log10_vol_mean": dyn_mlp["log10_vol_mean"],
                "vp_log10_vol_mean": dyn_ogan["log10_vol_mean"],
            },
        }
        (out_dir / "sec3_1_complete_metrics.json").write_text(json.dumps(summary, indent=2))

    rng = np.random.default_rng(2026)
    centers8, std8 = get_eight_gaussian_centers()
    centers25, std25 = get_grid_5x5_centers()

    # Fig 1: 8MoG (2x3) combining main baseline collapse + CLT ablation
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 10.2), dpi=220)
    plt.subplots_adjust(wspace=0.26, hspace=0.34)
    real_8 = sample_mog(centers8, std8, 2000, rng)

    a_mlp4 = agg_by_key["mlp_dz4_h32"]
    a_novp32 = agg_by_key["ogan_no_vp_dz32"]
    a_novp4 = agg_by_key["ogan_no_vp_dz4_n32"]
    a_vp32 = agg_by_key["vp_ogan_dz32_n32"]
    a_vp4 = agg_by_key["vp_ogan_dz4_n32"]

    panels = [
        ("mlp_dz4_h32", a_mlp4, f"(a) Classic MLP (B=64, H=32)\n{a_mlp4['covered_modes_mean']:.1f}/8 Modes (KL={a_mlp4['kl_divergence_mean']:.3f})", "#EF4444"),
        ("ogan_no_vp_dz32", a_novp32, f"(b) Pure Unitary (d_z=32, N=32, w/o VP)\nCLT Cloud (HQ={a_novp32['hq_ratio_mean']*100:.1f}%, KL={a_novp32['kl_divergence_mean']:.3f})", "#D97706"),
        ("ogan_no_vp_dz4_n32", a_novp4, f"(c) Pure Unitary Zero-Padded (d_z=4->32)\nBreaks CLT (HQ={a_novp4['hq_ratio_mean']*100:.1f}%, KL={a_novp4['kl_divergence_mean']:.3f})", "#0F766E"),
        ("vp_ogan_dz32_n32", a_vp32, f"(d) VP-OGAN Full Latent (d_z=32, N=32)\n{a_vp32['covered_modes_mean']:.1f}/8 Modes, Imbalanced (KL={a_vp32['kl_divergence_mean']:.3f})", "#F59E0B"),
        ("vp_ogan_dz4_n32", a_vp4, f"(e) VP-OGAN Zero-Padded (d_z=4->32, Ours)\n{a_vp4['covered_modes_mean']:.1f}/8 Modes, Sharp Spread={a_vp4['spread_mean']:.3f}", "#1D4ED8"),
    ]
    for idx, (k, ag, title, col) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        m = first_by_key[k]["metrics"]
        pts = np.asarray(first_by_key[k]["samples"])
        ax.scatter(real_8[:, 0], real_8[:, 1], s=5, alpha=0.18, color="#9CA3AF", label="Target 8MoG (σ=0.03)")
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.42, color=col, label=f"Gen (HQ={m['high_quality_ratio_3sigma']:.1%}, KL={m['kl_divergence']:.3f})")
        ax.scatter(centers8[:, 0], centers8[:, 1], s=80, marker="+", color="#0F1216", linewidths=1.8)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(r"$x_1$", fontsize=10.0, fontweight="bold")
        ax.set_ylabel(r"$x_2$", fontsize=10.0, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)
        ax.grid(True, alpha=0.25)

    ax = axes[1, 2]
    m_idx = np.arange(1, 9)
    m_mlp4 = first_by_key["mlp_dz4_h32"]["metrics"]
    m_novp32 = first_by_key["ogan_no_vp_dz32"]["metrics"]
    m_vp32 = first_by_key["vp_ogan_dz32_n32"]["metrics"]
    m_vp4 = first_by_key["vp_ogan_dz4_n32"]["metrics"]
    ax.bar(m_idx - 0.30, m_mlp4["mode_fractions"], width=0.20, color="#EF4444", alpha=0.85, label=f"Classic MLP (KL={m_mlp4['kl_divergence']:.3f})")
    ax.bar(m_idx - 0.10, m_novp32["mode_fractions"], width=0.20, color="#D97706", alpha=0.85, label=f"Pure Unitary d_z=32 (KL={m_novp32['kl_divergence']:.3f})")
    ax.bar(m_idx + 0.10, m_vp32["mode_fractions"], width=0.20, color="#F59E0B", alpha=0.85, label=f"VP-OGAN d_z=32 (KL={m_vp32['kl_divergence']:.3f})")
    ax.bar(m_idx + 0.30, m_vp4["mode_fractions"], width=0.20, color="#1D4ED8", alpha=0.90, label=f"VP-OGAN d_z=4->32 (KL={m_vp4['kl_divergence']:.4f})")
    ax.axhline(0.125, color="#0F1216", linestyle="--", linewidth=1.4, label="Ideal Uniform (0.125)")
    ax.set_xticks(m_idx, [f"M{i}" for i in m_idx])
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("8MoG Ring Mode Index (M1–M8)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Sample Fraction per Mode", fontsize=10.0, fontweight="bold")
    ax.set_title("(f) 8MoG Mode Balance: Collapse vs. Uniformity", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(True, alpha=0.25)
    fig.suptitle(f"Section 3.1: 8MoG Ring Baseline & Unitary CLT Gaussianization Ablation ({len(seeds)}-Seed Suite)", fontsize=13.0, fontweight="bold", y=0.98)
    fig.savefig(fig_dir / "sec3_1_fig1_8mog_baseline_and_clt_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: 25MoG (1x3 layout matching paper)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220, constrained_layout=True)
    real_25 = sample_mog(centers25, std25, 2500, rng)
    m25_mlp = first_by_key["mlp_b256_hd128"]["metrics"]
    m25_vp = first_by_key["vp_ogan_b256_hd128"]["metrics"]
    a25_mlp = agg_by_key["mlp_b256_hd128"]
    a25_vp = agg_by_key["vp_ogan_b256_hd128"]

    for ax, key, m, ag_cur, col, title in [
        (axes[0], "mlp_b256_hd128", m25_mlp, a25_mlp, "#C0392B", rf"(a) Classic MLP ($B = 256, H_D = 128$)" + f"\n{a25_mlp['covered_modes_mean']:.1f}±{a25_mlp['covered_modes_std']:.1f}/25 Modes ({len(seeds)} seeds)"),
        (axes[1], "vp_ogan_b256_hd128", m25_vp, a25_vp, "#1D4ED8", rf"(b) VP-OGAN ($B = 256, H_D = 128, d_z = 4 \to 32$)" + f"\n{a25_vp['covered_modes_mean']:.1f}±{a25_vp['covered_modes_std']:.1f}/25 Modes (Spread={a25_vp['spread_mean']:.3f})"),
    ]:
        pts = np.asarray(first_by_key[key]["samples"])
        ax.scatter(real_25[:, 0], real_25[:, 1], s=5, alpha=0.18, color="#9CA3AF", label=r"Target 25MoG ($\sigma=0.025$)")
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.45, color=col, label=f"Gen (HQ={m['high_quality_ratio_3sigma']:.1%}, KL={m['kl_divergence']:.3f})")
        ax.scatter(centers25[:, 0], centers25[:, 1], s=60, marker="+", color="#0F1216", linewidths=1.6)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(r"$x_1$", fontsize=10.2, fontweight="bold")
        ax.set_ylabel(r"$x_2$", fontsize=10.2, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)
        ax.grid(True, alpha=0.25)

    ax = axes[2]
    ranks = np.arange(1, 26)
    ax.plot(ranks, np.sort(m25_mlp["mode_fractions"])[::-1], "s--", color="#D93829", linewidth=2.0, markersize=4.8, label=rf"Classic MLP ({m25_mlp['covered_modes']}/25, KL={m25_mlp['kl_divergence']:.2f})")
    ax.plot(ranks, np.sort(m25_vp["mode_fractions"])[::-1], "o-", color="#1D5B9B", linewidth=2.2, markersize=5.0, label=rf"VP-OGAN ({m25_vp['covered_modes']}/25, KL={m25_vp['kl_divergence']:.3f})")
    ax.axhline(0.04, color="#0F1216", linestyle="--", linewidth=1.3, label="Ideal Uniform (1/25 = 0.040)")
    ax.set_xlabel("Sorted Mode Rank (1 to 25)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Mode Sample Fraction", fontsize=10.2, fontweight="bold")
    ax.set_title("(c) 25MoG Sorted Mode Mass Distribution\n" + r"($B = 256, H_D = 128$ Matched Comparison)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.25)
    fig.suptitle(r"Section 3.1: Matched 25MoG ($5 \times 5$ Grid) Mode Coverage & Distribution Uniformity ($B = 256, H_D = 128$)", fontsize=12.6, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "sec3_1_fig2_25mog_grid_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Exact Per-Sample SVD & Local Area Preservation (1x3 layout matching paper)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=220, constrained_layout=True)
    k_idx = np.arange(1, 33)
    sv_lin = np.asarray(dyn_ogan["svd_steps"][final_step_8]["linear_trunk_sv"])
    sv_full = np.asarray(dyn_ogan["svd_steps"][final_step_8]["full_trunk_sv"])
    sv_mlp = np.asarray(dyn_mlp["svd_steps"][final_step_8]["trunk_sv"])

    ax = axes[0]
    ax.semilogy(k_idx, sv_lin, "o-", color="#1D5B9B", lw=1.8, ms=4.2, label=r"VP-OGAN Linear Trunk ($|\det|\equiv 1$)")
    ax.semilogy(k_idx, sv_full, "d-", color="#007A78", lw=1.8, ms=4.2, label=rf"VP-OGAN Full Trunk w/ $\psi_{{\mathbb{{C}}}}$ ($\sigma_{{\min}}={dyn_ogan['svd_steps'][final_step_8]['trunk_sigma_min']:.2e}$)")
    ax.semilogy(k_idx, np.clip(sv_mlp, 1e-12, None), "s--", color="#D93829", lw=1.8, ms=4.2, label=rf"Classic MLP Trunk ($\sigma_{{\min}}={dyn_mlp['svd_steps'][final_step_8]['trunk_sigma_min']:.1e}$)")
    ax.axhline(1.0, ls=":", color="gray", lw=1.2, label=r"Isometric Reference ($\sigma=1.0$)")
    ax.set_ylim(1e-12, 20.0)
    ax.set_xlabel("Hidden-Trunk Singular Value Index k (1–32)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Singular Value $\sigma_k$ (log scale)", fontsize=10.0, fontweight="bold")
    ax.set_title(f"(a) Per-Sample Trunk SVD Spectrum\n(Step {final_step_8:,}, Matched B=64)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    for li, gp in enumerate(dyn_ogan["vp_gain_profiles"]):
        ax.plot(np.arange(1, len(gp) + 1), gp, lw=1.6, label=rf"Layer {li+1} ($\prod g_k = {dyn_ogan['vp_gain_products'][li]:.6f}$)")
    ax.axhline(1.0, color="#0F1216", ls="--", lw=1.2, label=r"Unit Gain ($g_k = 1.0$)")
    ax.set_xlabel("Optical Quadrature Index k (1–32 Re, 33–64 Im)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(r"Channel Gain $g_k = \exp(\hat{s}_k)$", fontsize=10.0, fontweight="bold")
    ax.set_title(f"(b) Learned Unimodular VP-Scaling Gains\n" + rf"($\prod g_k \equiv 1$, Dynamic Range {dyn_ogan['vp_db_range']:.1f} dB)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    area_vp = np.asarray(dyn_ogan["local_area_factors"], dtype=float)
    area_mlp = np.asarray(dyn_mlp["local_area_factors"], dtype=float)
    geo_vp = float(np.exp(np.mean(np.log(np.clip(area_vp, 1e-12, None)))))
    geo_mlp = float(np.exp(np.mean(np.log(np.clip(area_mlp, 1e-12, None)))))
    ratio = geo_vp / max(geo_mlp, 1e-12)
    lo = min(float(np.min(area_vp)), float(np.min(area_mlp)), 5e-4)
    hi = max(float(np.max(area_vp)), float(np.max(area_mlp)), 2.0)
    bins = np.logspace(np.log10(max(lo * 0.8, 1e-6)), np.log10(hi * 1.2), 34)
    h_vp, _, _ = ax.hist(area_vp, bins=bins, weights=np.ones_like(area_vp) / len(area_vp), color="#2B6CB0", edgecolor="#1A365D", alpha=0.80, label=f"VP-OGAN (Geo. Mean = {geo_vp:.3f})")
    h_mlp, _, _ = ax.hist(area_mlp, bins=bins, weights=np.ones_like(area_mlp) / len(area_mlp), color="#D9483B", edgecolor="#7F1D1D", alpha=0.72, label=f"Classic MLP (Geo. Mean = {geo_mlp:.4f})")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axvline(geo_vp, color="#1A365D", ls="--", lw=1.6)
    ax.axvline(geo_mlp, color="#7F1D1D", ls="--", lw=1.6)
    ymax = max(float(np.max(h_vp)), float(np.max(h_mlp)), 0.15)
    ax.set_ylim(0.0, ymax * 1.32)
    if ratio >= 1.5:
        y_arr = ymax * 1.05
        ax.annotate("", xy=(geo_vp, y_arr), xytext=(geo_mlp, y_arr), arrowprops=dict(arrowstyle="<->", color="#0F1216", lw=1.6))
        ax.text(math.sqrt(geo_vp * geo_mlp), y_arr * 1.04, f"{ratio:.0f}× larger", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xlabel(r"End-to-End Local Area Factor $\sigma_1(J_G)\,\sigma_2(J_G)$", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Sample Fraction", fontsize=10.0, fontweight="bold")
    ax.set_title(f"(c) End-to-End Local Area Preservation\n(VP-OGAN is {ratio:.1f}× Larger Across Latent Space)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle("Section 3.1: Empirical Verification of Hidden-Trunk Singular Value Bound & Local Area Preservation", fontsize=12.6, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "sec3_1_fig3_jacobian_singular_value_spectrum.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Extra dynamics figure
    snap_steps = dyn_ogan["snap_steps"]
    fig = plt.figure(figsize=(15.0, 8.8), dpi=180)
    gs = fig.add_gridspec(3, len(snap_steps), hspace=0.42, wspace=0.28)
    for i, st in enumerate(snap_steps):
        ax0 = fig.add_subplot(gs[0, i])
        p_m = np.asarray(dyn_mlp["snapshots"][st])
        ax0.scatter(p_m[:, 0], p_m[:, 1], s=3, color="#EF4444", alpha=0.4)
        ax0.set_title(f"MLP Step {st}", fontsize=9); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
        ax1 = fig.add_subplot(gs[1, i])
        p_o = np.asarray(dyn_ogan["snapshots"][st])
        ax1.scatter(p_o[:, 0], p_o[:, 1], s=3, color="#1D4ED8", alpha=0.4)
        ax1.set_title(f"VP-OGAN Step {st}", fontsize=9); ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax_l = fig.add_subplot(gs[2, : len(snap_steps) // 2])
    if dyn_ogan["loss_history"]:
        ax_l.plot([x["step"] for x in dyn_ogan["loss_history"]], [x["d_loss"] for x in dyn_ogan["loss_history"]], label="VP-OGAN D")
        ax_l.plot([x["step"] for x in dyn_mlp["loss_history"]], [x["d_loss"] for x in dyn_mlp["loss_history"]], "--", label="MLP D")
        ax_l.legend(fontsize=8)
    ax_l.set_title("Loss Trajectory (Real Steps)", fontsize=9.5)
    ax_c = fig.add_subplot(gs[2, len(snap_steps) // 2 :])
    c_steps = first_by_key["vp_ogan_b256_hd128"]["cov_steps"]
    ax_c.plot(c_steps, [first_by_key["vp_ogan_b256_hd128"]["coverage_curve"][s] for s in c_steps], "o-", label="VP-OGAN B=256")
    ax_c.plot(c_steps, [first_by_key["mlp_b256_hd128"]["coverage_curve"][s] for s in c_steps], "s--", label="MLP B=256")
    ax_c.set_title("25MoG Mode Coverage (Real Steps)", fontsize=9.5); ax_c.legend(fontsize=8)
    fig.savefig(fig_dir / "sec3_1_fig4_training_dynamics_and_snapshots.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.1 Experimental Suite (5-Seed Gaussian Prior)")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (8 steps, 1 seed, 200 eval samples)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes")
    parser.add_argument("--seeds", type=str, default="42,142,242,342,442", help="Comma-separated random seeds")
    parser.add_argument("--steps-8mog", type=int, default=None, help="Override 8MoG training steps")
    parser.add_argument("--steps-25mog", type=int, default=None, help="Override 25MoG training steps")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for JSON metrics")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR, help="Output directory for figures")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from cached per-job JSONs")
    parser.add_argument("--force", action="store_true", help="Ignore cached per-job JSONs and re-run")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)

    cfg8 = yaml.safe_load((ROOT / "configs" / "mog_8.yaml").read_text())
    cfg25 = yaml.safe_load((ROOT / "configs" / "mog_25.yaml").read_text())
    assert cfg8["latent"]["dim"] == 4 and cfg25["latent"]["dim"] == 4

    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    s8 = 8 if args.smoke else (args.steps_8mog or int(cfg8["training"]["steps"]))
    s25 = 8 if args.smoke else (args.steps_25mog or int(cfg25["training"]["steps"]))
    n_eval = 200 if args.smoke else 5000

    dist8 = str(cfg8["latent"]["distribution"])
    dist25 = str(cfg25["latent"]["distribution"])
    s8_in = float(cfg8["generator"]["input_scale_init"])
    s25_in = float(cfg25["generator"]["input_scale_init"])
    b8 = int(cfg8["training"]["batch_size"])
    hd8 = int(cfg8["discriminator"]["hidden_dim"])
    lr8 = float(cfg8["training"]["lr"])
    b25 = int(cfg25["training"]["batch_size"])
    hd25 = int(cfg25["discriminator"]["hidden_dim"])
    lr25 = float(cfg25["training"]["lr"])

    bias_max_8 = float(cfg8["generator"]["bias_max"])
    bias_max_25 = float(cfg25["generator"]["bias_max"])
    ms8 = list(cfg8["training"].get("lr_decay_milestones", [0.55, 0.80]))
    g8 = float(cfg8["training"].get("lr_decay_gamma", 0.5))
    ms25 = list(cfg25["training"].get("lr_decay_milestones", [0.55, 0.80]))
    g25 = float(cfg25["training"].get("lr_decay_gamma", 0.5))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    configs: list[dict[str, Any]] = []
    for s_idx, sd in enumerate(seeds):
        is_first = s_idx == 0
        # 1) 8MoG Main Baseline (strictly matched B=64, H_D=64, LR=2e-4)
        configs.extend(
            [
                {"key": "mlp_dz4_h32", "group": "8mog_main", "name": "Classic MLP (d_z=4, H=32, B=64)", "task": "8mog", "arch": "mlp", "dz": 4, "bsz": b8, "hd": hd8, "lr": lr8, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8, "record_dynamics": is_first},
                {"key": "mlp_dz32_h32", "group": "8mog_main", "name": "Classic MLP (d_z=32, H=32, B=64)", "task": "8mog", "arch": "mlp", "dz": 32, "bsz": b8, "hd": hd8, "lr": lr8, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "ogan_no_vp_dz4_b64", "group": "8mog_main", "name": "Pure Unitary OGAN (d_z=4->32, B=64)", "task": "8mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": False, "bias_trainable": False, "bias_max": bias_max_8, "input_scale": s8_in, "bsz": b8, "hd": hd8, "lr": lr8, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "vp_ogan_dz4_b64", "group": "8mog_main", "name": "VP-OGAN Zero-Padded (d_z=4->32, B=64)", "task": "8mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": True, "bias_trainable": True, "bias_max": bias_max_8, "input_scale": s8_in, "bsz": b8, "hd": hd8, "lr": lr8, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8, "record_dynamics": is_first},
            ]
        )
        # 2) 8MoG CLT Ablation (strictly matched B=128, H_D=128, LR=4e-4)
        configs.extend(
            [
                {"key": "clt_mlp_dz4_h32", "group": "8mog_clt", "name": "Classic MLP (d_z=4, B=128)", "task": "8mog", "arch": "mlp", "dz": 4, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "ogan_no_vp_dz32", "group": "8mog_clt", "name": "OGAN w/o VP (d_z=32, N=32)", "task": "8mog", "arch": "ogan", "dz": 32, "odim": 32, "mzi_layers": 32, "vp_trainable": False, "bias_trainable": False, "bias_max": bias_max_8, "input_scale": 1.0, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "vp_ogan_dz32_n32", "group": "8mog_clt", "name": "VP-OGAN Full Latent (d_z=32, N=32)", "task": "8mog", "arch": "ogan", "dz": 32, "odim": 32, "mzi_layers": 32, "vp_trainable": True, "bias_trainable": True, "bias_max": bias_max_8, "input_scale": 1.0, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "vp_ogan_dz8_n8", "group": "8mog_clt", "name": "VP-OGAN Medium Latent (d_z=8, N=8)", "task": "8mog", "arch": "ogan", "dz": 8, "odim": 8, "mzi_layers": 8, "vp_trainable": True, "bias_trainable": True, "bias_max": bias_max_8, "input_scale": 2.5, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "ogan_no_vp_dz4_n32", "group": "8mog_clt", "name": "Pure Unitary OGAN (d_z=4->32, w/o VP)", "task": "8mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": False, "bias_trainable": False, "bias_max": bias_max_8, "input_scale": s8_in, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8},
                {"key": "vp_ogan_dz4_n32", "group": "8mog_clt", "name": "VP-OGAN Zero-Padded (d_z=4->32)", "task": "8mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": True, "bias_trainable": True, "bias_max": bias_max_8, "input_scale": s8_in, "bsz": 128, "hd": 128, "lr": 4e-4, "steps": s8, "n_eval": n_eval, "seed": sd, "latent_dist": dist8, "lr_decay_milestones": ms8, "lr_decay_gamma": g8, "record_dynamics": is_first},
            ]
        )
        # 3) 25MoG Main Comparison (strictly matched B=256, H_D=128, LR=4e-4)
        configs.extend(
            [
                {"key": "mlp_b256_hd128", "group": "25mog", "name": "Classic MLP (B=256, H_D=128)", "task": "25mog", "arch": "mlp", "dz": 4, "bsz": b25, "hd": hd25, "lr": lr25, "steps": s25, "n_eval": n_eval, "seed": sd, "latent_dist": dist25, "lr_decay_milestones": ms25, "lr_decay_gamma": g25, "record_cov": is_first},
                {"key": "ogan_no_vp_b256_hd128", "group": "25mog", "name": "Pure Unitary OGAN (w/o VP, B=256)", "task": "25mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": False, "bias_trainable": False, "bias_max": bias_max_25, "input_scale": s25_in, "bsz": b25, "hd": hd25, "lr": lr25, "steps": s25, "n_eval": n_eval, "seed": sd, "latent_dist": dist25, "lr_decay_milestones": ms25, "lr_decay_gamma": g25, "record_cov": is_first},
                {"key": "vp_ogan_b256_hd128", "group": "25mog", "name": "VP-OGAN (B=256, H_D=128, d_z=4->32)", "task": "25mog", "arch": "ogan", "dz": 4, "odim": 32, "mzi_layers": 32, "vp_trainable": True, "bias_trainable": True, "bias_max": bias_max_25, "input_scale": s25_in, "bsz": b25, "hd": hd25, "lr": lr25, "steps": s25, "n_eval": n_eval, "seed": sd, "latent_dist": dist25, "lr_decay_milestones": ms25, "lr_decay_gamma": g25, "record_cov": is_first},
            ]
        )

    cache_dir = out_dir / "cache"
    res_by_key_seed: dict[str, dict[int, dict[str, Any]]] = {}

    if args.plot_only:
        for c in configs:
            p = cache_dir / f"{c['key']}_s{c['seed']}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing cached file {p}")
            res_by_key_seed.setdefault(c["key"], {})[c["seed"]] = _normalize_cached_result(json.loads(p.read_text()))
        ordered = {k: [res_by_key_seed[k][sd] for sd in seeds] for k in res_by_key_seed}
        save_summary_and_plot(ordered, configs, seeds, out_dir, fig_dir, write_summary=False)
        print(f"Section 3.1 figures regenerated from cache in {cache_dir}.")
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    to_run: list[dict[str, Any]] = []
    for c in configs:
        c["cache_tag"] = f"{c['key']}_s{c['seed']}"
        cache_path = cache_dir / f"{c['cache_tag']}.json"
        if not args.force and cache_path.exists():
            res_by_key_seed.setdefault(c["key"], {})[c["seed"]] = _normalize_cached_result(json.loads(cache_path.read_text()))
        else:
            to_run.append(c)

    if to_run:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_single_experiment, c): c for c in to_run}
            for fut in as_completed(futures):
                c = futures[fut]
                res = fut.result()
                (cache_dir / f"{c['cache_tag']}.json").write_text(json.dumps(res))
                res_by_key_seed.setdefault(c["key"], {})[c["seed"]] = res
                print(f"[done] {c['cache_tag']} ({res['metrics']['elapsed_s']}s)", flush=True)

    ordered = {k: [res_by_key_seed[k][sd] for sd in seeds] for k in res_by_key_seed}
    save_summary_and_plot(ordered, configs, seeds, out_dir, fig_dir, write_summary=True)
    print(f"Section 3.1 completed cleanly (smoke={args.smoke}, seeds={seeds}, dist={dist8}).")


if __name__ == "__main__":
    main()
