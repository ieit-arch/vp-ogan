"""Section 3.5 Full-Link Silicon-Photonics Hardware Simulation (5-Seed Gaussian Prior):
Compares 3 trained 25MoG VP-OGAN protocols (5,000 steps):
  1. Hardware-Aware Clements (32-stage NeurophoxRMTorch trained with static chip bs_error & xtalk)
  2. Open-Loop Clements (ideal training deployed directly onto non-ideal Clements chip)
  3. Open-Loop Butterfly (5-stage O(log2 N) Butterfly mesh deployed directly onto non-ideal chip)

Across Monte Carlo full-link hardware sweeps (5 virtual chips x 10 MC trials = 50 trials/point):
  - DAC bit-width (4-8 bit vs FP64)
  - Uncompensated dynamic/residual thermo-optic crosstalk (0% - 10%)
  - Optical link budget (laser power -20 to +15 dBm, 0.10 vs 0.23 dB/MZI/stage IL)
  - Option-A Coherent I/Q O-E-O PPA & critical-path link-loss scaling across N=32, 128, 512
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
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vp_ogan.datasets import get_grid_5x5_centers, sample_latent, sample_mog
from vp_ogan.hardware import compute_ppa_table, physical_forward_full_link
from vp_ogan.layers import AdamOptimizer, RealImagVPScalingLayer
from vp_ogan.metrics import evaluate_mog_samples
from vp_ogan.models import (
    Discriminator,
    VPOGANGenerator,
    bce_with_logits_forward_backward,
)

OUT_DIR = ROOT / "results" / "sec3_5"
FIG_DIR = ROOT / "figures"
STATIC_BS_ERROR = 0.015
STATIC_XTALK = 0.005


def train_vp_ogan_25mog(
    seed: int,
    steps: int,
    *,
    latent_dist: str,
    input_scale_init: float,
    bias_max: float,
    mesh_type: str = "clements",
    in_situ: bool = False,
    static_bs_error: float = STATIC_BS_ERROR,
    static_xtalk: float = STATIC_XTALK,
    lr_decay_milestones: list[float] | tuple[float, ...] = (0.55, 0.80),
    lr_decay_gamma: float = 0.5,
) -> VPOGANGenerator:
    centers, std = get_grid_5x5_centers()
    rng = np.random.default_rng(seed)
    vp = VPOGANGenerator(
        latent_dim=4,
        optical_dim=32,
        output_dim=2,
        layers=4,
        mesh_type=mesh_type,
        num_mzi_layers=32 if mesh_type == "clements" else None,
        input_scale_init=input_scale_init,
        max_log_scale=2.5,
        bias_max=bias_max,
        final_bias=True,
        readout_mode="balanced",
        use_out_affine=True,
        bs_error=static_bs_error if in_situ else 0.0,
        thermal_xtalk=(static_xtalk if (in_situ and mesh_type == "clements") else 0.0),
        seed=seed,
    )
    disc = Discriminator(input_dim=2, hidden_dim=128, seed=1000 + seed)
    opt_g = AdamOptimizer(vp.parameters(), lr=4e-4, beta1=0.5, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=4e-4, beta1=0.5, beta2=0.999)
    decay_steps = {int(steps * float(m)) for m in lr_decay_milestones if int(steps * float(m)) > 0}

    for s in range(1, steps + 1):
        if s in decay_steps:
            opt_g.lr *= lr_decay_gamma
            opt_d.lr *= lr_decay_gamma

        real = sample_mog(centers, std, 128, rng)
        z = sample_latent(128, 4, latent_dist, rng)
        fake = vp.forward(z)
        opt_d.zero_grad()
        _, gr = bce_with_logits_forward_backward(disc.forward(real), 1.0)
        disc.backward(0.5 * gr, True)
        _, gf = bce_with_logits_forward_backward(disc.forward(fake), 0.0)
        disc.backward(0.5 * gf, True)
        opt_d.step()

        opt_g.zero_grad()
        z2 = sample_latent(128, 4, latent_dist, rng)
        fake2 = vp.forward(z2)
        _, gg = bce_with_logits_forward_backward(disc.forward(fake2), 1.0)
        vp.backward(disc.backward(gg, False))
        opt_g.step()

        if in_situ:
            for m in vp.mesh_layers:
                m.theta %= 2.0 * np.pi
                m.phi %= 2.0 * np.pi
                m.gamma %= 2.0 * np.pi
                if hasattr(m, "mask"):
                    m.theta *= m.mask
                    m.phi *= m.mask
    return vp


def _train_or_load_model(job: dict[str, Any], force: bool = False) -> str:
    cache_path = Path(job["cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        return str(cache_path)

    mdl = train_vp_ogan_25mog(
        seed=int(job["seed"]),
        steps=int(job["steps"]),
        latent_dist=str(job["latent_dist"]),
        input_scale_init=float(job["input_scale_init"]),
        bias_max=float(job["bias_max"]),
        mesh_type=str(job["mesh_type"]),
        in_situ=bool(job["in_situ"]),
        static_bs_error=float(job["static_bs_error"]),
        static_xtalk=float(job["static_xtalk"]),
        lr_decay_milestones=job["lr_decay_milestones"],
        lr_decay_gamma=float(job["lr_decay_gamma"]),
    )
    cache_path.write_bytes(pickle.dumps(mdl))
    return str(cache_path)


def _eval_mc_group(
    models: list[VPOGANGenerator],
    z_eval: np.ndarray,
    centers: np.ndarray,
    std: float,
    n_hw_trials: int,
    seed_base: int,
    **hw_kwargs: Any,
) -> dict[str, float]:
    modes_all, kl_all = [], []
    for mi, mdl in enumerate(models):
        for t in range(n_hw_trials):
            out = physical_forward_full_link(
                mdl,
                z_eval,
                rng=np.random.default_rng(seed_base + mi * 100 + t),
                **hw_kwargs,
            )
            ev = evaluate_mog_samples(out, centers, std)
            modes_all.append(ev["covered_modes"])
            kl_all.append(ev["kl_divergence"])
    return {
        "modes_mean": float(np.mean(modes_all)),
        "modes_std": float(np.std(modes_all)),
        "kl_mean": float(np.mean(kl_all)),
        "kl_std": float(np.std(kl_all)),
    }


def plot_sec3_5(metrics_35: dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    dac_results = metrics_35["dac_bitwidth_sweep"]
    xtalk_results = metrics_35["thermal_crosstalk_sweep"]
    link_power_results = metrics_35["laser_power_il_sweep"]
    ppa_rows = metrics_35["ppa_scaling_table"]
    n_models = int(metrics_35.get("n_models", 5))
    n_trials = int(metrics_35.get("n_hw_trials_per_model", 10))
    total_mc = int(metrics_35.get("total_mc_trials_per_point", n_models * n_trials))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), dpi=220, constrained_layout=True)

    # (a) DAC Bit-Width Sweep
    ax = axes[0, 0]
    x_b = np.arange(len(dac_results))
    b_lbls = [r["bits"] for r in dac_results]
    ins_m = np.array([r["insitu_clements"]["modes_mean"] for r in dac_results])
    ins_ms = np.array([r["insitu_clements"]["modes_std"] for r in dac_results])
    ins_kl = np.array([r["insitu_clements"]["kl_mean"] for r in dac_results])
    ins_ks = np.array([r["insitu_clements"]["kl_std"] for r in dac_results])
    olb_m = np.array([r["openloop_butterfly"]["modes_mean"] for r in dac_results])
    olc_m = np.array([r["openloop_clements"]["modes_mean"] for r in dac_results])

    bars = ax.bar(
        x_b, ins_m, yerr=ins_ms, capsize=3.5, width=0.48,
        color="#2B7FB8", alpha=0.84, edgecolor="#0E3054",
        error_kw={"elinewidth": 1.2, "ecolor": "#0E3054"},
        label="HW-Aware Clements (/25, Mean ± Std)",
    )
    ax.plot(x_b, olb_m, "^--", color="#007A78", lw=2.0, ms=6.0, label="Open-Loop Butterfly (/25)")
    ax.plot(x_b, olc_m, "s:", color="#C0392B", lw=1.9, ms=5.4, label="Open-Loop Clements (/25)")
    ax.set_ylim(0, 35.5)
    ax.set_xticks(x_b, b_lbls, fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Phase-Shifter / VGA / Input DAC Resolution", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Covered Modes (/25)", fontsize=9.5, fontweight="bold", color="#1D5B9B")
    ax.set_title(f"(a) Full-Link DAC Quantization Tolerance ({n_models} Virtual Chips × {n_trials} Trials)", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    for bar, mval, sd in zip(bars, ins_m, ins_ms):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mval + sd + 0.4,
            f"{mval:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0E3054",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.75),
        )
    ax2 = ax.twinx()
    ax2.errorbar(x_b, ins_kl, yerr=ins_ks, fmt="o-", color="#D95319", lw=1.8, ms=5.2, capsize=2.5, label="HW-Aware Clements KL")
    ax2.set_ylabel("Mode KL Divergence (HW-Aware)", fontsize=9.5, fontweight="bold", color="#D95319")
    ax2.set_ylim(0, float(np.max(ins_kl + ins_ks)) * 1.40 + 0.05)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=7.0, loc="upper right", ncol=2, frameon=True, framealpha=0.94)

    # (b) Uncompensated Thermal Crosstalk Sweep
    ax = axes[0, 1]
    al_pct = np.array([r["delta_alpha"] * 100 for r in xtalk_results])
    ic_m = np.array([r["insitu_clements"]["modes_mean"] for r in xtalk_results])
    ic_ms = np.array([r["insitu_clements"]["modes_std"] for r in xtalk_results])
    ic_kl = np.array([r["insitu_clements"]["kl_mean"] for r in xtalk_results])
    bf_m = np.array([r["openloop_butterfly"]["modes_mean"] for r in xtalk_results])
    bf_ms = np.array([r["openloop_butterfly"]["modes_std"] for r in xtalk_results])
    bf_kl = np.array([r["openloop_butterfly"]["kl_mean"] for r in xtalk_results])

    ax.plot(al_pct, ic_m, "o-", color="#1D5B9B", lw=2.2, ms=5.8, label="HW-Aware Clements Modes (/25)")
    ax.fill_between(al_pct, np.clip(ic_m - ic_ms, 0, 25), np.clip(ic_m + ic_ms, 0, 25), color="#1D5B9B", alpha=0.14)
    ax.plot(al_pct, bf_m, "s-", color="#007A78", lw=2.2, ms=5.8, label="Open-Loop Butterfly Modes (/25)")
    ax.fill_between(al_pct, np.clip(bf_m - bf_ms, 0, 25), np.clip(bf_m + bf_ms, 0, 25), color="#007A78", alpha=0.14)
    ax.axvspan(0, 3.0, color="#E6F4F3", alpha=0.60, label="Typical SiPh Isolation Window (<= 3%)")
    ax.set_ylim(0, 27.5)
    ax.set_xlabel(r"Uncompensated Adjacent Crosstalk $\Delta\alpha_{\mathrm{xtalk}}$ (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Covered Modes (/25)", fontsize=9.5, fontweight="bold")
    ax.set_title(f"(b) Uncompensated Thermal Crosstalk Tolerance ({total_mc} MC Trials)", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(al_pct, ic_kl, "^--", color="#D95319", lw=1.7, ms=5.0, label="HW-Aware Clements KL")
    ax2.plot(al_pct, bf_kl, "v:", color="#8B0000", lw=1.7, ms=5.0, label="Open-Loop Butterfly KL")
    ax2.set_ylabel("Mode KL Divergence", fontsize=9.5, fontweight="bold", color="#C0392B")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=7.0, loc="lower right", frameon=True, framealpha=0.94)

    # (c) Optical Link Budget
    ax = axes[1, 0]
    p_vals = np.array([r["p_laser_dbm"] for r in link_power_results["clements_il_0.10"]])
    for key, col, mk, ls, lbl in [
        ("clements_il_0.10", "#1D5B9B", "o", "-", "HW-Aware Clements (0.10 dB/MZI)"),
        ("clements_il_0.23", "#D95319", "s", "--", "HW-Aware Clements (0.23 dB/MZI)"),
        ("butterfly_il_0.23", "#007A78", "^", "-.", "Open-Loop Butterfly (0.23 dB/stage)"),
    ]:
        mv = np.array([r["modes_mean"] for r in link_power_results[key]])
        sv = np.array([r["modes_std"] for r in link_power_results[key]])
        ax.plot(p_vals, mv, marker=mk, linestyle=ls, color=col, lw=2.1, ms=5.8, label=lbl)
        ax.fill_between(p_vals, np.clip(mv - sv, 0, 25), np.clip(mv + sv, 0, 25), color=col, alpha=0.14)
    ax.axhline(25.0, ls=":", color="gray", lw=1.1)
    ax.axvspan(5.0, 15.0, color="#EBF3FA", alpha=0.65, label="Typical On-Chip Laser Power (5-15 dBm)")
    ax.set_ylim(0, 27.5)
    ax.set_xlabel(r"Input Laser Power per Active Channel $P_{\mathrm{laser}}$ (dBm)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Covered Modes (/25)", fontsize=9.5, fontweight="bold")
    ax.set_title(r"(c) Optical Link Budget: Laser Power & PD/TIA Noise ($B=10$ GHz)", fontsize=10.0, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (d) Architectural Link-Loss Scaling (Same-Platform Comparison)
    ax = axes[1, 1]
    n_labels = ["$N=32$\n(25MoG)", "$N=128$\n(MNIST $8\\times 8$)", "$N=512$\n(MNIST $16\\times 16$)"]
    x_n = np.arange(len(ppa_rows))
    il_c_023 = [r["il_clements_023_db"] for r in ppa_rows]
    il_c_010 = [r["il_clements_010_db"] for r in ppa_rows]
    il_b_023 = [r["il_butterfly_023_db"] for r in ppa_rows]
    il_b_010 = [r["il_butterfly_010_db"] for r in ppa_rows]
    w = 0.20
    b_a = ax.bar(x_n - 1.5 * w, il_c_023, w, color="#D95319", alpha=0.88, label="Clements (0.23 dB/MZI)")
    b_b = ax.bar(x_n - 0.5 * w, il_c_010, w, color="#2B7FB8", alpha=0.88, label="Clements (0.10 dB/MZI)")
    b_c = ax.bar(x_n + 0.5 * w, il_b_023, w, color="#007A78", alpha=0.88, label="Butterfly (0.23 dB/stage)")
    b_d = ax.bar(x_n + 1.5 * w, il_b_010, w, color="#14B8A6", alpha=0.88, label="Butterfly (0.10 dB/stage)")
    ax.axhline(20.0, ls="--", color="#8B0000", lw=1.2, label="Passive Link Margin (~20 dB)")
    ax.set_xticks(x_n, n_labels, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Single-Layer Critical-Path Insertion Loss (dB)", fontsize=9.5, fontweight="bold")
    ax.set_title("(d) Same-Platform Link-Loss Scaling (Clements vs. Butterfly)", fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, 138)
    ax.grid(True, axis="y", alpha=0.25)
    for bar in list(b_a) + list(b_b) + list(b_c) + list(b_d):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left")

    fig.suptitle(f"Section 3.5: Full-Link Photonic Hardware Simulation ({n_models} Virtual Chips × {n_trials} MC Trials) & PPA Scaling", fontsize=11.2, fontweight="bold", y=1.02)
    fig.savefig(fig_dir / "sec3_5_fig9_full_link_hardware_simulation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.5 Full-Link Silicon-Photonics Simulation (5-Seed Gaussian Prior)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from existing JSON metrics")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes")
    parser.add_argument("--num-seeds", type=int, default=5, help="Virtual chip training seeds (1..5)")
    parser.add_argument("--force", action="store_true", help="Ignore cached model checkpoints and retrain")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    cache_dir = out_dir / "cache"
    metrics_path = out_dir / "sec3_5_full_link_metrics.json"

    if args.plot_only:
        metrics_35 = json.loads(metrics_path.read_text())
        plot_sec3_5(metrics_35, fig_dir)
        print(f"Section 3.5 figure re-rendered cleanly from {metrics_path}.")
        return

    cfg25 = yaml.safe_load((ROOT / "configs" / "mog_25.yaml").read_text())
    assert cfg25["latent"]["dim"] == 4
    latent_dist = str(cfg25["latent"]["distribution"])
    input_scale_init = float(cfg25["generator"]["input_scale_init"])
    bias_max = float(cfg25["generator"]["bias_max"])

    steps = 8 if args.smoke else (args.steps or int(cfg25["training"]["steps"]))
    ms25 = list(cfg25["training"].get("lr_decay_milestones", [0.55, 0.80]))
    g25 = float(cfg25["training"].get("lr_decay_gamma", 0.5))
    all_seeds = [77, 177, 277, 377, 477]
    model_seeds = [77] if args.smoke else all_seeds[: max(1, min(5, int(args.num_seeds)))]
    n_hw_trials = 2 if args.smoke else 10
    n_eval = 200 if args.smoke else 2500

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    group_specs = [
        ("insitu_clements", "clements", True),
        ("openloop_clements", "clements", False),
        ("openloop_butterfly", "butterfly", False),
    ]
    jobs: list[dict[str, Any]] = []
    for gname, mtype, in_situ in group_specs:
        for sd in model_seeds:
            tag = f"{gname}_s{sd}_st{steps}"
            jobs.append(
                {
                    "tag": tag,
                    "group": gname,
                    "seed": sd,
                    "steps": steps,
                    "latent_dist": latent_dist,
                    "input_scale_init": input_scale_init,
                    "bias_max": bias_max,
                    "mesh_type": mtype,
                    "in_situ": in_situ,
                    "static_bs_error": STATIC_BS_ERROR,
                    "static_xtalk": STATIC_XTALK,
                    "lr_decay_milestones": ms25,
                    "lr_decay_gamma": g25,
                    "cache_path": str(cache_dir / f"{tag}.pkl"),
                }
            )

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_train_or_load_model, j, args.force or args.smoke) for j in jobs]
        for fut in as_completed(futs):
            _ = fut.result()

    centers, std = get_grid_5x5_centers()
    z_eval = sample_latent(n_eval, 4, latent_dist, np.random.default_rng(999))

    models_by_group: dict[str, list[VPOGANGenerator]] = {g[0]: [] for g in group_specs}
    ideal_stats: dict[str, list[dict[str, Any]]] = {g[0]: [] for g in group_specs}
    vp_inner95_dbs: dict[str, list[float]] = {g[0]: [] for g in group_specs}

    for j in jobs:
        mdl: VPOGANGenerator = pickle.loads(Path(j["cache_path"]).read_bytes())
        gname = j["group"]
        models_by_group[gname].append(mdl)
        ev = evaluate_mog_samples(mdl.forward(z_eval), centers, std)
        ideal_stats[gname].append(
            {
                "seed": j["seed"],
                "covered_modes": int(ev["covered_modes"]),
                "kl_divergence": float(ev["kl_divergence"]),
                "hq_ratio": float(ev["high_quality_ratio_3sigma"]),
                "spread": float(ev["mean_within_mode_spread"]),
            }
        )
        vp_layers = [mod for mod in mdl.modules if isinstance(mod, RealImagVPScalingLayer)]
        g_all = np.concatenate([l.gains for l in vp_layers])
        vp_inner95_dbs[gname].append(float(20.0 * np.log10(np.percentile(g_all, 97.5) / np.percentile(g_all, 2.5))))

    insitu_clem = models_by_group["insitu_clements"]
    openloop_clem = models_by_group["openloop_clements"]
    openloop_bfly = models_by_group["openloop_butterfly"]

    # (a) DAC bit-width sweep
    dac_results = []
    for b in [4, 5, 6, 7, 8, None]:
        dac_results.append(
            {
                "bits": "FP64" if b is None else f"{b}-bit",
                "insitu_clements": _eval_mc_group(
                    insitu_clem, z_eval, centers, std, n_hw_trials, 1000,
                    phase_bits=b, vp_bits=b, in_dac_bits=b,
                    bs_error=None, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK,
                    il_per_mzi_db=0.10, p_laser_dbm=10.0, adc_bits=8,
                ),
                "openloop_clements": _eval_mc_group(
                    openloop_clem, z_eval, centers, std, n_hw_trials, 1000,
                    phase_bits=b, vp_bits=b, in_dac_bits=b,
                    bs_error=STATIC_BS_ERROR, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK,
                    il_per_mzi_db=0.10, p_laser_dbm=10.0, adc_bits=8,
                ),
                "openloop_butterfly": _eval_mc_group(
                    openloop_bfly, z_eval, centers, std, n_hw_trials, 1000,
                    phase_bits=b, vp_bits=b, in_dac_bits=b,
                    bs_error=STATIC_BS_ERROR, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK,
                    il_per_mzi_db=0.10, p_laser_dbm=10.0, adc_bits=8,
                ),
            }
        )

    # (b) Uncompensated thermal crosstalk sweep (consistent STATIC_XTALK + dal on both architectures)
    xtalk_levels = [0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
    xtalk_results = []
    for dal in xtalk_levels:
        xtalk_results.append(
            {
                "delta_alpha": dal,
                "insitu_clements": _eval_mc_group(
                    insitu_clem, z_eval, centers, std, n_hw_trials, 2000,
                    phase_bits=7, vp_bits=7, in_dac_bits=7,
                    bs_error=None, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK + dal,
                    il_per_mzi_db=0.10, p_laser_dbm=10.0, adc_bits=8,
                ),
                "openloop_butterfly": _eval_mc_group(
                    openloop_bfly, z_eval, centers, std, n_hw_trials, 2000,
                    phase_bits=7, vp_bits=7, in_dac_bits=7,
                    bs_error=STATIC_BS_ERROR, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK + dal,
                    il_per_mzi_db=0.10, p_laser_dbm=10.0, adc_bits=8,
                ),
            }
        )

    # (c) Optical link budget sweep
    power_dbm_list = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
    link_power_results: dict[str, list[dict[str, float]]] = {
        "clements_il_0.10": [],
        "clements_il_0.23": [],
        "butterfly_il_0.23": [],
    }
    for p_dbm in power_dbm_list:
        for key, mdls, bse, il_val in [
            ("clements_il_0.10", insitu_clem, None, 0.10),
            ("clements_il_0.23", insitu_clem, None, 0.23),
            ("butterfly_il_0.23", openloop_bfly, STATIC_BS_ERROR, 0.23),
        ]:
            res_p = _eval_mc_group(
                mdls, z_eval, centers, std, n_hw_trials, 3000,
                phase_bits=7, vp_bits=7, in_dac_bits=7,
                bs_error=bse, phase_noise_std=0.015, thermal_xtalk=STATIC_XTALK,
                il_per_mzi_db=il_val, p_laser_dbm=p_dbm, adc_bits=8,
            )
            res_p["p_laser_dbm"] = p_dbm
            link_power_results[key].append(res_p)

    ppa_rows = compute_ppa_table(latent_dim=4)
    bf_ideal = ideal_stats["openloop_butterfly"]
    metrics_35: dict[str, Any] = {
        "protocol": "hardware_aware_clements_vs_openloop",
        "latent_dist": latent_dist,
        "input_scale_init": input_scale_init,
        "steps": steps,
        "static_bs_error": STATIC_BS_ERROR,
        "static_xtalk": STATIC_XTALK,
        "n_models": len(model_seeds),
        "n_hw_trials_per_model": n_hw_trials,
        "total_mc_trials_per_point": len(model_seeds) * n_hw_trials,
        "ideal_models": ideal_stats,
        "butterfly_25mog_summary": {
            "covered_modes_mean": float(np.mean([x["covered_modes"] for x in bf_ideal])),
            "covered_modes_std": float(np.std([x["covered_modes"] for x in bf_ideal])),
            "hq_ratio_mean": float(np.mean([x["hq_ratio"] for x in bf_ideal])),
            "hq_ratio_std": float(np.std([x["hq_ratio"] for x in bf_ideal])),
            "kl_mean": float(np.mean([x["kl_divergence"] for x in bf_ideal])),
            "kl_std": float(np.std([x["kl_divergence"] for x in bf_ideal])),
            "spread_mean": float(np.mean([x["spread"] for x in bf_ideal])),
            "spread_std": float(np.std([x["spread"] for x in bf_ideal])),
        },
        "vp_scaling_inner95_db_mean": {k: float(np.mean(v)) for k, v in vp_inner95_dbs.items()},
        "dac_bitwidth_sweep": dac_results,
        "thermal_crosstalk_sweep": xtalk_results,
        "laser_power_il_sweep": link_power_results,
        "ppa_scaling_table": ppa_rows,
    }
    metrics_path.write_text(json.dumps(metrics_35, indent=2))
    plot_sec3_5(metrics_35, fig_dir)
    print(f"Section 3.5 completed cleanly (steps={steps}, n_models={len(model_seeds)}, smoke={args.smoke}, dist={latent_dist}).")


if __name__ == "__main__":
    main()
