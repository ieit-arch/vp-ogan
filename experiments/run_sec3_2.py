"""Section 3.2 Experimental Suite (Full-Depth Clements, Gaussian Prior):
1. 30-cell 2D Hyperparameter Stability Basin (B x H_D)
2. 5-Seed Learning Rate & Adam Momentum beta1 Sensitivity Sweeps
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
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vp_ogan.datasets import get_grid_5x5_centers, sample_latent, sample_mog
from vp_ogan.layers import AdamOptimizer
from vp_ogan.metrics import evaluate_mog_samples
from vp_ogan.models import (
    Discriminator,
    MLPGenerator,
    VPOGANGenerator,
    bce_with_logits_forward_backward,
)

BATCH_SIZES = [16, 32, 64, 128, 256, 512]
DISC_DIMS = [32, 64, 128, 256, 512]
LR_VALUES = [5e-5, 1e-4, 2e-4, 4e-4, 8e-4, 1.5e-3, 3e-3]
BETA1_VALUES = [0.0, 0.3, 0.5, 0.7, 0.9]

OUT_DIR = ROOT / "results" / "sec3_2"
CACHE_DIR = OUT_DIR / "cache"
FIG_DIR = ROOT / "figures"


def _run_single_job(job: dict[str, Any], force: bool = False, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{job['tag']}.json"
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text())

    t0 = time.perf_counter()
    arch = job["arch"]
    hd = int(job["hd"])
    bs = int(job["bs"])
    steps = int(job["steps"])
    lr = float(job["lr"])
    beta1 = float(job["beta1"])
    seed = int(job["seed"])
    n_eval = int(job["n_eval"])
    latent_dist = str(job["latent_dist"])
    input_scale_init = float(job["input_scale_init"])
    use_lr_decay = bool(job.get("use_lr_decay", False))

    centers25, std25 = get_grid_5x5_centers()
    rng = np.random.default_rng(seed)

    if arch == "mlp":
        gen: Any = MLPGenerator(input_dim=4, hidden_dim=32, num_hidden_layers=4, output_dim=2, seed=seed)
    else:
        gen = VPOGANGenerator(
            latent_dim=4,
            optical_dim=32,
            output_dim=2,
            layers=4,
            mesh_type="clements",
            num_mzi_layers=32,
            input_scale_init=input_scale_init,
            max_log_scale=2.5,
            bias_max=float(job.get("bias_max", 2.0)),
            final_bias=True,
            seed=seed,
        )

    milestones = job.get("lr_decay_milestones", [0.55, 0.80])
    decay_gamma = float(job.get("lr_decay_gamma", 0.5))
    decay_steps = [int(steps * float(m)) for m in milestones] if use_lr_decay else []
    disc = Discriminator(input_dim=2, hidden_dim=hd, negative_slope=0.01, seed=seed + 100)
    opt_g = AdamOptimizer(gen.parameters(), lr=lr, beta1=beta1, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=lr, beta1=beta1, beta2=0.999)

    for s in range(1, steps + 1):
        if s in decay_steps:
            opt_g.lr *= decay_gamma
            opt_d.lr *= decay_gamma

        opt_d.zero_grad()
        xr = sample_mog(centers25, std25, bs, rng)
        zf = sample_latent(bs, 4, latent_dist, rng)
        xf = gen.forward(zf)
        _, gr = bce_with_logits_forward_backward(disc.forward(xr), 1.0)
        disc.backward(0.5 * gr, True)
        _, gf = bce_with_logits_forward_backward(disc.forward(xf), 0.0)
        disc.backward(0.5 * gf, True)
        opt_d.step()

        opt_g.zero_grad()
        zg = sample_latent(bs, 4, latent_dist, rng)
        xfg = gen.forward(zg)
        _, gg = bce_with_logits_forward_backward(disc.forward(xfg), 1.0)
        gen.backward(disc.backward(gg, False))
        opt_g.step()

    z_eval = sample_latent(n_eval, 4, latent_dist, np.random.default_rng(2026 + seed))
    pts = gen.forward(z_eval)
    m = evaluate_mog_samples(pts, centers25, std25)
    elapsed_s = time.perf_counter() - t0

    out: dict[str, Any] = {
        "tag": job["tag"],
        "group": job["group"],
        "arch": arch,
        "hd": hd,
        "bs": bs,
        "steps": steps,
        "lr": lr,
        "beta1": beta1,
        "seed": seed,
        "latent_dist": latent_dist,
        "elapsed_s": float(elapsed_s),
        "covered_modes": int(m["covered_modes"]),
        "high_quality_ratio_3sigma": float(m["high_quality_ratio_3sigma"]),
        "kl_divergence": float(m["kl_divergence"]),
        "mean_within_mode_spread": float(m["mean_within_mode_spread"]),
    }

    cache_path.write_text(json.dumps(out))
    return out


def build_all_jobs(
    mlp_steps: int,
    ogan_steps: int,
    n_eval: int,
    *,
    latent_dist: str,
    input_scale_init: float,
    bias_max: float,
    grid_seeds: list[int],
    sweep_seeds: list[int],
    lr_decay_milestones: list[float] | None = None,
    lr_decay_gamma: float = 0.5,
) -> list[dict[str, Any]]:
    ms = list(lr_decay_milestones) if lr_decay_milestones is not None else [0.55, 0.80]
    jobs: list[dict[str, Any]] = []
    for i_d, hd in enumerate(DISC_DIMS):
        grp = "grid_hd32_64" if hd in (32, 64) else f"grid_hd{hd}"
        for j_b, bs in enumerate(BATCH_SIZES):
            for gs_idx, g_off in enumerate(grid_seeds):
                sd = int(g_off) + i_d * 10 + j_b
                jobs.append({"tag": f"grid_mlp_{i_d}_{j_b}_s{gs_idx}", "group": grp, "arch": "mlp", "hd": hd, "bs": bs, "steps": mlp_steps, "n_eval": n_eval, "lr": 4e-4, "beta1": 0.5, "latent_dist": latent_dist, "input_scale_init": input_scale_init, "bias_max": bias_max, "use_lr_decay": True, "lr_decay_milestones": ms, "lr_decay_gamma": lr_decay_gamma, "seed": sd})
                jobs.append({"tag": f"grid_ogan_{i_d}_{j_b}_s{gs_idx}", "group": grp, "arch": "vp_ogan", "hd": hd, "bs": bs, "steps": ogan_steps, "n_eval": n_eval, "lr": 4e-4, "beta1": 0.5, "latent_dist": latent_dist, "input_scale_init": input_scale_init, "bias_max": bias_max, "use_lr_decay": True, "lr_decay_milestones": ms, "lr_decay_gamma": lr_decay_gamma, "seed": sd})

    for idx, lr_val in enumerate(LR_VALUES):
        for arch in ("mlp", "vp_ogan"):
            for s_idx, sw_base in enumerate(sweep_seeds):
                sd = int(sw_base) + idx
                jobs.append({"tag": f"lr_{arch}_{idx}_s{s_idx}", "group": "lr_beta", "arch": arch, "hd": 128, "bs": 128, "steps": mlp_steps if arch == "mlp" else ogan_steps, "n_eval": n_eval, "lr": lr_val, "beta1": 0.5, "latent_dist": latent_dist, "input_scale_init": input_scale_init, "bias_max": bias_max, "use_lr_decay": True, "lr_decay_milestones": ms, "lr_decay_gamma": lr_decay_gamma, "seed": sd})

    for idx, b1_val in enumerate(BETA1_VALUES):
        for arch in ("mlp", "vp_ogan"):
            for s_idx, sw_base in enumerate(sweep_seeds):
                sd = int(sw_base) + 100 + idx
                jobs.append({"tag": f"beta1_{arch}_{idx}_s{s_idx}", "group": "lr_beta", "arch": arch, "hd": 128, "bs": 128, "steps": mlp_steps if arch == "mlp" else ogan_steps, "n_eval": n_eval, "lr": 4e-4, "beta1": b1_val, "latent_dist": latent_dist, "input_scale_init": input_scale_init, "bias_max": bias_max, "use_lr_decay": True, "lr_decay_milestones": ms, "lr_decay_gamma": lr_decay_gamma, "seed": sd})

    return jobs


def aggregate_and_plot(
    mlp_steps: int,
    ogan_steps: int,
    n_eval: int,
    *,
    latent_dist: str,
    input_scale_init: float,
    bias_max: float,
    grid_seeds: list[int],
    sweep_seeds: list[int],
    out_dir: Path = OUT_DIR,
    fig_dir: Path = FIG_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    all_jobs = build_all_jobs(
        mlp_steps,
        ogan_steps,
        n_eval,
        latent_dist=latent_dist,
        input_scale_init=input_scale_init,
        bias_max=bias_max,
        grid_seeds=grid_seeds,
        sweep_seeds=sweep_seeds,
    )
    res_map = {j["tag"]: json.loads((cache_dir / f"{j['tag']}.json").read_text()) for j in all_jobs}

    def _grid_stats(prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cov_mean = np.zeros((len(DISC_DIMS), len(BATCH_SIZES)))
        cov_std = np.zeros_like(cov_mean)
        kl_mean = np.zeros_like(cov_mean)
        kl_std = np.zeros_like(cov_mean)
        for i in range(len(DISC_DIMS)):
            for j in range(len(BATCH_SIZES)):
                c_vals = [res_map[f"grid_{prefix}_{i}_{j}_s{k}"]["covered_modes"] for k in range(len(grid_seeds))]
                k_vals = [res_map[f"grid_{prefix}_{i}_{j}_s{k}"]["kl_divergence"] for k in range(len(grid_seeds))]
                cov_mean[i, j] = float(np.mean(c_vals))
                cov_std[i, j] = float(np.std(c_vals))
                kl_mean[i, j] = float(np.mean(k_vals))
                kl_std[i, j] = float(np.std(k_vals))
        return cov_mean, cov_std, kl_mean, kl_std

    cov_mlp, cov_mlp_std, kl_mlp, kl_mlp_std = _grid_stats("mlp")
    cov_ogan, cov_ogan_std, kl_ogan, kl_ogan_std = _grid_stats("ogan")

    def _sweep_stats(prefix: str, n_pts: int) -> tuple[list[float], list[float], list[float], list[float]]:
        cm, cs, km, ks = [], [], [], []
        for i in range(n_pts):
            cv = [res_map[f"{prefix}_{i}_s{k}"]["covered_modes"] for k in range(len(sweep_seeds))]
            kv = [res_map[f"{prefix}_{i}_s{k}"]["kl_divergence"] for k in range(len(sweep_seeds))]
            cm.append(float(np.mean(cv))); cs.append(float(np.std(cv)))
            km.append(float(np.mean(kv))); ks.append(float(np.std(kv)))
        return cm, cs, km, ks

    lr_mlp_cov, lr_mlp_cov_std, lr_mlp_kl, lr_mlp_kl_std = _sweep_stats("lr_mlp", len(LR_VALUES))
    lr_ogan_cov, lr_ogan_cov_std, lr_ogan_kl, lr_ogan_kl_std = _sweep_stats("lr_vp_ogan", len(LR_VALUES))
    b1_mlp_cov, b1_mlp_cov_std, b1_mlp_kl, b1_mlp_kl_std = _sweep_stats("beta1_mlp", len(BETA1_VALUES))
    b1_ogan_cov, b1_ogan_cov_std, b1_ogan_kl, b1_ogan_kl_std = _sweep_stats("beta1_vp_ogan", len(BETA1_VALUES))

    summary = {
        "latent_dist": latent_dist,
        "input_scale_init": input_scale_init,
        "grid_seeds": grid_seeds,
        "sweep_seeds": sweep_seeds,
        "mlp_steps": mlp_steps,
        "vp_ogan_steps": ogan_steps,
        "batch_sizes": BATCH_SIZES,
        "disc_hidden_dims": DISC_DIMS,
        "mlp_covered_modes_grid": cov_mlp.tolist(),
        "mlp_covered_modes_std_grid": cov_mlp_std.tolist(),
        "vp_ogan_covered_modes_grid": cov_ogan.tolist(),
        "vp_ogan_covered_modes_std_grid": cov_ogan_std.tolist(),
        "mlp_kl_grid": kl_mlp.tolist(),
        "mlp_kl_std_grid": kl_mlp_std.tolist(),
        "vp_ogan_kl_grid": kl_ogan.tolist(),
        "vp_ogan_kl_std_grid": kl_ogan_std.tolist(),
        "mlp_mean_covered_modes": float(np.mean(cov_mlp)),
        "vp_ogan_mean_covered_modes": float(np.mean(cov_ogan)),
        "lr_sweep": {
            "lr_values": LR_VALUES,
            "mlp_covered_modes": lr_mlp_cov,
            "mlp_covered_modes_std": lr_mlp_cov_std,
            "vp_ogan_covered_modes": lr_ogan_cov,
            "vp_ogan_covered_modes_std": lr_ogan_cov_std,
            "mlp_kl": lr_mlp_kl,
            "mlp_kl_std": lr_mlp_kl_std,
            "vp_ogan_kl": lr_ogan_kl,
            "vp_ogan_kl_std": lr_ogan_kl_std,
        },
        "beta1_sweep": {
            "beta1_values": BETA1_VALUES,
            "mlp_covered_modes": b1_mlp_cov,
            "mlp_covered_modes_std": b1_mlp_cov_std,
            "vp_ogan_covered_modes": b1_ogan_cov,
            "vp_ogan_covered_modes_std": b1_ogan_cov_std,
            "mlp_kl": b1_mlp_kl,
            "mlp_kl_std": b1_mlp_kl_std,
            "vp_ogan_kl": b1_ogan_kl,
            "vp_ogan_kl_std": b1_ogan_kl_std,
        },
    }
    (out_dir / "sec3_2_complete_metrics.json").write_text(json.dumps(summary, indent=2))

    # Fig 4: 1x2 Square-Aspect Stability Basin with Single Shared Right Colorbar
    base_cmap = plt.get_cmap("YlGnBu")
    light_cmap = LinearSegmentedColormap.from_list("LightYlGnBu", base_cmap(np.linspace(0.02, 0.68, 256)))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=220, constrained_layout=True)
    im = None
    for ax, grid, title in [
        (axes[0], cov_mlp, f"(a) Classic MLP Basin ({mlp_steps:,} Steps, Mean={np.mean(cov_mlp):.1f}/25)"),
        (axes[1], cov_ogan, f"(b) VP-OGAN Basin ({ogan_steps:,} Steps, Mean={np.mean(cov_ogan):.1f}/25)"),
    ]:
        im = ax.imshow(grid, cmap=light_cmap, vmin=0, vmax=25, aspect="equal")
        ax.set_xticks(range(len(BATCH_SIZES)), [str(b) for b in BATCH_SIZES])
        ax.set_yticks(range(len(DISC_DIMS)), [str(d) for d in DISC_DIMS])
        ax.set_xlabel("Batch Size B", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(r"Discriminator Hidden Dim $H_D$", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=10.6, fontweight="bold")
        for i in range(len(DISC_DIMS)):
            for j in range(len(BATCH_SIZES)):
                val_str = f"{int(round(grid[i, j]))}/25" if len(grid_seeds) == 1 else f"{grid[i, j]:.1f}"
                ax.text(j, i, val_str, ha="center", va="center", color="#0F172A", fontsize=8.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), label="Covered Modes (/25)", fraction=0.024, pad=0.025)
    cbar.set_label("Covered Modes (/25)", fontsize=10.2, fontweight="bold")
    fig.suptitle("Section 3.2: 2D Hyperparameter Stability Basin on 25MoG (Classic MLP vs. VP-OGAN)", fontsize=12.6, fontweight="bold", y=1.04)
    fig.savefig(fig_dir / "sec3_2_fig4_stability_basin_1x2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: 2x2 LR & beta1 Sensitivity with Mean +- Std shaded bands
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=220, constrained_layout=True)

    def _band(ax: plt.Axes, x: list[float], m_arr: list[float], s_arr: list[float], col: str, lo: float = 0.0, hi: float = 25.0) -> None:
        mv = np.asarray(m_arr, dtype=float)
        sv = np.asarray(s_arr, dtype=float)
        ax.fill_between(x, np.clip(mv - sv, lo, hi), np.clip(mv + sv, lo, hi), color=col, alpha=0.16)

    axes[0, 0].semilogx(LR_VALUES, lr_ogan_cov, "o-", color="#1D5B9B", lw=2.2, ms=6.2, label=f"VP-OGAN ({len(sweep_seeds)}-Seed Mean ± Std)")
    _band(axes[0, 0], LR_VALUES, lr_ogan_cov, lr_ogan_cov_std, "#1D5B9B")
    axes[0, 0].semilogx(LR_VALUES, lr_mlp_cov, "s--", color="#D93829", lw=2.2, ms=6.0, label=f"Classic MLP ({len(sweep_seeds)}-Seed Mean ± Std)")
    _band(axes[0, 0], LR_VALUES, lr_mlp_cov, lr_mlp_cov_std, "#D93829")
    axes[0, 0].set_ylim(0, 27.5)
    axes[0, 0].set_xlabel("Learning Rate (log scale)", fontsize=10.0, fontweight="bold")
    axes[0, 0].set_ylabel("Covered Modes (/25)", fontsize=10.0, fontweight="bold")
    axes[0, 0].set_title(r"(a) Learning Rate Sensitivity: Mode Coverage ($B = 128, H_D = 128$)", fontsize=10.4, fontweight="bold")
    axes[0, 0].legend(loc="lower left", fontsize=8.8); axes[0, 0].grid(True, which="both", alpha=0.25)

    axes[0, 1].loglog(LR_VALUES, np.clip(lr_ogan_kl, 1e-3, None), "o-", color="#1D5B9B", lw=2.2, ms=6.2, label="VP-OGAN (Ours)")
    _band(axes[0, 1], LR_VALUES, np.clip(lr_ogan_kl, 1e-3, None), lr_ogan_kl_std, "#1D5B9B", lo=1e-3, hi=10.0)
    axes[0, 1].loglog(LR_VALUES, np.clip(lr_mlp_kl, 1e-3, None), "s--", color="#D93829", lw=2.2, ms=6.0, label="Classic MLP")
    _band(axes[0, 1], LR_VALUES, np.clip(lr_mlp_kl, 1e-3, None), lr_mlp_kl_std, "#D93829", lo=1e-3, hi=10.0)
    axes[0, 1].set_xlabel("Learning Rate (log scale)", fontsize=10.0, fontweight="bold")
    axes[0, 1].set_ylabel("Mode Distribution KL Divergence (log scale)", fontsize=10.0, fontweight="bold")
    axes[0, 1].set_title("(b) Learning Rate Sensitivity: Mode Distribution KL Divergence", fontsize=10.4, fontweight="bold")
    axes[0, 1].legend(loc="upper left", fontsize=8.8); axes[0, 1].grid(True, which="both", alpha=0.25)

    axes[1, 0].plot(BETA1_VALUES, b1_ogan_cov, "o-", color="#1D5B9B", lw=2.2, ms=6.2, label=f"VP-OGAN ({len(sweep_seeds)}-Seed Mean ± Std)")
    _band(axes[1, 0], BETA1_VALUES, b1_ogan_cov, b1_ogan_cov_std, "#1D5B9B")
    axes[1, 0].plot(BETA1_VALUES, b1_mlp_cov, "s--", color="#D93829", lw=2.2, ms=6.0, label=f"Classic MLP ({len(sweep_seeds)}-Seed Mean ± Std)")
    _band(axes[1, 0], BETA1_VALUES, b1_mlp_cov, b1_mlp_cov_std, "#D93829")
    axes[1, 0].set_xticks(BETA1_VALUES)
    axes[1, 0].set_ylim(0, 27.5)
    axes[1, 0].set_xlabel(r"Adam First-Moment Momentum $\beta_1$", fontsize=10.0, fontweight="bold")
    axes[1, 0].set_ylabel("Covered Modes (/25)", fontsize=10.0, fontweight="bold")
    axes[1, 0].set_title(r"(c) Adam Momentum $\beta_1$ Sensitivity: Mode Coverage ($\mathrm{LR} = 4 \times 10^{-4}$)", fontsize=10.4, fontweight="bold")
    axes[1, 0].legend(loc="lower left", fontsize=8.8); axes[1, 0].grid(True, alpha=0.25)

    axes[1, 1].semilogy(BETA1_VALUES, np.clip(b1_ogan_kl, 1e-3, None), "o-", color="#1D5B9B", lw=2.2, ms=6.2, label="VP-OGAN (Ours)")
    _band(axes[1, 1], BETA1_VALUES, np.clip(b1_ogan_kl, 1e-3, None), b1_ogan_kl_std, "#1D5B9B", lo=1e-3, hi=10.0)
    axes[1, 1].semilogy(BETA1_VALUES, np.clip(b1_mlp_kl, 1e-3, None), "s--", color="#D93829", lw=2.2, ms=6.0, label="Classic MLP")
    _band(axes[1, 1], BETA1_VALUES, np.clip(b1_mlp_kl, 1e-3, None), b1_mlp_kl_std, "#D93829", lo=1e-3, hi=10.0)
    axes[1, 1].set_xticks(BETA1_VALUES)
    axes[1, 1].set_xlabel(r"Adam First-Moment Momentum $\beta_1$", fontsize=10.0, fontweight="bold")
    axes[1, 1].set_ylabel("Mode Distribution KL Divergence (log scale)", fontsize=10.0, fontweight="bold")
    axes[1, 1].set_title(r"(d) Adam Momentum $\beta_1$ Sensitivity: Mode Distribution KL", fontsize=10.4, fontweight="bold")
    axes[1, 1].legend(loc="upper left", fontsize=8.8); axes[1, 1].grid(True, which="both", alpha=0.25)

    fig.suptitle(rf"Section 3.2: Learning Rate & Adam Momentum $\beta_1$ Sensitivity ({len(sweep_seeds)}-Seed Mean ± Std, {mlp_steps:,} Steps)", fontsize=12.6, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "sec3_2_fig5_lr_and_beta1_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.2 Stability Basin Suite (Gaussian Prior)")
    parser.add_argument("--group", type=str, default="all", choices=["all", "grid", "lr_beta", "plot"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--grid-seeds", type=str, default="42", help="Comma-separated grid base seed offsets")
    parser.add_argument("--sweep-seeds", type=str, default="200,210,220,230,240", help="Comma-separated 1D sweep base seeds")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    cache_dir = out_dir / "cache"

    cfg25 = yaml.safe_load((ROOT / "configs" / "mog_25.yaml").read_text())
    assert cfg25["latent"]["dim"] == 4
    latent_dist = str(cfg25["latent"]["distribution"])
    input_scale_init = float(cfg25["generator"]["input_scale_init"])
    bias_max = float(cfg25["generator"]["bias_max"])
    unified_steps = 4 if args.smoke else int(cfg25["training"]["steps"])
    mlp_steps = unified_steps
    ogan_steps = unified_steps
    n_eval = 200 if args.smoke else 5000
    ms25 = list(cfg25["training"].get("lr_decay_milestones", [0.55, 0.80]))
    g25 = float(cfg25["training"].get("lr_decay_gamma", 0.5))

    grid_seeds = [42] if args.smoke else [int(s.strip()) for s in args.grid_seeds.split(",") if s.strip()]
    sweep_seeds = [200] if args.smoke else [int(s.strip()) for s in args.sweep_seeds.split(",") if s.strip()]

    all_jobs = build_all_jobs(
        mlp_steps,
        ogan_steps,
        n_eval,
        latent_dist=latent_dist,
        input_scale_init=input_scale_init,
        bias_max=bias_max,
        grid_seeds=grid_seeds,
        sweep_seeds=sweep_seeds,
        lr_decay_milestones=ms25,
        lr_decay_gamma=g25,
    )
    if args.group != "plot":
        if args.group == "grid":
            target = [j for j in all_jobs if j["group"].startswith("grid")]
        elif args.group == "all":
            target = all_jobs
        else:
            target = [j for j in all_jobs if j["group"] == args.group]

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_single_job, j, args.force or args.smoke, cache_dir) for j in target]
            for fut in as_completed(futs):
                _ = fut.result()

    if args.group in ("all", "plot"):
        aggregate_and_plot(
            mlp_steps,
            ogan_steps,
            n_eval,
            latent_dist=latent_dist,
            input_scale_init=input_scale_init,
            bias_max=bias_max,
            grid_seeds=grid_seeds,
            sweep_seeds=sweep_seeds,
            out_dir=out_dir,
            fig_dir=fig_dir,
        )
    print(f"Section 3.2 completed cleanly (group={args.group}, smoke={args.smoke}, dist={latent_dist}).")


if __name__ == "__main__":
    main()
