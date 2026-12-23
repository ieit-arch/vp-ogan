"""Section 3.3 Experimental Suite (Full-Depth Clements, 5-Seed Gaussian Prior):
Dual-Regime Regularization Ablation (Vanilla, Param-Matched H=38, +OrthoReg, +Exact SN, +WGAN-GP, +R1)
and R1 Penalty Coefficient gamma Sweep on 25MoG.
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
    wasserstein_linear_forward_backward,
)

GAMMAS = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0]
R1_SEEDS = [304, 404, 504, 604, 704]
R2_SEEDS = [45, 145, 245, 345, 445]
OUT_DIR = ROOT / "results" / "sec3_3"
CACHE_DIR = OUT_DIR / "cache"
FIG_DIR = ROOT / "figures"


def _run_single_job(job: dict[str, Any], force: bool = False, cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{job['cache_tag']}.json"
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text())

    arch = str(job["arch"])
    steps = int(job["steps"])
    bs = int(job["bs"])
    hd = int(job["hd"])
    lr = float(job["lr"])
    beta1 = float(job["beta1"])
    r1_gamma = float(job["r1_gamma"])
    lambda_gp = float(job.get("lambda_gp", 0.0))
    n_critic = int(job.get("n_critic", 1))
    loss_type = str(job.get("loss_type", "nsgan"))
    spectral_norm = bool(job["spectral_norm"])
    ortho_reg_beta = float(job["ortho_reg_beta"])
    seed = int(job["seed"])
    n_eval = int(job["n_eval"])
    latent_dist = str(job["latent_dist"])
    input_scale_init = float(job["input_scale_init"])
    bias_max = float(job["bias_max"])
    return_samples = bool(job.get("return_samples", False))

    centers25, std25 = get_grid_5x5_centers()
    rng = np.random.default_rng(seed)

    if arch.startswith("mlp"):
        mlp_h = 38 if arch == "mlp_h38" else 32
        gen: Any = MLPGenerator(
            input_dim=4,
            hidden_dim=mlp_h,
            num_hidden_layers=4,
            output_dim=2,
            negative_slope=0.01,
            ortho_reg_beta=ortho_reg_beta,
            seed=seed,
        )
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
            bias_max=bias_max,
            final_bias=True,
            seed=seed,
        )

    milestones = job.get("lr_decay_milestones", [0.55, 0.80])
    decay_gamma = float(job.get("lr_decay_gamma", 0.5))
    decay_steps = {int(steps * float(m)) for m in milestones if int(steps * float(m)) > 0}
    disc = Discriminator(input_dim=2, hidden_dim=hd, negative_slope=0.01, spectral_norm=spectral_norm, seed=seed + 100)
    opt_g = AdamOptimizer(gen.parameters(), lr=lr, beta1=beta1, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=lr, beta1=beta1, beta2=0.999)

    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        if s in decay_steps:
            opt_g.lr *= decay_gamma
            opt_d.lr *= decay_gamma

        for _ in range(n_critic):
            opt_d.zero_grad()
            xr = sample_mog(centers25, std25, bs, rng)
            zf = sample_latent(bs, 4, latent_dist, rng)
            xf = gen.forward(zf)
            if loss_type == "wgan_gp":
                _, gr = wasserstein_linear_forward_backward(disc.forward(xr, update_sn=True), -1.0)
                disc.backward(gr, True)
                _, gf = wasserstein_linear_forward_backward(disc.forward(xf, update_sn=True), +1.0)
                disc.backward(gf, True)
                disc.add_wgan_gp_penalty(xr, xf, lambda_gp=lambda_gp, rng=rng, update_sn=False)
            else:
                _, gr = bce_with_logits_forward_backward(disc.forward(xr, update_sn=True), 1.0)
                disc.backward(0.5 * gr, True)
                _, gf = bce_with_logits_forward_backward(disc.forward(xf, update_sn=True), 0.0)
                disc.backward(0.5 * gf, True)
                if r1_gamma > 0.0:
                    disc.add_r1_gradient_penalty(xr, r1_gamma, update_sn=False)
            opt_d.step()

        opt_g.zero_grad()
        zg = sample_latent(bs, 4, latent_dist, rng)
        xfg = gen.forward(zg)
        if loss_type == "wgan_gp":
            _, gg = wasserstein_linear_forward_backward(disc.forward(xfg, update_sn=False), -1.0)
        else:
            _, gg = bce_with_logits_forward_backward(disc.forward(xfg, update_sn=False), 1.0)
        gen.backward(disc.backward(gg, False))
        opt_g.step()

    elapsed_s = time.perf_counter() - t0
    z_eval = sample_latent(n_eval, 4, latent_dist, np.random.default_rng(2026 + seed))
    pts = gen.forward(z_eval)
    m = evaluate_mog_samples(pts, centers25, std25)

    out: dict[str, Any] = {
        "tag": job["tag"],
        "cache_tag": job["cache_tag"],
        "seed": seed,
        "seed_idx": int(job["seed_idx"]),
        "group": job["group"],
        "regime": job["regime"],
        "label": job["label"],
        "arch": arch,
        "steps": steps,
        "bs": bs,
        "hd": hd,
        "beta1": beta1,
        "r1_gamma": r1_gamma,
        "lambda_gp": lambda_gp,
        "n_critic": n_critic,
        "spectral_norm": spectral_norm,
        "ortho_reg_beta": ortho_reg_beta,
        "latent_dist": latent_dist,
        "elapsed_s": float(elapsed_s),
        "ms_per_step": float(elapsed_s * 1000.0 / float(steps)),
        "covered_modes": int(m["covered_modes"]),
        "high_quality_ratio_3sigma": float(m["high_quality_ratio_3sigma"]),
        "kl_divergence": float(m["kl_divergence"]),
        "js_divergence": float(m["js_divergence"]),
        "mean_within_mode_spread": float(m["mean_within_mode_spread"]),
    }
    if return_samples:
        out["samples"] = pts[: min(2500, n_eval)].tolist()
    cache_path.write_text(json.dumps(out))
    return out


def build_all_jobs(
    steps: int,
    n_eval: int,
    *,
    num_seeds: int,
    latent_dist: str,
    input_scale_init: float,
    bias_max: float,
    lr_decay_milestones: list[float] | None = None,
    lr_decay_gamma: float = 0.5,
) -> list[dict[str, Any]]:
    ms = list(lr_decay_milestones) if lr_decay_milestones is not None else [0.55, 0.80]
    jobs: list[dict[str, Any]] = []
    # (suffix, label, arch, r1_gamma, sn, ortho_beta, loss_type, lr, beta1_override, n_critic, lambda_gp, return_samples)
    core_specs = [
        ("mlp_r1_0.0", "MLP (Vanilla, H=32)", "mlp", 0.0, False, 0.0, "nsgan", 4e-4, None, 1, 0.0, True),
        ("mlp_h38", "MLP (Param-Matched H=38)", "mlp_h38", 0.0, False, 0.0, "nsgan", 4e-4, None, 1, 0.0, False),
        ("mlp_orthoreg", "MLP + OrthoReg", "mlp", 0.0, False, 0.1, "nsgan", 4e-4, None, 1, 0.0, False),
        ("mlp_sn", "MLP + SpectralNorm", "mlp", 0.0, True, 0.0, "nsgan", 4e-4, None, 1, 0.0, False),
        ("mlp_wgangp", "MLP + WGAN-GP (λ=10)", "mlp_wgangp", 0.0, False, 0.0, "wgan_gp", 1e-4, 0.0, 5, 10.0, False),
        ("mlp_r1_1.0", "MLP + R1 (γ=1.0)", "mlp", 1.0, False, 0.0, "nsgan", 4e-4, None, 1, 0.0, True),
        ("vp_ogan_r1_0.0", "VP-OGAN (Vanilla)", "vp_ogan", 0.0, False, 0.0, "nsgan", 4e-4, None, 1, 0.0, True),
        ("vp_ogan_sn", "VP-OGAN + SN", "vp_ogan", 0.0, True, 0.0, "nsgan", 4e-4, None, 1, 0.0, False),
        ("vp_ogan_r1_1.0", "VP-OGAN + R1 (γ=1.0)", "vp_ogan", 1.0, False, 0.0, "nsgan", 4e-4, None, 1, 0.0, True),
    ]

    for s_idx in range(num_seeds):
        sd_r1 = R1_SEEDS[s_idx]
        sd_r2 = R2_SEEDS[s_idx]
        for suffix, label, arch, rg, sn, ob, ltype, lr_v, b1_ov, nc, lgp, ret_s in core_specs:
            job_steps = max(2, steps // nc) if nc > 1 else steps
            for pfx, grp, rname, hd_v, b1_base, sd_v in [
                ("r1", "regime1", "regime1_beta1_0.9", 128, 0.9, sd_r1),
                ("r2", "regime2", "regime2_hd32", 32, 0.5, sd_r2),
            ]:
                tag = f"{pfx}_{suffix}"
                jobs.append(
                    {
                        "tag": tag,
                        "cache_tag": f"{tag}_s{s_idx}",
                        "seed_idx": s_idx,
                        "group": grp,
                        "regime": rname,
                        "label": label,
                        "arch": arch,
                        "steps": job_steps,
                        "n_eval": n_eval,
                        "bs": 128,
                        "hd": hd_v,
                        "lr": lr_v,
                        "beta1": b1_ov if b1_ov is not None else b1_base,
                        "r1_gamma": rg,
                        "lambda_gp": lgp,
                        "n_critic": nc,
                        "loss_type": ltype,
                        "spectral_norm": sn,
                        "ortho_reg_beta": ob,
                        "latent_dist": latent_dist,
                        "input_scale_init": input_scale_init,
                        "bias_max": bias_max,
                        "lr_decay_milestones": ms,
                        "lr_decay_gamma": lr_decay_gamma,
                        "seed": sd_v,
                        "return_samples": ret_s and (s_idx == 0),
                    }
                )

        for g_val in GAMMAS:
            if g_val in (0.0, 1.0):
                continue
            for arch, prefix in (("mlp", "MLP"), ("vp_ogan", "VP-OGAN")):
                tag = f"r2_{arch}_r1_{g_val}"
                jobs.append(
                    {
                        "tag": tag,
                        "cache_tag": f"{tag}_s{s_idx}",
                        "seed_idx": s_idx,
                        "group": "regime2",
                        "regime": "regime2_hd32",
                        "label": f"{prefix} + R1 (γ={g_val})",
                        "arch": arch,
                        "steps": steps,
                        "n_eval": n_eval,
                        "bs": 128,
                        "hd": 32,
                        "lr": 4e-4,
                        "beta1": 0.5,
                        "r1_gamma": g_val,
                        "lambda_gp": 0.0,
                        "n_critic": 1,
                        "loss_type": "nsgan",
                        "spectral_norm": False,
                        "ortho_reg_beta": 0.0,
                        "latent_dist": latent_dist,
                        "input_scale_init": input_scale_init,
                        "bias_max": bias_max,
                        "lr_decay_milestones": ms,
                        "lr_decay_gamma": lr_decay_gamma,
                        "seed": sd_r2,
                        "return_samples": False,
                    }
                )
    return jobs


def aggregate_and_plot(
    steps: int,
    n_eval: int,
    *,
    num_seeds: int,
    latent_dist: str,
    input_scale_init: float,
    bias_max: float,
    out_dir: Path = OUT_DIR,
    fig_dir: Path = FIG_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    all_jobs = build_all_jobs(
        steps,
        n_eval,
        num_seeds=num_seeds,
        latent_dist=latent_dist,
        input_scale_init=input_scale_init,
        bias_max=bias_max,
    )
    res_map = {j["cache_tag"]: json.loads((cache_dir / f"{j['cache_tag']}.json").read_text()) for j in all_jobs}

    sufs = [
        "mlp_r1_0.0",
        "mlp_h38",
        "mlp_orthoreg",
        "mlp_sn",
        "mlp_wgangp",
        "mlp_r1_1.0",
        "vp_ogan_r1_0.0",
        "vp_ogan_sn",
        "vp_ogan_r1_1.0",
    ]

    def _table(prefix: str) -> list[dict[str, Any]]:
        m_base = float(np.mean([res_map[f"{prefix}_mlp_r1_0.0_s{k}"]["ms_per_step"] for k in range(num_seeds)]))
        o_base = float(np.mean([res_map[f"{prefix}_vp_ogan_r1_0.0_s{k}"]["ms_per_step"] for k in range(num_seeds)]))
        rows = []
        for s in sufs:
            items = [res_map[f"{prefix}_{s}_s{k}"] for k in range(num_seeds)]
            r0 = items[0]
            is_mlp = r0["arch"].startswith("mlp")
            base = m_base if is_mlp else o_base
            ms_vals = [float(x["ms_per_step"]) for x in items]
            modes_vals = [float(x["covered_modes"]) for x in items]
            hq_vals = [float(x["high_quality_ratio_3sigma"]) for x in items]
            kl_vals = [float(x["kl_divergence"]) for x in items]
            js_vals = [float(x["js_divergence"]) for x in items]
            sp_vals = [float(x["mean_within_mode_spread"]) for x in items]
            rows.append(
                {
                    "method": r0["label"],
                    "model_type": "mlp" if is_mlp else "vp_ogan",
                    "steps": int(r0["steps"]),
                    "n_seeds": num_seeds,
                    "covered_modes": float(np.mean(modes_vals)),
                    "covered_modes_std": float(np.std(modes_vals)),
                    "high_quality_ratio_3sigma": float(np.mean(hq_vals)),
                    "hq_std": float(np.std(hq_vals)),
                    "kl_divergence": float(np.mean(kl_vals)),
                    "kl_std": float(np.std(kl_vals)),
                    "js_divergence": float(np.mean(js_vals)),
                    "js_std": float(np.std(js_vals)),
                    "within_mode_spread": float(np.mean(sp_vals)),
                    "spread_std": float(np.std(sp_vals)),
                    "ms_per_step": float(np.mean(ms_vals)),
                    "rel_step_cost": float(np.mean(ms_vals)) / max(base, 1e-9),
                    "per_seed": items,
                }
            )
        return rows

    table_r1 = _table("r1")
    table_r2 = _table("r2")

    def _gamma_stats(arch: str) -> tuple[list[float], list[float], list[float], list[float]]:
        cm, cs, km, ks = [], [], [], []
        for g in GAMMAS:
            key = f"r2_{arch}_r1_{g}"
            cv = [res_map[f"{key}_s{k}"]["covered_modes"] for k in range(num_seeds)]
            kv = [res_map[f"{key}_s{k}"]["kl_divergence"] for k in range(num_seeds)]
            cm.append(float(np.mean(cv))); cs.append(float(np.std(cv)))
            km.append(float(np.mean(kv))); ks.append(float(np.std(kv)))
        return cm, cs, km, ks

    g_mlp_cov, g_mlp_cov_std, g_mlp_kl, g_mlp_kl_std = _gamma_stats("mlp")
    g_ogan_cov, g_ogan_cov_std, g_ogan_kl, g_ogan_kl_std = _gamma_stats("vp_ogan")

    summary = {
        "latent_dist": latent_dist,
        "input_scale_init": input_scale_init,
        "num_seeds": num_seeds,
        "mlp_steps": steps,
        "vp_ogan_steps": steps,
        "regime1_beta1_0.9": {"ablation_table": table_r1},
        "regime2_hd32": {
            "ablation_table": table_r2,
            "r1_gamma_sweep": {
                "gammas": GAMMAS,
                "mlp_covered_modes": g_mlp_cov,
                "mlp_covered_modes_std": g_mlp_cov_std,
                "vp_ogan_covered_modes": g_ogan_cov,
                "vp_ogan_covered_modes_std": g_ogan_cov_std,
                "mlp_kl": g_mlp_kl,
                "mlp_kl_std": g_mlp_kl_std,
                "vp_ogan_kl": g_ogan_kl,
                "vp_ogan_kl_std": g_ogan_kl_std,
            },
        },
    }
    (out_dir / "sec3_3_complete_metrics.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=220, constrained_layout=True)
    for col_idx, (ax, tbl, title) in enumerate(
        [
            (axes[0, 0], table_r1, rf"(a) Regime 1: Momentum $\beta_1 = 0.9$ ($B = 128, H_D = 128$, {num_seeds} Seeds)"),
            (axes[0, 1], table_r2, rf"(b) Regime 2: Narrow Discriminator $H_D = 32$ ($B = 128, \beta_1 = 0.5$, {num_seeds} Seeds)"),
        ]
    ):
        y_pos = np.arange(len(tbl))
        cols = ["#F26464" if x["model_type"] == "mlp" else "#4378E8" for x in tbl]
        bars = ax.barh(
            y_pos,
            [x["covered_modes"] for x in tbl],
            xerr=[x["covered_modes_std"] for x in tbl],
            capsize=2.5,
            color=cols,
            height=0.62,
        )
        if col_idx == 0:
            ax.set_yticks(y_pos, [x["method"] for x in tbl], fontsize=9.2, fontweight="bold")
        else:
            ax.set_yticks(y_pos, [])
        ax.invert_yaxis()
        ax.set_xlim(0, 44)
        ax.axvline(25, color="#0F1216", ls=":", lw=1.2, alpha=0.65)
        ax.set_xlabel("Covered Modes (/25, Mean ± Std)", fontsize=10.0, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        for bar, item in zip(bars, tbl):
            ax.text(
                item["covered_modes"] + item["covered_modes_std"] + 0.6,
                bar.get_y() + bar.get_height() / 2,
                f"{item['covered_modes']:.1f}/25 (HQ={item['high_quality_ratio_3sigma']*100:.0f}%, KL={item['kl_divergence']:.2f})",
                va="center",
                fontsize=7.9,
                fontweight="bold",
            )
        ax.grid(True, axis="x", alpha=0.25)

    x_pos = np.arange(len(GAMMAS))
    ax = axes[1, 0]
    ax.plot(x_pos, g_ogan_cov, "o-", color="#1D5B9B", lw=2.2, ms=6.0, label=rf"VP-OGAN + $R_1$ ({num_seeds} Seeds)")
    ax.fill_between(x_pos, np.clip(np.array(g_ogan_cov) - np.array(g_ogan_cov_std), 0, 25), np.clip(np.array(g_ogan_cov) + np.array(g_ogan_cov_std), 0, 25), color="#1D5B9B", alpha=0.16)
    ax.plot(x_pos, g_mlp_cov, "s--", color="#D93829", lw=2.2, ms=5.8, label=rf"Classic MLP + $R_1$ ({num_seeds} Seeds)")
    ax.fill_between(x_pos, np.clip(np.array(g_mlp_cov) - np.array(g_mlp_cov_std), 0, 25), np.clip(np.array(g_mlp_cov) + np.array(g_mlp_cov_std), 0, 25), color="#D93829", alpha=0.16)
    ax.axhline(25, color="gray", ls=":", lw=1.1)
    ax.set_xticks(x_pos, [str(g) for g in GAMMAS], rotation=30)
    ax.set_ylim(0, 27.5)
    ax.set_xlabel(r"$R_1$ Penalty Coefficient $\gamma$ (Regime 2: $H_D = 32$)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Covered Modes (/25)", fontsize=10.0, fontweight="bold")
    ax.set_title(r"(c) Mode Coverage Sensitivity Across $R_1$ $\gamma \in [0, 20]$", fontsize=10.4, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.4)
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    opt_kl = min(g_ogan_kl)
    opt_g = GAMMAS[int(np.argmin(g_ogan_kl))]
    ax.semilogy(x_pos, np.clip(g_ogan_kl, 1e-3, None), "o-", color="#1D5B9B", lw=2.2, ms=6.0, label=rf"VP-OGAN + $R_1$ (Best KL={opt_kl:.3f} at $\gamma={opt_g}$)")
    ax.fill_between(x_pos, np.clip(np.array(g_ogan_kl) - np.array(g_ogan_kl_std), 1e-3, None), np.clip(np.array(g_ogan_kl) + np.array(g_ogan_kl_std), 1e-3, None), color="#1D5B9B", alpha=0.16)
    ax.semilogy(x_pos, np.clip(g_mlp_kl, 1e-3, None), "s--", color="#D93829", lw=2.2, ms=5.8, label=rf"Classic MLP + $R_1$")
    ax.fill_between(x_pos, np.clip(np.array(g_mlp_kl) - np.array(g_mlp_kl_std), 1e-3, None), np.clip(np.array(g_mlp_kl) + np.array(g_mlp_kl_std), 1e-3, None), color="#D93829", alpha=0.16)
    ax.set_xticks(x_pos, [str(g) for g in GAMMAS], rotation=30)
    ax.set_xlabel(r"$R_1$ Penalty Coefficient $\gamma$ (Regime 2: $H_D = 32$)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Mode Distribution KL Divergence (log scale)", fontsize=10.0, fontweight="bold")
    ax.set_title(r"(d) Mode Balance (KL) Sensitivity Across $R_1$ $\gamma \in [0, 20]$", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.4)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(rf"Section 3.3: Dual-Regime Regularization Ablation & $R_1$ Sensitivity ({num_seeds}-Seed Mean ± Std, {steps:,} Steps)", fontsize=12.6, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "sec3_3_fig5_regularization_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.3 Regularization Ablation Suite (5-Seed Gaussian Prior)")
    parser.add_argument("--group", type=str, default="all", choices=["all", "regime1", "regime2", "plot"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--num-seeds", type=int, default=5, help="Number of random seeds per cell (1..5)")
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
    n_eval = 200 if args.smoke else 5000
    num_seeds = 1 if args.smoke else max(1, min(5, int(args.num_seeds)))
    ms25 = list(cfg25["training"].get("lr_decay_milestones", [0.55, 0.80]))
    g25 = float(cfg25["training"].get("lr_decay_gamma", 0.5))

    all_jobs = build_all_jobs(
        unified_steps,
        n_eval,
        num_seeds=num_seeds,
        latent_dist=latent_dist,
        input_scale_init=input_scale_init,
        bias_max=bias_max,
        lr_decay_milestones=ms25,
        lr_decay_gamma=g25,
    )
    if args.group != "plot":
        target = all_jobs if args.group == "all" else [j for j in all_jobs if j["group"] == args.group]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_single_job, j, args.force or args.smoke, cache_dir) for j in target]
            for fut in as_completed(futs):
                _ = fut.result()

    if args.group in ("all", "plot"):
        aggregate_and_plot(
            unified_steps,
            n_eval,
            num_seeds=num_seeds,
            latent_dist=latent_dist,
            input_scale_init=input_scale_init,
            bias_max=bias_max,
            out_dir=out_dir,
            fig_dir=fig_dir,
        )
    print(f"Section 3.3 completed cleanly (group={args.group}, num_seeds={num_seeds}, smoke={args.smoke}, dist={latent_dist}).")


if __name__ == "__main__":
    main()
