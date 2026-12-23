"""Section 3.4 Experimental Suite (5-Seed Gaussian Prior, Official 8x8 & 16x16 MNIST):
- 8x8 MNIST (N=128): Full-depth 128-stage Clements mesh (plus Butterfly via run_butterfly.py)
- 16x16 MNIST (N=512): Butterfly 9-stage mesh by default (or `--mesh16 clements`)
- Evaluates strictly LR-aligned baselines + tuned MLP reference + WGAN-GP + Pure Unitary OGAN (w/o VP):
  1. Classic MLP (Vanilla, LR=8e-4 aligned)
  2. Classic MLP + WGAN-GP (lambda=10, nc=5)
  3. Classic MLP + R1 (gamma=1.0, LR=8e-4 aligned)
  4. [8x8 only] Classic MLP + R1 (LR=3e-4 tuned ref)
  5. Pure Unitary OGAN (w/o VP scaling, Vanilla)
  6. VP-OGAN (Vanilla)
  7. VP-OGAN + R1 (gamma=1.0)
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

from vp_ogan.datasets import load_official_mnist, sample_latent
from vp_ogan.layers import AdamOptimizer
from vp_ogan.metrics import evaluate_generated_mnist, get_or_train_classifier
from vp_ogan.models import (
    Discriminator,
    MLPGenerator,
    VPOGANGenerator,
    bce_with_logits_forward_backward,
    wasserstein_linear_forward_backward,
)

SEEDS = [42, 142, 242, 342, 442]
OUT_DIR = ROOT / "results" / "sec3_4"
CACHE_DIR = OUT_DIR / "cache"
FIG_DIR = ROOT / "figures"


def _run_single_mnist_job(job: dict[str, Any], force: bool = False) -> dict[str, Any]:
    out_dir = Path(job.get("out_dir", OUT_DIR))
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{job['cache_tag']}.json"
    samples_path = cache_dir / f"{job['cache_tag']}_samples.npy"
    need_samples = int(job["seed_idx"]) == 0
    if cache_path.exists() and (not need_samples or samples_path.exists()) and not force:
        return json.loads(cache_path.read_text())

    size = int(job["size"])
    arch = str(job["arch"])
    mesh_type = str(job["mesh_type"])
    r1_gamma = float(job["r1_gamma"])
    lambda_gp = float(job.get("lambda_gp", 0.0))
    n_critic = int(job.get("n_critic", 1))
    loss_type = str(job.get("loss_type", "nsgan"))
    use_inst_noise = bool(job.get("use_inst_noise", True))
    steps = int(job["steps"])
    seed = int(job["seed"])
    latent_dim = int(job["latent_dim"])
    latent_dist = str(job["latent_dist"])
    input_scale_init = float(job["input_scale_init"])
    bias_max = float(job["bias_max"])
    lr = float(job["lr"])
    beta1 = float(job["beta1"])
    bsz = int(job["batch_size"])
    n_eval = int(job["n_eval"])
    synthetic = bool(job["synthetic"])
    clf_epochs = int(job["clf_epochs"])

    out_dim = size * size
    optical_dim = 128 if size == 8 else 512
    mlp_hd = 128 if size == 8 else 256
    disc_hd = 128 if size == 8 else 256

    x_tr, y_tr, x_te, y_te = load_official_mnist(
        size,
        data_dir=ROOT / "data",
        cache_dir=out_dir / "data_cache",
        synthetic_fallback=synthetic,
    )
    clf, clf_acc = get_or_train_classifier(
        size,
        x_tr,
        y_tr,
        x_te,
        y_te,
        cache_dir=out_dir,
        epochs=clf_epochs,
        force=force and synthetic,
    )

    rng = np.random.default_rng(seed)
    if arch.startswith("mlp"):
        gen: Any = MLPGenerator(
            input_dim=latent_dim,
            hidden_dim=mlp_hd,
            num_hidden_layers=3,
            output_dim=out_dim,
            negative_slope=0.01,
            output_activation="sigmoid",
            seed=seed,
        )
    else:
        vp_trainable = arch != "ogan_no_vp"
        bias_trainable = arch != "ogan_no_vp"
        gen = VPOGANGenerator(
            latent_dim=latent_dim,
            optical_dim=optical_dim,
            output_dim=out_dim,
            layers=3,
            mesh_type=mesh_type,
            num_mzi_layers=optical_dim if mesh_type == "clements" else None,
            input_scale_init=input_scale_init,
            vp_scale_trainable=vp_trainable,
            max_log_scale=2.5,
            bias_trainable=bias_trainable,
            bias_max=bias_max,
            final_vp=vp_trainable,
            final_bias=bias_trainable,
            final_activation=False,
            readout_mode="balanced",
            output_activation="sigmoid",
            use_out_bias=True,
            out_bias_init=-1.5,
            seed=seed,
        )

    milestones = job.get("lr_decay_milestones", [0.60, 0.85])
    decay_gamma = float(job.get("lr_decay_gamma", 0.5))
    decay_steps = {int(steps * float(m)) for m in milestones if int(steps * float(m)) > 0}
    disc = Discriminator(input_dim=out_dim, hidden_dim=disc_hd, negative_slope=0.01, seed=seed + 100)
    opt_g = AdamOptimizer(gen.parameters(), lr=lr, beta1=beta1, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=lr, beta1=beta1, beta2=0.999)

    n_train = x_tr.shape[0]
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        if s in decay_steps:
            opt_g.lr *= decay_gamma
            opt_d.lr *= decay_gamma

        inst_std = (0.05 * max(0.0, 1.0 - s / float(steps))) if use_inst_noise else 0.0

        for _ in range(n_critic):
            opt_d.zero_grad()
            xr = x_tr[rng.integers(0, n_train, size=bsz)].astype(np.float64)
            zf = sample_latent(bsz, latent_dim, latent_dist, rng)
            xf = gen.forward(zf)

            xr_in = xr + rng.normal(0.0, inst_std, size=xr.shape) if inst_std > 0 else xr
            xf_in = xf + rng.normal(0.0, inst_std, size=xf.shape) if inst_std > 0 else xf

            if loss_type == "wgan_gp":
                _, gr = wasserstein_linear_forward_backward(disc.forward(xr_in), -1.0)
                disc.backward(gr, True)
                _, gf = wasserstein_linear_forward_backward(disc.forward(xf_in), +1.0)
                disc.backward(gf, True)
                disc.add_wgan_gp_penalty(xr, xf, lambda_gp=lambda_gp, rng=rng, update_sn=False)
            else:
                _, gr = bce_with_logits_forward_backward(disc.forward(xr_in), 1.0)
                disc.backward(0.5 * gr, True)
                _, gf = bce_with_logits_forward_backward(disc.forward(xf_in), 0.0)
                disc.backward(0.5 * gf, True)
                if r1_gamma > 0.0:
                    disc.add_r1_gradient_penalty(xr, r1_gamma)
            opt_d.step()

        opt_g.zero_grad()
        zg = sample_latent(bsz, latent_dim, latent_dist, rng)
        xfg = gen.forward(zg)
        xfg_in = xfg + rng.normal(0.0, inst_std, size=xfg.shape) if inst_std > 0 else xfg
        if loss_type == "wgan_gp":
            _, gg = wasserstein_linear_forward_backward(disc.forward(xfg_in), -1.0)
        else:
            _, gg = bce_with_logits_forward_backward(disc.forward(xfg_in), 1.0)
        gen.backward(disc.backward(gg, False))
        opt_g.step()

    elapsed_s = time.perf_counter() - t0
    z_eval = sample_latent(n_eval, latent_dim, latent_dist, np.random.default_rng(2026 + seed))
    gen_imgs = np.clip(gen.forward(z_eval), 0.0, 1.0)

    metrics = evaluate_generated_mnist(gen_imgs, x_te, clf)
    metrics.update(
        {
            "tag": job["tag"],
            "cache_tag": job["cache_tag"],
            "seed": seed,
            "seed_idx": int(job["seed_idx"]),
            "group": job["group"],
            "label": job["label"],
            "size": size,
            "arch": arch,
            "mesh_type": mesh_type,
            "latent_dim": latent_dim,
            "latent_dist": latent_dist,
            "r1_gamma": r1_gamma,
            "lambda_gp": lambda_gp,
            "steps": steps,
            "elapsed_s": float(elapsed_s),
            "ms_per_step": float(elapsed_s * 1000.0 / steps),
            "classifier_test_acc": clf_acc,
        }
    )
    if need_samples:
        np.save(samples_path, gen_imgs[:64].reshape(-1, size, size).astype(np.float32))
    cache_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def build_all_jobs(
    cfg8: dict[str, Any],
    cfg16: dict[str, Any],
    mesh16: str,
    num_seeds: int,
    smoke: bool,
    synthetic: bool,
    out_dir: Path = OUT_DIR,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for size, grp, cfg, mesh in (
        (8, "mnist8", cfg8, str(cfg8["generator"]["mesh_type"])),
        (16, "mnist16", cfg16, mesh16),
    ):
        assert int(cfg["latent"]["dim"]) == 4
        base_steps = 4 if smoke else int(cfg["training"]["steps"])
        base_lr = float(cfg["training"]["lr"])
        n_eval = 200 if smoke else 4000
        bsz = 16 if smoke else int(cfg["training"]["batch_size"])
        clf_epochs = 2 if smoke else 10
        input_scale_init = float(cfg["generator"]["input_scale_init"])
        bias_max = float(cfg["generator"]["bias_max"])
        latent_dist = str(cfg["latent"]["distribution"])

        # (suf, label, arch, r1_gamma, loss_type, lr, beta1, n_critic, lambda_gp, inst_noise, spec_mesh)
        specs = [
            ("mlp_vanilla", f"Classic MLP (Vanilla, LR={base_lr:.0e})", "mlp", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, mesh),
            ("mlp_wgangp", "Classic MLP + WGAN-GP (λ=10)", "mlp_wgangp", 0.0, "wgan_gp", 1e-4, 0.0, 5, 10.0, False, mesh),
            ("mlp_r1", f"Classic MLP + R1 (LR={base_lr:.0e})", "mlp", 1.0, "nsgan", base_lr, 0.5, 1, 0.0, True, mesh),
        ]
        if size == 8:
            specs.extend(
                [
                    ("mlp_r1_lr3e4", "Classic MLP + R1 (LR=3e-4 tuned)", "mlp_lr3e4", 1.0, "nsgan", 3e-4, 0.5, 1, 0.0, True, mesh),
                    ("ogan_no_vp_vanilla", "Pure Unitary OGAN (Clements, w/o VP)", "ogan_no_vp", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "clements"),
                    ("vp_ogan_vanilla", "VP-OGAN (Vanilla, Clements)", "vp_ogan", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "clements"),
                    ("vp_ogan_r1", "VP-OGAN + R1 (Clements, γ=1.0)", "vp_ogan", 1.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "clements"),
                    ("bfly_no_vp_vanilla", "Pure Unitary OGAN (Butterfly, w/o VP)", "ogan_no_vp", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "butterfly"),
                    ("bfly_vp_vanilla", "Butterfly VP-OGAN (Vanilla)", "vp_ogan", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "butterfly"),
                    ("bfly_vp_r1", "Butterfly VP-OGAN + R1 (γ=1.0)", "vp_ogan", 1.0, "nsgan", base_lr, 0.5, 1, 0.0, True, "butterfly"),
                ]
            )
        else:
            specs.extend(
                [
                    ("ogan_no_vp_vanilla", "Pure Unitary OGAN (Butterfly, w/o VP)", "ogan_no_vp", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, mesh),
                    ("vp_ogan_vanilla", "Butterfly VP-OGAN (Vanilla)", "vp_ogan", 0.0, "nsgan", base_lr, 0.5, 1, 0.0, True, mesh),
                    ("vp_ogan_r1", "Butterfly VP-OGAN + R1 (γ=1.0)", "vp_ogan", 1.0, "nsgan", base_lr, 0.5, 1, 0.0, True, mesh),
                ]
            )
        for s_idx in range(num_seeds):
            sd = SEEDS[s_idx]
            for suf, label, arch, rg, ltype, lr_v, b1_v, nc, lgp, inst_n, spec_mesh in specs:
                job_steps = max(2, base_steps // nc) if nc > 1 else base_steps
                tag = f"m{size}_{suf}"
                jobs.append(
                    {
                        "tag": tag,
                        "cache_tag": f"{tag}_s{s_idx}",
                        "seed_idx": s_idx,
                        "group": grp,
                        "label": label,
                        "size": size,
                        "arch": arch,
                        "mesh_type": spec_mesh,
                        "r1_gamma": rg,
                        "lambda_gp": lgp,
                        "n_critic": nc,
                        "loss_type": ltype,
                        "use_inst_noise": inst_n,
                        "lr": lr_v,
                        "beta1": b1_v,
                        "steps": job_steps,
                        "latent_dim": int(cfg["latent"]["dim"]),
                        "latent_dist": latent_dist,
                        "input_scale_init": input_scale_init,
                        "bias_max": bias_max,
                        "batch_size": bsz,
                        "n_eval": n_eval,
                        "clf_epochs": clf_epochs,
                        "lr_decay_milestones": list(cfg["training"].get("lr_decay_milestones", [0.60, 0.85])),
                        "lr_decay_gamma": float(cfg["training"].get("lr_decay_gamma", 0.5)),
                        "synthetic": synthetic,
                        "out_dir": str(out_dir),
                        "seed": sd,
                    }
                )
    return jobs


def _build_mosaic(imgs: np.ndarray, rows: int = 5, cols: int = 6) -> np.ndarray:
    h, w = imgs.shape[1], imgs.shape[2]
    canvas = np.ones((rows * (h + 2) + 2, cols * (w + 2) + 2), dtype=np.float32) * 0.15
    for idx in range(min(len(imgs), rows * cols)):
        r, c = divmod(idx, cols)
        y0 = 2 + r * (h + 2)
        x0 = 2 + c * (w + 2)
        canvas[y0 : y0 + h, x0 : x0 + w] = imgs[idx]
    return canvas


def _plot_resolution_grid(
    size: int,
    opt_dim: int,
    agg_map: dict[str, dict[str, Any]],
    first_map: dict[str, dict[str, Any]],
    samples_map: dict[str, np.ndarray],
    x_te: np.ndarray,
    fig_path: Path,
    num_seeds: int,
    vp_v_tag: str,
    vp_r_tag: str,
) -> None:
    prefix = f"m{size}"
    a_mlp_v = agg_map[f"{prefix}_mlp_vanilla"]
    a_mlp_r = agg_map[f"{prefix}_mlp_r1"]
    a_vp_v = agg_map[vp_v_tag]
    a_vp_r = agg_map[vp_r_tag]

    m_mlp_v = first_map[f"{prefix}_mlp_vanilla"]
    m_mlp_r = first_map[f"{prefix}_mlp_r1"]
    m_vp_v = first_map[vp_v_tag]
    m_vp_r = first_map[vp_r_tag]

    fig = plt.figure(figsize=(14.6, 9.4), dpi=220)
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.20)

    real_imgs = x_te[:30].reshape(-1, size, size)
    panels = [
        (0, 0, real_imgs, rf"(a) Official ${size}\times {size}$ MNIST" + "\n(Real Dataset Ground Truth)"),
        (0, 1, samples_map[f"{prefix}_mlp_vanilla"][:30], rf"(b) ${size}\times {size}$ Classic MLP (Vanilla)" + f"\n{a_mlp_v['covered_classes_mean']:.1f}/10 Classes (FID={a_mlp_v['mnist_fid_mean']:.2f}±{a_mlp_v['mnist_fid_std']:.2f})"),
        (0, 2, samples_map[f"{prefix}_mlp_r1"][:30], rf"(c) ${size}\times {size}$ Classic MLP + $R_1$" + f"\n{a_mlp_r['covered_classes_mean']:.1f}/10 Classes (FID={a_mlp_r['mnist_fid_mean']:.2f}±{a_mlp_r['mnist_fid_std']:.2f})"),
        (1, 0, samples_map[vp_v_tag][:30], rf"(d) ${size}\times {size}$ Butterfly VP-OGAN (Vanilla, $N = {opt_dim}$)" + f"\n{a_vp_v['covered_classes_mean']:.1f}/10 Classes (FID={a_vp_v['mnist_fid_mean']:.2f}±{a_vp_v['mnist_fid_std']:.2f})"),
        (1, 1, samples_map[vp_r_tag][:30], rf"(e) ${size}\times {size}$ Butterfly VP-OGAN + $R_1$ ($N = {opt_dim}$)" + f"\n{a_vp_r['covered_classes_mean']:.1f}/10 Classes (FID={a_vp_r['mnist_fid_mean']:.2f}±{a_vp_r['mnist_fid_std']:.2f})"),
    ]
    for r_i, c_i, imgs, title in panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        ax.imshow(_build_mosaic(imgs, 5, 6), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.axis("off")

    ax = fig.add_subplot(gs[1, 2])
    digits = np.arange(10)
    ax.bar(digits - 0.30, m_mlp_v["class_probabilities"], width=0.20, color="#EF4444", alpha=0.88, label=f"MLP Vanilla (KL={m_mlp_v['mode_kl_divergence']:.2f})")
    ax.bar(digits - 0.10, m_mlp_r["class_probabilities"], width=0.20, color="#F59E0B", alpha=0.88, label=rf"MLP + $R_1$ (KL={m_mlp_r['mode_kl_divergence']:.3f})")
    ax.bar(digits + 0.10, m_vp_v["class_probabilities"], width=0.20, color="#0F766E", alpha=0.88, label=f"Butterfly VP Vanilla (KL={m_vp_v['mode_kl_divergence']:.3f})")
    ax.bar(digits + 0.30, m_vp_r["class_probabilities"], width=0.20, color="#1D5B9B", alpha=0.92, label=rf"Butterfly VP + $R_1$ (KL={m_vp_r['mode_kl_divergence']:.3f})")
    ax.axhline(0.10, color="#0F1216", ls="--", lw=1.3, label="Uniform (0.10)")
    ax.set_xticks(digits, [str(d) for d in digits])
    ax.set_xlabel("Official MNIST Digit Class (0–9)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Classifier-Predicted Frequency", fontsize=10.2, fontweight="bold")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_title(rf"(f) ${size}\times {size}$ Digit Class Balance & Mode KL", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(rf"Section 3.4: Official ${size}\times {size}$ MNIST ($N = {opt_dim}$ Butterfly, $d_z = 4$, {num_seeds}-Seed Stats)", fontsize=12.8, fontweight="bold", y=0.98)
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def aggregate_and_plot(
    all_jobs: list[dict[str, Any]],
    num_seeds: int,
    out_dir: Path = OUT_DIR,
    fig_dir: Path = FIG_DIR,
    synthetic: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    res_map = {j["cache_tag"]: json.loads((cache_dir / f"{j['cache_tag']}.json").read_text()) for j in all_jobs}

    label_by_tag = {j["tag"]: j["label"] for j in all_jobs}
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for j in all_jobs:
        by_tag.setdefault(j["tag"], []).append(res_map[j["cache_tag"]])

    agg_map: dict[str, dict[str, Any]] = {}
    first_map: dict[str, dict[str, Any]] = {}
    for tag, items in by_tag.items():
        first_map[tag] = items[0]
        ag: dict[str, Any] = {
            "tag": tag,
            "label": label_by_tag[tag],
            "group": items[0]["group"],
            "size": items[0]["size"],
            "arch": items[0]["arch"],
            "mesh_type": items[0]["mesh_type"],
            "latent_dist": items[0]["latent_dist"],
            "n_seeds": len(items),
            "classifier_test_acc": float(items[0]["classifier_test_acc"]),
            "per_seed": items,
        }
        for key in ("covered_classes", "mode_kl_divergence", "mode_js_divergence", "mnist_fid", "precision", "recall"):
            vals = np.array([float(x[key]) for x in items], dtype=np.float64)
            ag[f"{key}_mean"] = float(np.mean(vals))
            ag[f"{key}_std"] = float(np.std(vals))
        agg_map[tag] = ag

    samples_map = {j["tag"]: np.load(cache_dir / f"{j['cache_tag']}_samples.npy") for j in all_jobs if j["seed_idx"] == 0}

    m8_keys = [
        k
        for k in (
            "mlp_vanilla",
            "mlp_wgangp",
            "mlp_r1",
            "mlp_r1_lr3e4",
            "ogan_no_vp_vanilla",
            "vp_ogan_vanilla",
            "vp_ogan_r1",
            "bfly_no_vp_vanilla",
            "bfly_vp_vanilla",
            "bfly_vp_r1",
        )
        if f"m8_{k}" in agg_map
    ]
    m16_keys = [k for k in ("mlp_vanilla", "mlp_wgangp", "mlp_r1", "ogan_no_vp_vanilla", "vp_ogan_vanilla", "vp_ogan_r1") if f"m16_{k}" in agg_map]
    summary = {
        "num_seeds": num_seeds,
        "mnist_8x8": {k: agg_map[f"m8_{k}"] for k in m8_keys},
        "mnist_16x16": {k: agg_map[f"m16_{k}"] for k in m16_keys},
    }
    (out_dir / "sec3_4_complete_metrics.json").write_text(json.dumps(summary, indent=2))

    _, _, x_te_8, _ = load_official_mnist(8, data_dir=ROOT / "data", cache_dir=out_dir / "data_cache", synthetic_fallback=synthetic)
    _plot_resolution_grid(
        8,
        128,
        agg_map,
        first_map,
        samples_map,
        x_te_8,
        fig_dir / "sec3_4_fig6_mnist_8x8_and_16x16_comparison.png",
        num_seeds,
        "m8_bfly_vp_vanilla",
        "m8_bfly_vp_r1",
    )

    _, _, x_te_16, _ = load_official_mnist(16, data_dir=ROOT / "data", cache_dir=out_dir / "data_cache", synthetic_fallback=synthetic)
    _plot_resolution_grid(
        16,
        512,
        agg_map,
        first_map,
        samples_map,
        x_te_16,
        fig_dir / "sec3_4_fig6b_mnist_16x16_comparison.png",
        num_seeds,
        "m16_vp_ogan_vanilla",
        "m16_vp_ogan_r1",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.4 Official MNIST Suite (5-Seed Gaussian Prior)")
    parser.add_argument("--group", type=str, default="all", choices=["all", "classifiers", "mnist8", "mnist16", "plot"])
    parser.add_argument("--mesh16", type=str, default=None, choices=["butterfly", "clements"])
    parser.add_argument("--num-seeds", type=int, default=5, help="Number of random seeds per model (1..5)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic offline digits instead of official MNIST")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    num_seeds = 1 if args.smoke else max(1, min(5, int(args.num_seeds)))

    cfg8 = yaml.safe_load((ROOT / "configs" / "mnist_8x8.yaml").read_text())
    cfg16 = yaml.safe_load((ROOT / "configs" / "mnist_16x16.yaml").read_text())
    mesh16 = args.mesh16 or str(cfg16["generator"]["mesh_type"])

    if args.group in ("classifiers", "all"):
        for size in (8, 16):
            x_tr, y_tr, x_te, y_te = load_official_mnist(
                size,
                data_dir=ROOT / "data",
                cache_dir=out_dir / "data_cache",
                synthetic_fallback=args.synthetic,
            )
            _, acc = get_or_train_classifier(
                size, x_tr, y_tr, x_te, y_te, cache_dir=out_dir, epochs=2 if args.smoke else 10, force=args.force or args.synthetic
            )
            print(f"MNIST {size}x{size} classifier test acc = {acc:.2%}", flush=True)
        if args.group == "classifiers":
            return

    all_jobs = build_all_jobs(cfg8, cfg16, mesh16, num_seeds, args.smoke, args.synthetic, out_dir=out_dir)
    if args.group != "plot":
        target = all_jobs if args.group == "all" else [j for j in all_jobs if j["group"] == args.group]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_single_mnist_job, j, args.force or args.smoke) for j in target]
            for fut in as_completed(futs):
                _ = fut.result()

    if args.group in ("all", "plot"):
        aggregate_and_plot(all_jobs, num_seeds=num_seeds, out_dir=out_dir, fig_dir=fig_dir, synthetic=args.synthetic)
    print(f"Section 3.4 completed cleanly (group={args.group}, num_seeds={num_seeds}, mesh16={mesh16}, smoke={args.smoke}).")


if __name__ == "__main__":
    main()
