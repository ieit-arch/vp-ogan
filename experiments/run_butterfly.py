"""O(log2 N)-Depth Butterfly Unitary VP-OGAN MNIST 8x8 Validation (5-Seed Gaussian Prior):
- Unitarity & determinant sanity check on ButterflyUnitaryLayer(32)
- Official 8x8 MNIST (N=128, 7 Butterfly stages, 3 layers, Vanilla & +R1, 5,000 steps, 5 seeds)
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

from vp_ogan.butterfly import ButterflyUnitaryLayer
from vp_ogan.datasets import load_official_mnist, sample_latent
from vp_ogan.layers import AdamOptimizer
from vp_ogan.metrics import evaluate_generated_mnist, get_or_train_classifier
from vp_ogan.models import Discriminator, VPOGANGenerator, bce_with_logits_forward_backward

SEEDS = [42, 142, 242, 342, 442]
OUT_DIR = ROOT / "results" / "butterfly"
FIG_DIR = ROOT / "figures"


def _run_bfly_job(job: dict[str, Any], force: bool = False) -> dict[str, Any]:
    out_dir = Path(job["out_dir"])
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{job['cache_tag']}.json"
    samples_path = cache_dir / f"{job['cache_tag']}_samples.npy"
    need_samples = int(job["seed_idx"]) == 0
    if cache_path.exists() and (not need_samples or samples_path.exists()) and not force:
        return json.loads(cache_path.read_text())

    size = 8
    opt_dim = 128
    out_dim = 64
    r1 = float(job["r1"])
    seed = int(job["seed"])
    steps = int(job["steps"])
    bsz = int(job["bsz"])
    n_eval = int(job["n_eval"])
    lr = float(job["lr"])
    ms_m = list(job["lr_decay_milestones"])
    g_m = float(job["lr_decay_gamma"])
    latent_dist = str(job["latent_dist"])
    input_scale_init = float(job["input_scale_init"])
    bias_max = float(job["bias_max"])
    synthetic = bool(job["synthetic"])

    x_tr, y_tr, x_te, y_te = load_official_mnist(
        size,
        data_dir=ROOT / "data",
        cache_dir=out_dir / "data_cache",
        synthetic_fallback=synthetic,
    )
    clf, _ = get_or_train_classifier(
        size, x_tr, y_tr, x_te, y_te, cache_dir=out_dir, epochs=2 if synthetic else 10, force=force and synthetic
    )

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    gen = VPOGANGenerator(
        latent_dim=4,
        optical_dim=opt_dim,
        output_dim=out_dim,
        layers=3,
        mesh_type="butterfly",
        input_scale_init=input_scale_init,
        max_log_scale=2.5,
        bias_max=bias_max,
        final_bias=True,
        readout_mode="balanced",
        output_activation="sigmoid",
        use_out_bias=True,
        out_bias_init=-1.5,
        seed=seed,
    )
    disc = Discriminator(input_dim=out_dim, hidden_dim=128, negative_slope=0.01, seed=seed + 100)
    decay_steps = {int(steps * float(m)) for m in ms_m if int(steps * float(m)) > 0}
    opt_g = AdamOptimizer(gen.parameters(), lr=lr, beta1=0.5, beta2=0.999)
    opt_d = AdamOptimizer(disc.parameters(), lr=lr, beta1=0.5, beta2=0.999)
    n_train = x_tr.shape[0]
    for s in range(1, steps + 1):
        if s in decay_steps:
            opt_g.lr *= g_m
            opt_d.lr *= g_m
        inst_std = 0.05 * max(0.0, 1.0 - s / float(steps))
        opt_d.zero_grad()
        xr = x_tr[rng.integers(0, n_train, size=bsz)].astype(np.float64)
        zf = sample_latent(bsz, 4, latent_dist, rng)
        xf = gen.forward(zf)
        xr_in = xr + rng.normal(0.0, inst_std, size=xr.shape) if inst_std > 0 else xr
        xf_in = xf + rng.normal(0.0, inst_std, size=xf.shape) if inst_std > 0 else xf
        _, gr = bce_with_logits_forward_backward(disc.forward(xr_in), 1.0)
        disc.backward(0.5 * gr, True)
        _, gf = bce_with_logits_forward_backward(disc.forward(xf_in), 0.0)
        disc.backward(0.5 * gf, True)
        if r1 > 0.0:
            disc.add_r1_gradient_penalty(xr, r1)
        opt_d.step()

        opt_g.zero_grad()
        z2 = sample_latent(bsz, 4, latent_dist, rng)
        xf2 = gen.forward(z2)
        xf2_in = xf2 + rng.normal(0.0, inst_std, size=xf2.shape) if inst_std > 0 else xf2
        _, gg = bce_with_logits_forward_backward(disc.forward(xf2_in), 1.0)
        gen.backward(disc.backward(gg, False))
        opt_g.step()

    z_ev = sample_latent(n_eval, 4, latent_dist, np.random.default_rng(999 + seed))
    imgs = np.clip(gen.forward(z_ev), 0.0, 1.0)
    ev = evaluate_generated_mnist(imgs, x_te, clf)
    dt = time.perf_counter() - t0
    out = {
        "key": job["key"],
        "cache_tag": job["cache_tag"],
        "seed": seed,
        "seed_idx": int(job["seed_idx"]),
        "steps": steps,
        "covered_classes": int(ev["covered_classes"]),
        "mode_kl": float(ev["mode_kl_divergence"]),
        "mode_js": float(ev["mode_js_divergence"]),
        "fid": float(ev["mnist_fid"]),
        "precision": float(ev["precision"]),
        "recall": float(ev["recall"]),
        "elapsed_s": round(dt, 1),
    }
    if need_samples:
        np.save(samples_path, imgs[:16].reshape(-1, size, size).astype(np.float32))
    cache_path.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Butterfly Unitary VP-OGAN MNIST 8x8 Validation (5-Seed Gaussian Prior)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for JSON metrics")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR, help="Output directory for figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    num_seeds = 1 if args.smoke else max(1, min(5, int(args.num_seeds)))

    cfg8 = yaml.safe_load((ROOT / "configs" / "mnist_8x8.yaml").read_text())
    assert cfg8["latent"]["dim"] == 4
    latent_dist = str(cfg8["latent"]["distribution"])
    input_scale_init = float(cfg8["generator"]["input_scale_init"])
    bias_max = float(cfg8["generator"]["bias_max"])
    lr = float(cfg8["training"]["lr"])

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    u_test = ButterflyUnitaryLayer(32, np.random.default_rng(0)).unitary_matrix()
    unitary_err = float(np.max(np.abs(u_test.conj().T @ u_test - np.eye(32))))
    det_abs = float(np.abs(np.linalg.det(u_test)))

    steps = 4 if args.smoke else int(cfg8["training"]["steps"])
    bsz = 16 if args.smoke else int(cfg8["training"]["batch_size"])
    ms_m = list(cfg8["training"].get("lr_decay_milestones", [0.60, 0.85]))
    g_m = float(cfg8["training"].get("lr_decay_gamma", 0.5))
    n_eval_mnist = 200 if args.smoke else 4000

    x_tr, y_tr, x_te, y_te = load_official_mnist(
        8, data_dir=ROOT / "data", cache_dir=out_dir / "data_cache", synthetic_fallback=args.synthetic
    )
    _ = get_or_train_classifier(
        8, x_tr, y_tr, x_te, y_te, cache_dir=out_dir, epochs=2 if args.smoke else 10, force=args.force and args.synthetic
    )

    jobs: list[dict[str, Any]] = []
    for s_idx in range(num_seeds):
        sd = SEEDS[s_idx]
        for r1 in (0.0, 1.0):
            key = f"mnist_8x8_{'vanilla' if r1 == 0 else 'r1'}"
            jobs.append(
                {
                    "key": key,
                    "cache_tag": f"{key}_s{s_idx}",
                    "seed": sd,
                    "seed_idx": s_idx,
                    "r1": r1,
                    "steps": steps,
                    "bsz": bsz,
                    "n_eval": n_eval_mnist,
                    "lr": lr,
                    "lr_decay_milestones": ms_m,
                    "lr_decay_gamma": g_m,
                    "latent_dist": latent_dist,
                    "input_scale_init": input_scale_init,
                    "bias_max": bias_max,
                    "synthetic": args.synthetic,
                    "out_dir": str(out_dir),
                }
            )

    by_key: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_bfly_job, j, args.force or args.smoke) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            by_key.setdefault(res["key"], []).append(res)

    mnist_res: dict[str, Any] = {}
    sample_panels: dict[str, np.ndarray] = {}
    for key in ("mnist_8x8_vanilla", "mnist_8x8_r1"):
        items = sorted(by_key[key], key=lambda x: x["seed_idx"])
        ag: dict[str, Any] = {"steps": steps, "n_seeds": num_seeds, "latent_dist": latent_dist, "per_seed": items}
        for fld in ("covered_classes", "mode_kl", "mode_js", "fid", "precision", "recall"):
            vals = np.array([float(x[fld]) for x in items], dtype=np.float64)
            ag[fld] = float(np.mean(vals))
            ag[f"{fld}_std"] = float(np.std(vals))
        mnist_res[key] = ag
        sample_panels[key] = np.load(out_dir / "cache" / f"{key}_s0_samples.npy")

    out_data = {
        "unitary_err": unitary_err,
        "det_abs": det_abs,
        "num_seeds": num_seeds,
        "latent_dist": latent_dist,
        "input_scale_init": input_scale_init,
        "mnist": mnist_res,
    }
    (out_dir / "butterfly_validation.json").write_text(json.dumps(out_data, indent=2))

    fig, axes = plt.subplots(1, len(sample_panels), figsize=(8.5, 4.0), dpi=180)
    if len(sample_panels) == 1:
        axes = [axes]
    for ax, (k, imgs) in zip(axes, sample_panels.items()):
        h, w = imgs.shape[1], imgs.shape[2]
        grid = np.zeros((4 * h, 4 * w))
        for idx in range(min(16, len(imgs))):
            r, c = divmod(idx, 4)
            grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = imgs[idx]
        ax.imshow(grid, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"{k}\nFID={mnist_res[k]['fid']:.2f}±{mnist_res[k]['fid_std']:.2f}", fontweight="bold")
        ax.axis("off")
    fig.savefig(fig_dir / "butterfly_mnist_samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Butterfly validation completed cleanly (num_seeds={num_seeds}, smoke={args.smoke}, dist={latent_dist}).")


if __name__ == "__main__":
    main()
