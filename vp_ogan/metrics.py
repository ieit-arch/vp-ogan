"""Evaluation metrics for MoG mode coverage and MNIST class balance / Feature FID."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import sqrtm

from .layers import AdamOptimizer


def evaluate_mog_samples(
    generated: np.ndarray,
    centers: np.ndarray,
    std: float,
    sigma_thresh: float = 3.0,
    min_mode_fraction: float = 0.005,
) -> dict[str, Any]:
    """Compute mode coverage, 3-sigma high-quality ratio, KL/JS divergence, and within-mode spread."""
    n_samples = generated.shape[0]
    n_modes = centers.shape[0]

    diff = generated[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    nearest_mode = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(n_samples), nearest_mode]

    hq_mask = min_dist <= (sigma_thresh * std)
    hq_ratio = float(np.mean(hq_mask))

    counts_all = np.bincount(nearest_mode, minlength=n_modes)
    fractions_all = counts_all / float(max(n_samples, 1))

    valid_mask = min_dist <= (4.0 * std)
    counts_valid = (
        np.bincount(nearest_mode[valid_mask], minlength=n_modes)
        if np.any(valid_mask)
        else np.zeros(n_modes, dtype=int)
    )
    fractions_valid = counts_valid / float(max(n_samples, 1))
    covered_modes = int(np.sum(fractions_valid >= min_mode_fraction))
    nonzero_modes = int(np.sum(counts_valid > 0))

    p_unif = np.full(n_modes, 1.0 / n_modes)
    p_emp = np.clip(fractions_all, 1e-10, 1.0)
    p_emp /= np.sum(p_emp)
    kl_div = float(np.sum(p_emp * np.log(p_emp / p_unif)))
    m_dist = 0.5 * (p_emp + p_unif)
    js_div = float(
        0.5 * np.sum(p_emp * np.log(p_emp / m_dist))
        + 0.5 * np.sum(p_unif * np.log(p_unif / m_dist))
    )

    spreads: list[float | None] = []
    for m in range(n_modes):
        pts = generated[nearest_mode == m]
        if pts.shape[0] == 0:
            spreads.append(None)
        else:
            spreads.append(float(np.mean(np.linalg.norm(pts - centers[m], axis=1))))

    valid_spreads = [s for s in spreads if s is not None]
    mean_spread = float(np.mean(valid_spreads)) if valid_spreads else float("nan")

    return {
        "covered_modes": covered_modes,
        "nonzero_modes": nonzero_modes,
        "total_modes": n_modes,
        "coverage_ratio": float(covered_modes / n_modes),
        "high_quality_ratio_3sigma": hq_ratio,
        "kl_divergence": kl_div,
        "js_divergence": js_div,
        "mean_within_mode_spread": mean_spread,
        "mode_fractions": fractions_all.tolist(),
        "within_mode_spread": spreads,
    }


class MNISTEvalClassifier:
    """2-hidden-layer MLP classifier trained on MNIST for Mode KL and 64-dim Feature FID."""

    def __init__(self, input_dim: int, seed: int = 1234) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((input_dim, 128)) * math.sqrt(2.0 / input_dim)).astype(np.float32)
        self.b1 = np.zeros(128, dtype=np.float32)
        self.w2 = (rng.standard_normal((128, 64)) * math.sqrt(2.0 / 128.0)).astype(np.float32)
        self.b2 = np.zeros(64, dtype=np.float32)
        self.w3 = (rng.standard_normal((64, 10)) * math.sqrt(2.0 / 64.0)).astype(np.float32)
        self.b3 = np.zeros(10, dtype=np.float32)

    def forward_features_and_logits(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x32 = np.asarray(x, dtype=np.float32)
        h1 = np.maximum(0.0, x32 @ self.w1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.w2 + self.b2)
        logits = h2 @ self.w3 + self.b3
        return h2, logits

    def train_on_mnist(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_te: np.ndarray,
        y_te: np.ndarray,
        epochs: int = 10,
    ) -> float:
        rng = np.random.default_rng(42)
        params = [
            (self.w1, np.zeros_like(self.w1)),
            (self.b1, np.zeros_like(self.b1)),
            (self.w2, np.zeros_like(self.w2)),
            (self.b2, np.zeros_like(self.b2)),
            (self.w3, np.zeros_like(self.w3)),
            (self.b3, np.zeros_like(self.b3)),
        ]
        opt = AdamOptimizer(params, lr=2e-3, beta1=0.9, beta2=0.999)
        n = x_tr.shape[0]
        bs = 256
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                xb = x_tr[idx]
                yb = y_tr[idx]
                opt.zero_grad()

                u1 = xb @ self.w1 + self.b1
                h1 = np.maximum(0.0, u1)
                u2 = h1 @ self.w2 + self.b2
                h2 = np.maximum(0.0, u2)
                logits = h2 @ self.w3 + self.b3

                logits_shift = logits - np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits_shift)
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                g_logits = probs
                g_logits[np.arange(len(yb)), yb] -= 1.0
                g_logits /= float(len(yb))

                params[4][1][:] = h2.T @ g_logits
                params[5][1][:] = np.sum(g_logits, axis=0)
                g_h2 = (g_logits @ self.w3.T) * (u2 > 0)
                params[2][1][:] = h1.T @ g_h2
                params[3][1][:] = np.sum(g_h2, axis=0)
                g_h1 = (g_h2 @ self.w2.T) * (u1 > 0)
                params[0][1][:] = xb.T @ g_h1
                params[1][1][:] = np.sum(g_h1, axis=0)
                opt.step()

        _, te_logits = self.forward_features_and_logits(x_te)
        return float(np.mean(np.argmax(te_logits, axis=1) == y_te))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2, w3=self.w3, b3=self.b3)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.w1, self.b1 = d["w1"], d["b1"]
        self.w2, self.b2 = d["w2"], d["b2"]
        self.w3, self.b3 = d["w3"], d["b3"]


def get_or_train_classifier(
    size: int,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    cache_dir: str | Path = "results/sec3_4",
    epochs: int = 10,
    force: bool = False,
) -> tuple[MNISTEvalClassifier, float]:
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clf_path = out_dir / f"mnist_clf_{size}x{size}.npz"
    meta_path = out_dir / f"mnist_clf_{size}x{size}.json"
    clf = MNISTEvalClassifier(size * size)
    if clf_path.exists() and meta_path.exists() and not force:
        clf.load(clf_path)
        acc = json.loads(meta_path.read_text())["test_accuracy"]
        return clf, float(acc)
    acc = clf.train_on_mnist(x_tr, y_tr, x_te, y_te, epochs=epochs)
    clf.save(clf_path)
    meta_path.write_text(json.dumps({"size": size, "test_accuracy": acc}, indent=2))
    return clf, acc


def compute_knn_precision_recall(
    feat_real: np.ndarray,
    feat_gen: np.ndarray,
    k: int = 5,
) -> tuple[float, float]:
    """Compute Improved Precision & Recall (Kynkaanmiemi et al., NeurIPS 2019) in feature space."""
    fr = np.asarray(feat_real, dtype=np.float64)
    fg = np.asarray(feat_gen, dtype=np.float64)
    n_r = fr.shape[0]
    n_g = fg.shape[0]
    k_eff = min(int(k), n_r - 1, n_g - 1)
    if k_eff < 1:
        return 0.0, 0.0

    r_sq = np.sum(fr * fr, axis=1, keepdims=True)
    g_sq = np.sum(fg * fg, axis=1, keepdims=True)

    d_rr = np.maximum(r_sq + r_sq.T - 2.0 * (fr @ fr.T), 0.0)
    np.fill_diagonal(d_rr, np.inf)
    radii_r = np.partition(d_rr, k_eff - 1, axis=1)[:, k_eff - 1]

    d_gg = np.maximum(g_sq + g_sq.T - 2.0 * (fg @ fg.T), 0.0)
    np.fill_diagonal(d_gg, np.inf)
    radii_g = np.partition(d_gg, k_eff - 1, axis=1)[:, k_eff - 1]

    d_rg = np.maximum(r_sq + g_sq.T - 2.0 * (fr @ fg.T), 0.0)
    precision = float(np.mean(np.any(d_rg <= radii_r[:, None], axis=0)))
    recall = float(np.mean(np.any(d_rg <= radii_g[None, :], axis=1)))
    return precision, recall


def evaluate_generated_mnist(
    gen_imgs: np.ndarray,
    real_imgs: np.ndarray,
    clf: MNISTEvalClassifier,
) -> dict[str, Any]:
    """Compute 10-class coverage, Mode KL/JS, 64-dim Feature-Space FID, and k-NN Precision/Recall."""
    feat_r, _ = clf.forward_features_and_logits(real_imgs[: min(4000, len(real_imgs))])
    feat_g, logits_g = clf.forward_features_and_logits(gen_imgs)

    preds = np.argmax(logits_g, axis=1)
    counts = np.bincount(preds, minlength=10)
    probs = counts / float(len(preds))
    covered_classes = int(np.sum(probs >= 0.01))

    p_unif = np.full(10, 0.1)
    p_emp = np.clip(probs, 1e-10, 1.0)
    p_emp /= np.sum(p_emp)
    kl_div = float(np.sum(p_emp * np.log(p_emp / p_unif)))
    m_dist = 0.5 * (p_emp + p_unif)
    js_div = float(0.5 * np.sum(p_emp * np.log(p_emp / m_dist)) + 0.5 * np.sum(p_unif * np.log(p_unif / m_dist)))

    fr64 = feat_r.astype(np.float64)
    fg64 = feat_g.astype(np.float64)
    mu_r = np.mean(fr64, axis=0)
    mu_g = np.mean(fg64, axis=0)
    cov_r = np.cov(fr64, rowvar=False) + np.eye(fr64.shape[1]) * 1e-4
    cov_g = np.cov(fg64, rowvar=False) + np.eye(fg64.shape[1]) * 1e-4
    covmean = sqrtm(cov_r @ cov_g)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(np.sum((mu_r - mu_g) ** 2) + np.trace(cov_r + cov_g - 2.0 * covmean))
    precision, recall = compute_knn_precision_recall(fr64, fg64, k=5)

    return {
        "covered_classes": covered_classes,
        "class_probabilities": probs.tolist(),
        "mode_kl_divergence": kl_div,
        "mode_js_divergence": js_div,
        "mnist_fid": fid,
        "precision": precision,
        "recall": recall,
    }
