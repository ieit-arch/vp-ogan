"""Datasets and latent samplers for 8MoG, 25MoG, and official 8x8 / 16x16 MNIST."""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def get_eight_gaussian_centers() -> tuple[np.ndarray, float]:
    centers = np.array(
        [
            [0.85, 0.5],
            [0.7475, 0.7475],
            [0.5, 0.85],
            [0.2525, 0.7475],
            [0.15, 0.5],
            [0.2525, 0.2525],
            [0.5, 0.15],
            [0.7475, 0.2525],
        ],
        dtype=np.float64,
    )
    return centers, 0.03


def get_grid_5x5_centers() -> tuple[np.ndarray, float]:
    coords = [0.1, 0.3, 0.5, 0.7, 0.9]
    centers = np.array([[x, y] for x in coords for y in coords], dtype=np.float64)
    return centers, 0.025


def sample_mog(
    centers: np.ndarray,
    std: float,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    idx = rng.integers(0, centers.shape[0], size=batch_size)
    return centers[idx] + rng.normal(0.0, std, size=(batch_size, centers.shape[1]))


def sample_latent(
    batch_size: int,
    latent_dim: int = 4,
    distribution: str = "uniform",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    r = rng if rng is not None else np.random.default_rng()
    dist = str(distribution).lower()
    if dist in ("uniform", "unif"):
        bound = math.sqrt(3.0)
        return r.uniform(-bound, bound, size=(batch_size, latent_dim))
    if dist in ("normal", "gaussian"):
        return r.standard_normal((batch_size, latent_dim))
    raise ValueError(f"Unsupported latent distribution '{distribution}'")


def _generate_synthetic_mnist(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 10-class synthetic patterns for offline smoke verification."""
    rng = np.random.default_rng(12345)
    n_tr, n_te = 2000, 500
    templates = np.zeros((10, size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = (size - 1) / 2.0, (size - 1) / 2.0
    for d in range(10):
        angle = 2.0 * math.pi * d / 10.0
        px = cx + 0.3 * size * math.cos(angle)
        py = cy + 0.3 * size * math.sin(angle)
        blob = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (0.14 * size * size))
        bar = np.exp(-((xx - cx) * math.sin(angle) - (yy - cy) * math.cos(angle)) ** 2 / (0.06 * size * size))
        templates[d] = np.clip(0.65 * blob + 0.35 * bar, 0.0, 1.0)

    def make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 10, size=n, dtype=np.uint8)
        x = templates[y] + rng.normal(0.0, 0.06, size=(n, size, size)).astype(np.float32)
        return np.clip(x, 0.0, 1.0).reshape(n, size * size), y

    x_tr, y_tr = make_split(n_tr)
    x_te, y_te = make_split(n_te)
    return x_tr, y_tr, x_te, y_te


def load_official_mnist(
    size: int,
    data_dir: str | Path = "data",
    cache_dir: str | Path | None = None,
    synthetic_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official 60k train / 10k test MNIST, downsample via PIL BOX filter to (size, size) in [0, 1]."""
    if synthetic_fallback:
        return _generate_synthetic_mnist(size)

    data_root = Path(data_dir)
    c_dir = Path(cache_dir) if cache_dir is not None else (data_root / "cache")
    c_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = c_dir / f"mnist_{size}x{size}.npz"
    if cache_npz.exists():
        d = np.load(cache_npz)
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]

    raw_dir = data_root / "MNIST" / "raw"
    req_gz = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    req_raw = [name[:-3] for name in req_gz]

    def find_file(gz_name: str, raw_name: str) -> tuple[Path, bool]:
        if (raw_dir / gz_name).exists():
            return raw_dir / gz_name, True
        if (raw_dir / raw_name).exists():
            return raw_dir / raw_name, False
        raise FileNotFoundError(f"Missing MNIST file {gz_name} / {raw_name} in {raw_dir}")

    def read_imgs(gz_name: str, raw_name: str) -> np.ndarray:
        p, is_gz = find_file(gz_name, raw_name)
        opener: Any = gzip.open if is_gz else open
        with opener(p, "rb") as f:
            _, n, r, c = struct.unpack(">IIII", f.read(16))
            raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r, c)
        resized = np.empty((n, size, size), dtype=np.float32)
        resample = Image.Resampling.BOX
        for i in range(n):
            img = Image.fromarray(raw[i], mode="L").resize((size, size), resample=resample)
            resized[i] = np.asarray(img, dtype=np.float32) / 255.0
        return resized.reshape(n, size * size)

    def read_lbls(gz_name: str, raw_name: str) -> np.ndarray:
        p, is_gz = find_file(gz_name, raw_name)
        opener: Any = gzip.open if is_gz else open
        with opener(p, "rb") as f:
            _, n = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), dtype=np.uint8).copy()

    x_tr = read_imgs(req_gz[0], req_raw[0])
    y_tr = read_lbls(req_gz[1], req_raw[1])
    x_te = read_imgs(req_gz[2], req_raw[2])
    y_te = read_lbls(req_gz[3], req_raw[3])
    np.savez_compressed(cache_npz, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return x_tr, y_tr, x_te, y_te
