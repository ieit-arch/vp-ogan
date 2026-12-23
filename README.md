# VP-OGAN: Volume-Preserving Optical Generative Adversarial Networks

Official simulation and benchmarking code for the manuscript:

> **Mitigating mode collapse in volume-preserving optical generative adversarial networks**  
> Jinzhe Jiang, Xin Zhang\*, Chen Li, Yunlong Yu, and Hailing Liu  
> *IEIT SYSTEMS (Beijing) Co., Ltd. & IEIT SYSTEMS Co., Ltd.*  
> Manuscript submitted to *Photonics Research* (2026)

---

## Overview

**VP-OGAN** is a theory-driven, hardware-aware hybrid optoelectronic GAN generator designed to mitigate mode collapse and hyperparameter fragility in single-step optical generative modeling:

- **Determinant-one linear optoelectronic blocks**: Pairs passive Mach–Zehnder interferometer (MZI) Clements or $O(\log_2 N)$-depth butterfly unitary meshes ($\vert{}\det U_\ell\vert{} \equiv 1$) with coherent homodyne in-phase/quadrature (I/Q) optical–electrical–optical (O–E–O) unimodular gain modulation ($\det G_\ell = \prod_{k=1}^{2N} g_{\ell,k} \equiv 1$), cleanly separating exact linear unimodularity ($\det(G_\ell\tilde{U}_\ell)=\pm 1$) from bounded split-complex $\tanh_{\mathbb{C}}$ contraction.
- **Zero-padded single-quadrature Gaussian embedding ($d_z \ll N$)**: Breaks full-port unitary central-limit-theorem (CLT) re-Gaussianization while reducing input electro-optic modulators by $N/d_z$ ($2N/d_z$ relative to full I/Q encoding).
- **Reproducible 5-seed benchmarks & silicon-photonics link modeling**: Covers 8MoG, 25MoG, 30-cell $(B, H_D)$ stability basins, optimizer and regularization sweeps, official $8\times 8$ and $16\times 16$ MNIST (including $R_1$ complementarity and $9.0\times$–$9.1\times$ butterfly parameter reduction), full-link silicon-photonics impairment simulations (DAC quantization, thermal crosstalk, laser RIN, insertion loss, receiver noise), and closed multi-layer PPA scaling up to $N=512$.

---

## Repository Structure

```text
.
├── vp_ogan/
│   ├── __init__.py          # Package exports
│   ├── layers.py            # Unimodular I/Q VGA scaling, split-complex tanh, readout layers
│   ├── models.py            # VPOGANGenerator (Clements / Butterfly) and digital baselines
│   ├── butterfly.py         # Structured O(log2 N)-depth butterfly unitary mesh
│   ├── neurophox_rm.py      # Pure NumPy/BLAS Clements rectangular MZI mesh implementation
│   ├── hardware.py          # Full-link silicon-photonics noise, crosstalk, and quantization models
│   ├── datasets.py          # 8MoG, 25MoG, latent samplers, and official MNIST loader
│   └── metrics.py           # Mode coverage, KL, high-quality rate, Jacobian SVD, FID, Precision/Recall
├── configs/
│   ├── mog_8.yaml           # 8-mode Gaussian mixture configuration
│   ├── mog_25.yaml          # 25-mode 5x5 Gaussian mixture configuration
│   ├── mnist_8x8.yaml       # Official 8x8 MNIST configuration (N=128)
│   └── mnist_16x16.yaml     # Official 16x16 MNIST configuration (N=512)
├── experiments/
│   ├── plot_fig1_architecture.py  # Fig. 1: End-to-end architecture & I/Q O-E-O node schematic
│   ├── run_sec3_1.py              # Sec. 3.1: 8MoG, CLT ablation, 25MoG, Jacobian SVD (Table 1, Figs. 2-4)
│   ├── run_sec3_2.py              # Sec. 3.2: 30-cell (B, H_D) stability basin & LR/beta1 sweeps (Figs. 5-6)
│   ├── run_sec3_3.py              # Sec. 3.3: Regularization ablation, WGAN-GP, H=38, R1 sweep (Table 2, Fig. 7)
│   ├── run_sec3_4.py              # Sec. 3.4: Official 8x8 & 16x16 MNIST 5-seed benchmarks (Table 3, Fig. 8)
│   ├── run_butterfly.py           # Sec. 3.4: Butterfly 8x8 MNIST 5-seed validation
│   ├── run_sec3_5.py              # Sec. 3.5: Full-link silicon-photonics & PPA scaling (Fig. 9, Table 4)
│   ├── format_server_tables.py    # Export summary JSON metrics into formatted LaTeX tables
│   └── run_all_server.sh          # End-to-end reproduction script
├── tests/
│   └── test_layers_and_models.py  # Unit tests for unitarity, unimodularity, and forward/backward passes
├── results/                       # (Optional) Precomputed 5-seed summary JSONs & server_tables.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Installation

The core `vp_ogan` library and all benchmark scripts run on **pure NumPy/BLAS** (no GPU or PyTorch required).

- **Python**: `>= 3.12`
- **Dependencies**: `numpy`, `matplotlib`, `pyyaml`, `pillow`, `pytest`

```bash
git clone https://github.com/ieit-arch/vp-ogan.git
cd vp-ogan

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy matplotlib pyyaml pillow pytest scipy
```

Verify the installation with the unit tests:

```bash
pytest tests/test_layers_and_models.py -q
```

---

## Preparing the Official MNIST Dataset (Required for Section 3.4)

`vp_ogan/datasets.py` loads the official 60k/10k MNIST IDX files from `data/MNIST/raw/` and downsamples them via `PIL.Image.Resampling.BOX` to $8\times 8$ and $16\times 16$. Before running `run_sec3_4.py` or `run_butterfly.py`, download the four raw files:

```bash
mkdir -p data/MNIST/raw
BASE_URL="[https://ossci-datasets.s3.amazonaws.com/mnist](https://ossci-datasets.s3.amazonaws.com/mnist)"
for f in \
  train-images-idx3-ubyte.gz \
  train-labels-idx1-ubyte.gz \
  t10k-images-idx3-ubyte.gz \
  t10k-labels-idx1-ubyte.gz; do
  curl -fsSL "${BASE_URL}/${f}" -o "data/MNIST/raw/${f}"
done
```

> *(Optional)* If you already have `torchvision` installed, `python3 -c "import torchvision; torchvision.datasets.MNIST('data', download=True)"` places the files in the exact same directory.

---

## Reproducing Paper Results

### 1. Run Individual Sections

All multi-seed experiments accept `--workers <N>` to parallelize across CPU cores (example below uses 16 workers):

```bash
# Figure 1: Architecture & coherent homodyne I/Q O-E-O schematic
python experiments/plot_fig1_architecture.py

# Section 3.1: 5-seed 8MoG, full-port vs. zero-padded CLT ablation, 25MoG, Jacobian SVD (Table 1, Figs. 2-4)
python experiments/run_sec3_1.py --workers 16

# Section 3.2: 30-cell (B, H_D) stability basin & 5-seed LR / beta_1 sweeps (Figs. 5-6)
python experiments/run_sec3_2.py --workers 16

# Section 3.3: 5-seed regularization ablation (OrthoReg, SN, WGAN-GP, R1) & H=38 matched MLP (Table 2, Fig. 7)
python experiments/run_sec3_3.py --workers 16 --num-seeds 5

# Section 3.4: 5-seed official 8x8 & 16x16 MNIST benchmarks (Table 3, Fig. 8)
python experiments/run_sec3_4.py --workers 16 --num-seeds 5
python experiments/run_butterfly.py --workers 16 --num-seeds 5

# Section 3.5: Full-link silicon-photonics hardware simulation (5 virtual chips x 10 MC) & PPA scaling (Fig. 9, Table 4)
python experiments/run_sec3_5.py --workers 16 --num-seeds 5
```

### 2. Run the Full Suite & Export Tables

```bash
bash experiments/run_all_server.sh 16
```

To regenerate the formatted numerical tables directly from the summary JSON files in `results/` without rerunning training:

```bash
python experiments/format_server_tables.py --results-root results --out-file results/server_tables.txt
```

---

## Citation

If you find this code or analysis useful in your research, please cite:

```bibtex
@article{Jiang2026VPOGAN,
  title   = {Mitigating mode collapse in volume-preserving optical generative adversarial networks},
  author  = {Jiang, Jinzhe and Zhang, Xin and Li, Chen and Yu, Yunlong and Liu, Hailing},
  journal = {Photonics Research},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions regarding the manuscript or codebase, please contact Jinzhe Jiang (`jiangjinzhe@ieisystem.com`).
