#!/usr/bin/env bash
set -euo pipefail

WORKERS="${1:-16}"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"        # uv environment (server)
  elif [ -x ".pixi/envs/default/bin/python" ]; then
    PYTHON_BIN=".pixi/envs/default/bin/python"   # pixi environment (local)
  else
    PYTHON_BIN="python3"
  fi
fi
echo "Using Python: $PYTHON_BIN"
mkdir -p results figures paper/overleaf_source

echo "[1/8] Running unit tests..."
"$PYTHON_BIN" -m pytest tests/ -q

echo "[2/8] Rendering Figure 1 schematic..."
"$PYTHON_BIN" experiments/plot_fig1_architecture.py

echo "[3/8] Running Section 3.1 (5-seed 8MoG Main + CLT + 25MoG)..."
"$PYTHON_BIN" experiments/run_sec3_1.py --workers "$WORKERS"

echo "[4/8] Running Section 3.2 (25MoG Basin + 5-seed LR/beta1 sweeps)..."
"$PYTHON_BIN" experiments/run_sec3_2.py --workers "$WORKERS"

echo "[5/8] Running Section 3.3 (5-seed Dual-Regime Ablation + WGAN-GP + H=38 + R1 sweep)..."
"$PYTHON_BIN" experiments/run_sec3_3.py --workers "$WORKERS" --num-seeds 5

echo "[6/8] Running Section 3.4 (5-seed Official 8x8 & 16x16 MNIST)..."
"$PYTHON_BIN" experiments/run_sec3_4.py --workers "$WORKERS" --num-seeds 5

echo "[7/8] Running Butterfly 8x8 MNIST (5-seed) & Section 3.5 (5 Virtual Chips x 10 MC)..."
"$PYTHON_BIN" experiments/run_butterfly.py --workers "$WORKERS" --num-seeds 5
"$PYTHON_BIN" experiments/run_sec3_5.py --workers "$WORKERS" --num-seeds 5

echo "[8/8] Copying figures to paper/overleaf_source/ and formatting LaTeX tables..."
cp -f figures/fig1_vp_ogan_architecture.pdf paper/overleaf_source/
cp -f figures/sec3_1_fig1_8mog_baseline_and_clt_ablation.png paper/overleaf_source/
cp -f figures/sec3_1_fig2_25mog_grid_comparison.png paper/overleaf_source/
cp -f figures/sec3_1_fig3_jacobian_singular_value_spectrum.png paper/overleaf_source/
cp -f figures/sec3_2_fig4_stability_basin_1x2.png paper/overleaf_source/
cp -f figures/sec3_2_fig5_lr_and_beta1_sensitivity.png paper/overleaf_source/
cp -f figures/sec3_3_fig5_regularization_ablation.png paper/overleaf_source/
cp -f figures/sec3_4_fig6_mnist_8x8_and_16x16_comparison.png paper/overleaf_source/
cp -f figures/sec3_5_fig9_full_link_hardware_simulation.png paper/overleaf_source/

"$PYTHON_BIN" experiments/format_server_tables.py --results-root results --out-file results/server_tables.txt
echo "Tables saved to results/server_tables.txt"
echo "All 5-seed server runs and table exports completed."
