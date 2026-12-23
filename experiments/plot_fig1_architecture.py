"""Generate two-panel publication-grade Figure 1 for VP-OGAN:
  (a) End-to-End Hybrid Optoelectronic Generator Architecture
  (b) Hardware Realization of Layer-l Coherent Homodyne I/Q O-E-O & Unimodular Scaling Node

Outputs:
  - paper/overleaf_source/fig1_vp_ogan_architecture.pdf
  - figures/fig1_vp_ogan_architecture.pdf
  - figures/fig1_vp_ogan_architecture.png
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OPTICA_BLUE = "#004A87"
OPTICA_TEAL = "#007A78"
OPTICA_ORANGE = "#C85A17"
OPTICA_LIGHT_BLUE = "#EBF3FA"
OPTICA_LIGHT_TEAL = "#E6F4F3"
OPTICA_LIGHT_ORANGE = "#FDF1E8"
SLATE = "#1E293B"
MUTED = "#475569"
BORDER_GRAY = "#94A3B8"
ELEC_GRAY = "#F1F5F9"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = OPTICA_LIGHT_BLUE,
    ec: str = OPTICA_BLUE,
    lw: float = 1.5,
    pad: float = 0.008,
    title_color: str = SLATE,
    title_size: float = 9.4,
    sub_size: float = 7.8,
    title_y: float = 0.68,
    sub_y: float = 0.30,
    zorder: int = 3,
    linestyle: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * sub_y,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=MUTED,
            zorder=zorder + 1,
            linespacing=1.22,
        )
    else:
        ax.text(
            cx,
            y + h * 0.5,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = SLATE,
    lw: float = 1.6,
    ls: str = "-",
    zorder: int = 4,
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)

def _dashed_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#B45309",
    lw: float = 1.7,
    dashes: tuple[float, float] = (3.4, 2.1),
    zorder: int = 4,
) -> None:
    """Draw a crisp dashed shaft with a solid arrowhead so short control lines stay clearly dashed."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    head_frac = min(0.24, 0.022 / max(dist, 1e-6))
    xs = x1 - dx * head_frac
    ys = y1 - dy * head_frac
    ax.plot(
        [x0, xs],
        [y0, ys],
        color=color,
        linewidth=lw,
        linestyle=(0, dashes),
        solid_capstyle="butt",
        dash_capstyle="butt",
        zorder=zorder,
    )
    head = FancyArrowPatch(
        (xs, ys),
        (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle="-",
        zorder=zorder + 1,
    )
    ax.add_patch(head)


def plot_figure_1(out_paths: list[Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
        }
    )

    fig, (ax_a, ax_b) = plt.subplots(
        2,
        1,
        figsize=(14.8, 8.6),
        gridspec_kw={"height_ratios": [1.0, 1.48], "hspace": 0.14},
    )

    # =========================================================================
    # Panel (a): End-to-End Hybrid Optoelectronic VP-OGAN Generator
    # =========================================================================
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    ax_a.text(
        0.008,
        0.97,
        r"(a) End-to-End Hybrid Optoelectronic VP-OGAN Generator  $G_\theta: \mathbb{R}^{d_z} \rightarrow \mathbb{R}^{d_{\mathrm{out}}}$",
        fontsize=11.0,
        fontweight="bold",
        color=OPTICA_BLUE,
        va="top",
    )

    # 1. Latent prior (padded x: [0.008, 0.110], y: [0.224, 0.656], center y = 0.44)
    _box(
        ax_a,
        0.014,
        0.23,
        0.090,
        0.42,
        "Latent Prior",
        r"$\mathbf{z} \sim p_z$" + "\n" + r"($d_z = 4 \ll N$)",
        fc=OPTICA_LIGHT_BLUE,
        ec=OPTICA_BLUE,
        pad=0.006,
        title_size=9.1,
        sub_size=7.6,
    )

    # 2. Zero-padded real E/O injection (padded x: [0.130, 0.276], y: [0.224, 0.656])
    _box(
        ax_a,
        0.136,
        0.23,
        0.134,
        0.42,
        "Zero-Padded Real E/O",
        r"$x_m^{(0)} = s_{\mathrm{in}} z_m\;(m\leq d_z)$"
        + "\n"
        + r"$x_m^{(0)} = 0\;(m>d_z)$"
        + "\n"
        + r"($N/d_z$ Mod. Saving)",
        fc=OPTICA_LIGHT_BLUE,
        ec=OPTICA_BLUE,
        pad=0.006,
        title_size=8.6,
        sub_size=7.3,
        title_y=0.73,
        sub_y=0.34,
    )
    _arrow(ax_a, (0.111, 0.44), (0.129, 0.44), color=SLATE)

    # Dashed trunk enclosure (padded x: [0.290, 0.862], width=0.572, y: [0.032, 0.878])
    trunk_bg = FancyBboxPatch(
        (0.298, 0.04),
        0.556,
        0.83,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor=OPTICA_TEAL,
        linewidth=1.6,
        linestyle="--",
        zorder=1,
    )
    ax_a.add_patch(trunk_bg)
    ax_a.text(
        0.576,
        0.818,
        r"Cascaded Unimodular Optoelectronic Trunk ($L - 1$ Hybrid Nonlinear Blocks + Final Linear Block $L$)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=OPTICA_TEAL,
        zorder=2,
    )

    # Layers 1..L-1 sub-container (padded x: [0.302, 0.610], y: [0.184, 0.756])
    l_sub = FancyBboxPatch(
        (0.308, 0.19),
        0.296,
        0.56,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor="#FFFFFF",
        edgecolor=BORDER_GRAY,
        linewidth=1.1,
        zorder=2,
    )
    ax_a.add_patch(l_sub)
    ax_a.text(
        0.456,
        0.712,
        r"Repeat $\ell = 1, \dots, L-1$",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=SLATE,
        zorder=3,
    )

    # Inner boxes (padded y: [0.224, 0.656], center y = 0.44)
    # Unitary Mesh: padded x: [0.312, 0.442]
    _box(
        ax_a,
        0.318,
        0.23,
        0.118,
        0.42,
        "Unitary Mesh",
        r"Clements / Bfly" + "\n" + r"$U_\ell \in \mathrm{U}(N)$" + "\n" + r"$|\det U_\ell| \equiv 1$",
        fc=OPTICA_LIGHT_TEAL,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.6,
        sub_size=7.4,
        title_y=0.75,
        sub_y=0.35,
    )
    # I/Q O-E-O + NL: padded x: [0.468, 0.600]
    _box(
        ax_a,
        0.474,
        0.23,
        0.120,
        0.42,
        "I/Q O-E-O + NL",
        r"VGA $G_\ell\;(\det G_\ell\equiv 1)$" + "\n" + r"$+\,\mathbf{b}_\ell,\;\tanh_{\mathbb{C}}(\cdot)$" + "\n" + "(See Panel b)",
        fc=ELEC_GRAY,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.5,
        sub_size=7.2,
        title_y=0.75,
        sub_y=0.35,
    )
    _arrow(ax_a, (0.443, 0.44), (0.467, 0.44), color=OPTICA_TEAL)

    # Layer L sub-container (padded x: [0.636, 0.850], y: [0.184, 0.756])
    f_sub = FancyBboxPatch(
        (0.642, 0.19),
        0.202,
        0.56,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor="#FFFFFF",
        edgecolor=BORDER_GRAY,
        linewidth=1.1,
        zorder=2,
    )
    ax_a.add_patch(f_sub)
    ax_a.text(
        0.743,
        0.712,
        r"Final Layer $L$ (No $\tanh$)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=SLATE,
        zorder=3,
    )
    # U_L: padded x: [0.646, 0.730]
    _box(
        ax_a,
        0.652,
        0.23,
        0.072,
        0.42,
        r"$U_L$",
        r"$\mathrm{U}(N)$" + "\n" + r"Mesh",
        fc=OPTICA_LIGHT_TEAL,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=9.1,
        sub_size=7.5,
        title_y=0.72,
        sub_y=0.32,
    )
    # G_L + b_L: padded x: [0.756, 0.840] (gap 0.026 matching l_sub!)
    _box(
        ax_a,
        0.762,
        0.23,
        0.072,
        0.42,
        r"$G_L+\mathbf{b}_L$",
        r"I/Q VGA" + "\n" + r"$\det G_L=1$",
        fc=ELEC_GRAY,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.2,
        sub_size=7.3,
        title_y=0.72,
        sub_y=0.32,
    )
    _arrow(ax_a, (0.731, 0.44), (0.755, 0.44), color=OPTICA_TEAL)

    # Connecting arrows into/across/out of trunk (all aligned at y = 0.44)
    _arrow(ax_a, (0.277, 0.44), (0.301, 0.44), color=OPTICA_BLUE)
    _arrow(ax_a, (0.611, 0.44), (0.635, 0.44), color=OPTICA_BLUE)

    # Bottom theorem summary note strictly inside trunk (aligned with Theorem 1 Eq. 7)
    ax_a.text(
        0.576,
        0.108,
        r"$|\det(J_{\mathrm{lin}})|\equiv 1$   |   "
        + r"$\sigma_{\min}(J_{\mathrm{trunk}}(\mathbf{z})) \geq e^{-\Delta_s}[\mathrm{sech}^2(M(\mathbf{z}))\,e^{-\Delta_s}]^{L-1} > 0$",
        ha="center",
        va="center",
        fontsize=8.0,
        fontstyle="italic",
        color=SLATE,
        zorder=3,
    )

    # 4. Physical optical readout (padded x: [0.878, 0.992], y: [0.224, 0.656])
    _box(
        ax_a,
        0.884,
        0.23,
        0.102,
        0.42,
        "Optical Readout",
        r"$\mathcal{R}(\mathbf{x}^{(L)}) \rightarrow \hat{\mathbf{y}}$"
        + "\n"
        + r"$|x_m|^2$ / Balanced"
        + "\n"
        + r"($+$ Sig. on MNIST)",
        fc=OPTICA_LIGHT_ORANGE,
        ec=OPTICA_ORANGE,
        pad=0.006,
        title_size=8.6,
        sub_size=7.3,
        title_y=0.73,
        sub_y=0.34,
    )
    _arrow(ax_a, (0.851, 0.44), (0.877, 0.44), color=OPTICA_BLUE)

    # =========================================================================
    # Panel (b): Coherent Homodyne I/Q O-E-O & Unimodular VGA Scaling Node
    # =========================================================================
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    ax_b.text(
        0.008,
        0.975,
        r"(b) Physical Realization of Layer-$\ell$ Coherent Homodyne I/Q O-E-O & Unimodular Scaling Node (Waveguide $m$)",
        fontsize=11.0,
        fontweight="bold",
        color=OPTICA_BLUE,
        va="top",
    )

    # Outer node box (padded y: [0.054, 0.906])
    node_bg = FancyBboxPatch(
        (0.012, 0.06),
        0.976,
        0.84,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        facecolor="#FAFCFF",
        edgecolor=BORDER_GRAY,
        linewidth=1.2,
        zorder=1,
    )
    ax_b.add_patch(node_bg)

    # Optical input & LO (center y: 0.74 and 0.24)
    _box(
        ax_b,
        0.025,
        0.64,
        0.112,
        0.20,
        r"From Mesh $U_\ell$",
        r"$v_m^{(\ell)} = (U_\ell \mathbf{x}^{(\ell-1)})_m$",
        fc=OPTICA_LIGHT_BLUE,
        ec=OPTICA_BLUE,
        pad=0.006,
        title_size=8.6,
        sub_size=7.4,
    )
    _box(
        ax_b,
        0.025,
        0.14,
        0.112,
        0.20,
        "Phase-Locked LO",
        "CW Optical Ref.",
        fc=OPTICA_LIGHT_TEAL,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.4,
        sub_size=7.5,
    )

    # 90-degree Optical Hybrid (center y: 0.49)
    _box(
        ax_b,
        0.164,
        0.245,
        0.110,
        0.49,
        r"$90^\circ$ Optical" + "\nHybrid",
        "Coherent I/Q\nDemodulation",
        fc=OPTICA_LIGHT_TEAL,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.8,
        sub_size=7.5,
        title_y=0.66,
        sub_y=0.28,
    )
    _arrow(ax_b, (0.144, 0.74), (0.157, 0.64), color=OPTICA_BLUE)
    _arrow(ax_b, (0.144, 0.24), (0.157, 0.34), color=OPTICA_TEAL)

    # Balanced PDs + TIAs (I padded y: [0.669, 0.876], Q padded y: [0.104, 0.311])
    _box(
        ax_b,
        0.302,
        0.675,
        0.115,
        0.195,
        "I-Branch BPD+TIA",
        r"$\mathrm{Re}(v_m^{(\ell)})$",
        fc=ELEC_GRAY,
        ec=SLATE,
        pad=0.006,
        title_size=8.3,
        sub_size=7.8,
    )
    _box(
        ax_b,
        0.302,
        0.110,
        0.115,
        0.195,
        "Q-Branch BPD+TIA",
        r"$\mathrm{Im}(v_m^{(\ell)})$",
        fc=ELEC_GRAY,
        ec=SLATE,
        pad=0.006,
        title_size=8.3,
        sub_size=7.8,
    )
    _arrow(ax_b, (0.281, 0.64), (0.295, 0.7725), color=OPTICA_BLUE)
    _arrow(ax_b, (0.281, 0.34), (0.295, 0.2075), color=OPTICA_BLUE)

    # Electronic I/Q VGAs (center x = 0.507)
    _box(
        ax_b,
        0.448,
        0.675,
        0.118,
        0.195,
        "I-Channel VGA",
        r"$\times g_{R,m} = e^{\hat{s}_{R,m}}$",
        fc=OPTICA_LIGHT_ORANGE,
        ec=OPTICA_ORANGE,
        pad=0.006,
        title_size=8.4,
        sub_size=7.7,
    )
    _box(
        ax_b,
        0.448,
        0.110,
        0.118,
        0.195,
        "Q-Channel VGA",
        r"$\times g_{I,m} = e^{\hat{s}_{I,m}}$",
        fc=OPTICA_LIGHT_ORANGE,
        ec=OPTICA_ORANGE,
        pad=0.006,
        title_size=8.4,
        sub_size=7.7,
    )
    _arrow(ax_b, (0.424, 0.7725), (0.441, 0.7725), color=OPTICA_ORANGE)
    _arrow(ax_b, (0.424, 0.2075), (0.441, 0.2075), color=OPTICA_ORANGE)

    # Shared Zero-Mean Log-Gain Controller centered vertically between I & Q VGAs
    # padded y: [0.416, 0.564] -> generous 0.105 vertical gaps to both VGAs!
    _box(
        ax_b,
        0.416,
        0.422,
        0.182,
        0.136,
        "Zero-Mean Log-Gain Ctrl",
        r"$\sum_{k=1}^{2N}\hat{s}_{\ell,k}=0 \;\Rightarrow\; \prod g_{\ell,k}=1$",
        fc="#FFFBEB",
        ec="#B45309",
        lw=1.3,
        pad=0.006,
        title_size=7.9,
        sub_size=7.2,
        title_y=0.73,
        sub_y=0.31,
    )
    _dashed_arrow(ax_b, (0.507, 0.566), (0.507, 0.667), color="#B45309", lw=1.75, dashes=(3.6, 2.2))
    _dashed_arrow(ax_b, (0.507, 0.414), (0.507, 0.313), color="#B45309", lw=1.75, dashes=(3.6, 2.2))
    ax_b.text(0.519, 0.616, r"$\hat{s}_{R,m}$", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#B45309", zorder=5)
    ax_b.text(0.519, 0.364, r"$\hat{s}_{I,m}$", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#B45309", zorder=5)

    # Bounded bias + electronic tanh
    _box(
        ax_b,
        0.598,
        0.675,
        0.128,
        0.195,
        r"Bias & $\tanh(\cdot)$",
        r"$\tanh(g_{R,m}\mathrm{Re}\,v_m + b_{R,m})$",
        fc=ELEC_GRAY,
        ec=SLATE,
        pad=0.006,
        title_size=8.3,
        sub_size=7.2,
    )
    _box(
        ax_b,
        0.598,
        0.110,
        0.128,
        0.195,
        r"Bias & $\tanh(\cdot)$",
        r"$\tanh(g_{I,m}\mathrm{Im}\,v_m + b_{I,m})$",
        fc=ELEC_GRAY,
        ec=SLATE,
        pad=0.006,
        title_size=8.3,
        sub_size=7.2,
    )
    _arrow(ax_b, (0.573, 0.7725), (0.591, 0.7725), color=OPTICA_ORANGE)
    _arrow(ax_b, (0.573, 0.2075), (0.591, 0.2075), color=OPTICA_ORANGE)

    # Dual-Parallel I/Q MZM + CW Laser input (center y: 0.49)
    _box(
        ax_b,
        0.756,
        0.285,
        0.112,
        0.41,
        "Dual-Parallel\nI/Q MZM",
        "E-O Remodulation\n(I & Q Drivers)",
        fc=OPTICA_LIGHT_TEAL,
        ec=OPTICA_TEAL,
        pad=0.006,
        title_size=8.6,
        sub_size=7.4,
        title_y=0.66,
        sub_y=0.28,
    )
    _arrow(ax_b, (0.733, 0.7725), (0.749, 0.62), color=OPTICA_ORANGE)
    _arrow(ax_b, (0.733, 0.2075), (0.749, 0.36), color=OPTICA_ORANGE)

    # CW Laser feed into I/Q MZM (clearly inside node_bg)
    ax_b.text(
        0.812,
        0.125,
        "CW Laser Carrier",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=OPTICA_BLUE,
    )
    _arrow(ax_b, (0.812, 0.155), (0.812, 0.277), color=OPTICA_BLUE)

    # Output to Layer l+1 (center y: 0.49)
    _box(
        ax_b,
        0.894,
        0.37,
        0.084,
        0.24,
        r"To Mesh $U_{\ell+1}$",
        r"$x_m^{(\ell)} \in \mathbb{C}$",
        fc=OPTICA_LIGHT_BLUE,
        ec=OPTICA_BLUE,
        pad=0.006,
        title_size=8.3,
        sub_size=7.9,
    )
    _arrow(ax_b, (0.875, 0.49), (0.887, 0.49), color=OPTICA_BLUE)

    # Legend placed cleanly below node_bg
    legend_handles = [
        Line2D([0], [0], color=OPTICA_BLUE, lw=2.0, label="Optical Waveguide / Carrier"),
        Line2D([0], [0], color=OPTICA_ORANGE, lw=2.0, label="Electronic Analog I/Q Signal"),
        Line2D([0], [0], color="#B45309", lw=1.75, ls=(0, (3.6, 2.2)), label="Zero-Mean Unimodular Control"),
    ]
    ax_b.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=3,
        fontsize=8.3,
        handlelength=3.0,
        frameon=True,
        facecolor="white",
        edgecolor=BORDER_GRAY,
    )

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_paths = [
        root / "paper" / "overleaf_source" / "fig1_vp_ogan_architecture.pdf",
        root / "figures" / "fig1_vp_ogan_architecture.pdf",
        root / "figures" / "fig1_vp_ogan_architecture.png",
    ]
    plot_figure_1(out_paths)
    print("Generated Figure 1 cleanly:", [str(p) for p in out_paths])


if __name__ == "__main__":
    main()
