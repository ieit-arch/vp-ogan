"""Format 5-seed Mean ± Std JSON results into LaTeX table rows for Tables 1–4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pm(mean: float, std: float, fmt: str = ".3f") -> str:
    return f"${mean:{fmt}} \\pm {std:{fmt}}$"


def _fmt_pct_pm(mean: float, std: float) -> str:
    return f"${mean * 100:.1f} \\pm {std * 100:.1f}$"


def format_tables(results_root: Path) -> str:
    out: list[str] = []

    # Table 1: Section 3.1
    s31_path = results_root / "sec3_1" / "sec3_1_complete_metrics.json"
    if s31_path.exists():
        s31 = json.loads(s31_path.read_text())
        out.append("% === TABLE 1 (Section 3.1: 8MoG Main + CLT + 25MoG) ===")
        for sec_label, grp in [
            ("8MoG Main (B=64, H_D=64, LR=2e-4)", s31.get("8mog_main_b64", {})),
            ("8MoG CLT (B=128, H_D=128, LR=4e-4)", s31.get("8mog_clt_b128", {})),
            ("25MoG (B=256, H_D=128, LR=4e-4)", s31.get("25mog_results", {})),
        ]:
            out.append(f"% -- {sec_label} --")
            for _, v in grp.items():
                tot = v["per_seed"][0]["total_modes"]
                out.append(
                    f"  {v['name']} & ${_pm(v['covered_modes_mean'], v['covered_modes_std'], '.1f')[1:-1]}/{tot}$ & "
                    f"{_fmt_pct_pm(v['hq_ratio_mean'], v['hq_ratio_std'])} & "
                    f"{_pm(v['kl_divergence_mean'], v['kl_divergence_std'])} & "
                    f"{_pm(v['js_divergence_mean'], v['js_divergence_std'])} & "
                    f"{_pm(v['spread_mean'], v['spread_std'])} \\\\"
                )
        sv = s31.get("svd_verification", {})
        if sv:
            out.append(
                f"% SVD: VP trunk_sigma_min={sv['vp_ogan_final'].get('trunk_sigma_min', 0):.4g}, "
                f"sub_sigma_min={sv['vp_ogan_final'].get('sub_sigma_min', 0):.4g}, "
                f"MLP trunk_sigma_min={sv['mlp_final'].get('trunk_sigma_min', 0):.4g}, "
                f"VP log10_vol={sv.get('vp_log10_vol_mean', 0):.4f}, MLP log10_vol={sv.get('mlp_log10_vol_mean', 0):.4f}"
            )
        out.append("")

    # Section 3.2 summary
    s32_path = results_root / "sec3_2" / "sec3_2_complete_metrics.json"
    if s32_path.exists():
        s32 = json.loads(s32_path.read_text())
        out.append("% === SECTION 3.2 (Stability Basin & 1D Sweeps) ===")
        out.append(
            f"% Basin Mean Covered Modes: MLP={s32['mlp_mean_covered_modes']:.1f}/25, "
            f"VP-OGAN={s32['vp_ogan_mean_covered_modes']:.1f}/25"
        )
        out.append("")

    # Table 2: Section 3.3
    s33_path = results_root / "sec3_3" / "sec3_3_complete_metrics.json"
    if s33_path.exists():
        s33 = json.loads(s33_path.read_text())
        out.append("% === TABLE 2 (Section 3.3: Dual-Regime Ablation) ===")
        for rkey in ("regime1_beta1_0.9", "regime2_hd32"):
            out.append(f"% -- {rkey} --")
            for row in s33[rkey]["ablation_table"]:
                out.append(
                    f"  {row['method']} & ${_pm(row['covered_modes'], row['covered_modes_std'], '.1f')[1:-1]}/25$ & "
                    f"{_fmt_pct_pm(row['high_quality_ratio_3sigma'], row['hq_std'])} & "
                    f"{_pm(row['kl_divergence'], row['kl_std'])} & "
                    f"{_pm(row['js_divergence'], row['js_std'])} & "
                    f"{row['ms_per_step']:.2f} ms/st \\\\"
                )
        out.append("")

    # Table 3: Section 3.4 + Butterfly 8x8
    s34_path = results_root / "sec3_4" / "sec3_4_complete_metrics.json"
    if s34_path.exists():
        s34 = json.loads(s34_path.read_text())
        out.append("% === TABLE 3 (Section 3.4: MNIST 8x8 & 16x16) ===")
        for res_key in ("mnist_8x8", "mnist_16x16"):
            out.append(f"% -- {res_key} --")
            for _, v in s34[res_key].items():
                p_std = float(v.get("precision_std", 0.0))
                r_std = float(v.get("recall_std", 0.0))
                out.append(
                    f"  {v['label']} & ${_pm(v['covered_classes_mean'], v['covered_classes_std'], '.1f')[1:-1]}/10$ & "
                    f"{_pm(v['mode_kl_divergence_mean'], v['mode_kl_divergence_std'])} & "
                    f"{_pm(v['mnist_fid_mean'], v['mnist_fid_std'], '.2f')} & "
                    f"${v['precision_mean']:.3f} \\pm {p_std:.3f}$ / ${v['recall_mean']:.3f} \\pm {r_std:.3f}$ \\\\"
                )
        out.append("")

    bf_path = results_root / "butterfly" / "butterfly_validation.json"
    if bf_path.exists():
        bf = json.loads(bf_path.read_text())
        out.append("% === BUTTERFLY 8x8 MNIST (run_butterfly.py) ===")
        for k, v in bf["mnist"].items():
            p_std = float(v.get("precision_std", 0.0))
            r_std = float(v.get("recall_std", 0.0))
            out.append(
                f"  {k} & ${_pm(v['covered_classes'], v['covered_classes_std'], '.1f')[1:-1]}/10$ & "
                f"{_pm(v['mode_kl'], v['mode_kl_std'])} & "
                f"{_pm(v['fid'], v['fid_std'], '.2f')} & "
                f"${v['precision']:.3f} \\pm {p_std:.3f}$ / ${v['recall']:.3f} \\pm {r_std:.3f}$ \\\\"
            )
        out.append("")

    # Table 4: Section 3.5
    s35_path = results_root / "sec3_5" / "sec3_5_full_link_metrics.json"
    if s35_path.exists():
        s35 = json.loads(s35_path.read_text())
        out.append("% === TABLE 4 & SEC 3.5 SUMMARY ===")
        b25 = s35.get("butterfly_25mog_summary", {})
        if b25:
            out.append(
                f"% Butterfly 25MoG: {b25['covered_modes_mean']:.1f}±{b25.get('covered_modes_std', 0):.1f}/25, "
                f"KL={b25['kl_mean']:.3f}±{b25.get('kl_std', 0):.3f}"
            )
        for row in s35.get("ppa_scaling_table", []):
            ps_c = row.get("ps_total_clements", row["mzi_per_layer_clements"])
            ps_b = row.get("ps_total_butterfly", row["mzi_per_layer_butterfly"])
            a_ct = row.get("area_total_clem_to_mm2", row.get("area_clements_to_mm2", 0.0))
            a_bt = row.get("area_total_bfly_to_mm2", row.get("area_butterfly_to_mm2", 0.0))
            a_bp = row.get("area_total_bfly_pcm_mm2", row.get("area_butterfly_pcm_mm2", 0.0))
            out.append(
                f"  {row['task']} & {ps_c:,} / {ps_b:,} & "
                f"{row['il_clements_010_db']} / {row['il_clements_023_db']} dB & "
                f"{row['il_butterfly_010_db']} / {row['il_butterfly_023_db']} ({row['il_butterfly_023_planar_xing_db']}) dB & "
                f"{a_ct} / {a_bt} / {a_bp} mm2 & "
                f"{row['power_clements_to_static_w']} / {row['power_butterfly_to_static_w']} / 0 W & "
                f"{row['power_coherent_oeo_w']:.2f} W ({row['energy_per_sample_bfly_pcm_pj']:.0f} pJ) & "
                f"{row['latency_butterfly_ps']} / {row['latency_e2e_butterfly_ps']} ps \\\\"
            )
        out.append("")

    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Format 5-seed VP-OGAN JSON results into LaTeX tables")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    txt = format_tables(args.results_root)
    if args.out_file is not None:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
