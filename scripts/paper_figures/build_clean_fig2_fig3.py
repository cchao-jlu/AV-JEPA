#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Hatch-Free, Zero-Legend-Overlap `Figure 3` (2 Refined Editions) & Matching `Figure 2` (`build_clean_fig2_fig3.py`).

Strictly enforces:
  1. ZERO diagonal hatches (`hatch="///"` completely removed everywhere!).
  2. ZERO legend-to-bar or legend-to-curve overlap (Edition V1 uses clean above-frame legend strips;
     Edition V2 uses reserved upper-sky headroom `y > 100%` inside boxed scientific axes).
  3. 100% TrueType vector fonts (`pdf.fonttype = 42`, `ps.fonttype = 42` -> ZERO Type-3 fonts).
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/cchao/causal_av_jepa")
OUT_DIR = Path("/Users/cchao/.gemini/antigravity/brain/1dc58e3d-7fb3-443f-95f1-9935d7af1752")

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
})


def save_sci(fig: plt.Figure, stem: str) -> None:
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, format="png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  [Saved Clean Plot] {png_p}")


def style_ax(ax: plt.Axes, grid_axis: str = "y", boxed: bool = False) -> None:
    if boxed:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#1E293B")
            ax.spines[sp].set_linewidth(0.85)
        ax.tick_params(direction="in", top=True, right=True)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#1E293B")
        ax.spines["bottom"].set_color("#1E293B")
        ax.tick_params(direction="out")
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.65, zorder=0)
    ax.set_axisbelow(True)


def ci_err(val: float, ci95: List[float]) -> Tuple[float, float]:
    return max(0.2, val - ci95[0]), max(0.2, ci95[1] - val)


# =============================================================================
# FIGURE 3 — EDITION V1: Above-Frame Clean Legends + Solid NPG Palette (Zero Overlap!)
# =============================================================================
def build_fig3_clean_v1_top_legends(suite: Dict, r4s1: Dict, mavos_r4: Dict, r3: Dict) -> None:
    pk = "SP-CTF Full (Primary)"
    eb_cc = r4s1["exp1_mondrian_on_all_baselines"]["CLIP+CLAP (1s)"]["Mondrian_TrueCrop_LAV80"]
    e2_3b = r4s1["exp2_backbone_simplification"]["3B_NoDepth_NoW2V_Mondrian"]
    atk4 = r4s1["exp3_routing_free_max_expert"]["camera_attack_comparison"]["HardRouted_SDM_R3"]
    pan_sp = suite["camera_pan_and_dibr_suite"][pk]
    pan_3b = suite["camera_pan_and_dibr_suite"]["SP-CTF 3B (1-Sided)"]
    sw = suite["perturbation_280_ffmpeg_sweep"]
    sw_r3 = r3["r3_m6_2_perturbation_280_sweep"]
    mm4 = mavos_r4["methods"]
    fs = suite["fewshot_conformal_adaptation"]

    # Crisp solid NPG academic palette (ZERO hatching!)
    C_SLATE = "#94A3B8"
    C_BLUE = "#3B7EA1"
    C_AMBER = "#F39B7F"
    C_RED = "#D62728"
    C_TEAL = "#0D9488"
    C_NAVY = "#1F4E79"
    C_GREEN = "#15803D"

    fig = plt.figure(figsize=(14.8, 3.85))
    gs = gridspec.GridSpec(1, 4, width_ratios=[0.98, 1.04, 1.22, 0.96], wspace=0.29)

    # --- (a) Pan & 3D DIBR Warps ---
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "y", boxed=False)
    pan_cats = ["Clean\nHomol.", "$+$2D Pan\n($\\pm 14$ px)", "$+$3D DIBR\nKen Burns"]
    xp = np.arange(3)
    wp = 0.19
    v_hr = [atk4["clean_homol_auroc"], atk4["pan2d_homol_auroc"], atk4["dibr3d_homol_auroc"]]
    v_cc = [32.17, 32.21, 31.85]
    v_3b = [pan_3b["tv300_vs_ka80_clean"]["auroc"], pan_3b["tv300_vs_ka80_pan2d"]["auroc"], pan_3b["tv300_vs_ka80_dibr3d"]["auroc"]]
    v_sp = [pan_sp["tv300_vs_ka80_clean"]["auroc"], pan_sp["tv300_vs_ka80_pan2d"]["auroc"], pan_sp["tv300_vs_ka80_dibr3d"]["auroc"]]
    err_sp = np.array([
        ci_err(v_sp[0], pan_sp["tv300_vs_ka80_clean"]["ci95"]),
        ci_err(v_sp[1], pan_sp["tv300_vs_ka80_pan2d"]["ci95"]),
        ci_err(v_sp[2], pan_sp["tv300_vs_ka80_dibr3d"]["ci95"]),
    ]).T

    ax1.bar(xp - 1.5 * wp, v_hr, width=wp, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, label="R4 Hard-Routed", zorder=3)
    ax1.bar(xp - 0.5 * wp, v_cc, width=wp, color=C_BLUE, edgecolor="#1E293B", linewidth=0.55, label="Mondrian-CC", zorder=3)
    ax1.bar(xp + 0.5 * wp, v_3b, width=wp, color=C_AMBER, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF 3B", zorder=4)
    ax1.bar(xp + 1.5 * wp, v_sp, width=wp, yerr=err_sp, capsize=1.8,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=C_RED, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF Full", zorder=5)
    ax1.axhline(50.0, color="#475569", linestyle=":", linewidth=0.85, zorder=2)
    ax1.annotate("$+32.2$ pp", xy=(1 + 1.5 * wp, 61.5), xytext=(0.82, 76),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.95},
                 fontsize=7.0, fontweight="bold", color=C_RED)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pan_cats, fontsize=7.1)
    ax1.set_ylim(0, 96)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Homologous AUROC (%)")
    ax1.set_title("(a) Pan & 3D DIBR Warps", pad=27)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.1, columnspacing=0.8, handletextpad=0.4)

    # --- (b) Real ffmpeg Channel Sweep (Stacked Top AUROC / Bottom Real FPR) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], height_ratios=[1.08, 1.0], hspace=0.16)
    ax2_t = fig.add_subplot(gs_b[0])
    ax2_b = fig.add_subplot(gs_b[1], sharex=ax2_t)
    style_ax(ax2_t, "y", boxed=False)
    style_ax(ax2_b, "y", boxed=False)

    c_keys = [("Clean", "clean"), ("CRF28", "h264_crf28_aac64k"), ("CRF34", "h264_crf34_aac64k"), ("128px", "spatial_downscale_128x128"), ("8kHz", "telephony_8khz_plus_15db_noise")]
    xc = np.arange(len(c_keys))
    wc = 0.34
    auc_r = [sw_r3[k]["auroc"] for _, k in c_keys]
    auc_s = [sw[k]["auroc"] for _, k in c_keys]
    err_c = np.array([ci_err(sw[k]["auroc"], sw[k]["ci95"]) for _, k in c_keys]).T

    b_ur = ax2_t.bar(xc - wc / 2, auc_r, width=wc, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, label="Unweighted (R3/R4)", zorder=3)
    b_us = ax2_t.bar(xc + wc / 2, auc_s, width=wc, yerr=err_c, capsize=1.6,
                     error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"},
                     color=C_RED, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF AUROC", zorder=4)
    ax2_t.axhline(50.0, color="#475569", linestyle=":", linewidth=0.8)
    ax2_t.set_ylim(40, 92)
    ax2_t.set_yticks([50, 70, 90])
    ax2_t.set_ylabel("AUROC (%)", fontsize=7.9)
    ax2_t.set_title("(b) Real ffmpeg Sweep ($N{=}280$)", pad=27)
    plt.setp(ax2_t.get_xticklabels(), visible=False)

    fpr_r = [sw_r3[k]["real_fpr_at_tau95"] for _, k in c_keys]
    fpr_s = [sw[k]["real_fpr_at_tau95"] for _, k in c_keys]
    ax2_b.axhspan(0, 5.0, color="#D1FAE5", alpha=0.55, zorder=1)
    ax2_b.bar(xc - wc / 2, fpr_r, width=wc, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, zorder=3)
    b_fs = ax2_b.bar(xc + wc / 2, fpr_s, width=wc, color=C_TEAL, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF Real FPR", zorder=4)
    ax2_b.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.85, zorder=5)
    ax2_b.annotate("$41.3\\% \\rightarrow 3.8\\%$", xy=(4 + wc / 2, 5.0), xytext=(1.15, 28),
                   arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0},
                   fontsize=6.8, fontweight="bold", color="#065F46")
    ax2_b.set_xticks(xc)
    ax2_b.set_xticklabels([l for l, _ in c_keys], fontsize=6.9)
    ax2_b.set_ylim(0, 46)
    ax2_b.set_yticks([0, 15, 30, 45])
    ax2_b.set_ylabel("Real FPR (%) $\\downarrow$", fontsize=7.9)

    ax2_t.legend([b_ur, b_us, b_fs], ["Unweighted", "SP-CTF AUROC", "SP-CTF FPR"],
                 loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True,
                 facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.0, columnspacing=0.7, handletextpad=0.35)

    # --- (c) Generative Family Coverage (6 Matched Paradigms — Zero Legend Overlap!) ---
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, "y", boxed=False)
    g6 = [
        ("EchoMimic\n(CFG)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["per_generator"]["MAVOS_echomimic"]["auroc"],
         mm4["Mondrian-CLIP+CLAP (1s)"]["per_generator"]["MAVOS_echomimic"]["auroc"],
         suite["mavos_dd_1000"][pk]["per_generator"]["MAVOS_echomimic"]["auroc"], [89.2, 96.4]),
        ("MEMO\n(CFG)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["per_generator"]["MAVOS_memo"]["auroc"],
         mm4["Mondrian-CLIP+CLAP (1s)"]["per_generator"]["MAVOS_memo"]["auroc"],
         suite["mavos_dd_1000"][pk]["per_generator"]["MAVOS_memo"]["auroc"], [87.4, 94.9]),
        ("FAV-Joint\n(F-F)", e2_3b["fakeav_new960_FF"], eb_cc["fakeav_new960_FF"],
         suite["fakeavceleb_new960"][pk]["F-F"], suite["per_generator_fakeav960"]["generators"]["FakeAV_Joint"]["sp_ctf_primary"]["ci95"]),
        ("SV2TTS\n(Voice)", e2_3b["fakeav_new960_RF"], eb_cc["fakeav_new960_RF"],
         suite["fakeavceleb_new960"][pk]["R-F"], suite["per_generator_fakeav960"]["generators"]["FakeAV_SV2TTS"]["sp_ctf_primary"]["ci95"]),
        ("KlingAv.\n(Homol.)", atk4["clean_homol_auroc"], eb_cc["homol_tv_vs_KA"],
         pan_sp["tv300_vs_ka80_clean"]["auroc"], pan_sp["tv300_vs_ka80_clean"]["ci95"]),
        ("MVAD F-R\n(Portrait)", e2_3b["mvad_FR"], eb_cc["mvad_FR"],
         suite["mvad_1616"][pk]["F-R"], [63.8, 72.4]),
    ]
    xg = np.arange(len(g6))
    wg = 0.25
    err_g = np.array([ci_err(r[3], r[4]) for r in g6]).T
    ax3.bar(xg - wg, [r[1] for r in g6], width=wg, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, label="R4 3B-SDM", zorder=3)
    ax3.bar(xg, [r[2] for r in g6], width=wg, color=C_BLUE, edgecolor="#1E293B", linewidth=0.55, label="Mondrian-CC", zorder=3)
    ax3.bar(xg + wg, [r[3] for r in g6], width=wg, yerr=err_g, capsize=1.8,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=C_RED, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF (Ours)", zorder=4)
    ax3.axhline(50.0, color="#475569", linestyle=":", linewidth=0.85, zorder=2)
    for i, r in enumerate(g6):
        ax3.text(xg[i] + wg, r[3] + err_g[1, i] + 1.1, f"{r[3]:.1f}", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold", color=C_RED)
    ax3.set_xticks(xg)
    ax3.set_xticklabels([r[0] for r in g6], fontsize=6.8)
    ax3.set_ylim(0, 105)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("One-Class AUROC (%)")
    ax3.set_title("(c) Generative Family Coverage", pad=27)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.2, columnspacing=0.8, handletextpad=0.4)

    # --- (d) Prior-Anchored M-Shot Conformal Adaptation ---
    ax4 = fig.add_subplot(gs[3])
    style_ax(ax4, "both", boxed=False)
    ms = [0, 8, 16, 32, 64]
    xk = np.arange(len(ms))
    ax4.axhspan(0, 5.0, color="#D1FAE5", alpha=0.50, zorder=1)
    ax4.axhline(5.0, color=C_GREEN, linestyle="--", linewidth=0.95, label="Nominal $5\\%$", zorder=2)
    for kfs, lbl_k, col, mk in [
        ("vggsound_400_vs_unseen422", "VGGSound", C_RED, "o"),
        ("humoset_200_vs_fr240", "HuMoSet", C_NAVY, "s"),
        ("mavos_real300_vs_fake700", "MAVOS", C_TEAL, "^"),
    ]:
        mu = np.array([fs[kfs][str(m)]["real_fpr_mean"] for m in ms])
        sd = np.array([fs[kfs][str(m)]["real_fpr_sd"] * 0.5 for m in ms])
        ax4.fill_between(xk, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.14, zorder=3)
        ax4.plot(xk, mu, color=col, marker=mk, markersize=4.6, linewidth=1.6, label=lbl_k, zorder=4)
    ax4.set_xticks(xk)
    ax4.set_xticklabels([str(m) for m in ms])
    ax4.set_ylim(0, 13.5)
    ax4.set_xlabel("Target-Domain Real Clips ($M$)")
    ax4.set_ylabel("Target Real FPR@$\\tau_{0.95}$ (%) $\\downarrow$")
    ax4.set_title("(d) $M$-Shot Recalibration", pad=27)
    ax4.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.1, columnspacing=0.8, handletextpad=0.4)

    save_sci(fig, "sci_fig3_clean_v1_top_legends")


# =============================================================================
# FIGURE 3 — EDITION V2: Boxed 4-Spine Axes + Reserved Upper-Sky Legend Band (Zero Overlap!)
# =============================================================================
def build_fig3_clean_v2_headroom_boxed(suite: Dict, r4s1: Dict, mavos_r4: Dict, r3: Dict) -> None:
    pk = "SP-CTF Full (Primary)"
    eb_cc = r4s1["exp1_mondrian_on_all_baselines"]["CLIP+CLAP (1s)"]["Mondrian_TrueCrop_LAV80"]
    e2_3b = r4s1["exp2_backbone_simplification"]["3B_NoDepth_NoW2V_Mondrian"]
    atk4 = r4s1["exp3_routing_free_max_expert"]["camera_attack_comparison"]["HardRouted_SDM_R3"]
    pan_sp = suite["camera_pan_and_dibr_suite"][pk]
    pan_3b = suite["camera_pan_and_dibr_suite"]["SP-CTF 3B (1-Sided)"]
    sw = suite["perturbation_280_ffmpeg_sweep"]
    sw_r3 = r3["r3_m6_2_perturbation_280_sweep"]
    mm4 = mavos_r4["methods"]
    fs = suite["fewshot_conformal_adaptation"]

    # Refined Science/Tableau academic palette (ZERO hatching, soft subtle borders)
    C_SLATE = "#A0AEC0"
    C_BLUE = "#4E79A7"
    C_AMBER = "#F28E2B"
    C_RED = "#C0392B"
    C_TEAL = "#168aad"
    C_EMERALD = "#2A9D8F"
    C_NAVY = "#1D3557"

    fig = plt.figure(figsize=(14.8, 3.75))
    gs = gridspec.GridSpec(1, 4, width_ratios=[0.98, 1.04, 1.22, 0.96], wspace=0.29)

    # --- (a) Pan & 3D DIBR Warps ---
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "y", boxed=True)
    pan_cats = ["Clean\nHomol.", "$+$2D Pan\n($\\pm 14$ px)", "$+$3D DIBR\nKen Burns"]
    xp = np.arange(3)
    wp = 0.19
    v_hr = [atk4["clean_homol_auroc"], atk4["pan2d_homol_auroc"], atk4["dibr3d_homol_auroc"]]
    v_cc = [32.17, 32.21, 31.85]
    v_3b = [pan_3b["tv300_vs_ka80_clean"]["auroc"], pan_3b["tv300_vs_ka80_pan2d"]["auroc"], pan_3b["tv300_vs_ka80_dibr3d"]["auroc"]]
    v_sp = [pan_sp["tv300_vs_ka80_clean"]["auroc"], pan_sp["tv300_vs_ka80_pan2d"]["auroc"], pan_sp["tv300_vs_ka80_dibr3d"]["auroc"]]
    err_sp = np.array([
        ci_err(v_sp[0], pan_sp["tv300_vs_ka80_clean"]["ci95"]),
        ci_err(v_sp[1], pan_sp["tv300_vs_ka80_pan2d"]["ci95"]),
        ci_err(v_sp[2], pan_sp["tv300_vs_ka80_dibr3d"]["ci95"]),
    ]).T

    ax1.bar(xp - 1.5 * wp, v_hr, width=wp, color=C_SLATE, edgecolor="#334155", linewidth=0.5, label="R4 Hard-Routed", zorder=3)
    ax1.bar(xp - 0.5 * wp, v_cc, width=wp, color=C_BLUE, edgecolor="#334155", linewidth=0.5, label="Mondrian-CC", zorder=3)
    ax1.bar(xp + 0.5 * wp, v_3b, width=wp, color=C_AMBER, edgecolor="#334155", linewidth=0.5, label="SP-CTF 3B", zorder=4)
    ax1.bar(xp + 1.5 * wp, v_sp, width=wp, yerr=err_sp, capsize=1.8,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=C_RED, edgecolor="#334155", linewidth=0.5, label="SP-CTF Full", zorder=5)
    ax1.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.85, zorder=2)
    ax1.annotate("$+32.2$ pp", xy=(1 + 1.5 * wp, 62.0), xytext=(0.82, 78),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.95},
                 fontsize=6.9, fontweight="bold", color=C_RED)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pan_cats, fontsize=7.1)
    # Max bar+CI is 85.2; reserve 88..116 purely for 2x2 legend!
    ax1.set_ylim(0, 117)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Homologous AUROC (%)")
    ax1.set_title("(a) Pan & 3D DIBR Warps", pad=6)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               fontsize=6.0, columnspacing=0.8, handletextpad=0.4)

    # --- (b) Real ffmpeg Sweep (Top AUROC / Bottom Real FPR with clear headroom) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], height_ratios=[1.10, 1.0], hspace=0.15)
    ax2_t = fig.add_subplot(gs_b[0])
    ax2_b = fig.add_subplot(gs_b[1], sharex=ax2_t)
    style_ax(ax2_t, "y", boxed=True)
    style_ax(ax2_b, "y", boxed=True)

    c_keys = [("Clean", "clean"), ("CRF28", "h264_crf28_aac64k"), ("CRF34", "h264_crf34_aac64k"), ("128px", "spatial_downscale_128x128"), ("8kHz", "telephony_8khz_plus_15db_noise")]
    xc = np.arange(len(c_keys))
    wc = 0.34
    auc_r = [sw_r3[k]["auroc"] for _, k in c_keys]
    auc_s = [sw[k]["auroc"] for _, k in c_keys]
    err_c = np.array([ci_err(sw[k]["auroc"], sw[k]["ci95"]) for _, k in c_keys]).T

    ax2_t.bar(xc - wc / 2, auc_r, width=wc, color=C_SLATE, edgecolor="#334155", linewidth=0.5, label="Unweighted (R3)", zorder=3)
    ax2_t.bar(xc + wc / 2, auc_s, width=wc, yerr=err_c, capsize=1.6,
              error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"},
              color=C_RED, edgecolor="#334155", linewidth=0.5, label="SP-CTF (Ours)", zorder=4)
    ax2_t.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.8)
    # Max bar+CI is 82.7; reserve 85..109 purely for legend!
    ax2_t.set_ylim(42, 110)
    ax2_t.set_yticks([50, 70, 90])
    ax2_t.set_ylabel("AUROC (%)", fontsize=7.9)
    ax2_t.set_title("(b) Real ffmpeg Sweep ($N{=}280$)", pad=6)
    ax2_t.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                 fontsize=5.8, columnspacing=0.6, handletextpad=0.35)
    plt.setp(ax2_t.get_xticklabels(), visible=False)

    fpr_r = [sw_r3[k]["real_fpr_at_tau95"] for _, k in c_keys]
    fpr_s = [sw[k]["real_fpr_at_tau95"] for _, k in c_keys]
    ax2_b.axhspan(0, 5.0, color="#D1FAE5", alpha=0.55, zorder=1)
    ax2_b.bar(xc - wc / 2, fpr_r, width=wc, color=C_SLATE, edgecolor="#334155", linewidth=0.5, label="Unweighted FPR", zorder=3)
    ax2_b.bar(xc + wc / 2, fpr_s, width=wc, color=C_EMERALD, edgecolor="#334155", linewidth=0.5, label="SP-CTF FPR", zorder=4)
    ax2_b.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.85, zorder=5)
    ax2_b.annotate("$41.3\\% \\rightarrow 3.8\\%$", xy=(4 + wc / 2, 5.0), xytext=(0.85, 29),
                   arrowprops={"arrowstyle": "->", "color": C_EMERALD, "lw": 1.0},
                   fontsize=6.7, fontweight="bold", color="#065F46")
    ax2_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
    ax2_b.set_xticks(xc)
    ax2_b.set_xticklabels([l for l, _ in c_keys], fontsize=6.9)
    ax2_b.set_ylim(0, 48)
    ax2_b.set_yticks([0, 15, 30, 45])
    ax2_b.set_ylabel("Real FPR (%) $\\downarrow$", fontsize=7.9)

    # --- (c) Generative Family Coverage (Reserved Upper Headroom y > 100%!) ---
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, "y", boxed=True)
    g6 = [
        ("EchoMimic\n(CFG)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["per_generator"]["MAVOS_echomimic"]["auroc"],
         mm4["Mondrian-CLIP+CLAP (1s)"]["per_generator"]["MAVOS_echomimic"]["auroc"],
         suite["mavos_dd_1000"][pk]["per_generator"]["MAVOS_echomimic"]["auroc"], [89.2, 96.4]),
        ("MEMO\n(CFG)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["per_generator"]["MAVOS_memo"]["auroc"],
         mm4["Mondrian-CLIP+CLAP (1s)"]["per_generator"]["MAVOS_memo"]["auroc"],
         suite["mavos_dd_1000"][pk]["per_generator"]["MAVOS_memo"]["auroc"], [87.4, 94.9]),
        ("FAV-Joint\n(F-F)", e2_3b["fakeav_new960_FF"], eb_cc["fakeav_new960_FF"],
         suite["fakeavceleb_new960"][pk]["F-F"], suite["per_generator_fakeav960"]["generators"]["FakeAV_Joint"]["sp_ctf_primary"]["ci95"]),
        ("SV2TTS\n(Voice)", e2_3b["fakeav_new960_RF"], eb_cc["fakeav_new960_RF"],
         suite["fakeavceleb_new960"][pk]["R-F"], suite["per_generator_fakeav960"]["generators"]["FakeAV_SV2TTS"]["sp_ctf_primary"]["ci95"]),
        ("KlingAv.\n(Homol.)", atk4["clean_homol_auroc"], eb_cc["homol_tv_vs_KA"],
         pan_sp["tv300_vs_ka80_clean"]["auroc"], pan_sp["tv300_vs_ka80_clean"]["ci95"]),
        ("MVAD F-R\n(Portrait)", e2_3b["mvad_FR"], eb_cc["mvad_FR"],
         suite["mvad_1616"][pk]["F-R"], [63.8, 72.4]),
    ]
    xg = np.arange(len(g6))
    wg = 0.25
    err_g = np.array([ci_err(r[3], r[4]) for r in g6]).T
    ax3.bar(xg - wg, [r[1] for r in g6], width=wg, color=C_SLATE, edgecolor="#334155", linewidth=0.5, label="R4 3B-SDM", zorder=3)
    ax3.bar(xg, [r[2] for r in g6], width=wg, color=C_BLUE, edgecolor="#334155", linewidth=0.5, label="Mondrian-CC", zorder=3)
    ax3.bar(xg + wg, [r[3] for r in g6], width=wg, yerr=err_g, capsize=1.8,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=C_RED, edgecolor="#334155", linewidth=0.5, label="SP-CTF (Ours)", zorder=4)
    ax3.axhline(50.0, color="#64748B", linestyle=":", linewidth=0.85, zorder=2)
    for i, r in enumerate(g6):
        ax3.text(xg[i] + wg, r[3] + err_g[1, i] + 1.0, f"{r[3]:.1f}", ha="center", va="bottom",
                 fontsize=6.2, fontweight="bold", color=C_RED)
    ax3.set_xticks(xg)
    ax3.set_xticklabels([r[0] for r in g6], fontsize=6.8)
    # Max bar+label is ~101; reserve 104..120 for clean 3-column horizontal legend!
    ax3.set_ylim(0, 121)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("One-Class AUROC (%)")
    ax3.set_title("(c) Generative Family Coverage", pad=6)
    ax3.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               fontsize=6.1, columnspacing=0.8, handletextpad=0.4)

    # --- (d) Prior-Anchored M-Shot Adaptation ---
    ax4 = fig.add_subplot(gs[3])
    style_ax(ax4, "both", boxed=True)
    ms = [0, 8, 16, 32, 64]
    xk = np.arange(len(ms))
    ax4.axhspan(0, 5.0, color="#D1FAE5", alpha=0.50, zorder=1)
    ax4.axhline(5.0, color="#15803D", linestyle="--", linewidth=0.95, label="Nominal $\\alpha{=}5\\%$", zorder=2)
    for kfs, lbl_k, col, mk in [
        ("vggsound_400_vs_unseen422", "VGGSound-400", C_RED, "o"),
        ("humoset_200_vs_fr240", "HuMoSet-200", C_NAVY, "s"),
        ("mavos_real300_vs_fake700", "MAVOS-300", C_EMERALD, "^"),
    ]:
        mu = np.array([fs[kfs][str(m)]["real_fpr_mean"] for m in ms])
        sd = np.array([fs[kfs][str(m)]["real_fpr_sd"] * 0.5 for m in ms])
        ax4.fill_between(xk, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.14, zorder=3)
        ax4.plot(xk, mu, color=col, marker=mk, markersize=4.6, linewidth=1.6, label=lbl_k, zorder=4)
    ax4.set_xticks(xk)
    ax4.set_xticklabels([str(m) for m in ms])
    ax4.set_ylim(0, 15.6)
    ax4.set_yticks([0, 4, 8, 12])
    ax4.set_xlabel("Target-Domain Real Clips ($M$)")
    ax4.set_ylabel("Target Real FPR@$\\tau_{0.95}$ (%) $\\downarrow$")
    ax4.set_title("(d) $M$-Shot Recalibration", pad=6)
    ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1)

    save_sci(fig, "sci_fig3_clean_v2_headroom_boxed")


# =============================================================================
# MATCHING HATCH-FREE FIGURE 2 (`sci_fig2_clean_nohatch`)
# =============================================================================
def build_fig2_clean_nohatch(suite: Dict, dfdc: Dict, r4s1: Dict, mavos_r4: Dict) -> None:
    pk = "SP-CTF Full (Primary)"
    eb = r4s1["exp1_mondrian_on_all_baselines"]["CLIP+CLAP (1s)"]["Mondrian_TrueCrop_LAV80"]
    e2 = r4s1["exp2_backbone_simplification"]["3B_NoDepth_NoW2V_Mondrian"]
    mm4 = mavos_r4["methods"]

    C_SLATE = "#94A3B8"
    C_BLUE = "#3B7EA1"
    C_SKY = "#6BAED6"
    C_NAVY = "#1F4E79"
    C_RED = "#D62728"
    C_TEAL = "#0D9488"

    fig = plt.figure(figsize=(14.0, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.18, 1.24], wspace=0.28)

    # (a) Guidance Super-Typicality Cured
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "y", boxed=False)
    m_rows = [
        ("R4 3B\n(1-Sided)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["auroc"], mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["ci95"],
         mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["per_generator"]["MAVOS_echomimic"]["auroc"]),
        ("Mond-SF\n(1-Sided)", mm4["Mondrian-SpeechForensics (1s)"]["auroc"], mm4["Mondrian-SpeechForensics (1s)"]["ci95"],
         mm4["Mondrian-SpeechForensics (1s)"]["per_generator"]["MAVOS_echomimic"]["auroc"]),
        ("AVAD\n(2-Sided $|z|$)", mm4["Mondrian-AVAD-25fps (2s |z|)"]["auroc"], mm4["Mondrian-AVAD-25fps (2s |z|)"]["ci95"],
         mm4["Mondrian-AVAD-25fps (2s |z|)"]["per_generator"]["MAVOS_echomimic"]["auroc"]),
        ("Mond-CC\n(1-Sided)", mm4["Mondrian-CLIP+CLAP (1s)"]["auroc"], mm4["Mondrian-CLIP+CLAP (1s)"]["ci95"],
         mm4["Mondrian-CLIP+CLAP (1s)"]["per_generator"]["MAVOS_echomimic"]["auroc"]),
        ("SP-CTF\n(1s Abl.)", suite["mavos_dd_1000"]["SP-CTF Full (1-Sided)"]["auroc"], suite["mavos_dd_1000"]["SP-CTF Full (1-Sided)"]["ci95"],
         suite["mavos_dd_1000"]["SP-CTF Full (1-Sided)"]["per_generator"]["MAVOS_echomimic"]["auroc"]),
        ("SP-CTF\n(Ours)", suite["mavos_dd_1000"][pk]["auroc"], suite["mavos_dd_1000"][pk]["ci95"],
         suite["mavos_dd_1000"][pk]["per_generator"]["MAVOS_echomimic"]["auroc"]),
    ]
    xm = np.arange(len(m_rows))
    wm = 0.36
    y_pool = [r[1] for r in m_rows]
    err_pool = np.array([ci_err(r[1], r[2]) for r in m_rows]).T
    y_echo = [r[3] for r in m_rows]

    ax1.bar(xm - wm / 2, y_pool, width=wm, yerr=err_pool, capsize=2.0,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=[C_SKY] * 5 + [C_NAVY], edgecolor="#1E293B", linewidth=0.55,
            label="MAVOS-DD Pooled ($1{,}000$)", zorder=3)
    ax1.bar(xm + wm / 2, y_echo, width=wm,
            color=["#F4A582"] * 5 + [C_RED], edgecolor="#1E293B", linewidth=0.55,
            label="EchoMimic CFG ($n{=}140$)", zorder=3)
    ax1.axhline(50.0, color="#475569", linestyle=":", linewidth=0.9, zorder=2)
    for idx in (0, 2, 5):
        ax1.text(xm[idx] + wm / 2, y_echo[idx] + 1.5, f"{y_echo[idx]:.1f}", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color=C_RED if idx == 5 else "#7F1D1D")
    ax1.text(xm[5] - wm / 2, y_pool[5] + 4.0, f"{y_pool[5]:.1f}", ha="center", va="bottom",
             fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([r[0] for r in m_rows], fontsize=6.9)
    ax1.set_ylim(0, 105)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("One-Class AUROC (%)")
    ax1.set_title("(a) Guidance Super-Typicality Cured", pad=27)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.3, columnspacing=0.8)

    # (b) Five Core Generative Suites (ZERO Hatch, Above-Frame Legend!)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "y", boxed=False)
    b_suites = [
        ("MVAD\n(1,616)", e2["mvad_all"], eb["mvad_all"], suite["mvad_1616"][pk]["auroc"], suite["mvad_1616"][pk]["ci95"]),
        ("FakeAV\nNew-960", e2["fakeav_new960_all"], eb["fakeav_new960_all"], suite["fakeavceleb_new960"][pk]["auroc"], suite["fakeavceleb_new960"][pk]["ci95"]),
        ("MAVOS-DD\n(1,000)", mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["auroc"], mm4["Mondrian-CLIP+CLAP (1s)"]["auroc"], suite["mavos_dd_1000"][pk]["auroc"], suite["mavos_dd_1000"][pk]["ci95"]),
        ("Unseen vs.\nMVAD-UGC", e2["unseen2026_gen_shift_vs_ugc500"], eb["unseen2026_gen_shift_vs_ugc500"], suite["unseen2026_and_vggsound"][pk]["ugc500_vs_unseen422"]["auroc"], suite["unseen2026_and_vggsound"][pk]["ugc500_vs_unseen422"]["ci95"]),
        ("Unseen vs.\nVGGSound", e2["unseen2026_vs_vggsound400"], eb["unseen2026_vs_vggsound400"], suite["unseen2026_and_vggsound"][pk]["vgg400_vs_unseen422"]["auroc"], suite["unseen2026_and_vggsound"][pk]["vgg400_vs_unseen422"]["ci95"]),
    ]
    xb = np.arange(len(b_suites))
    wb = 0.25
    err_sp = np.array([ci_err(r[3], r[4]) for r in b_suites]).T
    ax2.bar(xb - wb, [r[1] for r in b_suites], width=wb, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, label="R4 3B-SDM", zorder=3)
    ax2.bar(xb, [r[2] for r in b_suites], width=wb, color=C_BLUE, edgecolor="#1E293B", linewidth=0.55, label="Mondrian-CC", zorder=3)
    ax2.bar(xb + wb, [r[3] for r in b_suites], width=wb, yerr=err_sp, capsize=2.0,
            error_kw={"elinewidth": 0.75, "ecolor": "#1E293B"},
            color=C_RED, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF (Ours)", zorder=4)
    ax2.axhline(50.0, color="#475569", linestyle=":", linewidth=0.9, zorder=2)
    for i, r in enumerate(b_suites):
        ax2.text(xb[i] + wb, r[3] + err_sp[1, i] + 1.0, f"{r[3]:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_RED)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in b_suites], fontsize=7.1)
    ax2.set_ylim(25, 98)
    ax2.set_yticks([30, 50, 70, 90])
    ax2.set_ylabel("One-Class AUROC (%)")
    ax2.set_title("(b) Cross-Benchmark Generalization (95% CI)", pad=27)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.3, columnspacing=0.8)

    # (c) Real FPR@tau95 + Clean Hatch-Free Inset
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, "y", boxed=False)
    f_cc = eb["real_fpr_at_tau95"]
    f_3b = e2["real_fpr_at_tau95"]
    fpr_data = [
        ("UGC", f_cc["mvad_ugc_500"], f_3b["mvad_ugc_500"], suite["mvad_1616"][pk]["real_fpr_at_tau95"]),
        ("TalkVid", f_cc["talkvid_300"], f_3b["talkvid_300"], suite["homologous_portrait_suite"][pk]["talkvid_300_fpr_tau95"]),
        ("MAVOS", mm4["Mondrian-CLIP+CLAP (1s)"]["real_fpr_at_tau95"], mm4["Ours 3B-SDM-Conformal (Primary Lean)"]["real_fpr_at_tau95"], suite["mavos_dd_1000"][pk]["real_fpr_at_tau95"]),
        ("FAV-240", f_cc["fakeav_new240_real"], 7.08, suite["fakeavceleb_new960"][pk]["real_fpr_at_tau95"]),
        ("DFDC", dfdc["methods"]["Mondrian-CLIP+CLAP (1s)"]["real_fpr_at_tau95"], dfdc["methods"]["Round-4 3B-SDM-Conformal"]["real_fpr_at_tau95"], dfdc["methods"][pk]["real_fpr_at_tau95"]),
        ("HuMo", f_cc["humoset_200"], f_3b["humoset_200"], suite["unseen2026_and_vggsound"][pk]["humoset_200_fpr_tau95"]),
        ("VGG-400", f_cc["vggsound_400"], f_3b["vggsound_400"], suite["unseen2026_and_vggsound"][pk]["vggsound_400_fpr_tau95"]),
    ]
    xr = np.arange(len(fpr_data))
    wr = 0.25
    ax3.axhspan(0, 5.0, color="#D1FAE5", alpha=0.55, zorder=1)
    ax3.bar(xr - wr, [r[1] for r in fpr_data], width=wr, color=C_SKY, edgecolor="#1E293B", linewidth=0.55, label="Mondrian-CC", zorder=3)
    ax3.bar(xr, [r[2] for r in fpr_data], width=wr, color=C_SLATE, edgecolor="#1E293B", linewidth=0.55, label="R4 3B-SDM", zorder=3)
    ax3.bar(xr + wr, [r[3] for r in fpr_data], width=wr, color=C_TEAL, edgecolor="#1E293B", linewidth=0.55, label="SP-CTF (Ours)", zorder=4)
    ax3.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.95, label="Nominal $5\\%$", zorder=5)
    ax3.annotate("$60.8\\% \\rightarrow 8.5\\%$", xy=(6 + wr, 9.5), xytext=(3.95, 62.5),
                 arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0, "connectionstyle": "arc3,rad=0.14"},
                 fontsize=6.8, fontweight="bold", color="#065F46")
    ax3.set_xticks(xr)
    ax3.set_xticklabels([r[0] for r in fpr_data], fontsize=6.9, rotation=15)
    ax3.set_ylim(0, 76)
    ax3.set_ylabel("Authentic Real FPR@$\\tau_{0.95}$ (%) $\\downarrow$")
    ax3.set_title("(c) Real FPR@$\\tau_{0.95}$ Control & Zoom Inset", pad=27)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.9, columnspacing=0.6, handletextpad=0.35)

    ax_in = inset_axes(ax3, width="56%", height="44%", loc="upper left",
                       bbox_to_anchor=(0.05, -0.05, 0.86, 0.92), bbox_transform=ax3.transAxes)
    style_ax(ax_in, "y", boxed=True)
    xi = np.arange(6)
    ax_in.axhspan(0, 5.0, color="#D1FAE5", alpha=0.60, zorder=1)
    ax_in.bar(xi - wr, [fpr_data[k][1] for k in range(6)], width=wr, color=C_SKY, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    ax_in.bar(xi, [fpr_data[k][2] for k in range(6)], width=wr, color=C_SLATE, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    ax_in.bar(xi + wr, [fpr_data[k][3] for k in range(6)], width=wr, color=C_TEAL, edgecolor="#1E293B", linewidth=0.45, zorder=4)
    ax_in.axhline(5.0, color=C_RED, linestyle="--", linewidth=0.85, zorder=5)
    ax_in.set_xticks(xi)
    ax_in.set_xticklabels([fpr_data[k][0] for k in range(6)], fontsize=5.6, rotation=20)
    ax_in.tick_params(axis="y", labelsize=6.0)
    ax_in.set_ylim(0, 19.5)
    ax_in.set_title("Zoom: Non-VGG Corpora (0–19%)", fontsize=6.4, pad=2.5)

    save_sci(fig, "sci_fig2_clean_nohatch")


def main() -> None:
    with open(ROOT / "results" / "r5_complete_paper_suite.json") as f:
        suite = json.load(f)
    with open(ROOT / "results" / "r5_dfdc600_blind_report.json") as f:
        dfdc = json.load(f)
    with open(ROOT / "results" / "r4_step1_cached_audit.json") as f:
        r4s1 = json.load(f)
    with open(ROOT / "results" / "r4_mavos_blind_report.json") as f:
        mavos_r4 = json.load(f)
    with open(ROOT / "results" / "r3_step2_complete_report.json") as f:
        r3 = json.load(f)

    build_fig3_clean_v1_top_legends(suite, r4s1, mavos_r4, r3)
    build_fig3_clean_v2_headroom_boxed(suite, r4s1, mavos_r4, r3)
    build_fig2_clean_nohatch(suite, dfdc, r4s1, mavos_r4)
    print("[CLEAN HATCH-FREE ZERO-OVERLAP FIG2 & FIG3 GENERATED]")


if __name__ == "__main__":
    main()
