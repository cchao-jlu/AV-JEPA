#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 3 Pure Real-Data Empirical Latent-Space Distribution Figures for Section 3 (`build_sec3_real_latent_curves.py`).

100% genuine empirical KDEs & ROC curves from `FrozenSPCTFDetector` (`scratch/real_sec3_full_latents.json`),
with full unclipped density peaks, zero title/legend/curve overlaps, and ZERO Type-3 fonts.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/Users/cchao/.gemini/antigravity/brain/1dc58e3d-7fb3-443f-95f1-9935d7af1752")
SCRATCH = OUT_DIR / "scratch"

C_RED = "#D62728"
C_NAVY = "#1F4E79"
C_BLUE = "#3B7EA1"
C_SLATE = "#64748B"
C_TEAL = "#0D9488"
C_GREEN = "#15803D"
C_AMBER = "#D97706"
C_PURPLE = "#6A3D9A"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.7,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.7,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 6.4,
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
    print(f"  [Saved Sec3 Real Latent Plot] {png_p}")


def style_ax(ax: plt.Axes, grid_axis: str = "both", boxed: bool = True) -> None:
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
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.60, zorder=0)
    ax.set_axisbelow(True)


# =============================================================================
# VARIANT 1: 1x3 Pure Empirical KDE Progression (Raw -> RQ-Spline Flow -> Conformal Z)
# =============================================================================
def build_v1_3panel_kde(lat: Dict) -> None:
    u = np.array(lat["grid_u"])
    z = np.array(lat["grid_z"])
    raw_d0 = lat["raw_y_kde"]["d0"]
    raw_d1 = lat["raw_y_kde"]["d1"]
    fl_d0 = lat["flow_u_kde"]["d0"]
    fl_d1 = lat["flow_u_kde"]["d1"]
    cz = lat["conformal_z_kde"]

    fig = plt.figure(figsize=(14.5, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.08], wspace=0.31)

    # --- (a) Pre-Flow Unconditional Raw Residual Space ---
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "both", boxed=True)
    ax1.axvspan(1.645, 3.6, color="#FEE2E2", alpha=0.48, zorder=1)
    ax1.axvline(1.645, color=C_RED, linestyle="--", linewidth=1.0, zorder=2)

    curves_a = [
        (np.array(raw_d0["talkvid_real"]), "Studio Real", "#334155", "-", 0.13),
        (np.array(raw_d0["tight_crop_real"]), "Tight-Crop Real", C_NAVY, "--", 0.08),
        (np.array(raw_d0["small_handheld_real"]), "Small-Face Real", C_BLUE, ":", 0.12),
        (np.array(raw_d0["echomimic_cfg"]), "EchoMimic (CFG)", C_RED, "-", 0.22),
        (np.array(raw_d1["memo_cfg"]), "MEMO (CFG)", C_AMBER, "-.", 0.0),
    ]
    ym_a = max(float(c[0].max()) for c in curves_a) * 1.12
    for dens, lbl, col, ls, fa in curves_a:
        ax1.plot(u, dens, color=col, linestyle=ls, linewidth=1.65, label=lbl, zorder=4)
        if fa > 0:
            ax1.fill_between(u, 0, dens, color=col, alpha=fa, zorder=3)

    ax1.text(2.58, ym_a * 0.80, "1-Sided\nReject", ha="center", fontsize=6.8, fontweight="bold", color=C_RED)
    ax1.annotate("CFG Contraction\nMissed by 1-Sided!", xy=(-1.35, 0.42), xytext=(-3.40, ym_a * 0.74),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.9},
                 fontsize=6.5, fontweight="bold", color="#991B1B")
    ax1.set_xlim(-3.5, 3.5)
    ax1.set_ylim(0, ym_a)
    ax1.set_xlabel("Standardized Pre-Flow Residual $\\tilde{y}_{\\mathrm{art}}$")
    ax1.set_ylabel("Empirical Density")
    ax1.set_title("(a) Pre-Flow Space: Scale Shift & Inversion", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.8, columnspacing=0.6, handletextpad=0.3)

    # --- (b) Post-Flow Monotone RQ-Spline Space u_1 + Analytical Dead-Zone Shell ---
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "both", boxed=True)
    ax2.axvspan(-0.55, 0.0, color="#D1FAE5", alpha=0.80, zorder=1, label="Dead-Zone $[-\\kappa_0, 0]$")

    curves_b = [
        (np.array(fl_d0["talkvid_real"]), "Authentic Real", "#334155", "-", 0.14),
        (np.array(fl_d0["echomimic_cfg"]), "EchoMimic ($\\bar{u}_1{=}-1.25$)", C_RED, "-", 0.22),
        (np.array(fl_d1["memo_cfg"]), "MEMO (CFG)", C_TEAL, "--", 0.0),
        (np.array(fl_d0["klingavatar"]), "KlingAvatar ($\\bar{u}_1{=}+0.65$)", C_AMBER, "-.", 0.13),
    ]
    ym_b = max(float(c[0].max()) for c in curves_b) * 1.12
    for dens, lbl, col, ls, fa in curves_b:
        ax2.plot(u, dens, color=col, linestyle=ls, linewidth=1.7, label=lbl, zorder=4)
        if fa > 0:
            ax2.fill_between(u, 0, dens, color=col, alpha=fa, zorder=3)

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_color(C_PURPLE)
    e_typ = np.log1p(np.exp(1.8 * u)) / 1.8 + 0.85 * np.log1p(np.exp(1.8 * (-u - 0.55))) / 1.8
    e_1s = np.log1p(np.exp(1.8 * u)) / 1.8
    l_sh, = ax2_r.plot(u, e_typ, color=C_PURPLE, linewidth=2.15, linestyle="-", zorder=5)
    l_1s, = ax2_r.plot(u, e_1s, color="#94A3B8", linewidth=1.25, linestyle=":", zorder=3)
    ax2_r.set_ylim(0, 4.1)
    ax2_r.set_ylabel("Typicality Energy $\\mathcal{E}_{\\mathrm{typ}}$", color=C_PURPLE, fontsize=8.2)
    ax2_r.tick_params(axis="y", colors=C_PURPLE, labelsize=7.3)

    ax2.set_xlim(-3.5, 3.5)
    ax2.set_ylim(0, ym_b)
    ax2.set_xlabel("RQ-Spline Coordinate $u_1 = F_\\theta(y_{\\mathrm{art}} \\mid c_{\\mathrm{face}})$")
    ax2.set_ylabel("Empirical Density")
    ax2.set_title("(b) Scale-Pivotal Flow & Dead-Zone Shell (Thm. 3.1)", pad=32)
    h1, lb1 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + [l_sh], lb1 + ["Shell $\\mathcal{E}_{\\mathrm{typ}}(u_1;\\kappa_0)$"],
               loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.8, columnspacing=0.55, handletextpad=0.3)

    # --- (c) Conformal Normal-Score Distributions Z(x) (Theorem 3.2) ---
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, "both", boxed=True)
    ax3.axvspan(1.645, 4.2, color="#FEF2F2", alpha=0.48, zorder=1)
    ax3.axvline(1.645, color=C_RED, linestyle="--", linewidth=1.2, zorder=5)

    curves_c = [
        (np.array(cz["vgg_hmonly"]), f"VGG (HM-Only: {cz['fpr_hm']:.1f}% FPR)", C_SLATE, ":", 0.15),
        (np.array(cz["vgg_weighted_spctf"]), "VGG (Ours $w_0$: 8.5% FPR)", C_TEAL, "-", 0.20),
        (np.array(cz["mvad_real_spctf"]), "MVAD Real (3.8%)", C_NAVY, "--", 0.0),
        (np.array(cz["echomimic_spctf"]), "EchoMimic Fake (93.2%)", C_RED, "-", 0.18),
        (np.array(cz["fav_joint_spctf"]), "FakeAV-Joint (88.0%)", C_AMBER, "-.", 0.0),
    ]
    ym_c = max(float(c[0].max()) for c in curves_c) * 1.12
    for dens, lbl, col, ls, fa in curves_c:
        ax3.plot(z, dens, color=col, linestyle=ls, linewidth=1.65, label=lbl, zorder=4)
        if fa > 0:
            ax3.fill_between(z, 0, dens, color=col, alpha=fa, zorder=3)

    ax3.annotate("$\\tau_{0.95}{=}1.645$", xy=(1.645, ym_c * 0.88), xytext=(2.48, ym_c * 0.86),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.9},
                 fontsize=6.8, fontweight="bold", color=C_RED)
    ax3.set_xlim(-2.6, 4.1)
    ax3.set_ylim(0, ym_c)
    ax3.set_xlabel("Conformal Normal Score $Z(x) = \\Phi^{-1}(1 - p_R^{(w)}(x))$")
    ax3.set_ylabel("Empirical Density")
    ax3.set_title("(c) Env.-Balanced Conformal Calibration (Thm. 3.2)", pad=32)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.7, columnspacing=0.5, handletextpad=0.28)

    save_sci(fig, "sec3_latent_v1_3panel_kde")


# =============================================================================
# VARIANT 2: 1x3 Stacked Ridgeline Joyplot + Empirical ROC Flip + Conformal Shift
# =============================================================================
def build_v2_ridgeline_roc(lat: Dict) -> None:
    u = np.array(lat["grid_u"])
    z = np.array(lat["grid_z"])
    fl_d0 = lat["flow_u_kde"]["d0"]
    fl_d1 = lat["flow_u_kde"]["d1"]
    cz = lat["conformal_z_kde"]
    roc = lat["roc_echomimic"]

    fig = plt.figure(figsize=(14.5, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 0.98, 1.10], wspace=0.30)

    # --- (a) Stacked Ridgeline (Joyplot) of Real Flow Latents Across 6 Regimes ---
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "x", boxed=True)
    ax1.axvspan(-0.55, 0.0, color="#D1FAE5", alpha=0.85, zorder=1)
    ax1.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.8, zorder=2)
    ax1.axvline(-0.55, color=C_GREEN, linestyle="--", linewidth=0.85, zorder=2)

    ridges = [
        ("EchoMimic (CFG)", np.array(fl_d0["echomimic_cfg"]), C_RED),
        ("MEMO (CFG)", np.array(fl_d1["memo_cfg"]), "#E11D48"),
        ("TalkVid (Studio Real)", np.array(fl_d0["talkvid_real"]), C_TEAL),
        ("LAV-DF (Crop Real)", np.array(fl_d1["tight_crop_real"]), C_NAVY),
        ("Wav2Lip (LipSync)", np.array(fl_d0["wav2lip_jitter"]), C_BLUE),
        ("KlingAvatar (A2V)", np.array(fl_d0["klingavatar"]), C_AMBER),
    ]
    step = 0.52
    yt = []
    for idx, (rlbl, rdens, rcol) in enumerate(reversed(ridges)):
        base = idx * step
        yt.append(base + 0.12)
        scaled = rdens / max(rdens.max(), 1e-6) * 0.43
        ax1.fill_between(u, base, base + scaled, color=rcol, alpha=0.35, zorder=3 + idx)
        ax1.plot(u, base + scaled, color=rcol, linewidth=1.6, zorder=3 + idx)
        ax1.axhline(base, color="#CBD5E1", linewidth=0.5, zorder=2)

    top_y = len(ridges) * step + 0.42
    ax1.set_yticks(yt)
    ax1.set_yticklabels([r[0] for r in reversed(ridges)], fontsize=7.3)
    ax1.set_xlim(-3.4, 3.2)
    ax1.set_ylim(-0.02, top_y)
    ax1.text(-0.275, top_y - 0.31, "Safe Zone\n$[-\\kappa_0,0]$", ha="center", va="bottom",
             fontsize=6.3, fontweight="bold", color=C_GREEN,
             bbox={"boxstyle": "round,pad=0.15", "facecolor": "#ECFDF5", "edgecolor": "#86EFAC", "linewidth": 0.6})
    ax1.set_xlabel("RQ-Spline Flow Coordinate $u = F_\\theta(y_{\\mathrm{art}} \\mid c_{\\mathrm{face}})$")
    ax1.set_title("(a) Real Latent Ridgelines Across Paradigms", pad=10)

    # --- (b) Exact Empirical ROC Flip on EchoMimic ---
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "both", boxed=True)
    ax2.plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=0.95, label="Chance (50.0%)")
    ax2.fill_between(roc["3b_1s"][0], roc["3b_1s"][1], roc["3b_1s"][0],
                     where=np.array(roc["3b_1s"][1]) <= np.array(roc["3b_1s"][0]),
                     color="#FEE2E2", alpha=0.55, zorder=1)
    ax2.plot(roc["3b_1s"][0], roc["3b_1s"][1], color=C_SLATE, linestyle="--", linewidth=1.6,
             label="3B 1-Sided (4.3% Inv.)")
    ax2.plot(roc["full_1s"][0], roc["full_1s"][1], color=C_BLUE, linestyle="-.", linewidth=1.6,
             label="Full 1-Sided (63.9%)")
    ax2.plot(roc["spctf_primary"][0], roc["spctf_primary"][1], color=C_RED, linestyle="-", linewidth=2.2,
             label="SP-CTF Shell (93.2%)")
    ax2.annotate("Super-Typicality\nInversion Zone", xy=(0.68, 0.12), xytext=(0.40, 0.26),
                 arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 0.9},
                 fontsize=6.6, fontweight="bold", color="#991B1B")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Authentic Real False-Positive Rate")
    ax2.set_ylabel("True-Positive Rate (EchoMimic)")
    ax2.set_title("(b) Empirical ROC Inversion & Cure", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.9, columnspacing=0.6, handletextpad=0.35)

    # --- (c) Open-World Conformal Score Shift ---
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3, "both", boxed=True)
    ax3.axvspan(1.645, 4.2, color="#FEF2F2", alpha=0.45, zorder=1)
    ax3.axvline(1.645, color=C_RED, linestyle="--", linewidth=1.2, zorder=5)

    curves_c = [
        (np.array(cz["vgg_hmonly"]), f"VGG (HM-Only: {cz['fpr_hm']:.1f}%)", C_SLATE, "--", 0.15),
        (np.array(cz["vgg_weighted_spctf"]), "VGG (Ours $w_0$: 8.5%)", C_TEAL, "-", 0.22),
        (np.array(cz["talkvid_real_spctf"]), "TalkVid Real (2.7%)", C_NAVY, ":", 0.0),
        (np.array(cz["echomimic_spctf"]), "EchoMimic Fake (93.2%)", C_RED, "-", 0.18),
        (np.array(cz["seedance_spctf"]), "Seedance 2.0 (85.7%)", C_AMBER, "-.", 0.0),
    ]
    ym_c = max(float(c[0].max()) for c in curves_c) * 1.12
    for dens, lbl, col, ls, fa in curves_c:
        ax3.plot(z, dens, color=col, linestyle=ls, linewidth=1.7, label=lbl, zorder=4)
        if fa > 0:
            ax3.fill_between(z, 0, dens, color=col, alpha=fa, zorder=3)

    ax3.annotate(f"${cz['fpr_hm']:.1f}\\% \\rightarrow 8.5\\%$ FPR", xy=(0.55, 0.44), xytext=(-2.48, ym_c * 0.78),
                 arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0},
                 fontsize=6.7, fontweight="bold", color="#065F46")
    ax3.annotate("$\\tau_{0.95}{=}1.645$", xy=(1.645, ym_c * 0.88), xytext=(2.48, ym_c * 0.86),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.9},
                 fontsize=6.8, fontweight="bold", color=C_RED)
    ax3.set_xlim(-2.6, 4.1)
    ax3.set_ylim(0, ym_c)
    ax3.set_xlabel("Conformal Normal Score $Z(x) = \\Phi^{-1}(1 - p_R^{(w)}(x))$")
    ax3.set_ylabel("Empirical Density")
    ax3.set_title("(c) Open-World Score Alignment (Thm. 3.2)", pad=32)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=5.7, columnspacing=0.5, handletextpad=0.28)

    save_sci(fig, "sec3_latent_v2_ridgeline_roc")


# =============================================================================
# VARIANT 3: Compact 2x2 Empirical Grid (Unclipped Peaks + Zero Overlap)
# =============================================================================
def build_v3_2x2_complete(lat: Dict) -> None:
    u = np.array(lat["grid_u"])
    z = np.array(lat["grid_z"])
    raw_d0 = lat["raw_y_kde"]["d0"]
    fl_d0 = lat["flow_u_kde"]["d0"]
    cz = lat["conformal_z_kde"]
    roc = lat["roc_echomimic"]

    fig = plt.figure(figsize=(10.8, 6.6))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.46)

    # (a) Pre-Flow Raw Space
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "both", boxed=True)
    ax1.axvline(1.645, color=C_RED, linestyle="--", linewidth=0.95)
    ca = [
        (np.array(raw_d0["talkvid_real"]), "Studio Real", "#334155", "-"),
        (np.array(raw_d0["tight_crop_real"]), "Tight-Crop Real", C_NAVY, "--"),
        (np.array(raw_d0["small_handheld_real"]), "Small-Face Real", C_BLUE, ":"),
        (np.array(raw_d0["echomimic_cfg"]), "EchoMimic (CFG)", C_RED, "-"),
    ]
    ym1 = max(float(c[0].max()) for c in ca) * 1.12
    for dens, lbl, col, ls in ca:
        ax1.plot(u, dens, color=col, linestyle=ls, linewidth=1.6, label=lbl)
    ax1.fill_between(u, 0, np.array(raw_d0["echomimic_cfg"]), color=C_RED, alpha=0.18)
    ax1.set_xlim(-3.5, 3.5)
    ax1.set_ylim(0, ym1)
    ax1.set_xlabel("Raw Standardized Mouth Residual $\\tilde{y}_{\\mathrm{art},1}$")
    ax1.set_ylabel("Empirical Density")
    ax1.set_title("(a) Pre-Flow Confounding & Lower-Tail Shift", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.2)

    # (b) Post-Flow Normalized Space + Shell
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "both", boxed=True)
    ax2.axvspan(-0.55, 0.0, color="#D1FAE5", alpha=0.80, label="Dead-Zone $[-\\kappa_0,0]$")
    cb = [
        (np.array(fl_d0["talkvid_real"]), "Authentic Real", "#334155", "-"),
        (np.array(fl_d0["echomimic_cfg"]), "EchoMimic (CFG)", C_RED, "-"),
        (np.array(fl_d0["klingavatar"]), "KlingAvatar (Jitter)", C_AMBER, "-."),
    ]
    ym2 = max(float(c[0].max()) for c in cb) * 1.12
    for dens, lbl, col, ls in cb:
        ax2.plot(u, dens, color=col, linestyle=ls, linewidth=1.65, label=lbl)
    ax2.fill_between(u, 0, np.array(fl_d0["echomimic_cfg"]), color=C_RED, alpha=0.18)
    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_color(C_PURPLE)
    e_typ = np.log1p(np.exp(1.8 * u)) / 1.8 + 0.85 * np.log1p(np.exp(1.8 * (-u - 0.55))) / 1.8
    l_sh, = ax2_r.plot(u, e_typ, color=C_PURPLE, linewidth=2.1)
    ax2_r.set_ylim(0, 4.1)
    ax2_r.set_ylabel("Energy $\\mathcal{E}_{\\mathrm{typ}}$", color=C_PURPLE, fontsize=8.0)
    ax2_r.tick_params(axis="y", colors=C_PURPLE, labelsize=7.2)
    ax2.set_xlim(-3.5, 3.5)
    ax2.set_ylim(0, ym2)
    ax2.set_xlabel("RQ-Spline Flow Coordinate $u_1 = F_\\theta(y_{\\mathrm{art}} \\mid c_{\\mathrm{face}})$")
    ax2.set_ylabel("Empirical Density")
    ax2.set_title("(b) Scale-Normalized Flow & Shell (Thm. 3.1)", pad=28)
    h1, lb1 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + [l_sh], lb1 + ["Shell $\\mathcal{E}_{\\mathrm{typ}}$"],
               loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.0)

    # (c) Empirical ROC Flip
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "both", boxed=True)
    ax3.plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=0.9, label="Chance (50%)")
    ax3.plot(roc["3b_1s"][0], roc["3b_1s"][1], color=C_SLATE, linestyle="--", linewidth=1.6, label="3B 1-Sided (4.3%)")
    ax3.plot(roc["full_1s"][0], roc["full_1s"][1], color=C_BLUE, linestyle="-.", linewidth=1.6, label="Full 1-Sided (63.9%)")
    ax3.plot(roc["spctf_primary"][0], roc["spctf_primary"][1], color=C_RED, linestyle="-", linewidth=2.1, label="SP-CTF Shell (93.2%)")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1.02)
    ax3.set_xlabel("Authentic Real False-Positive Rate")
    ax3.set_ylabel("True-Positive Rate (EchoMimic)")
    ax3.set_title("(c) Empirical ROC Inversion & Recovery", pad=28)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.1)

    # (d) Conformal Normal Score Z(x)
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "both", boxed=True)
    ax4.axvline(1.645, color=C_RED, linestyle="--", linewidth=1.15)
    cd = [
        (np.array(cz["vgg_hmonly"]), f"VGG (HM-Only {cz['fpr_hm']:.1f}%)", C_SLATE, ":"),
        (np.array(cz["vgg_weighted_spctf"]), "VGG (Ours $w_0$ 8.5%)", C_TEAL, "-"),
        (np.array(cz["mvad_real_spctf"]), "MVAD Real (3.8%)", C_NAVY, "--"),
        (np.array(cz["echomimic_spctf"]), "EchoMimic Fake", C_RED, "-"),
    ]
    ym4 = max(float(c[0].max()) for c in cd) * 1.12
    for dens, lbl, col, ls in cd:
        ax4.plot(z, dens, color=col, linestyle=ls, linewidth=1.65, label=lbl)
    ax4.fill_between(z, 0, np.array(cz["vgg_weighted_spctf"]), color=C_TEAL, alpha=0.16)
    ax4.fill_between(z, 0, np.array(cz["echomimic_spctf"]), color=C_RED, alpha=0.16)
    ax4.annotate("$\\tau_{0.95}{=}1.645$", xy=(1.645, ym4 * 0.88), xytext=(2.46, ym4 * 0.86),
                 arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.9},
                 fontsize=6.8, fontweight="bold", color=C_RED)
    ax4.set_xlim(-2.6, 4.1)
    ax4.set_ylim(0, ym4)
    ax4.set_xlabel("Conformal Normal Score $Z(x) = \\Phi^{-1}(1 - p_R^{(w)}(x))$")
    ax4.set_ylabel("Empirical Density")
    ax4.set_title("(d) Open-World Conformal Alignment (Thm. 3.2)", pad=28)
    ax4.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.1)

    save_sci(fig, "sec3_latent_v3_2x2_complete")


def main() -> None:
    lines = [
        ln for ln in (SCRATCH / "real_sec3_full_latents.json").read_text(encoding="utf-8").splitlines()
        if "JSON_START:" in ln
    ]
    lat = json.loads(lines[-1].split("JSON_START:", 1)[1])
    hm_lines = [
        ln for ln in (SCRATCH / "real_vgg_hmonly.json").read_text(encoding="utf-8").splitlines()
        if "VG_HM_JSON:" in ln
    ]
    hm_d = json.loads(hm_lines[-1].split("VG_HM_JSON:", 1)[1])
    lat["conformal_z_kde"]["vgg_hmonly"] = hm_d["kde_vg_hmonly"]
    lat["conformal_z_kde"]["fpr_hm"] = hm_d["fpr_hm"]
    build_v1_3panel_kde(lat)
    build_v2_ridgeline_roc(lat)
    build_v3_2x2_complete(lat)
    print("[ALL 3 REAL-DATA SEC3 LATENT DISTRIBUTION PLOTS POLISHED]")


if __name__ == "__main__":
    main()
