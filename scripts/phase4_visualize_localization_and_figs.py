# -*- coding: utf-8 -*-
"""Generate 4 High-Resolution (300 DPI) Publication-Ready Figures for Causal AV-JEPA v4:
  - `fig1_baselines_and_cross_benchmark.png`: Public Zero-Shot Baselines & Cross-Dataset Generalization
  - `fig2_zero_shot_modality_attribution.png`: 2D Physical Attribution Phase Diagram, Isolation ROC & Confusion Matrix
  - `fig3_multimodal_forensic_case_studies.png`: 4-Quadrant RGB + 3D Depth Heatmaps + Mel-Spectrogram + Stepwise Surprise
  - `fig4_lavdf_temporal_localization.png`: Frame-Level Partial Forgery Localization on Official `LAV-DF` Videos
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extract_features_h5 import AUD_SAMPLES, AUD_SR, CLIP_SECONDS, probe_duration


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def compute_roc_curve_np(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores)
    y_s = y_true[order]
    tps = np.cumsum(y_s == 1)
    fps = np.cumsum(y_s == 0)
    tpr = np.concatenate([[0.0], tps / max(tps[-1], 1)])
    fpr = np.concatenate([[0.0], fps / max(fps[-1], 1)])
    return fpr, tpr


def decode_keyframes_and_mel(video_path: str, start_sec: float = 0.0, n_kf: int = 8, sz: int = 280) -> Tuple[np.ndarray, np.ndarray]:
    """Decode `n_kf` RGB keyframes [n_kf, sz, sz, 3] and 4.0s Log-Mel spectrogram [64, 200]."""
    fps_str = f"{n_kf / 4.0:.3f}"
    vb = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-ss", f"{start_sec:.3f}", "-t", "4.000", "-i", video_path,
            "-vf", f"fps={fps_str},scale={sz}:{sz}:force_original_aspect_ratio=increase,crop={sz}:{sz}",
            "-frames:v", str(n_kf), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        stderr=subprocess.DEVNULL, timeout=15,
    )
    fb = sz * sz * 3
    nf = max(1, len(vb) // fb)
    fr = np.frombuffer(vb[: nf * fb], dtype=np.uint8).reshape(nf, sz, sz, 3).copy()
    if nf < n_kf:
        fr = np.tile(fr, ((n_kf + nf - 1) // nf, 1, 1, 1))[:n_kf]
    else:
        fr = fr[:n_kf]

    ab = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-ss", f"{start_sec:.3f}", "-t", "4.000", "-i", video_path,
            "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
        ],
        stderr=subprocess.DEVNULL, timeout=15,
    )
    wav = np.frombuffer(ab, dtype=np.float32).copy()
    if wav.size < AUD_SAMPLES:
        wav = np.pad(wav, (0, AUD_SAMPLES - wav.size))
    else:
        wav = wav[:AUD_SAMPLES]

    # Compute STFT log-power spectrogram [129, ~200] -> pool to [64, 200]
    w_t = torch.from_numpy(wav)
    win = torch.hann_window(512)
    stft = torch.stft(w_t, n_fft=512, hop_length=320, win_length=512, window=win, return_complex=True)
    mag = torch.log10(stft.abs().pow(2) + 1e-7).unsqueeze(0).unsqueeze(0)  # [1, 1, 257, 201]
    mel_approx = F.adaptive_avg_pool2d(mag, (64, 200)).squeeze().numpy()
    return fr, mel_approx


def make_fig1_baselines_and_cross_bench(rep: Dict, fig_dir: str) -> None:
    fig = plt.figure(figsize=(14.2, 5.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)

    # Panel A: Public Zero-Shot Baselines vs Causal AV-JEPA Evolution on MVAD & CRF=23
    ax1 = fig.add_subplot(gs[0])
    std_b = rep["public_baselines_mvad"]["official_mvad"]
    crf_b = rep["public_baselines_mvad"]["crf23_mvad"]

    labels = [
        "PE-AV Sim. (Hu et al. '26)*",
        "AV-Onset Energy Sync",
        "CLIP + CLAP Desync",
        "CLIP-ViT D3 Drift",
        "DINOv2 Drift + k-NN",
        "Static V-JEPA2+AST SVDD",
        "Static V-JEPA2+AST k-NN",
        "Causal AV-JEPA v2 (MVP)",
        "Causal AV-JEPA v3 (Dir-A)",
        "Causal AV-JEPA v4 (Ours)",
    ]
    v_std = [
        40.28,
        std_b["1. Classic AV-Onset Energy Sync (AVFF-Style Zero-Shot)"]["Overall"]["auroc"],
        std_b["2. CLIP + CLAP Cross-Modal Desync (PE-AV/ImageBind Paradigm)"]["Overall"]["auroc"],
        std_b["3. CLIP-ViT D3 / RIGID Zero-Shot Temporal Curvature Drift"]["Overall"]["auroc"],
        std_b["4. DINOv2 Self-Supervised Spatiotemporal Drift + k-NN"]["Overall"]["auroc"],
        std_b["5. Static V-JEPA 2 + AST DeepSVDD Hypersphere (No Dynamics)"]["Overall"]["auroc"],
        std_b["6. Static V-JEPA 2 + AST One-Class k-NN (k=15, No Dynamics)"]["Overall"]["auroc"],
        66.73,
        76.83,
        std_b["7. Ours: Causal AV-JEPA v4 (Zero-Fake Physical World Model)"]["Overall"]["auroc"],
    ]
    v_crf = [
        np.nan,
        crf_b["1. Classic AV-Onset Energy Sync (AVFF-Style Zero-Shot)"]["Overall"]["auroc"],
        crf_b["2. CLIP + CLAP Cross-Modal Desync (PE-AV/ImageBind Paradigm)"]["Overall"]["auroc"],
        crf_b["3. CLIP-ViT D3 / RIGID Zero-Shot Temporal Curvature Drift"]["Overall"]["auroc"],
        crf_b["4. DINOv2 Self-Supervised Spatiotemporal Drift + k-NN"]["Overall"]["auroc"],
        crf_b["5. Static V-JEPA 2 + AST DeepSVDD Hypersphere (No Dynamics)"]["Overall"]["auroc"],
        crf_b["6. Static V-JEPA 2 + AST One-Class k-NN (k=15, No Dynamics)"]["Overall"]["auroc"],
        63.72,
        71.50,
        crf_b["7. Ours: Causal AV-JEPA v4 (Zero-Fake Physical World Model)"]["Overall"]["auroc"],
    ]

    y_pos = np.arange(len(labels))
    h = 0.37
    colors_std = ["#94a3b8"] * 7 + ["#60a5fa", "#2563eb", "#dc2626"]
    bars1 = ax1.barh(y_pos + h / 2, v_std, height=h, color=colors_std, edgecolor="none", label="Official MVAD (1,616 clips)")
    v_crf_plot = [0 if np.isnan(x) else x for x in v_crf]
    bars2 = ax1.barh(y_pos - h / 2, v_crf_plot, height=h, color="#cbd5e1", alpha=0.88, hatch="//", edgecolor="#64748b", linewidth=0.5, label="Codec-Matched CRF=23 (996 clips)")
    bars2[-1].set_color("#fca5a5")
    bars2[-1].set_edgecolor("#b91c1c")

    ax1.axvline(50.0, color="#475569", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.get_yticklabels()[-1].set_color("#b91c1c")
    ax1.set_xlim(25, 90)
    ax1.set_xlabel("Zero-Fake (One-Class) Detection AUROC (%)")
    ax1.set_title("(a) Zero-Fake Comparison vs. Public Baselines on MVAD")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.3)
    for idx_b, val in enumerate(v_std):
        ax1.text(val + 0.8, y_pos[idx_b] + h / 2, f"{val:.1f}%", va="center", fontsize=8, fontweight="bold" if idx_b == len(labels) - 1 else "normal")

    # Panel B: Cross-Benchmark Generalization (100% Frozen Causal AV-JEPA v4)
    ax2 = fig.add_subplot(gs[1])
    u_m = rep["cross_benchmark_unseen2026"]["methods"]
    l_m = rep["cross_benchmark_lavdf"]["video_level"]

    bench_names = ["MVAD-Official\n(10 Generators)", "MVAD-Unseen-2026\n(5 New Gen + HumoSet)", "Official LAV-DF\n(Localized 4-Quad)"]
    x = np.arange(len(bench_names))
    w = 0.24

    c_clip = [
        std_b["3. CLIP-ViT D3 / RIGID Zero-Shot Temporal Curvature Drift"]["Overall"]["auroc"],
        u_m["CLIP-ViT D3 Drift"]["auroc"],
        l_m["CLIP-ViT D3 Drift"]["Overall"]["auroc"],
    ]
    c_knn = [
        std_b["6. Static V-JEPA 2 + AST One-Class k-NN (k=15, No Dynamics)"]["Overall"]["auroc"],
        u_m["Static V-JEPA2+AST k-NN"]["auroc"],
        l_m["Static V-JEPA2+AST k-NN"]["Overall"]["auroc"],
    ]
    c_ours = [
        std_b["7. Ours: Causal AV-JEPA v4 (Zero-Fake Physical World Model)"]["Overall"]["auroc"],
        u_m["Ours: Frozen Causal AV-JEPA v4"]["auroc"],
        l_m["Ours: Frozen Causal AV-JEPA v4"]["Overall"]["auroc"],
    ]

    b_c1 = ax2.bar(x - w, c_clip, width=w, color="#94a3b8", label="CLIP-ViT D3 Drift")
    b_c2 = ax2.bar(x, c_knn, width=w, color="#3b82f6", label="Static V-JEPA2+AST k-NN")
    b_c3 = ax2.bar(x + w, c_ours, width=w, color="#dc2626", label="Frozen Causal AV-JEPA v4 (Ours)")

    ax2.axhline(50.0, color="#475569", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bench_names, fontsize=9)
    ax2.set_ylim(35, 97)
    ax2.set_ylabel("Zero-Shot Cross-Benchmark AUROC (%)")
    ax2.set_title("(b) 100% Frozen Cross-Benchmark Generalization")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.3)

    for bars in [b_c1, b_c2, b_c3]:
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold" if bars is b_c3 else "normal")

    plt.tight_layout()
    out_p = os.path.join(fig_dir, "fig1_baselines_and_cross_benchmark.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Figure 1] -> {out_p}", flush=True)


def make_fig2_modality_attribution(rep: Dict, attr_npz: str, fig_dir: str) -> None:
    d = np.load(attr_npz)
    zv = np.clip(d["z_v3d"], -2.0, 9.5)
    za = np.clip(d["z_aud"], -2.0, 9.5)
    mods = d["mods"]

    fig = plt.figure(figsize=(15.0, 4.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 0.95, 1.0], wspace=0.42)

    # Panel A: 2D Physical Violation Phase Space
    ax1 = fig.add_subplot(gs[0])
    styles = [
        ("real_real", "Authentic Real (R-R)", "#10b981", "o", 18, 0.45),
        ("fake_real", "Visual Forged / Real Audio (F-R)", "#2563eb", "^", 24, 0.62),
        ("real_fake", "Real Video / Audio Forged (R-F)", "#f59e0b", "s", 22, 0.62),
        ("fake_fake", "Joint Video+Audio Forged (F-F)", "#ef4444", "D", 20, 0.50),
    ]
    for q_key, lbl, col, mk, sz, al in styles:
        m = (mods == q_key)
        # Subsample slightly for visual clarity while plotting exact group centroid
        idx = np.where(m)[0]
        ax1.scatter(za[idx], zv[idx], c=col, marker=mk, s=sz, alpha=al, edgecolors="none", label=lbl)
        cx, cy = float(np.median(za[idx])), float(np.median(zv[idx]))
        ax1.scatter([cx], [cy], c=col, marker=mk, s=130, edgecolors="#0f172a", linewidths=1.5, zorder=10)

    ax1.plot([-2, 9.5], [-2, 9.5], color="#334155", linestyle="--", linewidth=1.1, alpha=0.75, label="Equal Modality Line")
    ax1.set_xlim(-1.8, 9.2)
    ax1.set_ylim(-1.8, 9.2)
    ax1.set_xlabel("Standardized Acoustic Violation $\\tilde{Z}_{\\mathrm{AUD}}$ (z-score)")
    ax1.set_ylabel("Standardized Visual + 3D Violation $\\tilde{Z}_{\\mathrm{V3D}}$ (z-score)")
    ax1.set_title("(a) Zero-Fake Physical Attribution Phase Space")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel B: Modality Isolation ROC (`F-R` vs `R-F`)
    ax2 = fig.add_subplot(gs[1])
    sf = np.isin(mods, ["fake_real", "real_fake"])
    y_iso = (mods[sf] == "fake_real").astype(np.int64)
    fpr, tpr = compute_roc_curve_np(y_iso, d["z_v3d"][sf] - d["z_aud"][sf])
    iso_auc = rep["zero_shot_modality_attribution"]["visual_vs_audio_isolation_auroc"]
    ci = rep["zero_shot_modality_attribution"]["ci95"]

    ax2.plot(fpr * 100, tpr * 100, color="#dc2626", linewidth=2.3, label=f"$\\tilde{{Z}}_{{\\mathrm{{V3D}}}} - \\tilde{{Z}}_{{\\mathrm{{AUD}}}}$\nAUROC = {iso_auc:.2f}% [{ci[0]:.1f}, {ci[1]:.1f}]")
    ax2.fill_between(fpr * 100, tpr * 100, alpha=0.12, color="#dc2626")
    ax2.plot([0, 100], [0, 100], color="#64748b", linestyle="--", linewidth=1.0)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("False Positive Rate (%)")
    ax2.set_ylabel("True Positive Rate (%)")
    ax2.set_title("(b) Zero-Shot Visual vs. Audio Isolation")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel C: 3-Way Attribution Confusion Matrix
    ax3 = fig.add_subplot(gs[2])
    cm_pct = np.array(rep["zero_shot_modality_attribution"]["confusion_matrix_row_pct"])
    cm_cnt = np.array(rep["zero_shot_modality_attribution"]["confusion_matrix_counts"])
    im = ax3.imshow(cm_pct, cmap="Blues", vmin=0, vmax=85)
    q_lbls = ["F-R\n(Video Fake)", "R-F\n(Audio Fake)", "F-F\n(Both Fake)"]
    ax3.set_xticks([0, 1, 2]); ax3.set_xticklabels(q_lbls, fontsize=8.5)
    ax3.set_yticks([0, 1, 2]); ax3.set_yticklabels(q_lbls, fontsize=8.5)
    ax3.set_xlabel("Zero-Shot Predicted Quadrant")
    ax3.set_ylabel("Ground-Truth Quadrant")
    ax3.set_title(f"(c) 3-Way Attribution (Macro Rec: {rep['zero_shot_modality_attribution']['three_way_macro_recall_pct']:.1f}%)")
    for i in range(3):
        for j in range(3):
            col_t = "white" if cm_pct[i, j] > 48 else "#0f172a"
            ax3.text(j, i, f"{cm_pct[i,j]:.1f}%\n({cm_cnt[i,j]})", ha="center", va="center", color=col_t, fontsize=8.5, fontweight="bold" if i == j else "normal")

    plt.tight_layout()
    out_p = os.path.join(fig_dir, "fig2_zero_shot_modality_attribution.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Figure 2] -> {out_p}", flush=True)


@torch.no_grad()
def make_fig3_case_studies(step_npz: str, depth_dir: str, fig_dir: str, device: torch.device) -> None:
    d = np.load(step_npz)
    paths, srcs, mods, s_v4 = d["paths"], d["srcs"], d["mods"], d["s_v4"]
    sv, sa, sc = d["step_vis"], d["step_aud"], d["step_cross"]

    # Pick 4 canonical cases: 1 Low-Surprise Authentic Real (`MVAD_Real_UGC`), 1 High-Confidence `Seedance2.0` (`F-F`),
    # 1 High-Confidence `MMAudio` (`R-F`), 1 High-Confidence `KlingAvatar` (`F-R`)
    real_idx = np.where(mods == "real_real")[0]
    i_real = int(real_idx[np.argsort(s_v4[real_idx])[len(real_idx) // 3]])

    def _pick_top(gen_name: str) -> int:
        cand = np.where(srcs == gen_name)[0]
        return int(cand[np.argsort(-s_v4[cand])[2]])

    cases = [
        (i_real, "Authentic Real UGC (R-R)", "#10b981"),
        (_pick_top("Seedance2.0"), "Seedance 2.0 Joint T2AV (F-F)", "#ef4444"),
        (_pick_top("MMAudio"), "MMAudio V2A Foley (R-F)", "#f59e0b"),
        (_pick_top("KlingAvatar"), "KlingAvatar Portrait A2V (F-R)", "#2563eb"),
    ]

    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)

    rv_m, rv_s = sv[real_idx].mean(), sv[real_idx].std() + 1e-4
    ra_m, ra_s = sa[real_idx].mean(), sa[real_idx].std() + 1e-4
    rc_m, rc_s = sc[real_idx].mean(), sc[real_idx].std() + 1e-4

    fig = plt.figure(figsize=(15.0, 10.6))
    outer = gridspec.GridSpec(4, 3, width_ratios=[1.35, 0.72, 1.05], hspace=0.36, wspace=0.22)
    t_grid = np.linspace(0.0625, 3.9375, 32)

    for row_i, (c_idx, title_lbl, col_theme) in enumerate(cases):
        vp = str(paths[c_idx])
        dur = probe_duration(vp)
        st = max(0.0, min((dur - 4.0) * 0.5, dur - 4.0)) if dur > 4.0 else 0.0
        fr4, mel = decode_keyframes_and_mel(vp, start_sec=st, n_kf=4, sz=280)

        x = (torch.from_numpy(fr4).to(device).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean) / im_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dm = depth_model(pixel_values=x).predicted_depth.float().cpu().numpy()

        # Left subgrid: 2x4 (top: 4 RGB keyframes, bottom: 4 Depth Anything V2 heatmaps)
        sub_l = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[row_i, 0], hspace=0.06, wspace=0.04)
        d_lo, d_hi = np.percentile(dm, 3), np.percentile(dm, 97) + 1e-4
        for k in range(4):
            ax_rgb = fig.add_subplot(sub_l[0, k])
            ax_rgb.imshow(fr4[k])
            ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
            if k == 0:
                ax_rgb.set_ylabel("RGB", fontsize=8, fontweight="bold")
            ax_rgb.set_title(f"{0.5 + k*1.0:.1f}s", fontsize=8, pad=2)

            ax_dep = fig.add_subplot(sub_l[1, k])
            ax_dep.imshow(dm[k], cmap="magma", vmin=d_lo, vmax=d_hi)
            ax_dep.set_xticks([]); ax_dep.set_yticks([])
            if k == 0:
                ax_dep.set_ylabel("3D Depth", fontsize=8, fontweight="bold")

        # Middle: Log-Mel Spectrogram
        ax_mel = fig.add_subplot(outer[row_i, 1])
        ax_mel.imshow(mel, aspect="auto", origin="lower", cmap="viridis", extent=[0, 4.0, 0, 8.0])
        ax_mel.set_ylabel("Freq (kHz)", fontsize=8.5)
        if row_i == 3:
            ax_mel.set_xlabel("Time (s)", fontsize=8.5)
        ax_mel.set_title(f"{title_lbl}\nZero-Fake Score $S_{{v4}} = {s_v4[c_idx]:.2f}$", fontsize=9.5, color=col_theme)

        # Right: 32-Step World Surprise Trajectories
        ax_cur = fig.add_subplot(outer[row_i, 2])
        zv_t = np.clip((sv[c_idx] - rv_m) / rv_s, -2.0, 7.5)
        za_t = np.clip((sa[c_idx] - ra_m) / ra_s, -2.0, 7.5)
        zc_t = np.clip((sc[c_idx] - rc_m) / rc_s, -2.0, 7.5)
        ax_cur.plot(t_grid, zv_t, color="#2563eb", linewidth=1.6, label="Visual/Kinematics $s_t^{\\mathrm{vis}}$")
        ax_cur.plot(t_grid, za_t, color="#f59e0b", linewidth=1.6, label="Physical Audio $s_t^{\\mathrm{aud}}$")
        ax_cur.plot(t_grid, zc_t, color="#dc2626", linewidth=1.8, linestyle="--", label="Cross-Modal $s_t^{\\mathrm{cross}}$")
        ax_cur.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9)
        ax_cur.set_xlim(0, 4.0)
        ax_cur.set_ylim(-2.2, 6.8)
        ax_cur.set_ylabel("Step Surprise (z)", fontsize=8.5)
        if row_i == 0:
            ax_cur.legend(loc="upper right", fontsize=7.4, ncol=1, frameon=True)
        if row_i == 3:
            ax_cur.set_xlabel("Time within 4.0s Clip (s)", fontsize=8.5)

    out_p = os.path.join(fig_dir, "fig3_multimodal_forensic_case_studies.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Figure 3] -> {out_p}", flush=True)


def make_fig4_lavdf_localization(rep: Dict, loc_json_p: str, fig_dir: str) -> None:
    examples = json.load(open(loc_json_p, "r", encoding="utf-8"))
    if not examples:
        print("[Warn] No LAV-DF localization examples found!", flush=True)
        return

    # Pick up to 3 diverse examples across quadrants
    chosen = []
    seen_q = set()
    for ex in sorted(examples, key=lambda x: -x["clip_frame_auroc"]):
        if ex["modality_type"] not in seen_q and len(chosen) < 3:
            chosen.append(ex)
            seen_q.add(ex["modality_type"])
    for ex in sorted(examples, key=lambda x: -x["clip_frame_auroc"]):
        if ex not in chosen and len(chosen) < 3:
            chosen.append(ex)

    loc_stats = rep["cross_benchmark_lavdf"]["frame_level_localization"]
    fig = plt.figure(figsize=(14.0, 8.8))
    outer = gridspec.GridSpec(len(chosen), 2, width_ratios=[1.15, 1.15], hspace=0.42, wspace=0.22)

    for r_i, ex in enumerate(chosen):
        w0 = float(ex["win_start"])
        fr8, _ = decode_keyframes_and_mel(ex["path"], start_sec=w0, n_kf=8, sz=224)
        sub_f = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[r_i, 0], hspace=0.24, wspace=0.06)

        for k in range(8):
            t_k = w0 + (k + 0.5) * 0.5
            is_fk = any((seg[0] - 0.15) <= t_k <= (seg[1] + 0.15) for seg in ex["fake_periods"])
            ax_f = fig.add_subplot(sub_f[k // 4, k % 4])
            ax_f.imshow(fr8[k])
            ax_f.set_xticks([]); ax_f.set_yticks([])
            for sp in ax_f.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(2.4 if is_fk else 0.7)
                sp.set_edgecolor("#dc2626" if is_fk else "#94a3b8")
            ax_f.set_title(f"{t_k:.1f}s" + (" [FAKE]" if is_fk else ""), fontsize=7.5, color="#dc2626" if is_fk else "#334155", pad=2)

        ax_t = fig.add_subplot(outer[r_i, 1])
        t_axis = w0 + np.linspace(0.0625, 3.9375, 32)
        for idx_s, seg in enumerate(ex["fake_periods"]):
            s_lo, s_hi = max(w0, float(seg[0])), min(w0 + 4.0, float(seg[1]))
            if s_hi > s_lo:
                ax_t.axvspan(s_lo, s_hi, color="#fecaca", alpha=0.65, label="GT Tampered Segment" if idx_s == 0 else None)

        ax_t.plot(t_axis, ex["curve_total"], color="#dc2626", linewidth=2.3, label="Causal AV-JEPA v4 $s_t^{\\mathrm{total}}$")
        ax_t.plot(t_axis, ex["curve_vis"], color="#2563eb", linewidth=1.1, alpha=0.65, linestyle="--", label="Visual $s_t^{\\mathrm{vis}}$")
        ax_t.plot(t_axis, ex["curve_aud"], color="#d97706", linewidth=1.1, alpha=0.65, linestyle=":", label="Audio $s_t^{\\mathrm{aud}}$")
        ax_t.axhline(0.0, color="#64748b", linewidth=0.8, linestyle=":")
        ax_t.set_xlim(w0, w0 + 4.0)
        ax_t.set_ylabel("Temporal Surprise (z)")
        if r_i == len(chosen) - 1:
            ax_t.set_xlabel("Timestamp in Video (s)")
        ax_t.set_title(
            f"LAV-DF #{ex['vid_id']} ({ex['modality_type']}) — Zero-Shot Frame AUROC: {ex['clip_frame_auroc']:.1f}%",
            fontsize=10,
        )
        if r_i == 0:
            ax_t.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle(
        f"Zero-Shot Frame-Level Temporal Forgery Localization on Official LAV-DF  |  "
        f"Causal AV-JEPA v4: {loc_stats['lavdf_v4_multimodal_frame_auroc']:.2f}%  vs.  "
        f"Visual-Only Baseline: {loc_stats['lavdf_visual_only_frame_auroc']:.2f}% (+{loc_stats['lavdf_v4_multimodal_frame_auroc'] - loc_stats['lavdf_visual_only_frame_auroc']:.2f} pp)",
        fontsize=11.2, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    out_p = os.path.join(fig_dir, "fig4_lavdf_temporal_localization.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Figure 4] -> {out_p}", flush=True)


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    out_dir = os.path.join(root, "checkpoints", "v4_phase4_complete")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    device = torch.device("cuda:0")

    rep = json.load(open(os.path.join(out_dir, "phase4_complete_report.json"), "r", encoding="utf-8"))
    make_fig1_baselines_and_cross_bench(rep, fig_dir)
    make_fig2_modality_attribution(rep, os.path.join(out_dir, "attribution_coords_mvad.npz"), fig_dir)
    make_fig3_case_studies(
        os.path.join(out_dir, "mvad_step_curves.npz"),
        os.path.join(root, "models", "depth-anything-v2-small"),
        fig_dir,
        device,
    )
    make_fig4_lavdf_localization(rep, os.path.join(out_dir, "lavdf_loc_examples.json"), fig_dir)
    print("[All 4 Publication Figures Rendered Successfully!]", flush=True)


if __name__ == "__main__":
    main()
