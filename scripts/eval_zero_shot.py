# -*- coding: utf-8 -*-
"""Zero-Shot Evaluation & Full Ablation Suite for Causal AV-JEPA.

Computes exact AUROC, Average Precision (AP), FPR@95%TPR, and 1,000-iteration
Stratified Bootstrap 95% Confidence Intervals using pure NumPy (zero sklearn dep),
standardized strictly via held-out REAL validation median/IQR from training!

Reports:
  1. Step-by-step Component Ablation Table (Overall + 3 MVAD Quadrants: F-F, R-F, F-R)
  2. Per-Generator Zero-Shot Breakdown (Veo 3, Sora 2, Seedance 2.0, Kling 3.0, Wan 2.6,
     FoleyCrafter, HunyuanVideo-Foley, AudioX, MMAudio, Wan 2.1, Kling Avatar, etc.)
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.models import CausalAVJEPA


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Exact AUROC, Average Precision (AP), and FPR@95%TPR in pure NumPy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return {"auroc": float("nan"), "ap": float("nan"), "fpr95": float("nan")}

    # Sort descending by score
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Distinct threshold indices to handle ties accurately
    distinct_idx = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    tps_0 = np.r_[0, tps]
    fps_0 = np.r_[0, fps]
    tpr = tps_0 / float(n_pos)
    fpr = fps_0 / float(n_neg)

    # Trapezoidal integration for exact AUROC
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Exact Average Precision (area under precision-recall step curve)
    prec = tps / np.maximum(tps + fps, 1e-12)
    rec = tps / float(n_pos)
    rec_diff = np.r_[rec[0], np.diff(rec)]
    ap = float(np.sum(prec * rec_diff))

    # FPR at 95% TPR
    idx95 = np.searchsorted(tpr, 0.95, side="left")
    idx95 = min(idx95, len(fpr) - 1)
    fpr95 = float(fpr[idx95])

    return {"auroc": auroc * 100.0, "ap": ap * 100.0, "fpr95": fpr95 * 100.0}


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Stratified bootstrap 95% CI for AUROC (%)."""
    point = compute_binary_metrics(y_true, y_score)["auroc"]
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return point, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        p_s = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_s = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_s, n_s])
        vals[b] = compute_binary_metrics(y_true[idx], y_score[idx])["auroc"]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


@torch.no_grad()
def run_inference(
    model: CausalAVJEPA,
    h5_paths: List[str],
    batch_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    keys = [
        "s_raw_l2", "s_v2a", "s_a2v", "s_v2v", "s_curv",
        "s_imp", "s_drr", "s_acausal", "s_desync",
    ]
    buf: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    labels_all, mods_all, srcs_all, paths_all = [], [], [], []

    for p in h5_paths:
        with h5py.File(p, "r") as f:
            N = f["z_v"].shape[0]
            labels_all.append(f["label"][:])
            mods_all.extend([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs_all.extend([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["source"][:]])
            paths_all.extend([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["path"][:]])

            for i in range(0, N, batch_size):
                zv = torch.from_numpy(f["z_v"][i : i + batch_size].astype(np.float32)).to(device)
                za = torch.from_numpy(f["z_a"][i : i + batch_size].astype(np.float32)).to(device)
                pa = torch.from_numpy(f["phys_aud"][i : i + batch_size].astype(np.float32)).to(device)
                out = model(zv, za, pa)
                for k in keys:
                    buf[k].append(out[k].float().cpu().numpy())

    res = {k: np.concatenate(buf[k], axis=0) for k in keys}
    res["label"] = np.concatenate(labels_all, axis=0)
    res["modality_type"] = np.array(mods_all)
    res["source"] = np.array(srcs_all)
    res["path"] = np.array(paths_all)
    return res


def z_norm(arr: np.ndarray, cal: Dict[str, Dict[str, float]], key: str) -> np.ndarray:
    c = cal[key]
    # Clip extreme negative tails at -2.5 so extraordinarily quiet/still clips don't mask violations in another branch
    return np.clip((arr - c["median"]) / (c["scale"] + 1e-6), -2.5, 25.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Shot Evaluation of Causal AV-JEPA.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--test_h5", type=str, nargs="+", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    m_args = ckpt["args"]
    cal = ckpt["calibration"]

    model = CausalAVJEPA(
        vis_dim=1024,
        aud_dim=768,
        phys_aud_dim=8,
        latent_dim=m_args.get("latent_dim", 256),
        num_layers=m_args.get("num_layers", 4),
        sigreg_weight=m_args.get("sigreg_weight", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    raw = run_inference(model, args.test_h5, args.batch_size, device)
    y = raw["label"]
    mods = raw["modality_type"]
    srcs = raw["source"]

    # Standardized zero-fake calibrated components
    z_v2a = z_norm(raw["s_v2a"], cal, "s_v2a")
    z_a2v = z_norm(raw["s_a2v"], cal, "s_a2v")
    z_v2v = z_norm(raw["s_v2v"], cal, "s_v2v")
    z_curv = z_norm(raw["s_curv"], cal, "s_curv")
    z_imp = z_norm(raw["s_imp"], cal, "s_imp")
    z_drr = z_norm(raw["s_drr"], cal, "s_drr")
    z_acausal = z_norm(raw["s_acausal"], cal, "s_acausal")
    z_desync = z_norm(raw["s_desync"], cal, "s_desync")

    # Define systematic ablation variants (all strictly zero-fake calibrated!)
    variants = {
        "1. Raw Uncalibrated AV L2": raw["s_raw_l2"],
        "2. Heteroscedastic AV Surprise (V<->A)": 0.5 * z_v2a + 0.5 * z_a2v,
        "3. Intra-Visual World + Curvature (V->V)": 0.6 * z_v2v + 0.4 * z_curv,
        "4. Multi-Stream World Surprise (AV + V2V)": 0.35 * z_v2a + 0.35 * z_a2v + 0.20 * z_v2v + 0.10 * z_curv,
        "5. 3 Physical Causality Probes Only": 0.35 * z_imp + 0.25 * z_drr + 0.20 * z_acausal + 0.20 * z_desync,
        "6. Full Causal AV-JEPA (Ours)": (
            0.28 * z_v2a
            + 0.24 * z_a2v
            + 0.16 * z_v2v
            + 0.08 * z_curv
            + 0.10 * z_imp
            + 0.06 * z_drr
            + 0.04 * z_acausal
            + 0.04 * z_desync
        ),
    }

    real_mask = (y == 0)
    quadrants = [
        ("Overall (All Quadrants)", np.ones_like(y, dtype=bool)),
        ("Fake-Video / Fake-Audio (F-F)", real_mask | (mods == "fake_fake")),
        ("Real-Video / Fake-Audio (R-F)", real_mask | (mods == "real_fake")),
        ("Fake-Video / Real-Audio (F-R)", real_mask | (mods == "fake_real")),
    ]

    report = {"n_real": int(real_mask.sum()), "n_fake": int((y == 1).sum()), "ablations": {}, "per_generator": {}}
    table_rows = []

    for v_name, scores in variants.items():
        report["ablations"][v_name] = {}
        row = [v_name]
        for q_title, q_mask in quadrants:
            if np.sum(y[q_mask] == 1) == 0:
                row.append("N/A")
                continue
            auroc, lo, hi = bootstrap_auroc_ci(y[q_mask], scores[q_mask], n_boot=1000)
            m_full = compute_binary_metrics(y[q_mask], scores[q_mask])
            report["ablations"][v_name][q_title] = {
                "auroc": round(auroc, 2),
                "ci95": [round(lo, 2), round(hi, 2)],
                "ap": round(m_full["ap"], 2),
                "fpr95": round(m_full["fpr95"], 2),
                "n_fake": int(np.sum(y[q_mask] == 1)),
            }
            row.append(f"{auroc:.2f} [{lo:.1f}, {hi:.1f}]")
        table_rows.append(row)

    print("\n================ ZERO-FAKE ABLATION RESULTS (AUROC % [95% CI]) ================")
    print(tabulate(table_rows, headers=["Method / Ablation", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"))

    # Per-generator breakdown for Full Causal AV-JEPA vs Raw L2 Baseline
    full_scores = variants["6. Full Causal AV-JEPA (Ours)"]
    raw_scores = variants["1. Raw Uncalibrated AV L2"]
    gen_rows = []
    unique_fake_srcs = sorted(set(srcs[y == 1]))
    for g in unique_fake_srcs:
        g_mask = real_mask | (srcs == g)
        n_g = int(np.sum(srcs == g))
        mod_g = str(mods[srcs == g][0])
        base_auc = compute_binary_metrics(y[g_mask], raw_scores[g_mask])["auroc"]
        ours_auc, lo, hi = bootstrap_auroc_ci(y[g_mask], full_scores[g_mask], n_boot=1000)
        ours_ap = compute_binary_metrics(y[g_mask], full_scores[g_mask])["ap"]
        delta = ours_auc - base_auc
        report["per_generator"][g] = {
            "modality_type": mod_g,
            "n_fake": n_g,
            "raw_l2_auroc": round(base_auc, 2),
            "causal_av_jepa_auroc": round(ours_auc, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "ap": round(ours_ap, 2),
            "delta_vs_raw_l2": round(delta, 2),
        }
        gen_rows.append([g, mod_g, n_g, f"{base_auc:.2f}%", f"{ours_auc:.2f}% [{lo:.1f}, {hi:.1f}]", f"{delta:+.2f} pp"])

    print("\n================ PER-GENERATOR ZERO-SHOT BREAKDOWN ================")
    print(tabulate(gen_rows, headers=["Generator", "Quadrant", "N_Fake", "Raw L2", "Causal AV-JEPA [95% CI]", "Gain"], tablefmt="github"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[Eval] Saved complete report to {args.out_json}")


if __name__ == "__main__":
    main()
