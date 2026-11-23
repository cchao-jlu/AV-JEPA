# -*- coding: utf-8 -*-
"""Round-3 Step-1 Fast Verification Suite (`run_r3_step1_fast_verify.py`).

Executes in ~60s on `wm` using cached tensors to verify all core Round-3 hypotheses:
  1. [R3-M4] Pure D_fit^real Inter-Regime Shift (|Delta_mu|) Audit & Exact Quantile Gates
             (0 synthetic labels, 0 test-set exposure).
  2. [R3-M1] Strictly Controlled Same-Input `(Z^v, Z^ast)` Ablation:
             - 1-Step Linear State-Space Predictor (1-sided & 2-sided) + Stepwise NLL/MSE stats
             - Multi-Step Autoregressive Rollout & Direct Horizon Predictors (h = 1, 2, 4, 8)
             - Static-Only Subspace (`Mean_t Z^v, Mean_t Z^ast` ONLY)
             - Pure Dynamic-Only Trajectory Subspace (`Std_t dZ, Std_t d2Z, Multi-Horizon` ONLY, 0 `Mean_t`)
             - Static + Dynamic `(Z^v, Z^ast)` Subspace
  3. [R3-M5] Fair One-Sided vs. Two-Sided (`|z|`) Real-Only Rank-Gauss Scoring Across ALL Baselines
             (`AVAD-25fps`, `SpeechForensics`, `AVH-Align`, `CLIP+CLAP`, `Static k-NN`, `DINOv2`, `CLIP-D3`),
             including both `MVAD` / `FakeAVCeleb` AUROC and Authentic Portrait `FPR@tau95`.
  4. [R3-M2 & R3-M3] Route A: Mondrian (Regime-Stratified) Conformal Calibration (`Pure Unit Weights, 0 Fake Tuning`):
             - Observable partition R(x) in {open, port, crop} from D_fit^real quantiles
             - Exact Real-vs.-Real Regime Invariance check: AUROC(Open Real, Portrait Real) ~ 50%
             - Deployed performance across `MVAD (1,616)`, `CRF=23 (996)`, all 5 Real Sets `FPR@tau95`,
               `MVAD / LAV-DF / FakeAVCeleb` `TPR@tau95`, Per-Generator `KlingAvatar / Wan2.1`,
               and `FakeAVCeleb (320)` blind evaluation.
  5. [R3-M6] Check unconfounded Open-Scene Real pool (`VGGSound/GreatestHits` held-out or open real split)
             for `MVAD-Unseen-2026` (`400` open F-F fakes) and full deployed score on 2D/3D camera warps.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import ArticulatorySyncWorldNet25, build_cmvn_articulatory_tensors
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import extract_full_v4_features_for_windows
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    extract_mc3d_and_multihorizon_v5,
    fit_ridge_np,
    predict_ridge_np,
)
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, eval_operating_points, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache, compute_nmt_branches
from scripts.run_step2_p1_p2_rebuttal_suite import paired_bootstrap_pvalue
from scripts.run_surgical_dirB_v4 import build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def mondrian_normal_score(cal_s: np.ndarray, q_s: np.ndarray) -> np.ndarray:
    """Map stratum scores to exact finite-sample N(0,1) normal scores with smooth upper tail."""
    return rank_gauss_1s(np.asarray(cal_s, dtype=np.float64), np.asarray(q_s, dtype=np.float64))


def get_far(dd: Dict[str, np.ndarray]) -> np.ndarray:
    if "far" in dd:
        return dd["far"]
    # Exact analytical inverse of wf = sigmoid(16 * (0.24 - far)) when face is present (wf < 0.999)
    wf = np.clip(dd["wf"], 1e-6, 1.0 - 1e-6)
    far_inv = 0.24 - np.log(wf / (1.0 - wf)) / 16.0
    return np.where(dd["wf"] >= 0.999, 0.0, np.maximum(0.0, far_inv))


def assign_regime(far: np.ndarray, gt: np.ndarray, tau_crop: float, tau_port: float) -> np.ndarray:
    """Observable label-free capture regime R(x) in {0: open, 1: port, 2: crop}."""
    r = np.zeros(len(far), dtype=np.int64)
    is_crop = far > tau_crop
    is_port = (~is_crop) & (gt >= tau_port)
    r[is_port] = 1
    r[is_crop] = 2
    return r


def compute_regime_experts(
    d: Dict[str, np.ndarray],
    cal_open: Dict[str, np.ndarray],
    cal_port: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute clean unit-weighted within-regime raw branch normal scores without w_fov distortion."""
    z1, z2 = rank_gauss_1s, rank_gauss_2s

    # --- Open-stratum standardized branches (7 branches: vis, aud, crs, 3d, mh, knn, phon50) ---
    vis_o = (
        0.50 * z1(cal_open["rvo"], d["rvo"])
        + 0.25 * z2(cal_open["mvo"], d["mvo"])
        + 0.25 * (0.60 * z1(cal_open["curv_g"], d["curv_g"]) + 0.40 * z1(cal_open["curv_p"], d["curv_p"]))
    )
    aud_o = 0.55 * z1(cal_open["rao"], d["rao"]) + 0.25 * z1(cal_open["rpao"], d["rpao"]) + 0.20 * z2(cal_open["mao"], d["mao"])
    crs_o = 0.80 * z1(cal_open["rjo"], d["rjo"]) + 0.20 * z1(cal_open["av_s"], d["av_s"])
    d3_o = (
        0.40 * z1(cal_open["rdo"], d["rdo"])
        + 0.25 * z1(cal_open["rj3o"], d["rj3o"])
        + 0.20 * z1(cal_open["mcr_f"][:, 0], d["mcr_f"][:, 0])
        + 0.15 * z1(cal_open["mcr_f"][:, 1], d["mcr_f"][:, 1])
    )
    mh_o = 0.65 * z1(cal_open["rmho"], d["rmho"]) + 0.35 * z2(cal_open["mmho"], d["mmho"])
    knn_o = z1(cal_open["knn_f"], d["knn_f"])
    ph_o = 0.65 * z1(cal_open["rwo"], d["rwo"]) + 0.35 * z2(cal_open["mwo"], d["mwo"])

    open_mat = np.column_stack([vis_o, aud_o, crs_o, d3_o, mh_o, knn_o, ph_o])
    s_open_soft = np.sqrt(np.mean(softplus_np(open_mat, 1.5) ** 2, axis=1))
    s_open_stouf = np.mean(open_mat, axis=1)

    # --- Portrait-stratum standardized branches (calibrated on cal_port!) ---
    vis_p = (
        0.50 * z1(cal_port["rvo"], d["rvo"])
        + 0.25 * z2(cal_port["mvo"], d["mvo"])
        + 0.25 * (0.60 * z1(cal_port["curv_g"], d["curv_g"]) + 0.40 * z1(cal_port["curv_p"], d["curv_p"]))
    )
    aud_p = 0.55 * z1(cal_port["rao"], d["rao"]) + 0.25 * z1(cal_port["rpao"], d["rpao"]) + 0.20 * z2(cal_port["mao"], d["mao"])
    crs_p = 0.80 * z1(cal_port["rjo"], d["rjo"]) + 0.20 * z1(cal_port["av_s"], d["av_s"])
    d3_p = (
        0.40 * z1(cal_port["rdo"], d["rdo"])
        + 0.25 * z1(cal_port["rj3o"], d["rj3o"])
        + 0.20 * z1(cal_port["mcr_f"][:, 0], d["mcr_f"][:, 0])
        + 0.15 * z1(cal_port["mcr_f"][:, 1], d["mcr_f"][:, 1])
    )
    mh_p = 0.65 * z1(cal_port["rmho"], d["rmho"]) + 0.35 * z2(cal_port["mmho"], d["mmho"])
    knn_p = z1(cal_port["knn_f"], d["knn_f"])
    ph_p = 0.65 * z1(cal_port["rwo"], d["rwo"]) + 0.35 * z2(cal_port["mwo"], d["mwo"])

    b25c, b25 = cal_port["bs25"], d["bs25"]
    zk25c = (
        0.52 * z1(cal_port["rk25"], cal_port["rk25"])
        + 0.18 * z2(cal_port["mk25"], cal_port["mk25"])
        + 0.12 * z1(b25c[:, 6] + b25c[:, 7], b25c[:, 6] + b25c[:, 7])
        + 0.10 * z1(-b25c[:, 4], -b25c[:, 4])
        + 0.08 * z2(b25c[:, 5], b25c[:, 5])
    )
    zk25 = (
        0.52 * z1(cal_port["rk25"], d["rk25"])
        + 0.18 * z2(cal_port["mk25"], d["mk25"])
        + 0.12 * z1(b25c[:, 6] + b25c[:, 7], b25[:, 6] + b25[:, 7])
        + 0.10 * z1(-b25c[:, 4], -b25[:, 4])
        + 0.08 * z2(b25c[:, 5], b25[:, 5])
    )
    art25_p = z1(zk25c, zk25)

    # Acoustic composite in portrait/crop (100% crop-invariant!)
    aud_comp_p = 0.60 * aud_p + 0.40 * ph_p
    # Full macro composite in portrait (for F-F / R-F portraits)
    macro_p_raw = np.mean(np.column_stack([vis_p, aud_p, crs_p, d3_p, mh_p, knn_p, ph_p]), axis=1)

    return {
        "s_open_soft": s_open_soft,
        "s_open_stouf": s_open_stouf,
        "art25_p": art25_p,
        "aud_p": aud_p,
        "ph_p": ph_p,
        "aud_comp_p": aud_comp_p,
        "macro_p_raw": macro_p_raw,
        "vis_p": vis_p,
    }


def slice_dict(d: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    n_full = max(len(v) for v in d.values() if isinstance(v, np.ndarray))
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and len(v) == n_full:
            out[k] = v[mask]
    return out


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    res_dir = os.path.join(root, "results")
    device = torch.device("cuda:0")

    print("==========================================================================", flush=True)
    print("[R3-Step1] Loading Cached Tensors & Splits...", flush=True)
    print("==========================================================================", flush=True)
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    R, meta = payload["R"], payload["meta"]
    rhm, rtvc, rmx, rtc = R["hm"], R["tv_c"], R["mix"], R["talk"]

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())
    tv_test_local = splits["tv_test_locked_offset"] - (n_r1 + n_hm)

    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_tv_safe = {k: v.copy() for k, v in art_tv_all.items()}
    for k in art_tv_safe:
        art_tv_safe[k][tv_test_local] = 0
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_safe[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    b_tv_zp = dirb_tv["za_proj64"].copy()
    b_tv_zp[tv_test_local] = 0
    t25_p2 = build_cmvn_articulatory_tensors(art_p2, {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)})
    g_talk_p2, w_fov_p2 = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    vg_fit_g = splits["vg_fit"]
    hm_fit_l, hm_cal_l = hm_fit_g - n_r1, hm_cal_g - n_r1
    tv_fit_l, tv_cal_l = tv_fit_g - n_r1, tv_cal_g - n_r1
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, tv_fit_g]))
    cand_f = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = cand_f[g_talk_p2[cand_f] >= 0.35]
    cand_c = np.sort(np.concatenate([tv_cal_l, hm_cal_l]))
    talk_cal_l = cand_c[g_talk_p2[cand_c] >= 0.45]

    report: Dict[str, object] = {}

    # =========================================================================
    # EXP 1 [R3-M4]: Pure D_fit^real Inter-Regime Shift (|Delta_mu|) Audit!
    # =========================================================================
    print("\n==========================================================================", flush=True)
    print("[Exp 1 / R3-M4] Pure D_fit^real Inter-Regime Shift Audit (0 Fake, 0 Test!)", flush=True)
    print("==========================================================================", flush=True)
    # Fit subspaces on hm_fit_g (`HarmonySet_fit`), then evaluate on `hm_cal_g` / `hm_fit_g` vs `tv_fit_g` (`TalkVid_fit`)!
    # Even simpler: check on `hm_fit` vs `tv_fit` (using leave-half-out or raw non-PCA physical scalars + open-fit PCA)!
    hm_f1, hm_f2 = hm_fit_g[:475], hm_fit_g[475:]
    pv_1 = fit_single_pca_model(s_all["v_vec"][hm_f1], 128)
    pa_1 = fit_single_pca_model(s_all["a_vec"][hm_f1], 128)
    pd_1 = fit_single_pca_model(sb_all["d_lat_vec"][hm_f1], 128)
    pmh_1 = fit_single_pca_model(sv5_all["mh_gv"][hm_f1], 128)
    pw_1 = fit_single_pca_model(sb_all["w2v_vec"][hm_f1], 128)
    mc_r1 = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)

    def _fit_scalars(idx_g):
        rvo, mvo = eval_single_pca_raw(pv_1, s_all["v_vec"][idx_g])
        rao, mao = eval_single_pca_raw(pa_1, s_all["a_vec"][idx_g])
        rdo, _ = eval_single_pca_raw(pd_1, sb_all["d_lat_vec"][idx_g])
        rmho, mmho = eval_single_pca_raw(pmh_1, sv5_all["mh_gv"][idx_g])
        rwo, mwo = eval_single_pca_raw(pw_1, sb_all["w2v_vec"][idx_g])
        mcr = predict_ridge_np(sv5_all["mc_X"][idx_g], mc_r1) - sv5_all["mc_Y"][idx_g]
        return {
            "periph_v (static periphery)": sb_all["bio_50hz"][idx_g, 14].numpy(),
            "act_dov (shallow DoF)": -sv5_all["mc_aux"][idx_g, 2],
            "fg_dov (fg DoF)": -sv5_all["mc_aux"][idx_g, 3],
            "rvo (vis PCA)": rvo,
            "rao (aud PCA)": rao,
            "rdo (depth PCA)": rdo,
            "rmho (multi-horizon PCA)": rmho,
            "rwo (wav2vec2 PCA)": rwo,
            "mcr_0 (MC-3D vel)": mcr[:, 0],
            "mcr_1 (MC-3D acc)": mcr[:, 1],
            "curv_g (vis curvature)": np.asarray(s_all["curv_g"])[idx_g],
            "av_s (onset sync)": s_all["av_sync"][idx_g, 1].numpy(),
        }

    sc_hm_fit = _fit_scalars(hm_f2)
    sc_tv_fit = _fit_scalars(tv_fit_g)
    shift_ranking = {}
    for k_name in sc_hm_fit:
        v_op, v_pt = sc_hm_fit[k_name], sc_tv_fit[k_name]
        scale = (np.percentile(v_op, 75) - np.percentile(v_op, 25)) / 1.349 + 1e-6
        d_med = float((np.median(v_pt) - np.median(v_op)) / scale)
        auc_real_vs_real = compute_binary_metrics(np.r_[np.zeros(len(v_op)), np.ones(len(v_pt))], np.r_[v_op, v_pt])["auroc"]
        shift_ranking[k_name] = {"signed_z_shift_tv_vs_hm_fit": round(d_med, 3), "real_port_vs_open_auroc": round(auc_real_vs_real, 2)}
    sorted_shifts = dict(sorted(shift_ranking.items(), key=lambda kv: abs(kv[1]["signed_z_shift_tv_vs_hm_fit"]), reverse=True))
    print("Pure D_fit^real Inter-Regime Shift Ranking (TalkVid_fit vs HarmonySet_fit):")
    for k_n, vd in sorted_shifts.items():
        print(f"  {k_n:28s}: z_shift = {vd['signed_z_shift_tv_vs_hm_fit']:+6.3f} | Real-Portrait vs Real-Open AUROC = {vd['real_port_vs_open_auroc']:5.2f}%", flush=True)

    # Exact D_fit^real quantiles of face_area_ratio & g_talk
    far_fit_all = art_p2["face_area_ratio"][np.concatenate([hm_fit_l, tv_fit_l])]
    far_hm_fit = art_p2["face_area_ratio"][hm_fit_l]
    far_tv_fit = art_p2["face_area_ratio"][tv_fit_l]
    gt_tv_fit = g_talk_p2[tv_fit_l]
    gt_hm_fit = g_talk_p2[hm_fit_l]
    q_far_99_fit = float(np.quantile(far_fit_all, 0.99))
    q_far_995_fit = float(np.quantile(far_fit_all, 0.995))
    q_far_tv_99 = float(np.quantile(far_tv_fit, 0.99))
    q_far_tv_998 = float(np.quantile(far_tv_fit, 0.998))
    q_far_tv_max = float(far_tv_fit.max())
    q_gt_tv_10 = float(np.quantile(gt_tv_fit[gt_tv_fit > 0.05], 0.10))
    q_gt_tv_20 = float(np.quantile(gt_tv_fit[gt_tv_fit > 0.05], 0.20))
    print(f"[D_fit^real Quantiles] far_tv q99={q_far_tv_99:.4f}, q99.8={q_far_tv_998:.4f}, max={q_far_tv_max:.4f} | gt_tv q10={q_gt_tv_10:.4f}, q20={q_gt_tv_20:.4f}", flush=True)
    report["exp1_dfit_real_only_shift_audit"] = {
        "sorted_shifts": sorted_shifts,
        "dfit_quantiles": {
            "far_q99_all_fit": round(q_far_99_fit, 4),
            "far_q995_all_fit": round(q_far_995_fit, 4),
            "far_q99_tv_fit": round(q_far_tv_99, 4),
            "far_q998_tv_fit": round(q_far_tv_998, 4),
            "far_max_tv_fit": round(q_far_tv_max, 4),
            "gt_tv_q10": round(q_gt_tv_10, 4),
            "gt_tv_q20": round(q_gt_tv_20, 4),
        },
    }

    # =========================================================================
    # EXP 2 [R3-M1]: Strictly Controlled Same-Input `(Z^v, Z^ast)` Ablation!
    # =========================================================================
    print("\n==========================================================================", flush=True)
    print("[Exp 2 / R3-M1] Strictly Controlled Same-Input (Z^v, Z^ast) Comparison", flush=True)
    print("==========================================================================", flush=True)
    with h5py.File(f"{feat_dir}/test_mvad.h5", "r") as f:
        zv_st, pa_st = f["z_v"][:], f["phys_aud"][:]
    ast_st = np.load(f"{feat_dir}/test_mvad_ast32.npy")
    sd_st = extract_rich_world_features(zv_st, ast_st, pa_st)
    std_y, std_mods = meta["std_y"], meta["std_mods"]
    mix_cal_g = np.concatenate([hm_cal_g, tv_cal_g])

    with torch.no_grad():
        vg_fit = F.normalize(s_all["vg32"][hm_fit_g].cuda(), dim=-1)      # [950, 32, 1024]
        za_fit = F.normalize(s_all["za32"][hm_fit_g, :, :768].cuda(), dim=-1)  # [950, 32, 768]
        vg_cal = F.normalize(s_all["vg32"][mix_cal_g].cuda(), dim=-1)
        za_cal = F.normalize(s_all["za32"][mix_cal_g, :, :768].cuda(), dim=-1)
        vg_tst = F.normalize(sd_st["vg32"].cuda(), dim=-1)
        za_tst = F.normalize(sd_st["za32"][:, :, :768].cuda(), dim=-1)

        # (a) 1-Step Linear State-Space Predictor: [z_t, dz_t] -> z_{t+1}
        jz_fit = torch.cat([vg_fit, za_fit], dim=-1)  # [950, 32, 1792]
        jz_cal = torch.cat([vg_cal, za_cal], dim=-1)
        jz_tst = torch.cat([vg_tst, za_tst], dim=-1)

        X1 = torch.cat([jz_fit[:, 1:-1], jz_fit[:, 1:-1] - jz_fit[:, :-2]], dim=-1).reshape(-1, 3584)
        Y1 = jz_fit[:, 2:].reshape(-1, 1792)
        W1 = torch.linalg.solve(X1.T @ X1 + 50.0 * torch.eye(3584, device=device), X1.T @ Y1)

        def _eval_1step(jz):
            Xq = torch.cat([jz[:, 1:-1], jz[:, 1:-1] - jz[:, :-2]], dim=-1)
            Yp = Xq @ W1
            ev = (Yp[:, :, :1024] - jz[:, 2:, :1024]).pow(2).sum(-1)  # [N, 30]
            ea = (Yp[:, :, 1024:] - jz[:, 2:, 1024:]).pow(2).sum(-1)  # [N, 30]
            return ev.cpu().numpy(), ea.cpu().numpy()

        ev_c1, ea_c1 = _eval_1step(jz_cal)
        ev_t1, ea_t1 = _eval_1step(jz_tst)

        # Stepwise residual/NLL distribution on MVAD test (Real vs F-F, R-F, F-R)
        etot_t1 = ev_t1 + ea_t1  # [1616, 30]
        stepwise_stats = {}
        for q_lbl, mask_q in [
            ("Real (R-R)", std_y == 0),
            ("Fake-Fake (F-F)", std_mods == "fake_fake"),
            ("Real-Fake (R-F)", std_mods == "real_fake"),
            ("Fake-Real (F-R)", std_mods == "fake_real"),
        ]:
            vals_step = etot_t1[mask_q].reshape(-1)
            vals_clip = etot_t1[mask_q].mean(axis=1)
            stepwise_stats[q_lbl] = {
                "step_mse_mean": round(float(vals_step.mean()), 4),
                "step_mse_std": round(float(vals_step.std()), 4),
                "clip_mean_mse_median": round(float(np.median(vals_clip)), 4),
                "clip_mean_mse_iqr": round(float(np.percentile(vals_clip, 75) - np.percentile(vals_clip, 25)), 4),
            }
        print("Stepwise 1-Step Prediction Error Stats:", json.dumps(stepwise_stats, indent=2), flush=True)

        s_1step_1s = 0.5 * rank_gauss_1s(ev_c1.mean(1), ev_t1.mean(1)) + 0.5 * rank_gauss_1s(ea_c1.mean(1), ea_t1.mean(1))
        s_1step_2s = 0.5 * (
            0.6 * rank_gauss_1s(ev_c1.mean(1), ev_t1.mean(1)) + 0.4 * rank_gauss_2s(ev_c1.mean(1), ev_t1.mean(1))
        ) + 0.5 * (
            0.6 * rank_gauss_1s(ea_c1.mean(1), ea_t1.mean(1)) + 0.4 * rank_gauss_2s(ea_c1.mean(1), ea_t1.mean(1))
        )

        # (b1) Autoregressive Multi-Step Rollout (h = 1, 2, 4, 8) using W1 iteratively!
        def _eval_ar_rollout(jz, horizons=(1, 2, 4, 8)):
            max_h = max(horizons)
            # Start from t = 1..31-max_h
            z_prev = jz[:, :-max_h - 1]
            z_curr = jz[:, 1:-max_h]
            errs = {}
            for step in range(1, max_h + 1):
                inp = torch.cat([z_curr, z_curr - z_prev], dim=-1)
                z_next = inp @ W1
                # Renormalize visual & audio halves as on unit sphere
                zv_n = F.normalize(z_next[:, :, :1024], dim=-1)
                za_n = F.normalize(z_next[:, :, 1024:], dim=-1)
                z_next = torch.cat([zv_n, za_n], dim=-1)
                if step in horizons:
                    gt_h = jz[:, 1 + step : 32 - max_h + step]
                    ev_h = (zv_n - gt_h[:, :, :1024]).pow(2).sum(-1).mean(1).cpu().numpy()
                    ea_h = (za_n - gt_h[:, :, 1024:]).pow(2).sum(-1).mean(1).cpu().numpy()
                    errs[step] = (ev_h, ea_h)
                z_prev, z_curr = z_curr, z_next
            return errs

        ar_c = _eval_ar_rollout(jz_cal)
        ar_t = _eval_ar_rollout(jz_tst)
        s_ar_multi_1s = np.mean([
            0.5 * rank_gauss_1s(ar_c[h][0], ar_t[h][0]) + 0.5 * rank_gauss_1s(ar_c[h][1], ar_t[h][1])
            for h in (1, 2, 4, 8)
        ], axis=0)
        s_ar_multi_2s = np.mean([
            0.5 * (0.6 * rank_gauss_1s(ar_c[h][0], ar_t[h][0]) + 0.4 * rank_gauss_2s(ar_c[h][0], ar_t[h][0]))
            + 0.5 * (0.6 * rank_gauss_1s(ar_c[h][1], ar_t[h][1]) + 0.4 * rank_gauss_2s(ar_c[h][1], ar_t[h][1]))
            for h in (1, 2, 4, 8)
        ], axis=0)

        # (b2) Direct Multi-Horizon Linear Predictors z_t -> z_{t+h} (h = 1, 2, 4, 8)
        dir_scores = []
        for h in (1, 2, 4, 8):
            Xh = torch.cat([jz_fit[:, 1:-h], jz_fit[:, 1:-h] - jz_fit[:, :-h - 1]], dim=-1).reshape(-1, 3584)
            Yh = jz_fit[:, 1 + h :].reshape(-1, 1792)
            Wh = torch.linalg.solve(Xh.T @ Xh + 50.0 * torch.eye(3584, device=device), Xh.T @ Yh)
            def _eh(jz):
                Xq = torch.cat([jz[:, 1:-h], jz[:, 1:-h] - jz[:, :-h - 1]], dim=-1)
                Yp = Xq @ Wh
                return (
                    (Yp[:, :, :1024] - jz[:, 1 + h :, :1024]).pow(2).sum(-1).mean(1).cpu().numpy(),
                    (Yp[:, :, 1024:] - jz[:, 1 + h :, 1024:]).pow(2).sum(-1).mean(1).cpu().numpy(),
                )
            evc, eac = _eh(jz_cal)
            evt, eat = _eh(jz_tst)
            dir_scores.append(
                0.5 * (0.6 * rank_gauss_1s(evc, evt) + 0.4 * rank_gauss_2s(evc, evt))
                + 0.5 * (0.6 * rank_gauss_1s(eac, eat) + 0.4 * rank_gauss_2s(eac, eat))
            )
        s_dir_multi = np.mean(dir_scores, axis=0)

        # (c1) STATIC-ONLY Subspace on `(Z^v, Z^ast)`: ONLY `Mean_t Z^v` (1024) and `Mean_t Z^ast` (768)!
        def _stat_dyn_vecs(vg, za):
            v_mean = vg.mean(dim=1).cpu()
            a_mean = za.mean(dim=1).cpu()
            dv1 = vg[:, 1:] - vg[:, :-1]
            dv2 = dv1[:, 1:] - dv1[:, :-1]
            dv_h2 = vg[:, 2:] - vg[:, :-2]
            dv_h4 = vg[:, 4:] - vg[:, :-4]
            da1 = za[:, 1:] - za[:, :-1]
            da2 = da1[:, 1:] - da1[:, :-1]
            da_h2 = za[:, 2:] - za[:, :-2]
            da_h4 = za[:, 4:] - za[:, :-4]
            # Pure Dynamic-Only: ZERO Mean_t, ZERO static level `Std_t Z` (strictly temporal increments dZ, d2Z, d_h2, d_h4!)
            v_inc = torch.cat([dv1.std(1), dv2.std(1), dv_h2.std(1), dv_h4.std(1)], dim=-1).cpu()
            a_inc = torch.cat([da1.std(1), da2.std(1), da_h2.std(1), da_h4.std(1)], dim=-1).cpu()
            return v_mean, a_mean, v_inc, a_inc

        vm_f, am_f, vd_f, ad_f = _stat_dyn_vecs(vg_fit, za_fit)
        vm_c, am_c, vd_c, ad_c = _stat_dyn_vecs(vg_cal, za_cal)
        vm_t, am_t, vd_t, ad_t = _stat_dyn_vecs(vg_tst, za_tst)

        p_vm = fit_single_pca_model(vm_f, 128)
        p_am = fit_single_pca_model(am_f, 128)
        p_vd = fit_single_pca_model(vd_f, 128)
        p_ad = fit_single_pca_model(ad_f, 128)
        # Also cross-modal dynamic increment PCA (whitened vd + whitened ad)
        mu_vdf, sd_vdf, P_vdf = fit_whitener(vd_f.cuda(), k=96)
        mu_adf, sd_adf, P_adf = fit_whitener(ad_f.cuda(), k=96)
        p_jad = fit_single_pca_model(torch.cat([
            apply_whitener(vd_f.cuda(), mu_vdf, sd_vdf, P_vdf).cpu(),
            apply_whitener(ad_f.cuda(), mu_adf, sd_adf, P_adf).cpu(),
        ], dim=-1), 64)

        def _pca_branch_score(pca_m, xc, xt):
            rc, mc = eval_single_pca_raw(pca_m, xc)
            rt, mt = eval_single_pca_raw(pca_m, xt)
            return 0.65 * rank_gauss_1s(rc, rt) + 0.35 * rank_gauss_2s(mc, mt)

        jc_dyn = torch.cat([apply_whitener(vd_c.cuda(), mu_vdf, sd_vdf, P_vdf).cpu(), apply_whitener(ad_c.cuda(), mu_adf, sd_adf, P_adf).cpu()], dim=-1)
        jt_dyn = torch.cat([apply_whitener(vd_t.cuda(), mu_vdf, sd_vdf, P_vdf).cpu(), apply_whitener(ad_t.cuda(), mu_adf, sd_adf, P_adf).cpu()], dim=-1)

        zv_stat = _pca_branch_score(p_vm, vm_c, vm_t)
        za_stat = _pca_branch_score(p_am, am_c, am_t)
        zv_dyn  = _pca_branch_score(p_vd, vd_c, vd_t)
        za_dyn  = _pca_branch_score(p_ad, ad_c, ad_t)
        zj_dyn  = _pca_branch_score(p_jad, jc_dyn, jt_dyn)

        s_static_only = np.sqrt(0.5 * softplus_np(zv_stat, 1.5)**2 + 0.5 * softplus_np(za_stat, 1.5)**2)
        s_pure_dynamic = np.sqrt((softplus_np(zv_dyn, 1.5)**2 + softplus_np(za_dyn, 1.5)**2 + softplus_np(zj_dyn, 1.5)**2) / 3.0)
        s_stat_plus_dyn = np.sqrt((softplus_np(zv_stat, 1.5)**2 + softplus_np(za_stat, 1.5)**2 + softplus_np(zv_dyn, 1.5)**2 + softplus_np(za_dyn, 1.5)**2 + softplus_np(zj_dyn, 1.5)**2) / 5.0)
        wf_st = R["std"]["wf"]
        s_pure_dynamic_wfg = np.sqrt((softplus_np(wf_st * zv_dyn, 1.5)**2 + softplus_np(za_dyn, 1.5)**2 + softplus_np(wf_st * zj_dyn, 1.5)**2) / 3.0)
        s_stat_plus_dyn_wfg = np.sqrt((softplus_np(wf_st * zv_stat, 1.5)**2 + softplus_np(za_stat, 1.5)**2 + softplus_np(wf_st * zv_dyn, 1.5)**2 + softplus_np(za_dyn, 1.5)**2 + softplus_np(wf_st * zj_dyn, 1.5)**2) / 5.0)

    r3_m1_results = {}
    for name_m1, sc_m1 in [
        ("1-Step Linear Predictor (1-sided MSE)", s_1step_1s),
        ("1-Step Linear Predictor (2-sided Typicality)", s_1step_2s),
        ("Multi-Step AR Rollout h={1,2,4,8} (1-sided)", s_ar_multi_1s),
        ("Multi-Step AR Rollout h={1,2,4,8} (2-sided)", s_ar_multi_2s),
        ("Direct Multi-Horizon Predictors h={1,2,4,8}", s_dir_multi),
        ("Static-Only Subspace (Mean_t Z^v, Mean_t Z^ast ONLY)", s_static_only),
        ("Pure Dynamic-Only Subspace (dZ, d2Z, d_h2, d_h4 ONLY, 0 Mean_t!)", s_pure_dynamic),
        ("Pure Dynamic-Only Subspace + wf-gate (0 Mean_t!)", s_pure_dynamic_wfg),
        ("Static + Dynamic Same-Input Subspace (Z^v, Z^ast ONLY)", s_stat_plus_dyn),
        ("Static + Dynamic Same-Input Subspace + wf-gate", s_stat_plus_dyn_wfg),
    ]:
        q_m1 = eval_mvad_quads(std_y, std_mods, sc_m1)
        r3_m1_results[name_m1] = q_m1
        print(f"  {name_m1:64s}: All={q_m1['auroc']:5.2f}% | F-F={q_m1['F-F']:5.2f} | R-F={q_m1['R-F']:5.2f} | F-R={q_m1['F-R']:5.2f} | TPR@5={q_m1['tpr5']:5.2f}%", flush=True)
    report["exp2_r3_m1_same_input_ablation"] = {"stepwise_mse_stats": stepwise_stats, "methods": r3_m1_results}

    # =========================================================================
    # EXP 3 [R3-M5]: Fair One-Sided vs. Two-Sided (`|z|`) Across ALL Baselines!
    # =========================================================================
    print("\n==========================================================================", flush=True)
    print("[Exp 3 / R3-M5] Fair 1-Sided vs. 2-Sided (|z|) Baseline Audit + Portrait FPR", flush=True)
    print("==========================================================================", flush=True)
    # Reconstruct raw baseline scores on Mix-Cal, MVAD, TalkVid_test, HuMoSet_Real, and FakeAVCeleb!
    w2v_p2 = torch.cat([torch.from_numpy(b_hm["w2v_vec"].astype(np.float32)), torch.from_numpy(dirb_tv["w2v_vec"].astype(np.float32))], dim=0)
    mu_w2v_sf, sd_w2v_sf, P_w2v_sf = fit_whitener(w2v_p2[talk_fit_l].cuda(), k=64)
    mu_vk_sf, sd_vk_sf, P_vk_sf = fit_whitener(t25_p2["vkin25_vec"][talk_fit_l].cuda(), k=64)
    p_sf = fit_single_pca_model(torch.cat([
        apply_whitener(w2v_p2[talk_fit_l].cuda(), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(),
        apply_whitener(t25_p2["vkin25_vec"][talk_fit_l].cuda(), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu(),
    ], dim=-1), k=48)

    def _raw_sf(w2v_np, vkin_t):
        q = torch.cat([
            apply_whitener(torch.from_numpy(w2v_np.astype(np.float32)).cuda(), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(),
            apply_whitener(vkin_t.cuda(), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu(),
        ], dim=-1)
        r_sf, _ = eval_single_pca_raw(p_sf, q)
        return r_sf

    vg_fit_flat = F.normalize(s_all["vg32"][idx_open_fit].reshape(-1, 1024), dim=-1).numpy().astype(np.float32)
    za_fit_flat = F.normalize(s_all["za32"][idx_open_fit, :, :768].reshape(-1, 768), dim=-1).numpy().astype(np.float32)
    W_avh = np.linalg.solve(vg_fit_flat.T @ vg_fit_flat + 10.0 * np.eye(1024, dtype=np.float32), vg_fit_flat.T @ za_fit_flat)
    del vg_fit_flat, za_fit_flat

    def _raw_avh(vg_t, za_t):
        vn = F.normalize(vg_t, dim=-1).numpy().astype(np.float32)
        an = F.normalize(za_t[:, :, :768], dim=-1).numpy().astype(np.float32)
        pa_p = vn @ W_avh
        pa_p /= (np.linalg.norm(pa_p, axis=-1, keepdims=True) + 1e-6)
        return (1.0 - (pa_p * an).sum(axis=-1)).mean(axis=-1)

    pb_val = dict(np.load(f"{feat_dir}/hm_val_public_baselines.npz"))
    pb_st = dict(np.load(f"{feat_dir}/test_mvad_public_baselines.npz"))
    pb_unseen = dict(np.load(f"{feat_dir}/cross_unseen2026_pb.npz"))
    pb_fav = dict(np.load(f"{feat_dir}/untouched_fakeavceleb_320_pb.npz"))
    Xc_v, Ya_v = pb_val["clip_emb"].astype(np.float32), pb_val["clap_emb"].astype(np.float32)
    W_cc = np.linalg.solve(Xc_v.T @ Xc_v + 5.0 * np.eye(Xc_v.shape[1], dtype=np.float32), Xc_v.T @ Ya_v)

    def _raw_cc(pb_d):
        pq = pb_d["clip_emb"].astype(np.float32) @ W_cc
        pq /= (np.linalg.norm(pq, axis=-1, keepdims=True) + 1e-6)
        return 1.0 - (pq * pb_d["clap_emb"].astype(np.float32)).sum(axis=-1)

    # Load AVAD-25fps checkpoint
    xv25_mu = t25_p2["xv_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
    xv25_sd = t25_p2["xv_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
    xa25_mu = t25_p2["xa_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
    xa25_sd = t25_p2["xa_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
    mu_vy25, sd_vy25, P_vy25 = fit_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].cuda().reshape(-1, 144), k=96)
    mu_ay25, sd_ay25, P_ay25 = fit_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].cuda().reshape(-1, 128), k=96)
    a25_m = ArticulatorySyncWorldNet25(v_in=398, a_in=256, v_tgt_dim=96, a_tgt_dim=96, sync_dim=128, lat_dim=192).to(device)
    a25_m.load_state_dict(torch.load(f"{root}/checkpoints/v7_routeA_art25/articulatory25_world_net_v7.pt", map_location=device))
    a25_m.eval()

    @torch.no_grad()
    def _raw_avad25(t25_d):
        n = t25_d["xv_25"].shape[0]
        acc: Dict[str, list] = {}
        for i in range(0, n, 64):
            xv25 = ((t25_d["xv_25"][i:i+64] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0).to(device)
            xa25 = ((t25_d["xa_25"][i:i+64] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0).to(device)
            yv25 = apply_whitener(t25_d["yv_pred_tgt"][i:i+64].to(device), mu_vy25, sd_vy25, P_vy25)
            ya25 = apply_whitener(t25_d["ya_pred_tgt"][i:i+64].to(device), mu_ay25, sd_ay25, P_ay25)
            oa = a25_m.infer_forensics(xv25, xa25, yv25, ya25, t25_d["sp_active"][i:i+64].to(device))
            for k in ("avad25", "sync25_desync", "sync25_peak_def"):
                acc.setdefault(k, []).append(oa[k].cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    bp_st = dict(np.load(f"{feat_dir}/test_mvad_surgical_dirB.npz"))
    ap_st = dict(np.load(f"{feat_dir}/test_mvad_art25.npz"))
    t25_st = build_cmvn_articulatory_tensors(ap_st, bp_st)

    fav_items = json.load(open(f"{root}/manifests/untouched_fakeavceleb_320.json", "r", encoding="utf-8"))
    zv_fav, ast_fav, pa_fav, bp_fav = extract_full_v4_features_for_windows(
        fav_items, f"{feat_dir}/untouched_fakeavceleb_320", root, device, use_win_start=False
    )
    y_fav = np.array([it["label"] for it in fav_items], dtype=np.int64)
    mods_fav = np.array([it["modality_type"] for it in fav_items])
    srcs_fav = np.array([it["source"] for it in fav_items])
    cids_fav = np.array([it["celeb_id"] for it in fav_items])
    ap_fav = dict(np.load(f"{feat_dir}/untouched_fakeavceleb_320_art25.npz"))
    sd_fav = extract_rich_world_features(zv_fav, ast_fav, pa_fav)
    t25_fav = build_cmvn_articulatory_tensors(ap_fav, bp_fav)

    # Also load TalkVid_test (`300` reals) & HuMoSet (`200` reals) for portrait FPR check of 2-sided baselines!
    t25_tv_test = build_cmvn_articulatory_tensors({k: v[tv_test_local] for k, v in art_tv_all.items()}, {"za_proj64": dirb_tv["za_proj64"][tv_test_local]})
    with h5py.File(f"{feat_dir}/cross_unseen2026_base.h5", "r") as f:
        zv_un, ast_un, pa_un = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    bp_un = dict(np.load(f"{feat_dir}/cross_unseen2026_dirB.npz"))
    ap_un = dict(np.load(f"{feat_dir}/cross_unseen2026_art25.npz"))
    sd_un = extract_rich_world_features(zv_un, ast_un, pa_un)
    t25_un = build_cmvn_articulatory_tensors(ap_un, bp_un)
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"

    mix_l = np.concatenate([hm_cal_l, tv_cal_l])
    # Compute raw baseline vectors on Open-Cal (`hm_cal`), Talk-Cal (`talk_cal_l`), Mix-Cal (`mix_l`), MVAD, TalkVid_test, HuMoSet, FakeAVCeleb
    sf_hm_c = _raw_sf(w2v_p2[hm_cal_l].numpy(), t25_p2["vkin25_vec"][hm_cal_l])
    sf_tk_c = _raw_sf(w2v_p2[talk_cal_l].numpy(), t25_p2["vkin25_vec"][talk_cal_l])
    sf_mx_c = _raw_sf(w2v_p2[mix_l].numpy(), t25_p2["vkin25_vec"][mix_l])
    sf_st   = _raw_sf(bp_st["w2v_vec"], t25_st["vkin25_vec"])
    sf_tv   = _raw_sf(dirb_tv["w2v_vec"][tv_test_local], t25_tv_test["vkin25_vec"])
    sf_hu   = _raw_sf(bp_un["w2v_vec"][humo_m], t25_un["vkin25_vec"][humo_m])
    sf_fav  = _raw_sf(bp_fav["w2v_vec"], t25_fav["vkin25_vec"])

    av_hm_c = _raw_avad25({k: v[hm_cal_l] for k, v in t25_p2.items()})
    av_tk_c = _raw_avad25({k: v[talk_cal_l] for k, v in t25_p2.items()})
    av_mx_c = _raw_avad25({k: v[mix_l] for k, v in t25_p2.items()})
    av_st   = _raw_avad25(t25_st)
    av_tv   = _raw_avad25(t25_tv_test)
    av_hu   = _raw_avad25({k: v[humo_m] for k, v in t25_un.items()})
    av_fav  = _raw_avad25(t25_fav)

    avh_hm_c = _raw_avh(s_all["vg32"][hm_cal_g], s_all["za32"][hm_cal_g])
    avh_mx_c = _raw_avh(s_all["vg32"][mix_cal_g], s_all["za32"][mix_cal_g])
    avh_st   = _raw_avh(sd_st["vg32"], sd_st["za32"])
    avh_tv   = _raw_avh(s_all["vg32"][splits["tv_test_locked_offset"]], s_all["za32"][splits["tv_test_locked_offset"]])
    avh_hu   = _raw_avh(sd_un["vg32"][humo_m], sd_un["za32"][humo_m])
    avh_fav  = _raw_avh(sd_fav["vg32"], sd_fav["za32"])

    cc_hm_c = _raw_cc(pb_val)
    cc_st   = _raw_cc(pb_st)
    cc_hu   = _raw_cc({k: v[humo_m] for k, v in pb_unseen.items()})
    cc_fav  = _raw_cc(pb_fav)

    def _eval_base_1s_2s(name, cal_v, st_v, tv_v, hu_v, fav_v):
        res_b = {}
        for mode_s, zfn in [("1-Sided", rank_gauss_1s), ("2-Sided (|z|)", rank_gauss_2s)]:
            sc_c = zfn(cal_v, cal_v)
            tau95 = float(np.quantile(sc_c, 0.95))
            sc_s = zfn(cal_v, st_v)
            q_mv = eval_mvad_quads(std_y, std_mods, sc_s)
            q_fv = eval_mvad_quads(y_fav, mods_fav, zfn(cal_v, fav_v)) if fav_v is not None else {"auroc": -1.0, "F-R": -1.0}
            fpr_ugc = float(100.0 * (sc_s[std_y == 0] > tau95).mean())
            fpr_tv = float(100.0 * (zfn(cal_v, tv_v) > tau95).mean()) if tv_v is not None else None
            fpr_hu = float(100.0 * (zfn(cal_v, hu_v) > tau95).mean()) if hu_v is not None else None
            res_b[mode_s] = {
                "mvad": q_mv,
                "fakeav": q_fv if fav_v is not None else None,
                "fpr_ugc": round(fpr_ugc, 2),
                "fpr_tv": round(fpr_tv, 2) if fpr_tv is not None else None,
                "fpr_humo": round(fpr_hu, 2) if fpr_hu is not None else None,
            }
            print(f"  {name:26s} [{mode_s:13s}]: MVAD={q_mv['auroc']:5.2f}% (F-F={q_mv['F-F']:5.2f}, R-F={q_mv['R-F']:5.2f}, F-R={q_mv['F-R']:5.2f}) | FakeAV={q_fv['auroc']:5.2f}% (F-R={q_fv['F-R']:5.2f}) | FPR(UGC/TV/HuMo)={fpr_ugc:.1f}/{fpr_tv if fpr_tv is not None else -1:.1f}/{fpr_hu if fpr_hu is not None else -1:.1f}%", flush=True)
        return res_b

    def _avad_comb(cal_d, q_d, zfn):
        return 0.45 * zfn(cal_d["avad25"], q_d["avad25"]) + 0.35 * zfn(cal_d["sync25_desync"], q_d["sync25_desync"]) + 0.20 * zfn(cal_d["sync25_peak_def"], q_d["sync25_peak_def"])

    r3_m5_results = {}
    for cal_tag, av_c_ref in [("TalkCal", av_tk_c), ("MixCal", av_mx_c), ("OpenCal", av_hm_c)]:
        r3_m5_results[f"AVAD-25fps ({cal_tag})"] = {}
        for mode_s, zfn in [("1-Sided", rank_gauss_1s), ("2-Sided (|z|)", rank_gauss_2s)]:
            sc_c = _avad_comb(av_c_ref, av_c_ref, zfn)
            tau95 = float(np.quantile(sc_c, 0.95))
            sc_s = _avad_comb(av_c_ref, av_st, zfn)
            sc_f = _avad_comb(av_c_ref, av_fav, zfn)
            q_mv = eval_mvad_quads(std_y, std_mods, sc_s)
            q_fv = eval_mvad_quads(y_fav, mods_fav, sc_f)
            fpr_ugc = float(100.0 * (sc_s[std_y == 0] > tau95).mean())
            fpr_tv = float(100.0 * (_avad_comb(av_c_ref, av_tv, zfn) > tau95).mean())
            fpr_hu = float(100.0 * (_avad_comb(av_c_ref, av_hu, zfn) > tau95).mean())
            r3_m5_results[f"AVAD-25fps ({cal_tag})"][mode_s] = {
                "mvad": q_mv,
                "fakeav": q_fv,
                "fpr_ugc": round(fpr_ugc, 2), "fpr_tv": round(fpr_tv, 2), "fpr_humo": round(fpr_hu, 2),
            }
            print(f"  AVAD-25fps ({cal_tag:7s})   [{mode_s:13s}]: MVAD={q_mv['auroc']:5.2f}% (F-F={q_mv['F-F']:5.2f}, R-F={q_mv['R-F']:5.2f}, F-R={q_mv['F-R']:5.2f}) | FakeAV={q_fv['auroc']:5.2f}% (F-R={q_fv['F-R']:5.2f}) | FPR(UGC/TV/HuMo)={fpr_ugc:.1f}/{fpr_tv:.1f}/{fpr_hu:.1f}%", flush=True)

    r3_m5_results["SpeechForensics (TalkCal)"] = _eval_base_1s_2s("SpeechForensics (TalkCal)", sf_tk_c, sf_st, sf_tv, sf_hu, sf_fav)
    r3_m5_results["SpeechForensics (MixCal)"]  = _eval_base_1s_2s("SpeechForensics (MixCal)", sf_mx_c, sf_st, sf_tv, sf_hu, sf_fav)
    r3_m5_results["AVH-Align (MixCal)"]        = _eval_base_1s_2s("AVH-Align (MixCal)", avh_mx_c, avh_st, avh_tv, avh_hu, avh_fav)
    r3_m5_results["CLIP+CLAP (OpenCal)"]       = _eval_base_1s_2s("CLIP+CLAP (OpenCal)", cc_hm_c, cc_st, None, cc_hu, cc_fav)
    r3_m5_results["Static k-NN (MixCal)"]      = _eval_base_1s_2s("Static k-NN (MixCal)", rmx["knn_f"], R["std"]["knn_f"], R["tv"]["knn_f"], R["unseen"]["knn_f"][humo_m], None)
    report["exp3_r3_m5_two_sided_baselines"] = r3_m5_results

    # =========================================================================
    # EXP 4 [R3-M2 & R3-M3]: Route A — Mondrian Regime-Stratified Conformal!
    # =========================================================================
    print("\n==========================================================================", flush=True)
    print("[Exp 4 / Route A] Mondrian Regime-Stratified Conformal Calibration (0 Fake Weights!)", flush=True)
    print("==========================================================================", flush=True)
    # Build raw dict for FakeAVCeleb using exact D_fit subspaces!
    with torch.no_grad():
        mu_vjo, sd_vjo, P_vjo = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_ajo, sd_ajo, P_ajo = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dlo, sd_dlo, P_dlo = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    pv_o = fit_single_pca_model(s_all["v_vec"][hm_fit_g], 128)
    pa_o = fit_single_pca_model(s_all["a_vec"][hm_fit_g], 128)
    ppa_o = fit_single_pca_model(s_all["pa_vec"][hm_fit_g], 20)
    pd_o = fit_single_pca_model(sb_all["d_lat_vec"][hm_fit_g], 128)
    pmh_o = fit_single_pca_model(sv5_all["mh_gv"][hm_fit_g], 128)
    pw_o = fit_single_pca_model(sb_all["w2v_vec"][hm_fit_g], 128)
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)
    pj_o = fit_single_pca_model(torch.cat([
        apply_whitener(s_all["v_vec"].cuda(), mu_vjo, sd_vjo, P_vjo).cpu(),
        apply_whitener(s_all["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu(),
        s_all["pa_vec"], s_all["av_sync"],
    ], dim=-1)[hm_fit_g], 80)
    pj3_o = fit_single_pca_model(torch.cat([
        apply_whitener(sb_all["d_lat_vec"].cuda(), mu_dlo, sd_dlo, P_dlo).cpu(),
        sb_all["d_phys_sum"], s_all["pa_vec"], sb_all["d_av_sync"],
        apply_whitener(s_all["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu()[:, :64],
    ], dim=-1)[hm_fit_g], 72)

    sb_fav = build_surgical_dirB_tensors(zv_fav, ast_fav, pa_fav, bp_fav)
    sv5_fav = extract_mc3d_and_multihorizon_v5(zv_fav, ast_fav, pa_fav, bp_fav)
    gt_fav, wf_fav = compute_talking_and_fov_gates(ap_fav, sv5_fav["mc_X"])
    rvo_fv, mvo_fv = eval_single_pca_raw(pv_o, sd_fav["v_vec"])
    rao_fv, mao_fv = eval_single_pca_raw(pa_o, sd_fav["a_vec"])
    rpao_fv, _ = eval_single_pca_raw(ppa_o, sd_fav["pa_vec"])
    rjo_fv, _ = eval_single_pca_raw(pj_o, torch.cat([
        apply_whitener(sd_fav["v_vec"].cuda(), mu_vjo, sd_vjo, P_vjo).cpu(),
        apply_whitener(sd_fav["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu(),
        sd_fav["pa_vec"], sd_fav["av_sync"],
    ], dim=-1))
    rdo_fv, _ = eval_single_pca_raw(pd_o, sb_fav["d_lat_vec"])
    rj3o_fv, _ = eval_single_pca_raw(pj3_o, torch.cat([
        apply_whitener(sb_fav["d_lat_vec"].cuda(), mu_dlo, sd_dlo, P_dlo).cpu(),
        sb_fav["d_phys_sum"], sd_fav["pa_vec"], sb_fav["d_av_sync"],
        apply_whitener(sd_fav["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu()[:, :64],
    ], dim=-1))
    rmho_fv, mmho_fv = eval_single_pca_raw(pmh_o, sv5_fav["mh_gv"])
    rwo_fv, mwo_fv = eval_single_pca_raw(pw_o, sb_fav["w2v_vec"])
    mcr_fv = predict_ridge_np(sv5_fav["mc_X"], mc_ridge) - sv5_fav["mc_Y"]
    rk25_fv, mk25_fv = eval_single_pca_raw(p_vkin25, t25_fav["vkin25_vec"])
    with torch.no_grad():
        st_q_fv = F.normalize(torch.cat([F.normalize(sd_fav["v_static"], dim=-1), F.normalize(sd_fav["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
        knn_f_fv = (1.0 - torch.topk(st_q_fv @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
    R_fav = {
        "rvo": rvo_fv, "mvo": mvo_fv, "rao": rao_fv, "mao": mao_fv, "rpao": rpao_fv,
        "rjo": rjo_fv, "rdo": rdo_fv, "rj3o": rj3o_fv, "rmho": rmho_fv, "mmho": mmho_fv,
        "rwo": rwo_fv, "mwo": mwo_fv, "mcr_f": mcr_fv, "rk25": rk25_fv, "mk25": mk25_fv,
        "bs25": t25_fav["bio25_scalars"].numpy(),
        "curv_g": np.asarray(sd_fav["curv_g"]), "curv_p": np.asarray(sd_fav["curv_p"]),
        "av_s": sd_fav["av_sync"][:, 1].numpy(), "knn_f": knn_f_fv,
        "gt": gt_fav, "wf": wf_fav, "far": ap_fav["face_area_ratio"],
    }

    # Check regime proportions across datasets using D_fit^real quantiles:
    # tau_crop = q99.8(far | TalkVid_fit), upper bound of medium-shot portraits in D_fit^real!
    tau_crop = q_far_tv_998
    tau_port = 0.45  # Exact talking-cal threshold already used to define R["talk"]!

    for d_name, dd in [
        ("Mix-Cal (500)", rmx),
        ("MVAD Real UGC (500)", slice_dict(R["std"], std_y == 0)),
        ("MVAD F-F (516)", slice_dict(R["std"], std_mods == "fake_fake")),
        ("MVAD R-F (360)", slice_dict(R["std"], std_mods == "real_fake")),
        ("MVAD F-R (240)", slice_dict(R["std"], std_mods == "fake_real")),
        ("TalkVid Real (300)", R["tv"]),
        ("HuMoSet Tripod (200)", slice_dict(R["unseen"], humo_m)),
        ("LAV-DF Real (160)", slice_dict(R["lav"], meta["lav_real_first_win"])),
        ("FakeAVCeleb All (320)", R_fav),
    ]:
        rg = assign_regime(get_far(dd), dd["gt"], tau_crop, tau_port)
        p0, p1, p2 = 100.0 * (rg == 0).mean(), 100.0 * (rg == 1).mean(), 100.0 * (rg == 2).mean()
        print(f"  Regime Split [{d_name:22s}]: open={p0:5.1f}% | port={p1:5.1f}% | crop={p2:5.1f}%", flush=True)

    def _eval_mondrian_variant(v_name: str, port_mode: str, crop_mode: str, use_hm_for_open: bool = False, tp_val: float = 0.45):
        rg_mix = assign_regime(get_far(rmx), rmx["gt"], tau_crop, tp_val)
        cal_open = slice_dict(rmx, rg_mix == 0)
        cal_port = slice_dict(rmx, rg_mix == 1)
        rg_hm = assign_regime(get_far(rhm), rhm["gt"], tau_crop, tp_val)
        cal_open_hm = slice_dict(rhm, rg_hm == 0)

        co = cal_open_hm if use_hm_for_open else cal_open
        cp = cal_port

        ex_co = compute_regime_experts(co, co, cp)
        ex_cp = compute_regime_experts(cp, co, cp)

        def _port_scalar(ex_d, ref_cp):
            z_art = ex_d["art25_p"]
            z_aud = mondrian_normal_score(ref_cp["aud_comp_p"], ex_d["aud_comp_p"])
            z_mac = mondrian_normal_score(ref_cp["macro_p_raw"], ex_d["macro_p_raw"])
            if port_mode == "art_only":
                return z_art
            elif port_mode == "art_plus_aud_1to1":
                return np.sqrt(0.5 * softplus_np(z_art, 1.5)**2 + 0.5 * softplus_np(z_aud, 1.5)**2)
            elif port_mode == "art_aud_mac_equal3":
                return np.sqrt((softplus_np(z_art, 1.5)**2 + softplus_np(z_aud, 1.5)**2 + softplus_np(z_mac, 1.5)**2) / 3.0)
            elif port_mode == "art_plus_mac_1to1":
                return np.sqrt(0.5 * softplus_np(z_art, 1.5)**2 + 0.5 * softplus_np(z_mac, 1.5)**2)
            elif port_mode == "art2_mac1":
                return np.sqrt((2.0 * softplus_np(z_art, 1.5)**2 + 1.0 * softplus_np(z_mac, 1.5)**2) / 3.0)
            else:
                raise ValueError(port_mode)

        def _crop_scalar(ex_d, ref_cp):
            z_art = ex_d["art25_p"]
            z_aud = mondrian_normal_score(ref_cp["aud_comp_p"], ex_d["aud_comp_p"])
            if crop_mode == "art_plus_aud_1to1":
                return np.sqrt(0.5 * softplus_np(z_art, 1.5)**2 + 0.5 * softplus_np(z_aud, 1.5)**2)
            elif crop_mode == "stouffer_art_aud":
                return (z_art + z_aud) / np.sqrt(2.0)
            else:
                raise ValueError(crop_mode)

        ref_s_open = ex_co["s_open_soft"]
        ref_s_port = _port_scalar(ex_cp, ex_cp)
        ref_s_crop = _crop_scalar(ex_cp, ex_cp)  # Crop-invariant (art25 + audio) calibrated on cp!

        def _score_dataset(dd: Dict[str, np.ndarray]) -> np.ndarray:
            rg = assign_regime(get_far(dd), dd["gt"], tau_crop, tp_val)
            ex = compute_regime_experts(dd, co, cp)
            a_open = mondrian_normal_score(ref_s_open, ex["s_open_soft"])
            a_port = mondrian_normal_score(ref_s_port, _port_scalar(ex, ex_cp))
            a_crop = mondrian_normal_score(ref_s_crop, _crop_scalar(ex, ex_cp))
            out = np.where(rg == 0, a_open, np.where(rg == 1, a_port, a_crop))
            return out

        tau95 = 1.6448536  # Exact Phi^{-1}(0.95) for N(0,1) Mondrian normal scores!
        # Also verify on D_dev (`df` vs `rmx`)
        a_mix = _score_dataset(rmx)
        a_df  = _score_dataset(R["df"])
        dev_auc = compute_binary_metrics(np.r_[np.zeros(len(a_mix)), np.ones(len(a_df))], np.r_[a_mix, a_df])["auroc"]

        a_st  = _score_dataset(R["std"])
        a_cr  = _score_dataset(R["crf"])
        a_tv  = _score_dataset(R["tv"])
        a_un  = _score_dataset(R["unseen"])
        a_lv  = _score_dataset(R["lav"])
        a_fv  = _score_dataset(R_fav)

        q_st = eval_mvad_quads(std_y, std_mods, a_st)
        q_cr = eval_mvad_quads(meta["crf_y"], meta["crf_mods"], a_cr)
        q_fv = eval_mvad_quads(y_fav, mods_fav, a_fv)

        # Same-ID paired F-R accuracy on FakeAVCeleb using DEPLOYED score `a_fv`!
        wins = 0.0
        for cid in sorted(set(cids_fav)):
            i_rr = np.where((cids_fav == cid) & (mods_fav == "real_real"))[0][0]
            i_fr = np.where((cids_fav == cid) & (mods_fav == "fake_real"))[0][0]
            wins += 1.0 if a_fv[i_fr] > a_fv[i_rr] else (0.5 if a_fv[i_fr] == a_fv[i_rr] else 0.0)
        fav_paired_acc = round(100.0 * wins / len(set(cids_fav)), 2)

        # Real FPRs & Fake TPRs at universal tau95 = Phi^{-1}(0.95) = 1.6449!
        fpr_ugc  = float(100.0 * (a_st[std_y == 0] > tau95).mean())
        tpr_mvad = float(100.0 * (a_st[std_y == 1] > tau95).mean())
        tpr_ka   = float(100.0 * (a_st[meta["std_srcs"] == "KlingAvatar"] > tau95).mean())
        tpr_w21  = float(100.0 * (a_st[meta["std_srcs"] == "Wan2.1_A2V"] > tau95).mean())
        auc_ka   = compute_binary_metrics(std_y[(std_y == 0) | (meta["std_srcs"] == "KlingAvatar")], a_st[(std_y == 0) | (meta["std_srcs"] == "KlingAvatar")])["auroc"]
        auc_w21  = compute_binary_metrics(std_y[(std_y == 0) | (meta["std_srcs"] == "Wan2.1_A2V")], a_st[(std_y == 0) | (meta["std_srcs"] == "Wan2.1_A2V")])["auroc"]

        fpr_tv   = float(100.0 * (a_tv > tau95).mean())
        fpr_hu   = float(100.0 * (a_un[humo_m] > tau95).mean())
        fpr_lav  = float(100.0 * (a_lv[meta["lav_real_first_win"]] > tau95).mean())
        fpr_fav  = float(100.0 * (a_fv[y_fav == 0] > tau95).mean())
        tpr_fav  = float(100.0 * (a_fv[y_fav == 1] > tau95).mean())

        # Video-level LAV-DF (pure window max, ZERO +Spike!)
        pids = meta["parent_ids_np"]
        v_y = np.asarray(meta["lav_y"], dtype=np.int64)
        v_s = np.array([float(a_lv[pids == pid].max()) for pid in range(len(v_y))])
        lav_vid_auc = compute_binary_metrics(v_y, v_s)["auroc"]
        tpr_lav_win = float(100.0 * (v_s[v_y == 1] > tau95).mean())

        # Exact Real-vs.-Real Regime Invariance Check: AUROC(MVAD UGC Real, TalkVid Real) & AUROC(MVAD UGC Real, HuMoSet Real)
        auc_real_tv_vs_ugc = compute_binary_metrics(np.r_[np.zeros((std_y == 0).sum()), np.ones(len(a_tv))], np.r_[a_st[std_y == 0], a_tv])["auroc"]
        auc_real_hu_vs_ugc = compute_binary_metrics(np.r_[np.zeros((std_y == 0).sum()), np.ones(humo_m.sum())], np.r_[a_st[std_y == 0], a_un[humo_m]])["auroc"]
        homol_tv_fr = compute_binary_metrics(np.r_[np.zeros(len(a_tv)), np.ones((std_mods == "fake_real").sum())], np.r_[a_tv, a_st[std_mods == "fake_real"]])["auroc"]

        res_v = {
            "dev_auroc": round(dev_auc, 2),
            "mvad": {**q_st, "tpr_tau95": round(tpr_mvad, 2)},
            "kling_avatar": {"auroc": round(auc_ka, 2), "tpr_tau95": round(tpr_ka, 2)},
            "wan21_a2v": {"auroc": round(auc_w21, 2), "tpr_tau95": round(tpr_w21, 2)},
            "crf23": q_cr,
            "homol_tv_vs_fr_deployed": round(homol_tv_fr, 2),
            "real_vs_real_deconf_check": {
                "tv_vs_ugc_auroc": round(auc_real_tv_vs_ugc, 2),
                "humo_vs_ugc_auroc": round(auc_real_hu_vs_ugc, 2),
            },
            "real_fpr_tau95": {
                "mvad_ugc": round(fpr_ugc, 2),
                "talkvid": round(fpr_tv, 2),
                "humoset": round(fpr_hu, 2),
                "lavdf_real_win": round(fpr_lav, 2),
                "fakeav_real": round(fpr_fav, 2),
            },
            "fakeav_deployed": {
                **q_fv,
                "tpr_tau95": round(tpr_fav, 2),
                "paired_same_id_fr_acc": fav_paired_acc,
            },
            "lavdf_window_max_only": {
                "video_auroc": round(lav_vid_auc, 2),
                "forged_win_tpr_tau95": round(tpr_lav_win, 2),
            },
        }
        print(
            f"\n[{v_name}] Dev={dev_auc:5.2f}% | MVAD={q_st['auroc']:5.2f}% (F-F={q_st['F-F']:5.2f}, R-F={q_st['R-F']:5.2f}, F-R={q_st['F-R']:5.2f}, KA={auc_ka:5.2f}/TPR={tpr_ka:4.1f}%, TPR@5={q_st['tpr5']:5.2f}%, TPR@1={q_st['tpr1']:5.2f}%)\n"
            f"  CRF23={q_cr['auroc']:5.2f}% (F-R={q_cr['F-R']:5.2f}) | Homol(S)={homol_tv_fr:5.2f}% | RealDeconf(TV/UGC={auc_real_tv_vs_ugc:5.2f}%, HuMo/UGC={auc_real_hu_vs_ugc:5.2f}%)\n"
            f"  5x Real FPR@tau95: UGC={fpr_ugc:4.2f}% | TV={fpr_tv:4.2f}% | HuMo={fpr_hu:4.2f}% | LAV={fpr_lav:4.2f}% (TPR={tpr_lav_win:4.1f}%, VidAUC={lav_vid_auc:5.2f}%) | FakeAV={fpr_fav:4.2f}% (TPR={tpr_fav:4.1f}%)\n"
            f"  FakeAV Deployed: All={q_fv['auroc']:5.2f}% (F-F={q_fv['F-F']:5.2f}, R-F={q_fv['R-F']:5.2f}, F-R={q_fv['F-R']:5.2f}, PairedFR={fav_paired_acc:5.2f}%)",
            flush=True,
        )
        return res_v

    mondrian_variants = {}
    for v_lbl, pm, cm, use_hm, tp_v in [
        ("Mondrian-M0 (Port: Art Only | Crop: Art+Aud 1:1 | MixOpen)", "art_only", "art_plus_aud_1to1", False, 0.45),
        ("Mondrian-M1 (Port: Art+Aud 1:1 | Crop: Art+Aud 1:1 | MixOpen)", "art_plus_aud_1to1", "art_plus_aud_1to1", False, 0.45),
        ("Mondrian-M2 (Port: Art+Aud+Mac 1:1:1 | Crop: Art+Aud 1:1 | MixOpen)", "art_aud_mac_equal3", "art_plus_aud_1to1", False, 0.45),
        ("Mondrian-M3 (Port: Art+Mac 1:1 | Crop: Art+Aud 1:1 | MixOpen)", "art_plus_mac_1to1", "art_plus_aud_1to1", False, 0.45),
        ("Mondrian-M4 (Port: Art2+Mac1 | Crop: Art+Aud 1:1 | MixOpen, tp=0.25)", "art2_mac1", "art_plus_aud_1to1", False, 0.25),
        ("Mondrian-M5 (Port: Art+Aud+Mac 1:1:1 | Crop: Art+Aud 1:1 | HMOpen)", "art_aud_mac_equal3", "art_plus_aud_1to1", True, 0.45),
    ]:
        mondrian_variants[v_lbl] = _eval_mondrian_variant(v_lbl, pm, cm, use_hm, tp_v)
    report["exp4_mondrian_conformal_variants"] = mondrian_variants

    # =========================================================================
    # EXP 5 [R3-M6]: Check Held-Out Open Real Pool (`train_real.h5` unused split)
    # =========================================================================
    print("\n==========================================================================", flush=True)
    print("[Exp 5 / R3-M6] Check Available Open-World Real Clips in Cache", flush=True)
    print("==========================================================================", flush=True)
    print(f"n_r1 (GreatestHits+VGGSound)={n_r1}, len(vg_fit_g)={len(vg_fit_g)}, unused open clips in r1={n_r1 - len(vg_fit_g)}", flush=True)
    report["exp5_open_real_pool_info"] = {
        "n_r1_total": int(n_r1),
        "n_vg_fit_used": int(len(vg_fit_g)),
        "n_r1_unused": int(n_r1 - len(vg_fit_g)),
    }

    out_json = os.path.join(res_dir, "r3_step1_fast_verify_report.json")
    with open(out_json, "w", encoding="utf-8") as fo:
        json.dump(report, fo, indent=2)
    print(f"\n[R3-Step1 Complete in {time.time()-t0:.1f}s] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
