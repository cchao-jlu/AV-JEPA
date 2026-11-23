# -*- coding: utf-8 -*-
"""Round-2 Step-1 Fast Diagnostic & Unified-Architecture Verification (`run_r2_step1_fast_verify.py`).

Tests all P0/P1 structural questions from `review_round2_av_jepa.md` on cached features in ~90s:
  1. [R2-M3] Exact ablation of Neural Prediction Heads:
     - Full System (with Macro + 25fps Neural Predictors)
     - Keep 25fps Neural Predictor ONLY (drop all Macro Neural Heads)
     - ZERO Neural Heads (100% Closed-Form Subspace + Kinematic + B1/B2 Statistical Detector)
     - Full-Dim Ridge Linear State-Space Predictor standalone check (why 128-D neural bottleneck got 60.2%)
  2. [R2-M1 & R2-M7] Single Unified Deployment Configuration (`U1 / U2 / U3`):
     - Evaluates ONE SINGLE score S(x) and ONE SINGLE locked 5% threshold tau_0.95 simultaneously across:
       * MVAD Official (Overall, F-F, R-F, F-R, TPR@5%, TPR@1%, EER) + Per-Generator Weighted-Avg Sanity Check
       * Codec CRF=23 (Overall, F-F, R-F, F-R)
       * ALL FOUR Pure Real Sets separately: MVAD UGC (500), TalkVid_real (300), HuMoSet_real (200), LAV-DF_real (160)
       * System-Level Homologous F-R: TalkVid_real vs. MVAD F-R, HuMoSet_real vs. HunyuanAvatar (using the SAME S(x)!)
       * Strictly Independent MVAD-Unseen-2026 (0 overlap with MVAD-Test 500 UGC reals!) & LAV-DF Video AUROC
  3. [R2-M5 & R2-M3] Fair Face-Gated Baselines (`AVAD`, `SpeechForensics`, `AVH-Align`) & Non-Strawman `+B1+B2` Fusion
  4. [R2-M6] Rank-Gauss / ECDF Normal-Scores vs. Median/IQR at Low-FPR (`TPR@5%FPR`, `TPR@1%FPR`)
"""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import (
    ArticulatorySyncWorldNet25,
    build_cmvn_articulatory_tensors,
)
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import (
    build_sliding_windows_manifest,
    fetch_remote_zip_subset,
    safe_video_duration,
    unpack_lavdf_subset,
)
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    MultiHorizonCausalAVJEPA,
    extract_mc3d_and_multihorizon_v5,
    fit_ridge_np,
    predict_ridge_np,
)
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


def rank_gauss_1s(ref: np.ndarray, q: np.ndarray, clip_z: float = 4.5) -> np.ndarray:
    """Empirical CDF normal-scores transform (one-sided upper anomaly)."""
    ref_s = np.sort(np.asarray(ref, dtype=np.float64))
    n = len(ref_s)
    # Mid-rank with Laplace smoothing (r + 0.5) / (n + 1)
    r_lo = np.searchsorted(ref_s, q, side="left")
    r_hi = np.searchsorted(ref_s, q, side="right")
    ranks = 0.5 * (r_lo + r_hi)
    u = np.clip((ranks + 0.5) / (n + 1.0), 1.0 / (2.0 * n + 2.0), 1.0 - 1.0 / (2.0 * n + 2.0))
    # Extrapolate upper tail linearly beyond 98th percentile so extreme fakes keep distinct ordering!
    z = torch.special.ndtri(torch.from_numpy(u)).numpy()
    q95 = float(np.quantile(ref_s, 0.95))
    q50 = float(np.median(ref_s))
    scale = max((q95 - q50) / 1.64485, 1e-6)
    z_lin = (np.asarray(q, dtype=np.float64) - q50) / scale
    hi_m = z > 1.64485
    z_out = np.where(hi_m, 1.64485 + 0.65 * np.maximum(0.0, z_lin - 1.64485), z)
    return np.clip(z_out, -clip_z, 8.0)


def rank_gauss_2s(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Two-sided typicality deviation |x - median(ref)| mapped to standard normal via ECDF."""
    med = float(np.median(ref))
    return rank_gauss_1s(np.abs(ref - med), np.abs(q - med))


def eval_operating_points(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    auc = compute_binary_metrics(y, s)["auroc"]
    ap = compute_binary_metrics(y, s)["ap"]
    s_real = s[y == 0]
    s_fake = s[y == 1]
    t95 = float(np.quantile(s_real, 0.95))
    t99 = float(np.quantile(s_real, 0.99))
    tpr5 = float((s_fake > t95).mean() * 100.0)
    tpr1 = float((s_fake > t99).mean() * 100.0)
    # EER
    order = np.argsort(-s)
    ys = y[order]
    tpr_c = np.cumsum(ys == 1) / max(float((ys == 1).sum()), 1.0)
    fpr_c = np.cumsum(ys == 0) / max(float((ys == 0).sum()), 1.0)
    fnr_c = 1.0 - tpr_c
    idx_eer = int(np.argmin(np.abs(fpr_c - fnr_c)))
    eer = float(0.5 * (fpr_c[idx_eer] + fnr_c[idx_eer]) * 100.0)
    return {
        "auroc": round(float(auc), 2),
        "ap": round(float(ap), 2),
        "eer": round(eer, 2),
        "tpr5": round(tpr5, 2),
        "tpr1": round(tpr1, 2),
    }


def eval_mvad_quads(y: np.ndarray, mods: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    rm = (y == 0)
    base = eval_operating_points(y, s)
    for ql, qv in [("F-F", "fake_fake"), ("R-F", "real_fake"), ("F-R", "fake_real")]:
        m = rm | (mods == qv)
        base[ql] = round(float(compute_binary_metrics(y[m], s[m])["auroc"]), 2)
    return base


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    device = torch.device("cuda:0")
    print("[R2-Step1] Loading cached real/dev/test packs...", flush=True)

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"]
    s_df, sb_df, sv5_df = dev_cache["s_df"], dev_cache["sb_df"], dev_cache["sv5_df"]
    mod_df = dev_cache["mod_df"]
    splits = dev_cache["splits"]

    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        zv_r1 = f["z_v"][:]
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        hm_m = (sp2 == "HarmonySet")
        tv_m = (sp2 == "TalkVid")
        zv_hm = f["z_v"][hm_m]
        zv_tv_raw = f["z_v"][tv_m]
        ast_tv_raw = f["ast32"][tv_m]
        pa_tv_raw = f["phys_aud"][tv_m]
    with h5py.File(f"{feat_dir}/train_legacy_fake_balanced4.h5", "r") as f:
        zv_df_raw = f["z_v"][:]

    n_r1, n_hm = len(zv_r1), len(zv_hm)
    tv_test_local = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
    zv_tv_safe = zv_tv_raw.copy()
    zv_tv_safe[tv_test_local] = 0.0
    zv_all = np.concatenate([zv_r1, zv_hm, zv_tv_safe], axis=0)
    del zv_r1, zv_hm, zv_tv_safe

    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_tv_safe = {k: v.copy() for k, v in art_tv_all.items()}
    for k in art_tv_safe:
        art_tv_safe[k][tv_test_local] = 0
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_safe[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    b_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    b_tv_zp = b_tv["za_proj64"].copy()
    b_tv_zp[tv_test_local] = 0
    t25_p2 = build_cmvn_articulatory_tensors(art_p2, {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)})
    g_talk_p2, w_fov_p2 = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])

    art_df = dict(np.load(f"{feat_dir}/train_legacy_balanced4_art25.npz"))
    b_df_full = dict(np.load(f"{feat_dir}/train_legacy_balanced4_surgical_dirB.npz"))
    t25_df = build_cmvn_articulatory_tensors(art_df, b_df_full)
    g_talk_df, w_fov_df = compute_talking_and_fov_gates(art_df, sv5_df["mc_X"])

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    vg_fit_g = splits["vg_fit"]
    gh_idx_g = np.where(src_r1 == "GreatestHits")[0]

    hm_fit_l, hm_cal_l = hm_fit_g - n_r1, hm_cal_g - n_r1
    tv_fit_l, tv_cal_l = tv_fit_g - n_r1, tv_cal_g - n_r1
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    idx_world_fit_with_gh = np.sort(np.concatenate([gh_idx_g, vg_fit_g, hm_fit_g]))
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, tv_fit_g]))
    idx_mix_cal_g = np.sort(np.concatenate([hm_cal_g, tv_cal_g]))
    idx_mix_cal_l = np.sort(np.concatenate([hm_cal_l, tv_cal_l]))

    fit_cand_l = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = fit_cand_l[g_talk_p2[fit_cand_l] >= 0.35]
    cal_cand_l = np.sort(np.concatenate([tv_cal_l, hm_cal_l]))
    talk_cal_l = cal_cand_l[g_talk_p2[cal_cand_l] >= 0.45]

    def _prep_test_pack(h5_p, ast_p, dirb_p, art_p, pb_p=None):
        with h5py.File(h5_p, "r") as f:
            zv = f["z_v"][:]
            pa = f["phys_aud"][:]
            y = f["label"][:].astype(np.int64) if "label" in f else np.zeros(len(zv), dtype=np.int64)
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]]) if "modality_type" in f else np.array(["real_real"] * len(zv))
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]]) if "source" in f else np.array(["ext"] * len(zv))
            ast = np.load(ast_p) if ast_p is not None else f["ast32"][:]
        bp = dict(np.load(dirb_p))
        ap = dict(np.load(art_p))
        pb = dict(np.load(pb_p)) if pb_p is not None else None
        sd = extract_rich_world_features(zv, ast, pa)
        sb = build_surgical_dirB_tensors(zv, ast, pa, bp)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        t25 = build_cmvn_articulatory_tensors(ap, bp)
        gt, wf = compute_talking_and_fov_gates(ap, sv5["mc_X"])
        return {"zv": zv, "y": y, "mods": mods, "srcs": srcs, "bp": bp, "ap": ap, "pb": pb, "sd": sd, "sb": sb, "sv5": sv5, "t25": t25, "gt": gt, "wf": wf}

    te_std = _prep_test_pack(f"{feat_dir}/test_mvad.h5", f"{feat_dir}/test_mvad_ast32.npy", f"{feat_dir}/test_mvad_surgical_dirB.npz", f"{feat_dir}/test_mvad_art25.npz", f"{feat_dir}/test_mvad_public_baselines.npz")
    te_crf = _prep_test_pack(f"{feat_dir}/test_mvad_crf23.h5", f"{feat_dir}/test_mvad_crf23_ast32.npy", f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz", f"{feat_dir}/test_mvad_crf23_art25.npz", f"{feat_dir}/test_mvad_crf23_public_baselines.npz")
    pb_val = dict(np.load(f"{feat_dir}/hm_val_public_baselines.npz"))

    unseen_specs = [
        ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
        ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
        ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 70),
        ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
        ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
        ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 22),
    ]
    unseen_items = []
    for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs):
        ps = fetch_remote_zip_subset(zp, os.path.join(root, "data", "cross_unseen2026", sn), max_files=cnt, seed=8100 + idx_u)
        for p in ps:
            if safe_video_duration(p) >= 1.5:
                unseen_items.append({"path": p, "label": lb, "modality_type": mt, "source": sn})
    te_unseen = _prep_test_pack(f"{feat_dir}/cross_unseen2026_base.h5", None, f"{feat_dir}/cross_unseen2026_dirB.npz", f"{feat_dir}/cross_unseen2026_art25.npz", f"{feat_dir}/cross_unseen2026_pb.npz")
    te_unseen["y"] = np.array([it["label"] for it in unseen_items], dtype=np.int64)
    te_unseen["mods"] = np.array([it["modality_type"] for it in unseen_items])
    te_unseen["srcs"] = np.array([it["source"] for it in unseen_items])

    lav_items = unpack_lavdf_subset(os.path.join(root, "data", "lavdf_raw"), os.path.join(root, "data", "lavdf_videos"), per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    parent_ids_np = np.array(parent_ids, dtype=np.int64)
    y_lav = np.array([it["label"] for it in lav_items], dtype=np.int64)
    lav_real_first_win = np.array([int(np.where(parent_ids_np == vi)[0][0]) for vi in np.where(y_lav == 0)[0]], dtype=np.int64)
    te_lav = _prep_test_pack(f"{feat_dir}/cross_lavdf_win_base.h5", None, f"{feat_dir}/cross_lavdf_win_dirB.npz", f"{feat_dir}/cross_lavdf_win_art25.npz", None)

    b_tv_test = {k: b_tv[k][tv_test_local] for k in b_tv}
    art_tv_test = {k: art_tv_all[k][tv_test_local] for k in art_tv_all}
    sv5_tv_t = extract_mc3d_and_multihorizon_v5(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local], b_tv_test)
    gt_tv_t, wf_tv_t = compute_talking_and_fov_gates(art_tv_test, sv5_tv_t["mc_X"])
    tv_test_pack = {
        "zv": zv_tv_raw[tv_test_local], "bp": b_tv_test, "ap": art_tv_test,
        "sd": extract_rich_world_features(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local]),
        "sb": build_surgical_dirB_tensors(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local], b_tv_test),
        "sv5": sv5_tv_t, "t25": build_cmvn_articulatory_tensors(art_tv_test, b_tv_test), "gt": gt_tv_t, "wf": wf_tv_t,
    }
    df_pack = {"zv": zv_df_raw, "bp": b_df_full, "ap": art_df, "sd": s_df, "sb": sb_df, "sv5": sv5_df, "t25": t25_df, "gt": g_talk_df, "wf": w_fov_df}

    def _make_p2_pack(g_idx: np.ndarray, l_idx: np.ndarray):
        return {
            "zv": zv_all[g_idx],
            "ap": {k: v[l_idx] for k, v in art_p2.items()},
            "bp": {"w2v_vec": sb_all["w2v_vec"][g_idx].numpy()},
            "sd": {k: (v[g_idx] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()},
            "sb": {k: v[g_idx] for k, v in sb_all.items()},
            "sv5": {k: v[g_idx] for k, v in sv5_all.items()},
            "t25": {k: v[l_idx] for k, v in t25_p2.items()},
            "gt": g_talk_p2[l_idx], "wf": w_fov_p2[l_idx],
        }

    hm_cal_pack = _make_p2_pack(hm_cal_g, hm_cal_l)
    tv_cal_pack = _make_p2_pack(tv_cal_g, tv_cal_l)
    mix_cal_pack = _make_p2_pack(idx_mix_cal_g, idx_mix_cal_l)
    talk_cal_pack = _make_p2_pack(n_r1 + talk_cal_l, talk_cal_l)

    # -------------------------------------------------------------------------
    # Inspect Observable Face/Speech/FOV Regime Stats across all datasets!
    # -------------------------------------------------------------------------
    print("\n=== [0] Observable Face / Speech / FOV Regime Statistics ===", flush=True)
    humo_m = (te_unseen["srcs"] == "HumoSet_Real")
    for name, ap_d, gt_v, wf_v in [
        ("Harmony_Cal (250)", hm_cal_pack["ap"], hm_cal_pack["gt"], hm_cal_pack["wf"]),
        ("TalkVid_Cal (250)", tv_cal_pack["ap"], tv_cal_pack["gt"], tv_cal_pack["wf"]),
        ("MVAD_UGC_Real (500)", {k: v[te_std["y"] == 0] for k, v in te_std["ap"].items()}, te_std["gt"][te_std["y"] == 0], te_std["wf"][te_std["y"] == 0]),
        ("TalkVid_Test (300)", tv_test_pack["ap"], tv_test_pack["gt"], tv_test_pack["wf"]),
        ("HuMoSet_Real (200)", {k: v[humo_m] for k, v in te_unseen["ap"].items()}, te_unseen["gt"][humo_m], te_unseen["wf"][humo_m]),
        ("LAV-DF_Real (160)", {k: v[lav_real_first_win] for k, v in te_lav["ap"].items()}, te_lav["gt"][lav_real_first_win], te_lav["wf"][lav_real_first_win]),
        ("MVAD_F-R_Fake (240)", {k: v[te_std["mods"] == "fake_real"] for k, v in te_std["ap"].items()}, te_std["gt"][te_std["mods"] == "fake_real"], te_std["wf"][te_std["mods"] == "fake_real"]),
    ]:
        fdr = ap_d["face_det_rate"]
        far = ap_d["face_area_ratio"]
        vr = ap_d["voiced_ratio25"]
        print(f"  {name:22s}: det>=0.5={100*(fdr>=0.5).mean():5.1f}% | area_med={np.median(far):.3f} | voiced_med={np.median(vr):.2f} | g_talk>=0.35={100*(gt_v>=0.35).mean():5.1f}% | w_fov_med={np.median(wf_v):.2f}", flush=True)

    # -------------------------------------------------------------------------
    # Fit Subspaces (including Portrait-Specific Subspaces on `tv_fit`!)
    # -------------------------------------------------------------------------
    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dl, sd_dl, P_dl = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        yv_r = (0.5 * s_all["vg32"] + 0.5 * s_all["vkin32"]).cuda()
        ya_r = s_all["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_r[idx_open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_r[idx_open_fit].reshape(-1, 776), k=128)
        yv_all_w = apply_whitener(yv_r, mu_vt, sd_vt, P_vt).cpu()
        ya_all_w = apply_whitener(ya_r, mu_at, sd_at, P_at).cpu()
        del yv_r, ya_r

        mu_d3t, sd_d3t, P_d3t = fit_whitener(sb_all["d3d_raw"][idx_open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(sb_all["a32_raw"][idx_open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(sb_all["v50_raw"][idx_open_fit].cuda().reshape(-1, 108), k=64)
        yd_all_w = apply_whitener(sb_all["d3d_raw"].cuda(), mu_d3t, sd_d3t, P_d3t).cpu()
        ya3_all_w = apply_whitener(sb_all["a32_raw"].cuda(), mu_a3t, sd_a3t, P_a3t).cpu()
        yv5_all_w = apply_whitener(sb_all["v50_raw"].cuda(), mu_v5t, sd_v5t, P_v5t).cpu()

        xd3_mu = sb_all["x_d3d"][idx_open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = sb_all["x_d3d"][idx_open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = sb_all["x_a50"][idx_open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = sb_all["x_a50"][idx_open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

        xv25_mu = t25_p2["xv_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
        xv25_sd = t25_p2["xv_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
        xa25_mu = t25_p2["xa_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
        xa25_sd = t25_p2["xa_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
        mu_vy25, sd_vy25, P_vy25 = fit_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].cuda().reshape(-1, 144), k=96)
        mu_ay25, sd_ay25, P_ay25 = fit_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].cuda().reshape(-1, 128), k=96)

        st_open_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_open_fit], dim=-1), F.normalize(s_all["a_static"][idx_open_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_port_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][tv_fit_g], dim=-1), F.normalize(s_all["a_static"][tv_fit_g], dim=-1)], dim=-1).cuda(), dim=-1)

    pv_hm = fit_single_pca_model(s_all["v_vec"][hm_fit_g], 128)
    pv_op = fit_single_pca_model(s_all["v_vec"][idx_open_fit], 128)
    pv_tv = fit_single_pca_model(s_all["v_vec"][tv_fit_g], 96)
    pa_hm = fit_single_pca_model(s_all["a_vec"][hm_fit_g], 128)
    pa_op = fit_single_pca_model(s_all["a_vec"][idx_open_fit], 128)
    pa_tv = fit_single_pca_model(s_all["a_vec"][tv_fit_g], 96)
    ppa_hm = fit_single_pca_model(s_all["pa_vec"][hm_fit_g], 20)
    ppa_tv = fit_single_pca_model(s_all["pa_vec"][tv_fit_g], 20)
    pd_hm = fit_single_pca_model(sb_all["d_lat_vec"][hm_fit_g], 128)
    pd_op = fit_single_pca_model(sb_all["d_lat_vec"][idx_open_fit], 128)
    pd_tv = fit_single_pca_model(sb_all["d_lat_vec"][tv_fit_g], 96)
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)
    mc_ridge_op = fit_ridge_np(sv5_all["mc_X"][idx_open_fit], sv5_all["mc_Y"][idx_open_fit], alpha=10.0)

    def _mk_j(sd_d):
        return torch.cat([
            apply_whitener(sd_d["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu(),
            apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu(),
            sd_d["pa_vec"], sd_d["av_sync"],
        ], dim=-1)

    def _mk_j3(sb_d, sd_d):
        return torch.cat([
            apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu(),
            sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"],
            apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64],
        ], dim=-1)

    pj_hm = fit_single_pca_model(_mk_j(s_all)[hm_fit_g], 80)
    pj3_hm = fit_single_pca_model(_mk_j3(sb_all, s_all)[hm_fit_g], 72)
    pmhgv_hm = fit_single_pca_model(sv5_all["mh_gv"][hm_fit_g], 128)
    pw_hm = fit_single_pca_model(sb_all["w2v_vec"][hm_fit_g], 128)
    pw_op = fit_single_pca_model(sb_all["w2v_vec"][idx_open_fit], 128)
    pw_tv = fit_single_pca_model(sb_all["w2v_vec"][tv_fit_g], 96)

    # Full-Dimensional Ridge State-Space World Predictor Check (R2-M3 diagnostic!)
    print("\n=== [1] Testing Full-Dimensional Ridge Linear Predictive World Model ===", flush=True)
    with torch.no_grad():
        vg_tr = F.normalize(s_all["vg32"][idx_open_fit].cuda(), dim=-1)  # [N, 32, 1024]
        za_tr = F.normalize(s_all["za32"][idx_open_fit, :, :768].cuda(), dim=-1)  # [N, 32, 768]
        # Predict [vg_{t+1}, za_{t+1}] from [vg_t, vg_t - vg_{t-1}, za_t, za_t - za_{t-1}]
        dv_tr = vg_tr[:, 1:-1] - vg_tr[:, :-2]
        da_tr = za_tr[:, 1:-1] - za_tr[:, :-2]
        X_dyn = torch.cat([vg_tr[:, 1:-1], dv_tr, za_tr[:, 1:-1], da_tr], dim=-1).reshape(-1, 1024 * 2 + 768 * 2)
        Y_dyn = torch.cat([vg_tr[:, 2:], za_tr[:, 2:]], dim=-1).reshape(-1, 1024 + 768)
        D_in = X_dyn.shape[1]
        W_ss = torch.linalg.solve(X_dyn.T @ X_dyn + 50.0 * torch.eye(D_in, device=device), X_dyn.T @ Y_dyn)
        del vg_tr, za_tr, dv_tr, da_tr, X_dyn, Y_dyn

        def _eval_ridge_world(sd_d):
            vg = F.normalize(sd_d["vg32"].cuda(), dim=-1)
            za = F.normalize(sd_d["za32"][:, :, :768].cuda(), dim=-1)
            dv = vg[:, 1:-1] - vg[:, :-2]
            da = za[:, 1:-1] - za[:, :-2]
            Xq = torch.cat([vg[:, 1:-1], dv, za[:, 1:-1], da], dim=-1)
            Yp = Xq @ W_ss
            err_v = (Yp[:, :, :1024] - vg[:, 2:]).pow(2).sum(dim=-1).mean(dim=-1).cpu().numpy()
            err_a = (Yp[:, :, 1024:] - za[:, 2:]).pow(2).sum(dim=-1).mean(dim=-1).cpu().numpy()
            return err_v, err_a

        rw_v_hc, rw_a_hc = _eval_ridge_world(hm_cal_pack["sd"])
        rw_v_st, rw_a_st = _eval_ridge_world(te_std["sd"])
        s_ridge_world = np.sqrt(
            softplus_np(robust_z1(rw_v_hc, rw_v_st), 1.5)**2
            + softplus_np(robust_z2(rw_v_hc, rw_v_st), 1.5)**2
            + softplus_np(robust_z1(rw_a_hc, rw_a_st), 1.5)**2
            + softplus_np(robust_z2(rw_a_hc, rw_a_st), 1.5)**2
        )
        print("  Standalone Full-Dim Ridge Predictive World Model on MVAD:", eval_mvad_quads(te_std["y"], te_std["mods"], s_ridge_world), flush=True)

    # Precompute deterministic statistical features for all packs
    def _eval_det(pack_d):
        sd_d, sb_d, sv5_d, t25_d, ap_d = pack_d["sd"], pack_d["sb"], pack_d["sv5"], pack_d["t25"], pack_d["ap"]
        rv_h, mv_h = eval_single_pca_raw(pv_hm, sd_d["v_vec"])
        rv_o, _ = eval_single_pca_raw(pv_op, sd_d["v_vec"])
        rv_t, mv_t = eval_single_pca_raw(pv_tv, sd_d["v_vec"])
        ra_h, ma_h = eval_single_pca_raw(pa_hm, sd_d["a_vec"])
        ra_o, _ = eval_single_pca_raw(pa_op, sd_d["a_vec"])
        ra_t, ma_t = eval_single_pca_raw(pa_tv, sd_d["a_vec"])
        rpa, _ = eval_single_pca_raw(ppa_hm, sd_d["pa_vec"])
        rpa_t, _ = eval_single_pca_raw(ppa_tv, sd_d["pa_vec"])
        rj, _ = eval_single_pca_raw(pj_hm, _mk_j(sd_d))
        rd_h, _ = eval_single_pca_raw(pd_hm, sb_d["d_lat_vec"])
        rd_o, _ = eval_single_pca_raw(pd_op, sb_d["d_lat_vec"])
        rd_t, _ = eval_single_pca_raw(pd_tv, sb_d["d_lat_vec"])
        rj3, _ = eval_single_pca_raw(pj3_hm, _mk_j3(sb_d, sd_d))
        rmhgv, mmhgv = eval_single_pca_raw(pmhgv_hm, sv5_d["mh_gv"])
        rw_h, mw_h = eval_single_pca_raw(pw_hm, sb_d["w2v_vec"])
        rw_o, _ = eval_single_pca_raw(pw_op, sb_d["w2v_vec"])
        rw_t, mw_t = eval_single_pca_raw(pw_tv, sb_d["w2v_vec"])
        mcr_f = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        mcr_o = predict_ridge_np(sv5_d["mc_X"], mc_ridge_op) - sv5_d["mc_Y"]
        rk25, mk25 = eval_single_pca_raw(p_vkin25, t25_d["vkin25_vec"])
        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn_op = (1.0 - torch.topk(st_q @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            knn_fl = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            knn_pt = (1.0 - torch.topk(st_q @ st_port_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        return {
            "rv_h": rv_h, "mv_h": mv_h, "rv_o": rv_o, "rv_t": rv_t, "mv_t": mv_t,
            "ra_h": ra_h, "ma_h": ma_h, "ra_o": ra_o, "ra_t": ra_t, "ma_t": ma_t,
            "rpa": rpa, "rpa_t": rpa_t, "rj": rj,
            "rd_h": rd_h, "rd_o": rd_o, "rd_t": rd_t, "rj3": rj3,
            "rmhgv": rmhgv, "mmhgv": mmhgv,
            "rw_h": rw_h, "mw_h": mw_h, "rw_o": rw_o, "rw_t": rw_t, "mw_t": mw_t,
            "vd_coh": -sb_d["d_av_sync"][:, 7].numpy(),
            "act_dov": -sv5_d["mc_aux"][:, 2],
            "fg_dov": -sv5_d["mc_aux"][:, 3],
            "periph_v": sb_d["bio_50hz"][:, 14].numpy(),
            "sharp50": sb_d["bio_50hz"][:, 8].numpy(),
            "mcr_f": mcr_f, "mcr_o": mcr_o, "rk25": rk25, "mk25": mk25, "bs25": t25_d["bio25_scalars"].numpy(),
            "curv_g": np.asarray(sd_d["curv_g"]), "curv_p": np.asarray(sd_d["curv_p"]),
            "av_sync1": sd_d["av_sync"][:, 1].numpy(),
            "knn_op": knn_op, "knn_fl": knn_fl, "knn_pt": knn_pt,
            "gt": pack_d["gt"], "wf": pack_d["wf"],
            "fdr": ap_d["face_det_rate"], "far": ap_d["face_area_ratio"], "vr": ap_d["voiced_ratio25"],
        }

    det_packs = {
        "hm_cal": _eval_det(hm_cal_pack),
        "tv_cal": _eval_det(tv_cal_pack),
        "mix_cal": _eval_det(mix_cal_pack),
        "talk_cal": _eval_det(talk_cal_pack),
        "df": _eval_det(df_pack),
        "std": _eval_det(te_std),
        "crf": _eval_det(te_crf),
        "tv": _eval_det(tv_test_pack),
        "unseen": _eval_det(te_unseen),
        "lav": _eval_det(te_lav),
    }

    # Train Seed 3072 Neural Heads ONCE (takes ~60s) so we can do exact WITH vs WITHOUT neural ablations!
    print("\n=== [2] Training Seed 3072 Neural Heads for Exact With/Without Ablations ===", flush=True)
    torch.manual_seed(3072)
    np.random.seed(3072)
    fit_idx = idx_world_fit_with_gh
    dl_v3_n = len(fit_idx)
    v3_m = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    zv_fit_gpu = torch.from_numpy(zv_all[fit_idx]).to(device)
    za_fit_gpu = s_all["za32"][fit_idx].to(device)
    yv_fit_gpu = yv_all_w[fit_idx].to(device)
    ya_fit_gpu = ya_all_w[fit_idx].to(device)
    opt3 = torch.optim.AdamW(v3_m.parameters(), lr=3.5e-4, weight_decay=1e-4)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=20)
    v3_m.train()
    for _ in range(20):
        perm3 = torch.randperm(dl_v3_n, device=device)
        for b0 in range(0, dl_v3_n, 64):
            bi = perm3[b0 : b0 + 64]
            opt3.zero_grad(set_to_none=True)
            zvb = zv_fit_gpu[bi].float()
            zab, yvb, yab = za_fit_gpu[bi], yv_fit_gpu[bi], ya_fit_gpu[bi]
            T = zvb.shape[1]
            dz4 = torch.zeros_like(zvb); dz4[:, 1:] = zvb[:, 1:] - zvb[:, :-1]; dz4[:, 0] = dz4[:, 1]
            d2z4 = torch.zeros_like(zvb); d2z4[:, 1:-1] = zvb[:, 2:] - 2 * zvb[:, 1:-1] + zvb[:, :-2]
            vs = v3_m.v_state_enc(zvb)
            vk = v3_m.v_kin_enc(torch.cat([dz4, d2z4], dim=-1))
            ac = F.layer_norm(v3_m.a_ctx_enc(zab), (v3_m.latent_dim,))
            vg_l = F.layer_norm(vs.mean(dim=2), (v3_m.latent_dim,))
            da = torch.zeros_like(ac); da[:, 1:] = ac[:, 1:] - ac[:, :-1]
            attn = F.softmax((v3_m.q_proj(ac + da).unsqueeze(2) * v3_m.k_proj(vs + vk)).sum(-1) / math.sqrt(v3_m.latent_dim), dim=-1)
            vc = F.layer_norm((attn.unsqueeze(-1) * v3_m.v_proj(vk + vs)).sum(2), (v3_m.latent_dim,))
            hv2a = v3_m.v2a_net(vg_l + vc + v3_m.pos_emb)
            ha2v = v3_m.a2v_net(ac + v3_m.pos_emb)
            cm = nn.Transformer.generate_square_subsequent_mask(T - 1, device=device)
            hv2v = v3_m.v2v_net(vg_l[:, :-1] + vc[:, :-1] + v3_m.pos_emb[:, :-1], mask=cm)
            def _lh(mp, lp, tp):
                lc = torch.clamp(lp, -4.0, 4.0)
                return ((mp - tp).pow(2) * torch.exp(-lc) + lc).mean()
            loss = _lh(v3_m.v2v_mu(hv2v), v3_m.v2v_logvar(hv2v), yvb[:, 1:]) + _lh(v3_m.v2a_mu(hv2a), v3_m.v2a_logvar(hv2a), yab) + _lh(v3_m.a2v_mu(ha2v), v3_m.a2v_logvar(ha2v), yvb) + 0.025 * (v3_m.sigreg(vg_l) + v3_m.sigreg(ac))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v3_m.parameters(), 1.0)
            opt3.step()
        sch3.step()
    del zv_fit_gpu, za_fit_gpu
    v3_m.eval()

    mh_m = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    yd_fit_gpu = yd_all_w[fit_idx].to(device)
    opt_mh = torch.optim.AdamW(mh_m.parameters(), lr=4e-4, weight_decay=1e-4)
    mh_m.train()
    for _ in range(16):
        perm_m = torch.randperm(dl_v3_n, device=device)
        for b0 in range(0, dl_v3_n, 64):
            bi = perm_m[b0 : b0 + 64]
            opt_mh.zero_grad(set_to_none=True)
            om = mh_m(yv_fit_gpu[bi], ya_fit_gpu[bi], yd_fit_gpu[bi])
            om["loss"].backward()
            torch.nn.utils.clip_grad_norm_(mh_m.parameters(), 1.0)
            opt_mh.step()
    del yv_fit_gpu, ya_fit_gpu
    mh_m.eval()

    pr_m = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    xd_fit_gpu = ((sb_all["x_d3d"][fit_idx] - xd3_mu) / xd3_sd).to(device)
    ya3_fit_gpu = ya3_all_w[fit_idx].to(device)
    xa5_fit_gpu = ((sb_all["x_a50"][fit_idx] - xa5_mu) / xa5_sd).to(device)
    yv5_fit_gpu = yv5_all_w[fit_idx].to(device)
    opt_pr = torch.optim.AdamW(pr_m.parameters(), lr=4e-4, weight_decay=1e-4)
    pr_m.train()
    for _ in range(16):
        perm_p = torch.randperm(dl_v3_n, device=device)
        for b0 in range(0, dl_v3_n, 64):
            bi = perm_p[b0 : b0 + 64]
            opt_pr.zero_grad(set_to_none=True)
            ob = pr_m(xd_fit_gpu[bi], yd_fit_gpu[bi], ya3_fit_gpu[bi], xa5_fit_gpu[bi], yv5_fit_gpu[bi])
            ob["loss"].backward()
            opt_pr.step()
    del xd_fit_gpu, yd_fit_gpu, ya3_fit_gpu, xa5_fit_gpu, yv5_fit_gpu
    pr_m.eval()

    a25_m = ArticulatorySyncWorldNet25(v_in=398, a_in=256, v_tgt_dim=96, a_tgt_dim=96, sync_dim=128, lat_dim=192).to(device)
    xv25_tr = ((t25_p2["xv_25"][talk_fit_l] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0).to(device)
    xa25_tr = ((t25_p2["xa_25"][talk_fit_l] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0).to(device)
    yv25_tr = apply_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].cuda(), mu_vy25, sd_vy25, P_vy25)
    ya25_tr = apply_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].cuda(), mu_ay25, sd_ay25, P_ay25)
    sp25_tr = t25_p2["sp_active"][talk_fit_l].to(device)
    opt25 = torch.optim.AdamW(a25_m.parameters(), lr=4e-4, weight_decay=2e-4)
    sch25 = torch.optim.lr_scheduler.CosineAnnealingLR(opt25, T_max=35)
    a25_m.train()
    n_t25 = len(talk_fit_l)
    for _ in range(35):
        perm = torch.randperm(n_t25, device=device)
        for bi in range(0, n_t25, 64):
            sl = perm[bi : bi + 64]
            opt25.zero_grad(set_to_none=True)
            xvb_g = F.dropout(xv25_tr[sl] + 0.05 * torch.randn_like(xv25_tr[sl]), p=0.08, training=True)
            xab_g = F.dropout(xa25_tr[sl] + 0.05 * torch.randn_like(xa25_tr[sl]), p=0.08, training=True)
            ls = a25_m.forward_train(xvb_g, xab_g, yv25_tr[sl], ya25_tr[sl], sp25_tr[sl])
            ls.backward()
            torch.nn.utils.clip_grad_norm_(a25_m.parameters(), 1.0)
            opt25.step()
        sch25.step()
    a25_m.eval()

    @torch.no_grad()
    def _infer_ns(pack_d):
        sd_d, sb_d, t25_d = pack_d["sd"], pack_d["sb"], pack_d["t25"]
        n = len(pack_d["zv"])
        acc: Dict[str, list] = {}
        for i in range(0, n, 64):
            zvb = torch.from_numpy(pack_d["zv"][i : i + 64]).to(device, dtype=torch.float32)
            zab = sd_d["za32"][i : i + 64].to(device)
            yvb = apply_whitener(0.5 * sd_d["vg32"][i : i + 64].to(device) + 0.5 * sd_d["vkin32"][i : i + 64].to(device), mu_vt, sd_vt, P_vt)
            yab = apply_whitener(zab, mu_at, sd_at, P_at)
            ydb = apply_whitener(sb_d["d3d_raw"][i : i + 64].to(device), mu_d3t, sd_d3t, P_d3t)

            T = zvb.shape[1]
            dz4 = torch.zeros_like(zvb); dz4[:, 1:] = zvb[:, 1:] - zvb[:, :-1]; dz4[:, 0] = dz4[:, 1]
            d2z4 = torch.zeros_like(zvb); d2z4[:, 1:-1] = zvb[:, 2:] - 2 * zvb[:, 1:-1] + zvb[:, :-2]
            vs = v3_m.v_state_enc(zvb)
            vk = v3_m.v_kin_enc(torch.cat([dz4, d2z4], dim=-1))
            ac = F.layer_norm(v3_m.a_ctx_enc(zab), (v3_m.latent_dim,))
            vg_l = F.layer_norm(vs.mean(dim=2), (v3_m.latent_dim,))
            da = torch.zeros_like(ac); da[:, 1:] = ac[:, 1:] - ac[:, :-1]
            attn = F.softmax((v3_m.q_proj(ac + da).unsqueeze(2) * v3_m.k_proj(vs + vk)).sum(-1) / math.sqrt(v3_m.latent_dim), dim=-1)
            vc = F.layer_norm((attn.unsqueeze(-1) * v3_m.v_proj(vk + vs)).sum(2), (v3_m.latent_dim,))
            hv2a = v3_m.v2a_net(vg_l + vc + v3_m.pos_emb)
            ha2v = v3_m.a2v_net(ac + v3_m.pos_emb)
            cm = nn.Transformer.generate_square_subsequent_mask(T - 1, device=device)
            hv2v = v3_m.v2v_net(vg_l[:, :-1] + vc[:, :-1] + v3_m.pos_emb[:, :-1], mask=cm)
            def _sh(m, l, tg): return ((m - tg).pow(2) * torch.exp(-torch.clamp(l, -4.0, 4.0))).mean(dim=(1, 2))
            acc.setdefault("s_v2v", []).append(_sh(v3_m.v2v_mu(hv2v), v3_m.v2v_logvar(hv2v), yvb[:, 1:]).cpu().numpy())
            acc.setdefault("s_v2a", []).append(_sh(v3_m.v2a_mu(hv2a), v3_m.v2a_logvar(hv2a), yab).cpu().numpy())
            acc.setdefault("s_a2v", []).append(_sh(v3_m.a2v_mu(ha2v), v3_m.a2v_logvar(ha2v), yvb).cpu().numpy())

            xd = ((sb_d["x_d3d"][i : i + 64] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb_d["a32_raw"][i : i + 64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb_d["x_a50"][i : i + 64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb_d["v50_raw"][i : i + 64].to(device), mu_v5t, sd_v5t, P_v5t)
            acc.setdefault("s_d2a", []).append(pr_m(xd, ydb, ya3, xa5, yv5)["s_d2a"].cpu().numpy())

            om = mh_m(yvb, yab, ydb)
            acc.setdefault("sav_mh", []).append((0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            acc.setdefault("sv_mh", []).append((0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            acc.setdefault("ode_smooth", []).append((-om["roll_vs_direct"]).cpu().numpy())

            xv25 = ((t25_d["xv_25"][i : i + 64] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0).to(device)
            xa25 = ((t25_d["xa_25"][i : i + 64] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0).to(device)
            yv25 = apply_whitener(t25_d["yv_pred_tgt"][i : i + 64].to(device), mu_vy25, sd_vy25, P_vy25)
            ya25 = apply_whitener(t25_d["ya_pred_tgt"][i : i + 64].to(device), mu_ay25, sd_ay25, P_ay25)
            oa25 = a25_m.infer_forensics(xv25, xa25, yv25, ya25, t25_d["sp_active"][i : i + 64].to(device))
            for kk in ("avad25", "sync25_desync", "sync25_peak_def", "s_a2v_25", "s_v2a_25"):
                acc.setdefault(kk, []).append(oa25[kk].cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    ns_packs = {k: _infer_ns(pk) for k, pk in [
        ("hm_cal", hm_cal_pack), ("tv_cal", tv_cal_pack), ("mix_cal", mix_cal_pack), ("talk_cal", talk_cal_pack),
        ("df", df_pack), ("std", te_std), ("crf", te_crf), ("tv", tv_test_pack), ("unseen", te_unseen), ("lav", te_lav),
    ]}

    # =========================================================================
    # [3] R2-M3 CRITICAL ABLATION: WITH vs. WITHOUT Neural Predictors!
    # =========================================================================
    print("\n=== [3] R2-M3 Critical Ablation: Dropping Neural Prediction Heads ===", flush=True)
    def _build_branches(pk_name: str, use_macro_neural: bool = True, use_25_neural: bool = True, use_rg: bool = False):
        d = det_packs[pk_name]
        n = ns_packs[pk_name]
        dh, nh = det_packs["hm_cal"], ns_packs["hm_cal"]
        dtc, ntc = det_packs["talk_cal"], ns_packs["talk_cal"]
        z1 = rank_gauss_1s if use_rg else robust_z1
        z2 = rank_gauss_2s if use_rg else robust_z2

        # 25fps Articulatory Probe (`z_art25`)
        b25_c, bs25 = dtc["bs25"], d["bs25"]
        z_k25_c = 0.52 * z1(dtc["rk25"], dtc["rk25"]) + 0.18 * z2(dtc["mk25"], dtc["mk25"]) + 0.12 * z1(b25_c[:, 6] + b25_c[:, 7], b25_c[:, 6] + b25_c[:, 7]) + 0.10 * z1(-b25_c[:, 4], -b25_c[:, 4]) + 0.08 * z2(b25_c[:, 5], b25_c[:, 5])
        z_k25 = 0.52 * z1(dtc["rk25"], d["rk25"]) + 0.18 * z2(dtc["mk25"], d["mk25"]) + 0.12 * z1(b25_c[:, 6] + b25_c[:, 7], bs25[:, 6] + bs25[:, 7]) + 0.10 * z1(-b25_c[:, 4], -bs25[:, 4]) + 0.08 * z2(b25_c[:, 5], bs25[:, 5])
        if use_25_neural:
            z_w25_c = 0.80 * z1(ntc["s_a2v_25"], ntc["s_a2v_25"]) + 0.20 * z1(ntc["s_v2a_25"], ntc["s_v2a_25"])
            z_w25 = 0.80 * z1(ntc["s_a2v_25"], n["s_a2v_25"]) + 0.20 * z1(ntc["s_v2a_25"], n["s_v2a_25"])
            z_art_c = 0.42 * z_w25_c + 0.58 * z_k25_c
            z_art_q = 0.42 * z_w25 + 0.58 * z_k25
        else:
            z_art_c = z_k25_c
            z_art_q = z_k25
        z_art = z1(z_art_c, z_art_q)

        # Open-calibrated branches
        if use_macro_neural:
            B_vis_op = 0.44 * z1(dh["rv_h"], d["rv_h"]) + 0.18 * z1(dh["rv_o"], d["rv_o"]) + 0.18 * z2(dh["mv_h"], d["mv_h"]) + 0.14 * (0.6 * z1(dh["curv_g"], d["curv_g"]) + 0.4 * z1(dh["curv_p"], d["curv_p"])) + 0.06 * z1(nh["s_v2v"], n["s_v2v"])
            B_crs_op = 0.55 * z1(dh["rj"], d["rj"]) + 0.22 * z1(nh["s_v2a"], n["s_v2a"]) + 0.15 * z1(nh["s_a2v"], n["s_a2v"]) + 0.08 * z1(dh["av_sync1"], d["av_sync1"])
            S_3d_surf_op = 0.45 * z1(dh["rd_h"], d["rd_h"]) + 0.15 * z1(dh["rd_o"], d["rd_o"]) + 0.25 * z1(dh["rj3"], d["rj3"]) + 0.15 * z1(nh["s_d2a"], n["s_d2a"])
            B_mh_op = 0.35 * z1(nh["sav_mh"], n["sav_mh"]) + 0.25 * z1(dh["rmhgv"], d["rmhgv"]) + 0.15 * z2(dh["mmhgv"], d["mmhgv"]) + 0.15 * z1(nh["sv_mh"], n["sv_mh"]) + 0.10 * z1(nh["ode_smooth"], n["ode_smooth"])
        else:
            B_vis_op = 0.47 * z1(dh["rv_h"], d["rv_h"]) + 0.19 * z1(dh["rv_o"], d["rv_o"]) + 0.19 * z2(dh["mv_h"], d["mv_h"]) + 0.15 * (0.6 * z1(dh["curv_g"], d["curv_g"]) + 0.4 * z1(dh["curv_p"], d["curv_p"]))
            B_crs_op = 0.85 * z1(dh["rj"], d["rj"]) + 0.15 * z1(dh["av_sync1"], d["av_sync1"])
            S_3d_surf_op = 0.53 * z1(dh["rd_h"], d["rd_h"]) + 0.18 * z1(dh["rd_o"], d["rd_o"]) + 0.29 * z1(dh["rj3"], d["rj3"])
            B_mh_op = 0.625 * z1(dh["rmhgv"], d["rmhgv"]) + 0.375 * z2(dh["mmhgv"], d["mmhgv"])

        B_aud_op = 0.52 * z1(dh["ra_h"], d["ra_h"]) + 0.20 * z1(dh["ra_o"], d["ra_o"]) + 0.16 * z1(dh["rpa"], d["rpa"]) + 0.12 * z2(dh["ma_h"], d["ma_h"])
        z_mc_law_op = 0.45 * z1(dh["mcr_o"][:, 0], d["mcr_o"][:, 0]) + 0.35 * z1(dh["mcr_o"][:, 1], d["mcr_o"][:, 1]) + 0.20 * z1(dh["mcr_o"][:, 2], d["mcr_o"][:, 2])
        z_focal_op = 0.55 * z1(dh["act_dov"], d["act_dov"]) + 0.45 * z1(dh["fg_dov"], d["fg_dov"])
        z_par_mc3d_op = 0.48 * z_mc_law_op + 0.32 * z_focal_op + 0.20 * z1(dh["vd_coh"], d["vd_coh"])
        B_knn_op = z1(dh["knn_op"], d["knn_op"])
        S_50hz_phon_op = 0.50 * z1(dh["rw_h"], d["rw_h"]) + 0.20 * z1(dh["rw_o"], d["rw_o"]) + 0.30 * z2(dh["mw_h"], d["mw_h"])
        z_periph_rig_op = 0.65 * z2(dh["periph_v"], d["periph_v"]) + 0.35 * z2(dh["sharp50"], d["sharp50"])
        g_port_mc_op = 1.0 / (1.0 + np.exp(-np.clip(1.5 * (0.60 * z_focal_op + 0.40 * z_mc_law_op - 0.30), -15.0, 15.0)))
        S_50hz_gated_op = g_port_mc_op * softplus_np(S_50hz_phon_op, 1.5) + 0.55 * softplus_np(z_periph_rig_op, 1.5)

        S_modeA = np.sqrt((softplus_np(np.column_stack([B_vis_op, B_aud_op, B_crs_op, S_3d_surf_op, z_par_mc3d_op, B_mh_op, B_knn_op]), 1.5)**2).sum(axis=-1) + S_50hz_gated_op**2)
        return {
            "S_modeA": S_modeA,
            "z_art25": z_art,
            "B_vis_op": B_vis_op, "B_aud_op": B_aud_op, "B_crs_op": B_crs_op,
            "S_3d_surf_op": S_3d_surf_op, "z_par_mc3d_op": z_par_mc3d_op,
            "B_mh_op": B_mh_op, "B_knn_op": B_knn_op, "S_50hz_phon_op": S_50hz_phon_op,
        }

    for tag, m_n, a_n, rg_f in [
        ("Mode A (Full Neural, Med/IQR)", True, True, False),
        ("Mode A (NO Macro Neural, Med/IQR)", False, True, False),
        ("Mode A (ZERO Neural at all, Med/IQR)", False, False, False),
        ("Mode A (Full Neural, Rank-Gauss)", True, True, True),
        ("Mode A (ZERO Neural, Rank-Gauss)", False, False, True),
    ]:
        b_st = _build_branches("std", m_n, a_n, rg_f)
        b_cr = _build_branches("crf", m_n, a_n, rg_f)
        b_tv = _build_branches("tv", m_n, a_n, rg_f)
        hom_auc = compute_binary_metrics(np.r_[np.zeros(300), np.ones(240)], np.r_[b_tv["z_art25"], b_st["z_art25"][te_std["mods"] == "fake_real"]])["auroc"]
        print(f"  {tag:38s} -> MVAD={eval_mvad_quads(te_std['y'], te_std['mods'], b_st['S_modeA'])} | CRF={compute_binary_metrics(te_crf['y'], b_cr['S_modeA'])['auroc']:.2f}% | Homol_z_art25={hom_auc:.2f}%", flush=True)

    # =========================================================================
    # [4] R2-M1 & R2-M7: DESIGN & TEST UNIFIED SINGLE-CONFIG DETECTOR!
    # =========================================================================
    print("\n=== [4] R2-M1: Unified Single-Config Regime-Conditioned Detectors (1 Score, 1 Threshold!) ===", flush=True)
    # Observable regime variables (100% label-free!):
    #   - `is_port`: sustained face presence (`fdr >= 0.50`), which covers TalkVid, HuMoSet tripod speakers, LAV-DF close-ups, AND F-R avatars!
    #   - `is_tight`: tight face crop (`far >= 0.20`, e.g., LAV-DF 224x224 crops)
    # Let's check portrait score constructed from portrait-calibrated (`tv_cal`) + FOV-invariant branches!

    def _compute_unified_scores(use_macro_neural: bool = False, use_25_neural: bool = True, w_art: float = 1.25):
        # Reference packs:
        #   Open non-portrait ref: `hm_cal` clips where `fdr < 0.50`
        #   Medium/Wide portrait ref: `tv_cal` + `hm_cal` clips where `fdr >= 0.50` & `far < 0.22`
        #   Note: What if we calibrate Portrait branch coordinates on `tv_cal` (authentic talking portraits) + `wf`-gated visual/depth?
        dtv = det_packs["tv_cal"]
        dmix = det_packs["mix_cal"]
        dhm = det_packs["hm_cal"]
        ntv = ns_packs["tv_cal"]

        def _raw_open_and_port(pk_name: str):
            d = det_packs[pk_name]
            n = ns_packs[pk_name]
            b = _build_branches(pk_name, use_macro_neural=use_macro_neural, use_25_neural=use_25_neural, use_rg=True)

            # 1) Open-scene score (for clips WITHOUT a sustained face, `fdr < 0.50`):
            #    Uses pure open-world branches (excluding portrait-framing shortcuts `z_focal_op` if desired, or standard open branches)
            s_open_raw = b["S_modeA"]

            # 2) Portrait-safe score (for clips WITH a sustained face, `fdr >= 0.50`):
            #    Every component is calibrated on `tv_cal` (authentic portraits) and gated by `wf` when tight-cropped (`LAV-DF`),
            #    so BOTH tight crops (`LAV-DF`) AND tripod portraits (`HuMoSet`, `TalkVid`) have benign null behavior!
            wf = d["wf"]
            gt = d["gt"]
            # Audio + 50Hz phonetic consistency (100% FOV-invariant, catches R-F & F-F on faces!)
            z_aud_p = 0.50 * rank_gauss_1s(dtv["ra_t"], d["ra_t"]) + 0.30 * rank_gauss_1s(dtv["rpa_t"], d["rpa_t"]) + 0.20 * rank_gauss_2s(dtv["ma_t"], d["ma_t"])
            z_ph50_p = 0.65 * rank_gauss_1s(dtv["rw_t"], d["rw_t"]) + 0.35 * rank_gauss_2s(dtv["mw_t"], d["mw_t"])
            # Visual temporal dynamics + MC-3D conditioned law (calibrated on `tv_cal`, damped by `wf` on tight 224x224 crops!)
            z_vis_p = wf * (0.55 * rank_gauss_1s(dtv["rv_t"], d["rv_t"]) + 0.25 * rank_gauss_2s(dtv["mv_t"], d["mv_t"])) + 0.20 * (
                0.6 * rank_gauss_1s(dtv["curv_g"], d["curv_g"]) + 0.4 * rank_gauss_1s(dtv["curv_p"], d["curv_p"])
            )
            z_mc_p = wf * (
                0.50 * rank_gauss_1s(dtv["mcr_f"][:, 0], d["mcr_f"][:, 0])
                + 0.35 * rank_gauss_1s(dtv["mcr_f"][:, 1], d["mcr_f"][:, 1])
                + 0.15 * rank_gauss_1s(dtv["rd_t"], d["rd_t"])
            )
            z_knn_p = wf * rank_gauss_1s(dtv["knn_fl"], d["knn_fl"])
            # 25fps Articulatory Mouth-Jaw-Speech World+Kinematic Probe (`b["z_art25"]`, calibrated on `talk_cal`!)
            z_art_p = gt * b["z_art25"]

            # Effective-DoF normalized Softplus Euclidean norm so tight crops (`wf ~ 0.13`) and medium portraits (`wf ~ 0.9`) share the SAME scale!
            num_sq = (
                (w_art * softplus_np(z_art_p, 1.5))**2
                + softplus_np(z_aud_p, 1.5)**2
                + (0.75 * softplus_np(z_ph50_p, 1.5))**2
                + softplus_np(z_vis_p, 1.5)**2
                + (0.75 * softplus_np(z_mc_p, 1.5))**2
                + (0.65 * softplus_np(z_knn_p, 1.5))**2
            )
            dof_p = (w_art * gt)**2 + 1.0**2 + 0.75**2 + (0.80 * wf + 0.20)**2 + (0.75 * wf)**2 + (0.65 * wf)**2
            s_port_raw = np.sqrt(num_sq / np.maximum(dof_p, 0.5))
            return s_open_raw, s_port_raw, d["gt"], d["wf"], {
                "z_art_p": z_art_p, "z_aud_p": z_aud_p, "z_ph50_p": z_ph50_p,
                "z_vis_p": z_vis_p, "z_mc_p": z_mc_p, "z_knn_p": z_knn_p,
            }

        so_hm, sp_hm, gt_hm, _, _ = _raw_open_and_port("hm_cal")
        so_tv, sp_tv, gt_tv, _, _ = _raw_open_and_port("tv_cal")

        # Null reference for Open stratum (`gt < 0.35` in `hm_cal`) and Portrait stratum (`gt >= 0.35` in `mix_cal`)
        ref_open = so_hm[gt_hm < 0.35]
        sp_mix = np.concatenate([sp_hm[gt_hm >= 0.35], sp_tv[gt_tv >= 0.35]])

        out_u = {}
        for pk_n in ("hm_cal", "tv_cal", "mix_cal", "df", "std", "crf", "tv", "unseen", "lav"):
            so_q, sp_q, gt_q, _, dbg = _raw_open_and_port(pk_n)
            z_op_q = rank_gauss_1s(ref_open, so_q)
            z_pt_q = rank_gauss_1s(sp_mix, sp_q)
            g_port = 1.0 / (1.0 + np.exp(-18.0 * (gt_q - 0.35)))
            out_u[pk_n] = ((1.0 - g_port) * z_op_q + g_port * z_pt_q) / np.sqrt((1.0 - g_port)**2 + g_port**2)
            out_u[pk_n + "_dbg"] = dbg
        return out_u

    # Print portrait branch diagnostics on TalkVid_Test, HuMoSet_Real, LAV-DF_Real, MVAD F-R!
    u_diag = _compute_unified_scores(False, True, 1.0)
    print("  [Portrait Branch 95th-Percentile Diagnostic across Real Portraits vs MVAD F-R]:", flush=True)
    for d_nm, d_dict, d_mask in [
        ("TalkVid_Test(300)", u_diag["tv_dbg"], np.ones(300, dtype=bool)),
        ("HuMoSet_Real(200)", u_diag["unseen_dbg"], humo_m),
        ("LAV-DF_Real(160) ", u_diag["lav_dbg"], lav_real_first_win),
        ("MVAD_F-R(240)    ", u_diag["std_dbg"], te_std["mods"] == "fake_real"),
    ]:
        stat_s = " | ".join(f"{kk}={np.quantile(vv[d_mask], 0.95):5.2f} (med {np.median(vv[d_mask]):5.2f})" for kk, vv in d_dict.items())
        print(f"    {d_nm}: {stat_s}", flush=True)

    for cfg_lbl, mn_f, an_f, wa_v in [
        ("Unified-A (0-MacroNeural + 25fpsNeural, w_art=1.0 [Equal])", False, True, 1.0),
        ("Unified-B (0-MacroNeural + 25fpsNeural, w_art=1.4 [Dev])", False, True, 1.4),
        ("Unified-C (Full Neural Macro+25fps, w_art=1.4)", True, True, 1.4),
        ("Unified-D (ZERO Neural Anywhere, w_art=1.4)", False, False, 1.4),
    ]:
        u_sc = _compute_unified_scores(use_macro_neural=mn_f, use_25_neural=an_f, w_art=wa_v)
        # Single universal threshold tau_0.95 on `mix_cal` (500 real clips: 250 Harmony + 250 TalkVid)
        tau95 = float(np.quantile(u_sc["mix_cal"], 0.95))
        mv_q = eval_mvad_quads(te_std["y"], te_std["mods"], u_sc["std"])
        cr_q = eval_mvad_quads(te_crf["y"], te_crf["mods"], u_sc["crf"])

        fpr_ugc = float((u_sc["std"][te_std["y"] == 0] > tau95).mean() * 100.0)
        fpr_tv = float((u_sc["tv"] > tau95).mean() * 100.0)
        fpr_humo = float((u_sc["unseen"][humo_m] > tau95).mean() * 100.0)
        fpr_lav = float((u_sc["lav"][lav_real_first_win] > tau95).mean() * 100.0)

        # System-level Homologous F-R using the EXACT SAME `u_sc` score!
        hom_tv_fr = compute_binary_metrics(np.r_[np.zeros(300), np.ones(240)], np.r_[u_sc["tv"], u_sc["std"][te_std["mods"] == "fake_real"]])["auroc"]
        hom_ka = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[u_sc["tv"], u_sc["std"][te_std["srcs"] == "KlingAvatar"]])["auroc"]
        hom_w21 = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[u_sc["tv"], u_sc["std"][te_std["srcs"] == "Wan2.1_A2V"]])["auroc"]
        hom_hm_hy = compute_binary_metrics(np.r_[np.zeros(200), np.ones(22)], np.r_[u_sc["unseen"][humo_m], u_sc["unseen"][te_unseen["srcs"] == "HunyuanAvatar"]])["auroc"]

        # Strictly independent Unseen-2026 (200 HuMoSet_Real + 300 TalkVid_Test vs 422 Unseen-2026 Fakes — ZERO MVAD test reals!)
        uns_indep = compute_binary_metrics(
            np.r_[np.zeros(500), np.ones(int((te_unseen["y"] == 1).sum()))],
            np.r_[u_sc["unseen"][humo_m], u_sc["tv"], u_sc["unseen"][te_unseen["y"] == 1]],
        )["auroc"]
        # LAV-DF Video-level AUROC (max over sliding windows per video)
        vid_lav_sc = np.array([float(u_sc["lav"][parent_ids_np == vi].max()) for vi in range(len(lav_items))])
        lav_vid_auc = compute_binary_metrics(y_lav, vid_lav_sc)["auroc"]

        print(f"\n  >>> {cfg_lbl} <<<", flush=True)
        print(f"    MVAD Official : Overall={mv_q['auroc']:.2f}% (F-F={mv_q['F-F']:.2f}%, R-F={mv_q['R-F']:.2f}%, F-R={mv_q['F-R']:.2f}%) | TPR@5%={mv_q['tpr5']:.2f}% | TPR@1%={mv_q['tpr1']:.2f}% | EER={mv_q['eer']:.2f}%", flush=True)
        print(f"    Codec CRF=23  : Overall={cr_q['auroc']:.2f}% (F-F={cr_q['F-F']:.2f}%, R-F={cr_q['R-F']:.2f}%, F-R={cr_q['F-R']:.2f}%) | TPR@5%={cr_q['tpr5']:.2f}%", flush=True)
        print(f"    Real FPR@tau95: UGC(500)={fpr_ugc:.2f}% | TalkVid(300)={fpr_tv:.2f}% | HuMoSet(200)={fpr_humo:.2f}% | LAV-DF(160)={fpr_lav:.2f}%", flush=True)
        print(f"    System Homol. : TalkVid vs All F-R={hom_tv_fr:.2f}% (KlingAv={hom_ka:.2f}%, Wan2.1={hom_w21:.2f}%) | HuMo vs Hunyuan={hom_hm_hy:.2f}%", flush=True)
        print(f"    External Bench: Unseen-2026 (Indep Reals)={uns_indep:.2f}% | LAV-DF Video AUROC={lav_vid_auc:.2f}%", flush=True)

    # =========================================================================
    # [5] R2-M5 & R2-M6: Fair Face-Gated Baselines + Non-Strawman `+B1+B2` + Operating Points!
    # =========================================================================
    print("\n=== [5] R2-M5 & R2-M6: Fair Gated Face Baselines & Operating Points ===", flush=True)
    Xc_v, Ya_v = pb_val["clip_emb"].astype(np.float32), pb_val["clap_emb"].astype(np.float32)
    W_c = np.linalg.solve(Xc_v.T @ Xc_v + 5.0 * np.eye(Xc_v.shape[1], dtype=np.float32), Xc_v.T @ Ya_v)
    pv_c = Xc_v @ W_c; pv_c /= (np.linalg.norm(pv_c, axis=-1, keepdims=True) + 1e-6)
    ref_cc = 1.0 - (pv_c * Ya_v).sum(axis=-1)
    pq_cc = te_std["pb"]["clip_emb"].astype(np.float32) @ W_c; pq_cc /= (np.linalg.norm(pq_cc, axis=-1, keepdims=True) + 1e-6)
    cc_std_rg = rank_gauss_1s(ref_cc, 1.0 - (pq_cc * te_std["pb"]["clap_emb"].astype(np.float32)).sum(axis=-1))
    knn_std_rg = rank_gauss_1s(det_packs["hm_cal"]["knn_op"], det_packs["std"]["knn_op"])

    print("  CLIP+CLAP (Rank-Gauss)      :", eval_mvad_quads(te_std["y"], te_std["mods"], cc_std_rg), flush=True)
    print("  Static V-JEPA2+AST k-NN     :", eval_mvad_quads(te_std["y"], te_std["mods"], knn_std_rg), flush=True)

    # Fair Non-Strawman `+ B1 + B2` Fusion (calibrated on `mix_cal` with identical `wf`/`gt` DoF normalization!)
    b_std_f = _build_branches("std", False, True, True)
    d_st, d_tv = det_packs["std"], det_packs["tv_cal"]
    wf_s, gt_s = d_st["wf"], d_st["gt"]
    z_mc_fair = wf_s * (0.50 * rank_gauss_1s(d_tv["mcr_f"][:, 0], d_st["mcr_f"][:, 0]) + 0.35 * rank_gauss_1s(d_tv["mcr_f"][:, 1], d_st["mcr_f"][:, 1]) + 0.15 * rank_gauss_1s(d_tv["rd_t"], d_st["rd_t"]))
    z_art_fair = gt_s * b_std_f["z_art25"]
    cc_plus_fair = np.sqrt((softplus_np(cc_std_rg, 1.5)**2 + (0.75 * softplus_np(z_mc_fair, 1.5))**2 + softplus_np(z_art_fair, 1.5)**2) / (1.0 + (0.75 * wf_s)**2 + gt_s**2))
    knn_plus_fair = np.sqrt((softplus_np(wf_s * knn_std_rg, 1.5)**2 + (0.75 * softplus_np(z_mc_fair, 1.5))**2 + softplus_np(z_art_fair, 1.5)**2) / np.maximum(wf_s**2 + (0.75 * wf_s)**2 + gt_s**2, 0.25))
    print("  FAIR CLIP+CLAP + B1 + B2    :", eval_mvad_quads(te_std["y"], te_std["mods"], cc_plus_fair), flush=True)
    print("  FAIR Static k-NN + B1 + B2  :", eval_mvad_quads(te_std["y"], te_std["mods"], knn_plus_fair), flush=True)

    # Fair Gated Face Baselines (`AVAD-25fps`, `SpeechForensics`, `AVH-Align`) on Face-Present Subset (`fdr >= 0.50`) & Gated Full MVAD!
    face_m = (te_std["ap"]["face_det_rate"] >= 0.50)
    print(f"\n  [Face-Present MVAD Subset: {int((face_m & (te_std['y']==0)).sum())} Real Face Clips vs {int((face_m & (te_std['y']==1)).sum())} Fake Face Clips ({int((face_m & (te_std['mods']=='fake_real')).sum())} F-R)]", flush=True)

    ns_tc, ns_st = ns_packs["talk_cal"], ns_packs["std"]
    z_avad_st = 0.45 * rank_gauss_1s(ns_tc["avad25"], ns_st["avad25"]) + 0.35 * rank_gauss_1s(ns_tc["sync25_desync"], ns_st["sync25_desync"]) + 0.20 * rank_gauss_1s(ns_tc["sync25_peak_def"], ns_st["sync25_peak_def"])

    w2v_p2 = torch.cat([
        torch.from_numpy(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz")["w2v_vec"].astype(np.float32)),
        torch.from_numpy(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz")["w2v_vec"].astype(np.float32)),
    ], dim=0)
    mu_w2v_sf, sd_w2v_sf, P_w2v_sf = fit_whitener(w2v_p2[talk_fit_l].cuda(), k=64)
    mu_vk_sf, sd_vk_sf, P_vk_sf = fit_whitener(t25_p2["vkin25_vec"][talk_fit_l].cuda(), k=64)
    p_sf = fit_single_pca_model(torch.cat([apply_whitener(w2v_p2[talk_fit_l].cuda(), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(), apply_whitener(t25_p2["vkin25_vec"][talk_fit_l].cuda(), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu()], dim=-1), k=48)
    rsf_cal, _ = eval_single_pca_raw(p_sf, torch.cat([apply_whitener(w2v_p2[talk_cal_l].cuda(), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(), apply_whitener(t25_p2["vkin25_vec"][talk_cal_l].cuda(), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu()], dim=-1))
    rsf_st, _ = eval_single_pca_raw(p_sf, torch.cat([apply_whitener(torch.from_numpy(te_std["bp"]["w2v_vec"].astype(np.float32)).cuda(), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(), apply_whitener(te_std["t25"]["vkin25_vec"].cuda(), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu()], dim=-1))
    z_sf_st = rank_gauss_1s(rsf_cal, rsf_st)

    u_best = _compute_unified_scores(use_macro_neural=False, use_25_neural=True, w_art=1.4)["std"]
    for b_nm, b_raw in [
        ("AVAD-25fps (Face-Gated)", np.where(face_m, z_avad_st, 0.0)),
        ("SpeechForensics (Face-Gated)", np.where(face_m, z_sf_st, 0.0)),
        ("Ours z_art25 Alone (Face-Gated)", np.where(face_m, b_std_f["z_art25"], 0.0)),
        ("Ours Unified System (Full)", u_best),
    ]:
        q_full = eval_mvad_quads(te_std["y"], te_std["mods"], b_raw)
        q_face = eval_mvad_quads(te_std["y"][face_m], te_std["mods"][face_m], b_raw[face_m])
        print(f"  {b_nm:32s} -> Full_MVAD(All={q_full['auroc']:.2f}%, F-R={q_full['F-R']:.2f}%) | Face_Subset(All={q_face['auroc']:.2f}%, F-R={q_face['F-R']:.2f}%)", flush=True)

    print(f"\n[R2-Step1 DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
