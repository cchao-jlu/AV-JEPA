# -*- coding: utf-8 -*-
"""Round-4 Step-1 Fast Cached Diagnostic Suite (`run_r4_step1_cached_audit.py`).

Runs 100% on cached features (plus ~20s CLIP+CLAP/DINOv2 cache completion on `hm_cal_250`
and `lavdf_real_160`) with ZERO retraining and ZERO modification to `r3_locked_sdm_manifest.json`:
  - Exp 1 (`R4-M1` & `R4-M2`): Method-Agnostic Mondrian Conformal Calibration applied to ALL
    baselines (`CLIP+CLAP`, `Static k-NN`, `DINOv2`, `AVAD-25fps`, `SpeechForensics`, `AVH-Align`)
    under BOTH R3's `D_cal^mix` strata AND genuine tight-crop `C_2^crop` (`LAV-DF_Real[:80]` &
    `FakeAV_Old80_Real`), plus exact `CRF=23` real FPR (`Sec 3.3`).
  - Exp 2 (`R4-M4`): Full column-by-column comparison of 2-Backbone Simplified (`V-JEPA 2 + AST`
    only: Open-Fit Panel A vs. Studio-Deconfounded Single vs. 2-Backbone + Mondrian) vs.
    3-Backbone (`V-JEPA 2 + AST + 25fps Probe B2`, dropping `Depth V2` & `Wav2Vec2`) vs.
    5-Backbone `SDM-Conformal` across MVAD, CRF=23, Homologous F-R, FakeAVCeleb-New-960,
    LAV-DF, and all Real FPRs.
  - Exp 3 (`R4-M5`): Routing-Free Conformal Max-Expert (Bonferroni, Sidak, and Conformalized-Max
    over Scene Expert + pan-invariant 25fps `Probe B2` whenever a face is present, ZERO `v_pan`
    camera-motion gate!) on pixel-rendered 2D Crop-Pan (`+-14 px`), 3D Ken Burns DIBR, and all
    clean benchmarks.
  - Exp 4 (`R4-M3`): Disentangling Unseen-2026 Generator Shift (`MVAD UGC` vs. `Unseen-2026 F-F`)
    from Authentic Source Shift (`MVAD UGC` vs. `VGGSound-400`), and testing `VGGSound` inclusion
    in `C_0` (`vg_cal` 250 clips -> disjoint `vg_dev` 150 clips).
"""

from __future__ import annotations
import glob
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable, Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import ArticulatorySyncWorldNet25, build_cmvn_articulatory_tensors
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import (
    build_sliding_windows_manifest,
    extract_public_baselines_cache,
    unpack_lavdf_subset,
)
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, fit_single_pca_model
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache, full_metrics_ci
from scripts.run_r3_step1b_decoupled_mondrian import build_decoupled_vecs
from scripts.run_r3_step2_complete_suite import (
    TAU_NORMAL_95,
    SDMConformalDetector,
    fetch_untouched_fakeavceleb_1280,
)
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def conformal_pvalue(ref_scores: np.ndarray, query_scores: np.ndarray) -> np.ndarray:
    """Exact upper-tail conformal p-value p(x) = (1 + #{i: R_i >= q}) / (n + 1) (Bates et al., 2023)."""
    ref_sorted = np.sort(np.asarray(ref_scores, dtype=np.float64))
    n = len(ref_sorted)
    # Count #{i: ref_sorted[i] >= q} = n - searchsorted(ref_sorted, q, side='left')
    n_ge = n - np.searchsorted(ref_sorted, np.asarray(query_scores, dtype=np.float64), side="left")
    return (n_ge + 1.0) / (n + 1.0)


def pval_to_z(p: np.ndarray) -> np.ndarray:
    u = torch.from_numpy(np.clip(1.0 - p, 1e-12, 1.0 - 1e-12).astype(np.float64))
    return torch.special.ndtri(u).numpy()


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")
    clip_dir = f"{root}/models/clip-vit-b16"
    clap_dir = f"{root}/models/clap-htsat"
    dino_dir = f"{root}/models/dinov2-small"

    print("[R4-Step1] Loading cached splits & locked SDM-Conformal...", flush=True)
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    R_old, meta = payload["R"], payload["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"
    lav_rw = meta["lav_real_first_win"]

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        p2_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_local_idx = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
        zv_tv_t = f["z_v"][n_hm:][tv_local_idx]
        pa_tv_t = f["phys_aud"][n_hm:][tv_local_idx]
        ast_tv_t = f["ast32"][n_hm:][tv_local_idx]

    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_tv_safe = {k: v.copy() for k, v in art_tv_all.items()}
    for k in art_tv_safe:
        art_tv_safe[k][tv_local_idx] = 0
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_safe[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    b_tv_zp = dirb_tv["za_proj64"].copy()
    b_tv_zp[tv_local_idx] = 0
    t25_p2 = build_cmvn_articulatory_tensors(art_p2, {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)})
    g_talk_p2, w_fov_p2 = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])

    sdm = SDMConformalDetector(s_all, sb_all, sv5_all, t25_p2, art_p2, splits, n_r1, device)

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    vg_fit_g, vg_cal_g, vg_dev_g = splits["vg_fit"], splits["vg_cal"], splits["vg_dev"]
    hm_fit_l, hm_cal_l = hm_fit_g - n_r1, hm_cal_g - n_r1
    tv_fit_l, tv_cal_l = tv_fit_g - n_r1, tv_cal_g - n_r1
    mix_cal_g = np.concatenate([hm_cal_g, tv_cal_g])
    mix_cal_l = np.concatenate([hm_cal_l, tv_cal_l])
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    cand_f = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = cand_f[g_talk_p2[cand_f] >= 0.35]

    # Ensure exact `hm_cal_250_pb.npz`, `tv_test_300_pb.npz`, and `lavdf_real160_pb.npz` exist (~25s total if uncached)
    hm_cal_paths = [p2_paths[i - n_r1] for i in hm_cal_g]
    tv_cal_paths = [p2_paths[i - n_r1] for i in tv_cal_g]
    tv_test_paths = [p2_paths[i - n_r1] for i in splits["tv_test_locked_offset"]]
    pb_hm_cal = extract_public_baselines_cache(f"{feat_dir}/hm_cal_250_pb.npz", hm_cal_paths, clip_dir, clap_dir, dino_dir, device)
    pb_tv_cal = extract_public_baselines_cache(f"{feat_dir}/tv_cal_250_pb.npz", tv_cal_paths, clip_dir, clap_dir, dino_dir, device)
    pb_tv_test = extract_public_baselines_cache(f"{feat_dir}/tv_test_300_pb.npz", tv_test_paths, clip_dir, clap_dir, dino_dir, device)

    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    pids_lv = np.array(parent_ids, dtype=np.int64)
    y_lav = np.asarray(meta["lav_y"], dtype=np.int64)
    lav_real_vid_ids = np.where(y_lav == 0)[0]
    assert len(lav_real_vid_ids) == 160
    lav_real_paths = [lav_items[vi]["path"] for vi in lav_real_vid_ids]
    pb_lav_real160 = extract_public_baselines_cache(f"{feat_dir}/lavdf_real160_pb.npz", lav_real_paths, clip_dir, clap_dir, dino_dir, device)

    pb_mix_cal = {k: np.concatenate([pb_hm_cal[k], pb_tv_cal[k]], axis=0) for k in pb_hm_cal}

    # Load all cached evaluation sets
    print("[R4-Step1] Loading cached test benchmarks (MVAD, CRF=23, FakeAV-1280, VGGSound-400, Unseen-2026, LAV-DF)...", flush=True)
    fav1280_items, n_prev_fav = fetch_untouched_fakeavceleb_1280(root, n_target_pairs=320, seed=20270520)
    assert n_prev_fav == 320 and len(fav1280_items) == 1280

    def _load_h5_pack(pref: str):
        with h5py.File(f"{pref}_base.h5", "r") as f:
            zv, ast, pa = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        bp = dict(np.load(f"{pref}_dirB.npz"))
        ap = dict(np.load(f"{pref}_art25.npz"))
        pb = dict(np.load(f"{pref}_pb.npz")) if os.path.exists(f"{pref}_pb.npz") else None
        return zv, ast, pa, bp, ap, pb

    zv_f0, ast_f0, pa_f0, bp_f0, ap_f0, pb_f0 = _load_h5_pack(f"{feat_dir}/untouched_fakeavceleb_320")
    zv_fn, ast_fn, pa_fn, bp_fn, ap_fn, pb_fn = _load_h5_pack(f"{feat_dir}/untouched_fakeavceleb_new960")
    zv_fav = np.concatenate([zv_f0, zv_fn], axis=0)
    ast_fav = np.concatenate([ast_f0, ast_fn], axis=0)
    pa_fav = np.concatenate([pa_f0, pa_fn], axis=0)
    bp_fav = {k: np.concatenate([bp_f0[k], bp_fn[k]], axis=0) for k in bp_f0}
    ap_fav = {k: np.concatenate([ap_f0[k], ap_fn[k]], axis=0) for k in ap_f0}
    pb_fav = {k: np.concatenate([pb_f0[k], pb_fn[k]], axis=0) for k in pb_f0}
    y_fav = np.array([it["label"] for it in fav1280_items], dtype=np.int64)
    mods_fav = np.array([it["modality_type"] for it in fav1280_items])
    srcs_fav = np.array([it["source"] for it in fav1280_items])
    pids_fav = np.array([it["pair_id"] for it in fav1280_items])

    zv_vh, ast_vh, pa_vh, bp_vh, ap_vh, pb_vh = _load_h5_pack(f"{feat_dir}/heldout_vggsound_400")
    zv_un, ast_un, pa_un, bp_un, ap_un, pb_un = _load_h5_pack(f"{feat_dir}/cross_unseen2026")

    with h5py.File(f"{feat_dir}/test_mvad.h5", "r") as f:
        zv_st, pa_st = f["z_v"][:], f["phys_aud"][:]
    ast_st = np.load(f"{feat_dir}/test_mvad_ast32.npy")
    bp_st = dict(np.load(f"{feat_dir}/test_mvad_surgical_dirB.npz"))
    ap_st = dict(np.load(f"{feat_dir}/test_mvad_art25.npz"))
    pb_st = dict(np.load(f"{feat_dir}/test_mvad_public_baselines.npz"))

    with h5py.File(f"{feat_dir}/test_mvad_crf23.h5", "r") as f:
        zv_cr, pa_cr = f["z_v"][:], f["phys_aud"][:]
    ast_cr = np.load(f"{feat_dir}/test_mvad_crf23_ast32.npy")
    bp_cr = dict(np.load(f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz"))
    ap_cr = dict(np.load(f"{feat_dir}/test_mvad_crf23_art25.npz" if os.path.exists(f"{feat_dir}/test_mvad_crf23_art25.npz") else f"{feat_dir}/test_mvad_art25.npz"))
    pb_cr = dict(np.load(f"{feat_dir}/test_mvad_crf23_public_baselines.npz"))

    bp_tv_t = {k: dirb_tv[k][tv_local_idx] for k in dirb_tv}
    ap_tv_t = {k: art_tv_all[k][tv_local_idx] for k in art_tv_all}

    lav_h5 = sorted(glob.glob(f"{feat_dir}/*lav*base.h5"))[0]
    with h5py.File(lav_h5, "r") as f:
        zv_lv, ast_lv, pa_lv = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    bp_lv = dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz"))
    ap_lv = dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz"))

    raw_st = sdm.extract_raw_from_tensors(zv_st, ast_st, pa_st, bp_st, ap_st)
    raw_cr = sdm.extract_raw_from_tensors(zv_cr, ast_cr, pa_cr, bp_cr, ap_cr)
    raw_tv = sdm.extract_raw_from_tensors(zv_tv_t, ast_tv_t, pa_tv_t, bp_tv_t, ap_tv_t)
    raw_un = sdm.extract_raw_from_tensors(zv_un, ast_un, pa_un, bp_un, ap_un)
    raw_vh = sdm.extract_raw_from_tensors(zv_vh, ast_vh, pa_vh, bp_vh, ap_vh)
    raw_lv = sdm.extract_raw_from_tensors(zv_lv, ast_lv, pa_lv, bp_lv, ap_lv)
    raw_fav = sdm.extract_raw_from_tensors(zv_fav, ast_fav, pa_fav, bp_fav, ap_fav)

    out_st = sdm.score(raw_st)
    out_cr = sdm.score(raw_cr)
    out_tv = sdm.score(raw_tv)
    out_un = sdm.score(raw_un)
    out_vh = sdm.score(raw_vh)
    out_lv = sdm.score(raw_lv)
    out_fav = sdm.score(raw_fav)

    y_st, mods_st, srcs_st = meta["std_y"], meta["std_mods"], meta["std_srcs"]
    y_cr, mods_cr = meta["crf_y"], meta["crf_mods"]
    un_ff_m = (meta["unseen_y"] == 1) & (meta["unseen_srcs"] != "HunyuanAvatar")

    # =========================================================================
    # Competitor Raw Scores on `mix_cal`, `lav_real160`, and all test sets!
    # =========================================================================
    pb_val = dict(np.load(f"{feat_dir}/hm_val_public_baselines.npz"))
    Xc_v, Ya_v = pb_val["clip_emb"].astype(np.float32), pb_val["clap_emb"].astype(np.float32)
    W_cc = np.linalg.solve(Xc_v.T @ Xc_v + 5.0 * np.eye(Xc_v.shape[1], dtype=np.float32), Xc_v.T @ Ya_v)
    pv_cc = Xc_v @ W_cc
    pv_cc /= (np.linalg.norm(pv_cc, axis=-1, keepdims=True) + 1e-6)
    ref_cc_hm = 1.0 - (pv_cc * Ya_v).sum(axis=-1)
    dino_bank = F.normalize(torch.from_numpy(pb_val["dino_emb"].astype(np.float32)).to(device), dim=-1)
    dino_ref_knn = (1.0 - torch.topk(dino_bank @ dino_bank.T, k=16, dim=-1).values[:, 1:].mean(dim=-1)).cpu().numpy()

    def _pb_scores(pb_d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        pq = pb_d["clip_emb"].astype(np.float32) @ W_cc
        pq /= (np.linalg.norm(pq, axis=-1, keepdims=True) + 1e-6)
        raw_cc = 1.0 - (pq * pb_d["clap_emb"].astype(np.float32)).sum(axis=-1)
        dq = F.normalize(torch.from_numpy(pb_d["dino_emb"].astype(np.float32)).to(device), dim=-1)
        d_knn = (1.0 - torch.topk(dq @ dino_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        return {
            "cc_1s": rank_gauss_1s(ref_cc_hm, raw_cc),
            "cc_2s": rank_gauss_2s(ref_cc_hm, raw_cc),
            "dino_1s": 0.55 * rank_gauss_1s(dino_ref_knn, d_knn) + 0.25 * rank_gauss_2s(pb_val["dino_vel"], pb_d["dino_vel"]) + 0.20 * rank_gauss_1s(pb_val["dino_curv"], pb_d["dino_curv"]),
            "clip_d3": 0.45 * rank_gauss_2s(pb_val["clip_vel"], pb_d["clip_vel"]) + 0.35 * rank_gauss_1s(pb_val["clip_curv"], pb_d["clip_curv"]) + 0.20 * rank_gauss_2s(pb_val["clip_acc"], pb_d["clip_acc"]),
        }

    pb_s_mc = _pb_scores(pb_mix_cal)
    pb_s_st = _pb_scores(pb_st)
    pb_s_cr = _pb_scores(pb_cr)
    pb_s_tv = _pb_scores(pb_tv_test)
    pb_s_un = _pb_scores(pb_un)
    pb_s_vh = _pb_scores(pb_vh)
    pb_s_fv = _pb_scores(pb_fav)
    pb_s_lv160 = _pb_scores(pb_lav_real160)

    # SpeechForensics, AVH-Align, & AVAD-25fps
    w2v_p2 = torch.cat([torch.from_numpy(b_hm["w2v_vec"].astype(np.float32)), torch.from_numpy(dirb_tv["w2v_vec"].astype(np.float32))], dim=0)
    mu_w2v_sf, sd_w2v_sf, P_w2v_sf = fit_whitener(w2v_p2[talk_fit_l].to(device), k=64)
    mu_vk_sf, sd_vk_sf, P_vk_sf = fit_whitener(t25_p2["vkin25_vec"][talk_fit_l].to(device), k=64)
    p_sf = fit_single_pca_model(
        torch.cat([
            apply_whitener(w2v_p2[talk_fit_l].to(device), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(),
            apply_whitener(t25_p2["vkin25_vec"][talk_fit_l].to(device), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu(),
        ], dim=-1),
        k=48,
    )

    def _raw_sf(w2v_np: np.ndarray, vkin_t: torch.Tensor) -> np.ndarray:
        q = torch.cat([
            apply_whitener(torch.from_numpy(w2v_np.astype(np.float32)).to(device), mu_w2v_sf, sd_w2v_sf, P_w2v_sf).cpu(),
            apply_whitener(vkin_t.to(device), mu_vk_sf, sd_vk_sf, P_vk_sf).cpu(),
        ], dim=-1)
        return eval_single_pca_raw(p_sf, q)[0]

    xv25_mu = t25_p2["xv_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
    xv25_sd = t25_p2["xv_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
    xa25_mu = t25_p2["xa_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
    xa25_sd = t25_p2["xa_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
    mu_vy25, sd_vy25, P_vy25 = fit_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].to(device).reshape(-1, 144), k=96)
    mu_ay25, sd_ay25, P_ay25 = fit_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].to(device).reshape(-1, 128), k=96)
    a25_m = ArticulatorySyncWorldNet25(v_in=398, a_in=256, v_tgt_dim=96, a_tgt_dim=96, sync_dim=128, lat_dim=192).to(device)
    a25_m.load_state_dict(torch.load(f"{root}/checkpoints/v7_routeA_art25/articulatory25_world_net_v7.pt", map_location=device))
    a25_m.eval()

    @torch.no_grad()
    def _infer_avad25(t25_d):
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

    def _avad_from(ref_d, q_d, zfn):
        return 0.45 * zfn(ref_d["avad25"], q_d["avad25"]) + 0.35 * zfn(ref_d["sync25_desync"], q_d["sync25_desync"]) + 0.20 * zfn(ref_d["sync25_peak_def"], q_d["sync25_peak_def"])

    avad_mc_d = _infer_avad25({k: v[mix_cal_l] for k, v in t25_p2.items()})
    avad_st_d = _infer_avad25(raw_st["t25"])
    avad_cr_d = _infer_avad25(raw_cr["t25"])
    avad_tv_d = _infer_avad25(raw_tv["t25"])
    avad_un_d = _infer_avad25(raw_un["t25"])
    avad_vh_d = _infer_avad25(raw_vh["t25"])
    avad_fv_d = _infer_avad25(raw_fav["t25"])
    avad_lv160_d = _infer_avad25({k: v[lav_rw] for k, v in raw_lv["t25"].items()})

    sf_mc = _raw_sf(w2v_p2[mix_cal_l].numpy(), t25_p2["vkin25_vec"][mix_cal_l])
    sf_st = _raw_sf(bp_st["w2v_vec"], raw_st["t25"]["vkin25_vec"])
    sf_cr = _raw_sf(bp_cr["w2v_vec"], raw_cr["t25"]["vkin25_vec"])
    sf_tv = _raw_sf(bp_tv_t["w2v_vec"], raw_tv["t25"]["vkin25_vec"])
    sf_un = _raw_sf(bp_un["w2v_vec"], raw_un["t25"]["vkin25_vec"])
    sf_vh = _raw_sf(bp_vh["w2v_vec"], raw_vh["t25"]["vkin25_vec"])
    sf_fv = _raw_sf(bp_fav["w2v_vec"], raw_fav["t25"]["vkin25_vec"])
    sf_lv160 = _raw_sf(bp_lv["w2v_vec"][lav_rw], raw_lv["t25"]["vkin25_vec"][lav_rw])

    # Helper to evaluate any method across ALL columns (including FakeAV-New-960 and CRF=23 Real FPR!)
    sl_new960 = slice(n_prev_fav, None)
    y_fn, mods_fn, srcs_fn, pids_fn = y_fav[sl_new960], mods_fav[sl_new960], srcs_fav[sl_new960], pids_fav[sl_new960]

    def _eval_full_row(
        s_st: np.ndarray,
        s_cr: np.ndarray,
        s_tv: np.ndarray,
        s_un: np.ndarray,
        s_vh: np.ndarray,
        s_lv_real160: np.ndarray,
        s_fav: np.ndarray,
        tau95: float = TAU_NORMAL_95,
        lav_eval_mask: slice = slice(None),
    ) -> Dict:
        mv_q = eval_mvad_quads(y_st, mods_st, s_st)
        cr_q = eval_mvad_quads(y_cr, mods_cr, s_cr)
        hom_all = float(compute_binary_metrics(np.r_[np.zeros(300, dtype=int), np.ones(240, dtype=int)], np.r_[s_tv, s_st[mods_st == "fake_real"]])["auroc"])
        hom_ka = float(compute_binary_metrics(np.r_[np.zeros(300, dtype=int), np.ones(120, dtype=int)], np.r_[s_tv, s_st[srcs_st == "KlingAvatar"]])["auroc"])

        # FakeAVCeleb-New-960 (Strict Clean Blind Set!)
        s_fn = s_fav[sl_new960]
        fav_auc = float(compute_binary_metrics(y_fn, s_fn)["auroc"])
        fav_ff = float(compute_binary_metrics(y_fn[(y_fn == 0) | (mods_fn == "fake_fake")], s_fn[(y_fn == 0) | (mods_fn == "fake_fake")])["auroc"])
        fav_rf = float(compute_binary_metrics(y_fn[(y_fn == 0) | (mods_fn == "real_fake")], s_fn[(y_fn == 0) | (mods_fn == "real_fake")])["auroc"])
        fav_fr = float(compute_binary_metrics(y_fn[(y_fn == 0) | (mods_fn == "fake_real")], s_fn[(y_fn == 0) | (mods_fn == "fake_real")])["auroc"])
        wins = 0.0
        uniq_p = sorted(set(pids_fn))
        for pid in uniq_p:
            irr = int(np.where((pids_fn == pid) & (mods_fn == "real_real"))[0][0])
            ifr = int(np.where((pids_fn == pid) & (mods_fn == "fake_real"))[0][0])
            wins += 1.0 if s_fn[ifr] > s_fn[irr] else (0.5 if s_fn[ifr] == s_fn[irr] else 0.0)
        fav_same_id = 100.0 * wins / len(uniq_p)

        # Unseen-2026 Generator Shift (vs MVAD UGC) & Source Shift (VGGSound-400 vs Unseen-2026)
        gen_shift_auc = float(compute_binary_metrics(np.r_[np.zeros(500, dtype=int), np.ones(400, dtype=int)], np.r_[s_st[y_st == 0], s_un[un_ff_m]])["auroc"])
        vgg_open_auc = float(compute_binary_metrics(np.r_[np.zeros(400, dtype=int), np.ones(400, dtype=int)], np.r_[s_vh, s_un[un_ff_m]])["auroc"])
        src_shift_auc = float(compute_binary_metrics(np.r_[np.zeros(500, dtype=int), np.ones(400, dtype=int)], np.r_[s_st[y_st == 0], s_vh])["auroc"])

        return {
            "mvad_all": round(float(mv_q["auroc"]), 2),
            "mvad_FF": round(float(mv_q["F-F"]), 2),
            "mvad_RF": round(float(mv_q["R-F"]), 2),
            "mvad_FR": round(float(mv_q["F-R"]), 2),
            "mvad_tpr5": round(float(mv_q["tpr5"]), 2),
            "mvad_tpr1": round(float(mv_q["tpr1"]), 2),
            "crf23_all": round(float(cr_q["auroc"]), 2),
            "crf23_FR": round(float(cr_q["F-R"]), 2),
            "homol_tv_vs_FR": round(hom_all, 2),
            "homol_tv_vs_KA": round(hom_ka, 2),
            "fakeav_new960_all": round(fav_auc, 2),
            "fakeav_new960_FF": round(fav_ff, 2),
            "fakeav_new960_RF": round(fav_rf, 2),
            "fakeav_new960_FR": round(fav_fr, 2),
            "fakeav_new960_sameID_FR": round(fav_same_id, 2),
            "unseen2026_gen_shift_vs_ugc500": round(gen_shift_auc, 2),
            "unseen2026_vs_vggsound400": round(vgg_open_auc, 2),
            "real_source_shift_ugc500_vs_vgg400": round(src_shift_auc, 2),
            "real_fpr_at_tau95": {
                "mvad_ugc_500": round(float(100.0 * (s_st[y_st == 0] > tau95).mean()), 2),
                "crf23_real_240": round(float(100.0 * (s_cr[y_cr == 0] > tau95).mean()), 2),
                "talkvid_300": round(float(100.0 * (s_tv > tau95).mean()), 2),
                "humoset_200": round(float(100.0 * (s_un[humo_m] > tau95).mean()), 2),
                "vggsound_400": round(float(100.0 * (s_vh > tau95).mean()), 2),
                "lavdf_real": round(float(100.0 * (s_lv_real160[lav_eval_mask] > tau95).mean()), 2),
                "fakeav_new240_real": round(float(100.0 * (s_fn[y_fn == 0] > tau95).mean()), 2),
            },
            "fake_tpr_at_tau95": {
                "mvad_1116": round(float(100.0 * (s_st[y_st == 1] > tau95).mean()), 2),
                "klingavatar_120": round(float(100.0 * (s_st[srcs_st == "KlingAvatar"] > tau95).mean()), 2),
                "fakeav_new720_fake": round(float(100.0 * (s_fn[y_fn == 1] > tau95).mean()), 2),
            },
        }

    # =========================================================================
    # EXP 1 (`R4-M1` & `R4-M2`): Method-Agnostic Mondrian Applied to All Baselines!
    # =========================================================================
    print("\n[Exp 1] Running Method-Agnostic Mondrian on ALL Baselines (R3 C2 vs True Crop C2)...", flush=True)
    rg_mc = sdm.rg_cal  # exact stratum of mix_cal (500)
    tc_mc = sdm.rtc_mask  # g_talk >= 0.45 in mix_cal (250)
    rg_Packs = {
        "st": out_st["stratum"],
        "cr": out_cr["stratum"],
        "tv": out_tv["stratum"],
        "un": out_un["stratum"],
        "vh": out_vh["stratum"],
        "lv160": out_lv["stratum"][lav_rw],
        "fav": out_fav["stratum"],
    }

    def _apply_mondrian_1d(cal_500: np.ndarray, c2_ref: np.ndarray, q_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        r0 = cal_500[rg_mc == 0]
        r1 = cal_500[rg_mc == 1]
        r2 = c2_ref
        out_m = {}
        for k, qv in q_dict.items():
            rg_q = rg_Packs[k]
            out_m[k] = np.where(rg_q == 0, rank_gauss_1s(r0, qv), np.where(rg_q == 1, rank_gauss_1s(r1, qv), rank_gauss_1s(r2, qv)))
        return out_m

    baseline_raw_packs = {
        "CLIP+CLAP (1s)": (
            pb_s_mc["cc_1s"], pb_s_lv160["cc_1s"],
            {"st": pb_s_st["cc_1s"], "cr": pb_s_cr["cc_1s"], "tv": pb_s_tv["cc_1s"], "un": pb_s_un["cc_1s"], "vh": pb_s_vh["cc_1s"], "lv160": pb_s_lv160["cc_1s"], "fav": pb_s_fv["cc_1s"]},
        ),
        "Static k-NN (Open-Bank 1s)": (
            sdm.cal_raw["knn_o"], raw_lv["knn_o"][lav_rw],
            {"st": raw_st["knn_o"], "cr": raw_cr["knn_o"], "tv": raw_tv["knn_o"], "un": raw_un["knn_o"], "vh": raw_vh["knn_o"], "lv160": raw_lv["knn_o"][lav_rw], "fav": raw_fav["knn_o"]},
        ),
        "Static k-NN (Full-Bank 2s |z|)": (
            rank_gauss_2s(sdm.cal_raw["knn_f"], sdm.cal_raw["knn_f"]),
            rank_gauss_2s(sdm.cal_raw["knn_f"], raw_lv["knn_f"][lav_rw]),
            {
                "st": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_st["knn_f"]),
                "cr": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_cr["knn_f"]),
                "tv": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_tv["knn_f"]),
                "un": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_un["knn_f"]),
                "vh": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_vh["knn_f"]),
                "lv160": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_lv["knn_f"][lav_rw]),
                "fav": rank_gauss_2s(sdm.cal_raw["knn_f"], raw_fav["knn_f"]),
            },
        ),
        "DINOv2 Drift+kNN (1s)": (
            pb_s_mc["dino_1s"], pb_s_lv160["dino_1s"],
            {"st": pb_s_st["dino_1s"], "cr": pb_s_cr["dino_1s"], "tv": pb_s_tv["dino_1s"], "un": pb_s_un["dino_1s"], "vh": pb_s_vh["dino_1s"], "lv160": pb_s_lv160["dino_1s"], "fav": pb_s_fv["dino_1s"]},
        ),
        "AVAD-25fps (2s |z|)": (
            _avad_from(avad_mc_d, avad_mc_d, rank_gauss_2s),
            _avad_from(avad_mc_d, avad_lv160_d, rank_gauss_2s),
            {
                "st": _avad_from(avad_mc_d, avad_st_d, rank_gauss_2s),
                "cr": _avad_from(avad_mc_d, avad_cr_d, rank_gauss_2s),
                "tv": _avad_from(avad_mc_d, avad_tv_d, rank_gauss_2s),
                "un": _avad_from(avad_mc_d, avad_un_d, rank_gauss_2s),
                "vh": _avad_from(avad_mc_d, avad_vh_d, rank_gauss_2s),
                "lv160": _avad_from(avad_mc_d, avad_lv160_d, rank_gauss_2s),
                "fav": _avad_from(avad_mc_d, avad_fv_d, rank_gauss_2s),
            },
        ),
        "SpeechForensics (1s)": (
            sf_mc, sf_lv160,
            {"st": sf_st, "cr": sf_cr, "tv": sf_tv, "un": sf_un, "vh": sf_vh, "lv160": sf_lv160, "fav": sf_fv},
        ),
    }

    exp1_mondrian_baselines = {}
    for b_name, (cal500, lv160_sc, qd) in baseline_raw_packs.items():
        # (a) No Mondrian (Global Mix-Cal 95% threshold)
        g_mc = rank_gauss_1s(cal500, cal500)
        no_m = {k: rank_gauss_1s(cal500, v) for k, v in qd.items()}
        # (b) Mondrian with R3's C2 (`tc_mc` in D_cal^mix)
        m_r3 = _apply_mondrian_1d(cal500, cal500[tc_mc], qd)
        # (c) Mondrian with True Tight-Crop C2 (`lav_real160[:80]`, evaluated on `lav_real160[80:]` and `FakeAV-New960`!)
        m_lav80 = _apply_mondrian_1d(cal500, lv160_sc[:80], qd)
        # (d) Mondrian with Same-Corpus Tight-Crop C2 (`FakeAV_Old320_Real`, 80 clips, disjoint from `FakeAV-New960`!)
        old80_real = qd["fav"][:n_prev_fav][y_fav[:n_prev_fav] == 0]
        m_fav80 = _apply_mondrian_1d(cal500, old80_real, qd)

        exp1_mondrian_baselines[b_name] = {
            "Global_MixCal": _eval_full_row(no_m["st"], no_m["cr"], no_m["tv"], no_m["un"], no_m["vh"], no_m["lv160"], no_m["fav"]),
            "Mondrian_R3_TalkC2": _eval_full_row(m_r3["st"], m_r3["cr"], m_r3["tv"], m_r3["un"], m_r3["vh"], m_r3["lv160"], m_r3["fav"]),
            "Mondrian_TrueCrop_LAV80": _eval_full_row(m_lav80["st"], m_lav80["cr"], m_lav80["tv"], m_lav80["un"], m_lav80["vh"], m_lav80["lv160"], m_lav80["fav"], lav_eval_mask=slice(80, 160)),
            "Mondrian_SameSourceCrop_FAV80": _eval_full_row(m_fav80["st"], m_fav80["cr"], m_fav80["tv"], m_fav80["un"], m_fav80["vh"], m_fav80["lv160"], m_fav80["fav"]),
        }

    # Also evaluate SDM-Conformal itself with True Tight-Crop C2 (`LAV80` & `FAV80`) for `R4-M2`!
    def _sdm_recal_c2(c2_s2_ref: np.ndarray, lav_sl: slice = slice(None)) -> Dict:
        def _rescore(raw_q):
            zd = sdm._compute_standardized_coords(raw_q)
            rg = sdm.assign_stratum(raw_q["far"], raw_q["gt"], raw_q["vp"])
            s0, s1, s2 = sdm._compute_stratum_raw_scores(zd, raw_q["gt"], raw_q["wf"])
            return np.where(rg == 0, rank_gauss_1s(sdm.ref_s0, s0), np.where(rg == 1, rank_gauss_1s(sdm.ref_s1, s1), rank_gauss_1s(c2_s2_ref, s2)))

        return _eval_full_row(
            _rescore(raw_st), _rescore(raw_cr), _rescore(raw_tv), _rescore(raw_un),
            _rescore(raw_vh), _rescore(raw_lv)[lav_rw], _rescore(raw_fav), lav_eval_mask=lav_sl,
        )

    s2_lv160 = sdm._compute_stratum_raw_scores(sdm._compute_standardized_coords(raw_lv), raw_lv["gt"], raw_lv["wf"])[2][lav_rw]
    s2_fav_old80 = sdm._compute_stratum_raw_scores(sdm._compute_standardized_coords(raw_fav), raw_fav["gt"], raw_fav["wf"])[2][:n_prev_fav][y_fav[:n_prev_fav] == 0]
    exp1_sdm_c2_exchangeability = {
        "SDM_R3_Locked_TalkC2": _eval_full_row(out_st["sdm"], out_cr["sdm"], out_tv["sdm"], out_un["sdm"], out_vh["sdm"], out_lv["sdm"][lav_rw], out_fav["sdm"]),
        "SDM_TrueCrop_LAV80": _sdm_recal_c2(s2_lv160[:80], slice(80, 160)),
        "SDM_SameSourceCrop_FAV80": _sdm_recal_c2(s2_fav_old80),
    }

    # =========================================================================
    # EXP 2 (`R4-M4`): 2-Backbone (`V-JEPA 2 + AST` ONLY) vs. 3-Backbone (`+ B2`) vs. 5-Backbone!
    # =========================================================================
    print("[Exp 2] Evaluating 2-Backbone (V-JEPA2+AST ONLY) & 3-Backbone (+B2) vs 5-Backbone...", flush=True)
    # Fit Open-Fit Static (`hm_fit`) as in Panel A to verify why Panel A got 80.01% / 79.69%!
    vm_all, am_all, vd_all, ad_all = build_decoupled_vecs(s_all["vg32"], s_all["za32"][:, :, :768])
    mu_vso, sd_vso, P_vso = fit_whitener(vm_all[hm_fit_g].to(device), k=128)
    mu_aso, sd_aso, P_aso = fit_whitener(am_all[hm_fit_g].to(device), k=128)
    jso_hm = torch.cat([apply_whitener(vm_all[hm_fit_g].to(device), mu_vso, sd_vso, P_vso).cpu(), apply_whitener(am_all[hm_fit_g].to(device), mu_aso, sd_aso, P_aso).cpu()], dim=-1)
    p_vmo = fit_single_pca_model(vm_all[hm_fit_g], 128)
    p_amo = fit_single_pca_model(am_all[hm_fit_g], 128)
    p_jso = fit_single_pca_model(jso_hm, 64)

    def _open_z6_coords(vg_t: torch.Tensor, za_t: torch.Tensor, wf_q: np.ndarray, use_wf: bool = True) -> np.ndarray:
        vm, am, vd, ad = build_decoupled_vecs(vg_t, za_t)
        jso = torch.cat([apply_whitener(vm.to(device), mu_vso, sd_vso, P_vso).cpu(), apply_whitener(am.to(device), mu_aso, sd_aso, P_aso).cpu()], dim=-1)
        jdo = torch.cat([apply_whitener(vd.to(device), sdm.mu_vd, sdm.sd_vd, sdm.P_vd).cpu(), apply_whitener(ad.to(device), sdm.mu_ad, sdm.sd_ad, sdm.P_ad).cpu()], dim=-1)
        raws = [eval_single_pca_raw(p_vmo, vm), eval_single_pca_raw(p_amo, am), eval_single_pca_raw(p_jso, jso), eval_single_pca_raw(sdm.p_vd_op, vd), eval_single_pca_raw(sdm.p_ad_op, ad), eval_single_pca_raw(sdm.p_jd_op, jdo)]
        return raws

    raw6_op_mc = _open_z6_coords(s_all["vg32"][mix_cal_g], s_all["za32"][mix_cal_g, :, :768], w_fov_p2[mix_cal_l])

    def _eval_2b_openfit(raw_q, vg_q, za_q, use_wf: bool) -> np.ndarray:
        rq = _open_z6_coords(vg_q, za_q, raw_q["wf"], use_wf)
        wf = raw_q["wf"] if use_wf else np.ones_like(raw_q["wf"])
        g6 = [wf, np.ones_like(wf), wf, wf, np.ones_like(wf), wf]
        z6 = np.column_stack([g6[i] * (0.65 * rank_gauss_1s(raw6_op_mc[i][0], rq[i][0]) + 0.35 * rank_gauss_2s(raw6_op_mc[i][1], rq[i][1])) for i in range(6)])
        return np.sqrt(np.mean(softplus_np(z6, 1.5) ** 2, axis=1))

    s_2b_op_mc_ug = _eval_2b_openfit({"wf": w_fov_p2[mix_cal_l]}, s_all["vg32"][mix_cal_g], s_all["za32"][mix_cal_g, :, :768], False)
    s_2b_op_mc_wf = _eval_2b_openfit({"wf": w_fov_p2[mix_cal_l]}, s_all["vg32"][mix_cal_g], s_all["za32"][mix_cal_g, :, :768], True)

    def _pack_2b_open(use_wf: bool, ref_mc: np.ndarray) -> Dict:
        def _g(rq):
            return rank_gauss_1s(ref_mc, _eval_2b_openfit(rq, rq["sd"]["vg32"], rq["sd"]["za32"][:, :, :768], use_wf))
        return _eval_full_row(_g(raw_st), _g(raw_cr), _g(raw_tv), _g(raw_un), _g(raw_vh), _g(raw_lv)[lav_rw], _g(raw_fav))

    # Studio-Deconfounded (`Full-Fit` Static + `Open-Fit` Dynamic) 2-Backbone ONLY (`z6` from `sdm` — 0 extra backbones!)
    z_mc_d = sdm._compute_standardized_coords(sdm.cal_raw)
    s2b_fl_mc = np.sqrt(np.mean(softplus_np(z_mc_d["z6"], 1.5) ** 2, axis=1))
    sdyn_mc = np.sqrt(np.mean(softplus_np(z_mc_d["z_dyn3"], 1.5) ** 2, axis=1))
    scrop_2b_mc = np.sqrt(np.mean(softplus_np(np.column_stack([z_mc_d["z6"][:, 1], z_mc_d["z6"][:, 4], z_mc_d["z_aud"]]), 1.5) ** 2, axis=1))

    # 3-Backbone (`V-JEPA 2 + AST + 25fps Probe B2`, NO Depth/MC-3D, NO Wav2Vec2!):
    s3b_s0_mc = np.sqrt(np.mean(softplus_np(np.column_stack([z_mc_d["z6"], sdm.cal_raw["gt"] * z_mc_d["z_art25"]]), 1.5) ** 2, axis=1))
    s3b_s1_mc = (z_mc_d["z_art25"] + rank_gauss_1s(sdyn_mc[rg_mc == 1], sdyn_mc)) / math.sqrt(2.0)
    s3b_s2_mc = np.sqrt(np.mean(softplus_np(np.column_stack([z_mc_d["z_aud"], z_mc_d["z_art25"], np.sqrt(np.maximum(sdm.cal_raw["wf"], 1e-4)) * z_mc_d["z_knn"]]), 1.5) ** 2, axis=1))

    def _score_2b_variants(raw_q) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        zd = sdm._compute_standardized_coords(raw_q)
        rg = sdm.assign_stratum(raw_q["far"], raw_q["gt"], raw_q["vp"])
        s_fl = np.sqrt(np.mean(softplus_np(zd["z6"], 1.5) ** 2, axis=1))
        sdyn = np.sqrt(np.mean(softplus_np(zd["z_dyn3"], 1.5) ** 2, axis=1))
        scrop = np.sqrt(np.mean(softplus_np(np.column_stack([zd["z6"][:, 1], zd["z6"][:, 4], zd["z_aud"]]), 1.5) ** 2, axis=1))

        # 2B Single-Threshold
        z_2b_single = rank_gauss_1s(s2b_fl_mc, s_fl)
        # 2B + Mondrian
        z_2b_mond = np.where(rg == 0, rank_gauss_1s(s2b_fl_mc[rg_mc == 0], s_fl), np.where(rg == 1, rank_gauss_1s(sdyn_mc[rg_mc == 1], sdyn), rank_gauss_1s(scrop_2b_mc[tc_mc], scrop)))
        # 3B (`V-JEPA2 + AST + Probe B2`, no Depth/Wav2Vec2) + Mondrian
        s3_0 = np.sqrt(np.mean(softplus_np(np.column_stack([zd["z6"], raw_q["gt"] * zd["z_art25"]]), 1.5) ** 2, axis=1))
        s3_1 = (zd["z_art25"] + rank_gauss_1s(sdyn_mc[rg_mc == 1], sdyn)) / math.sqrt(2.0)
        s3_2 = np.sqrt(np.mean(softplus_np(np.column_stack([zd["z_aud"], zd["z_art25"], np.sqrt(np.maximum(raw_q["wf"], 1e-4)) * zd["z_knn"]]), 1.5) ** 2, axis=1))
        z_3b_mond = np.where(rg == 0, rank_gauss_1s(s3b_s0_mc[rg_mc == 0], s3_0), np.where(rg == 1, rank_gauss_1s(s3b_s1_mc[rg_mc == 1], s3_1), rank_gauss_1s(s3b_s2_mc[tc_mc], s3_2)))
        return z_2b_single, z_2b_mond, z_3b_mond

    all_raws = [raw_st, raw_cr, raw_tv, raw_un, raw_vh, raw_lv, raw_fav]
    v_2bs, v_2bm, v_3bm = zip(*[_score_2b_variants(rq) for rq in all_raws])

    exp2_backbone_simplification = {
        "2B_OpenFit_PanelA_Ungated": _pack_2b_open(False, s_2b_op_mc_ug),
        "2B_OpenFit_PanelA_WfGated": _pack_2b_open(True, s_2b_op_mc_wf),
        "2B_StudioDeconf_Single": _eval_full_row(v_2bs[0], v_2bs[1], v_2bs[2], v_2bs[3], v_2bs[4], v_2bs[5][lav_rw], v_2bs[6]),
        "2B_StudioDeconf_Mondrian": _eval_full_row(v_2bm[0], v_2bm[1], v_2bm[2], v_2bm[3], v_2bm[4], v_2bm[5][lav_rw], v_2bm[6]),
        "3B_NoDepth_NoW2V_Mondrian": _eval_full_row(v_3bm[0], v_3bm[1], v_3bm[2], v_3bm[3], v_3bm[4], v_3bm[5][lav_rw], v_3bm[6]),
        "5B_SDM_Conformal_Locked": exp1_sdm_c2_exchangeability["SDM_R3_Locked_TalkC2"],
    }

    # =========================================================================
    # EXP 3 (`R4-M5`): Routing-Free Conformal Max-Expert (Bonferroni / Sidak / Conformalized-Max)!
    # =========================================================================
    print("[Exp 3] Evaluating Routing-Free Conformal Max-Expert on Clean + 2D/3D Camera Warps...", flush=True)
    # Scene Expert `E_scene`: 2-Backbone (`z6` without MC-3D!) OR `s0` (with MC-3D); Face Expert `E_face`: pure pan-invariant `Probe B2` (`z_art25`)!
    # Active whenever a talking face is detected (`gt >= 0.35`, ZERO `v_pan` camera-motion gate! Crop gate `far > tau_crop` uses crop expert `s2_no_mc3d`).
    face_mc = sdm.cal_raw["gt"] >= 0.35
    b2_cal_ref = z_mc_d["z_art25"][face_mc]

    def _routing_free_scores(raw_q, use_2b_scene: bool = True) -> Dict[str, np.ndarray]:
        zd = sdm._compute_standardized_coords(raw_q)
        is_crop = raw_q["far"] > sdm.tau_crop
        has_talk_face = raw_q["gt"] >= 0.35  # 100% invariant to camera pans!

        if use_2b_scene:
            e_scene_cal = s2b_fl_mc
            e_scene_q = np.sqrt(np.mean(softplus_np(zd["z6"], 1.5) ** 2, axis=1))
        else:
            e_scene_cal, _, _ = sdm._compute_stratum_raw_scores(z_mc_d, sdm.cal_raw["gt"], sdm.cal_raw["wf"])
            e_scene_q, _, _ = sdm._compute_stratum_raw_scores(zd, raw_q["gt"], raw_q["wf"])

        # For tight crops (`far > tau_crop`), full-frame scene is muted (`wf ~ 0.08`), so replace scene expert with crop expert `s2` (calibrated on `lav80` true tight crops!)
        _, _, s2_q = sdm._compute_stratum_raw_scores(zd, raw_q["gt"], raw_q["wf"])
        p_scene_full = conformal_pvalue(e_scene_cal, e_scene_q)
        p_crop = conformal_pvalue(s2_lv160[:80], s2_q)
        p_base = np.where(is_crop, p_crop, p_scene_full)
        p_b2 = conformal_pvalue(b2_cal_ref, zd["z_art25"])

        p_min = np.minimum(p_base, p_b2)
        p_bonf = np.where(has_talk_face & (~is_crop), np.minimum(1.0, 2.0 * p_min), p_base)
        p_sidak = np.where(has_talk_face & (~is_crop), 1.0 - (1.0 - p_min) ** 2, p_base)

        # Conformalized-Max: calibrate `max(z_scene, z_b2)` directly on `face_mc` talking clips in `mix_cal`!
        z_sc_mc = pval_to_z(conformal_pvalue(e_scene_cal, e_scene_cal))
        z_b2_mc = pval_to_z(conformal_pvalue(b2_cal_ref, z_mc_d["z_art25"]))
        max_cal_ref = np.maximum(z_sc_mc, z_b2_mc)[face_mc]
        z_max_q = np.maximum(pval_to_z(p_scene_full), pval_to_z(p_b2))
        p_conf_max = np.where(is_crop, p_crop, np.where(has_talk_face, conformal_pvalue(max_cal_ref, z_max_q), conformal_pvalue(e_scene_cal[~face_mc], e_scene_q)))

        return {
            "bonferroni": pval_to_z(p_bonf),
            "sidak": pval_to_z(p_sidak),
            "conformal_max": pval_to_z(p_conf_max),
        }

    rf_packs_2b = [_routing_free_scores(rq, use_2b_scene=True) for rq in all_raws]
    rf_packs_5b = [_routing_free_scores(rq, use_2b_scene=False) for rq in all_raws]

    # Load 2D Pan & 3D Ken Burns DIBR Attack Caches (`100` Reals + `80` KlingAvatar)
    def _load_atk(tag: str):
        pref = f"{feat_dir}/r2_px_{tag}"
        with h5py.File(f"{pref}_base.h5", "r") as f:
            zv_x, ast_x, pa_x = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        return sdm.extract_raw_from_tensors(zv_x, ast_x, pa_x, dict(np.load(f"{pref}_dirB.npz")), dict(np.load(f"{pref}_art25.npz")))

    rx_rc, rx_rp = _load_atk("real100_clean"), _load_atk("real100_pan2d")
    rx_kc, rx_kp, rx_kd = _load_atk("ka80_clean"), _load_atk("ka80_pan2d"), _load_atk("ka80_dibr3d")

    def _eval_atk_variant(fn_score: Callable) -> Dict:
        s_rc, s_rp = fn_score(rx_rc), fn_score(rx_rp)
        s_kc, s_kp, s_kd = fn_score(rx_kc), fn_score(rx_kp), fn_score(rx_kd)
        yk = np.r_[np.zeros(50, dtype=int), np.ones(80, dtype=int)]
        return {
            "real100_clean_fpr": round(float(100.0 * (s_rc > TAU_NORMAL_95).mean()), 2),
            "real100_pan2d_fpr": round(float(100.0 * (s_rp > TAU_NORMAL_95).mean()), 2),
            "clean_homol_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[50:], s_kc])["auroc"]), 2),
            "pan2d_homol_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[50:], s_kp])["auroc"]), 2),
            "dibr3d_homol_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[50:], s_kd])["auroc"]), 2),
            "clean_open_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[:50], s_kc])["auroc"]), 2),
            "pan2d_open_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[:50], s_kp])["auroc"]), 2),
            "dibr3d_open_auroc": round(float(compute_binary_metrics(yk, np.r_[s_rc[:50], s_kd])["auroc"]), 2),
            "clean_ka_tpr95": round(float(100.0 * (s_kc > TAU_NORMAL_95).mean()), 2),
            "pan2d_ka_tpr95": round(float(100.0 * (s_kp > TAU_NORMAL_95).mean()), 2),
            "dibr3d_ka_tpr95": round(float(100.0 * (s_kd > TAU_NORMAL_95).mean()), 2),
        }

    exp3_routing_free_max_expert = {
        "clean_benchmarks": {
            "2BScene_plus_B2_Bonferroni": _eval_full_row(*[p["bonferroni"] for p in rf_packs_2b[:5]], rf_packs_2b[5]["bonferroni"][lav_rw], rf_packs_2b[6]["bonferroni"], lav_eval_mask=slice(80, 160)),
            "2BScene_plus_B2_Sidak": _eval_full_row(*[p["sidak"] for p in rf_packs_2b[:5]], rf_packs_2b[5]["sidak"][lav_rw], rf_packs_2b[6]["sidak"], lav_eval_mask=slice(80, 160)),
            "2BScene_plus_B2_ConformalMax": _eval_full_row(*[p["conformal_max"] for p in rf_packs_2b[:5]], rf_packs_2b[5]["conformal_max"][lav_rw], rf_packs_2b[6]["conformal_max"], lav_eval_mask=slice(80, 160)),
            "5BScene_plus_B2_Sidak": _eval_full_row(*[p["sidak"] for p in rf_packs_5b[:5]], rf_packs_5b[5]["sidak"][lav_rw], rf_packs_5b[6]["sidak"], lav_eval_mask=slice(80, 160)),
            "5BScene_plus_B2_ConformalMax": _eval_full_row(*[p["conformal_max"] for p in rf_packs_5b[:5]], rf_packs_5b[5]["conformal_max"][lav_rw], rf_packs_5b[6]["conformal_max"], lav_eval_mask=slice(80, 160)),
        },
        "camera_attack_comparison": {
            "HardRouted_SDM_R3": _eval_atk_variant(lambda rq: sdm.score(rq)["sdm"]),
            "RoutingFree_2B_plus_B2_Bonferroni": _eval_atk_variant(lambda rq: _routing_free_scores(rq, True)["bonferroni"]),
            "RoutingFree_2B_plus_B2_Sidak": _eval_atk_variant(lambda rq: _routing_free_scores(rq, True)["sidak"]),
            "RoutingFree_2B_plus_B2_ConformalMax": _eval_atk_variant(lambda rq: _routing_free_scores(rq, True)["conformal_max"]),
            "RoutingFree_5B_plus_B2_Sidak": _eval_atk_variant(lambda rq: _routing_free_scores(rq, False)["sidak"]),
            "Standalone_Probe_B2_Only": _eval_atk_variant(lambda rq: sdm.score(rq)["z_art25"]),
        },
    }

    # =========================================================================
    # EXP 4 (`R4-M3(c)`): Adding `VGGSound` (`vg_cal` 250 clips + `vg_fit`) to Stratum-0!
    # =========================================================================
    print("[Exp 4] Testing VGGSound inclusion in C_0 & Fit (`vg_cal` 250 -> disjoint `vg_dev` 150)...", flush=True)
    vg_hold_idx = np.sort(np.concatenate([vg_dev_g, vg_cal_g]))
    is_vg_cal_in_hold = np.isin(vg_hold_idx, vg_cal_g)
    is_vg_dev_in_hold = np.isin(vg_hold_idx, vg_dev_g)
    assert int(is_vg_cal_in_hold.sum()) == 250 and int(is_vg_dev_in_hold.sum()) == 150

    # (a) Add `vg_cal` (250) to `C_0` ONLY (keeping subspaces fixed)
    ref_s0_plus_vg = np.concatenate([sdm.ref_s0, out_vh["single_s0"][is_vg_cal_in_hold]])
    s0_vgdev_a = rank_gauss_1s(ref_s0_plus_vg, out_vh["single_s0"][is_vg_dev_in_hold])
    s0_unff_a = rank_gauss_1s(ref_s0_plus_vg, out_un["single_s0"][un_ff_m])
    s0_st_a = np.where(out_st["stratum"] == 0, rank_gauss_1s(ref_s0_plus_vg, out_st["single_s0"]), out_st["sdm"])

    # (b) Also include `vg_fit` (`1,192` VGGSound clips) in 2-Backbone Static+Dynamic PCA AND `vg_cal` in `C_0`!
    idx_all_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g, tv_fit_g]))
    idx_open_vg_hm = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    mu_vs_all, sd_vs_all, P_vs_all = fit_whitener(vm_all[idx_all_fit].to(device), k=128)
    mu_as_all, sd_as_all, P_as_all = fit_whitener(am_all[idx_all_fit].to(device), k=128)
    mu_vd_oh, sd_vd_oh, P_vd_oh = fit_whitener(vd_all[idx_open_vg_hm].to(device), k=128)
    mu_ad_oh, sd_ad_oh, P_ad_oh = fit_whitener(ad_all[idx_open_vg_hm].to(device), k=128)
    p_vm_all = fit_single_pca_model(vm_all[idx_all_fit], 128)
    p_am_all = fit_single_pca_model(am_all[idx_all_fit], 128)
    p_js_all = fit_single_pca_model(torch.cat([apply_whitener(vm_all[idx_all_fit].to(device), mu_vs_all, sd_vs_all, P_vs_all).cpu(), apply_whitener(am_all[idx_all_fit].to(device), mu_as_all, sd_as_all, P_as_all).cpu()], dim=-1), 64)
    p_vd_oh = fit_single_pca_model(vd_all[idx_open_vg_hm], 128)
    p_ad_oh = fit_single_pca_model(ad_all[idx_open_vg_hm], 128)
    p_jd_oh = fit_single_pca_model(torch.cat([apply_whitener(vd_all[idx_open_vg_hm].to(device), mu_vd_oh, sd_vd_oh, P_vd_oh).cpu(), apply_whitener(ad_all[idx_open_vg_hm].to(device), mu_ad_oh, sd_ad_oh, P_ad_oh).cpu()], dim=-1), 64)

    def _raw6_vg_inclusive(vg_t, za_t):
        vm, am, vd, ad = build_decoupled_vecs(vg_t, za_t)
        js = torch.cat([apply_whitener(vm.to(device), mu_vs_all, sd_vs_all, P_vs_all).cpu(), apply_whitener(am.to(device), mu_as_all, sd_as_all, P_as_all).cpu()], dim=-1)
        jd = torch.cat([apply_whitener(vd.to(device), mu_vd_oh, sd_vd_oh, P_vd_oh).cpu(), apply_whitener(ad.to(device), mu_ad_oh, sd_ad_oh, P_ad_oh).cpu()], dim=-1)
        return [eval_single_pca_raw(p_vm_all, vm), eval_single_pca_raw(p_am_all, am), eval_single_pca_raw(p_js_all, js), eval_single_pca_raw(p_vd_oh, vd), eval_single_pca_raw(p_ad_oh, ad), eval_single_pca_raw(p_jd_oh, jd)]

    cal_vg_hm_tv_vg = torch.cat([raw_vh["sd"]["vg32"][is_vg_cal_in_hold], s_all["vg32"][mix_cal_g]], dim=0)
    cal_vg_hm_tv_za = torch.cat([raw_vh["sd"]["za32"][is_vg_cal_in_hold, :, :768], s_all["za32"][mix_cal_g, :, :768]], dim=0)
    cal_vg_hm_tv_wf = np.concatenate([raw_vh["wf"][is_vg_cal_in_hold], w_fov_p2[mix_cal_l]])
    r6_cal_inc = _raw6_vg_inclusive(cal_vg_hm_tv_vg, cal_vg_hm_tv_za)

    def _sc_inc(vg_t, za_t, wf_q):
        rq = _raw6_vg_inclusive(vg_t, za_t)
        g6 = [wf_q, np.ones_like(wf_q), wf_q, wf_q, np.ones_like(wf_q), wf_q]
        z6 = np.column_stack([g6[i] * (0.65 * rank_gauss_1s(r6_cal_inc[i][0], rq[i][0]) + 0.35 * rank_gauss_2s(r6_cal_inc[i][1], rq[i][1])) for i in range(6)])
        return np.sqrt(np.mean(softplus_np(z6, 1.5) ** 2, axis=1))

    s_inc_cal = _sc_inc(cal_vg_hm_tv_vg, cal_vg_hm_tv_za, cal_vg_hm_tv_wf)
    rg_inc_cal = np.concatenate([out_vh["stratum"][is_vg_cal_in_hold], rg_mc])
    ref_inc_c0 = s_inc_cal[rg_inc_cal == 0]
    z_inc_vgdev = rank_gauss_1s(ref_inc_c0, _sc_inc(raw_vh["sd"]["vg32"][is_vg_dev_in_hold], raw_vh["sd"]["za32"][is_vg_dev_in_hold, :, :768], raw_vh["wf"][is_vg_dev_in_hold]))
    z_inc_unff = rank_gauss_1s(ref_inc_c0, _sc_inc(raw_un["sd"]["vg32"][un_ff_m], raw_un["sd"]["za32"][un_ff_m, :, :768], raw_un["wf"][un_ff_m]))
    z_inc_st0 = rank_gauss_1s(ref_inc_c0, _sc_inc(raw_st["sd"]["vg32"], raw_st["sd"]["za32"][:, :, :768], raw_st["wf"]))
    z_inc_st = np.where(out_st["stratum"] == 0, z_inc_st0, out_st["sdm"])

    exp4_vggsound_exchangeability = {
        "Before_VGG_In_C0_on_vgdev150": {
            "vgdev150_real_fpr_tau95": round(float(100.0 * (out_vh["sdm"][is_vg_dev_in_hold] > TAU_NORMAL_95).mean()), 2),
            "vgdev150_vs_unseen400_auroc": round(float(compute_binary_metrics(np.r_[np.zeros(150, dtype=int), np.ones(400, dtype=int)], np.r_[out_vh["sdm"][is_vg_dev_in_hold], out_un["sdm"][un_ff_m]])["auroc"]), 2),
            "mvad_ugc500_real_fpr_tau95": round(float(100.0 * (out_st["sdm"][y_st == 0] > TAU_NORMAL_95).mean()), 2),
            "mvad_all_auroc": round(float(compute_binary_metrics(y_st, out_st["sdm"])["auroc"]), 2),
        },
        "Add_VGGCal250_to_C0_Only": {
            "vgdev150_real_fpr_tau95": round(float(100.0 * (s0_vgdev_a > TAU_NORMAL_95).mean()), 2),
            "vgdev150_vs_unseen400_auroc": round(float(compute_binary_metrics(np.r_[np.zeros(150, dtype=int), np.ones(400, dtype=int)], np.r_[s0_vgdev_a, s0_unff_a])["auroc"]), 2),
            "mvad_ugc500_real_fpr_tau95": round(float(100.0 * (s0_st_a[y_st == 0] > TAU_NORMAL_95).mean()), 2),
            "mvad_all_auroc": round(float(compute_binary_metrics(y_st, s0_st_a)["auroc"]), 2),
        },
        "Add_VGGFit1192_and_VGGCal250_2B": {
            "vgdev150_real_fpr_tau95": round(float(100.0 * (z_inc_vgdev > TAU_NORMAL_95).mean()), 2),
            "vgdev150_vs_unseen400_auroc": round(float(compute_binary_metrics(np.r_[np.zeros(150, dtype=int), np.ones(400, dtype=int)], np.r_[z_inc_vgdev, z_inc_unff])["auroc"]), 2),
            "mvad_ugc500_real_fpr_tau95": round(float(100.0 * (z_inc_st[y_st == 0] > TAU_NORMAL_95).mean()), 2),
            "mvad_all_auroc": round(float(compute_binary_metrics(y_st, z_inc_st)["auroc"]), 2),
        },
    }

    report = {
        "wall_seconds": round(time.time() - t0, 1),
        "exp1_mondrian_on_all_baselines": exp1_mondrian_baselines,
        "exp1b_sdm_true_crop_c2": exp1_sdm_c2_exchangeability,
        "exp2_backbone_simplification": exp2_backbone_simplification,
        "exp3_routing_free_max_expert": exp3_routing_free_max_expert,
        "exp4_vggsound_exchangeability": exp4_vggsound_exchangeability,
    }
    out_p = f"{res_dir}/r4_step1_cached_audit.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(report, fo, indent=2)
    print(f"\n[R4-Step1 DONE in {time.time() - t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
