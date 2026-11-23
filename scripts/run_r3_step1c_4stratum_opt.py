# -*- coding: utf-8 -*-
"""R3 Step 1c: 4-Stratum Exchangeable Mondrian Calibration (`Scene / Moving-Talk / Studio-Portrait / Tight-Crop`)."""

from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import build_cmvn_articulatory_tensors
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import extract_full_v4_features_for_windows
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5, fit_ridge_np, predict_ridge_np
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache, compute_nmt_branches
from scripts.run_surgical_dirB_v4 import build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def get_far(dd):
    if "far" in dd:
        return dd["far"]
    wf = np.clip(dd["wf"], 1e-6, 1.0 - 1e-6)
    return np.where(dd["wf"] >= 0.999, 0.0, np.maximum(0.0, 0.24 - np.log(wf / (1.0 - wf)) / 16.0))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    R, meta = payload["R"], payload["meta"]
    rhm, rtvc, rmx, rtc = R["hm"], R["tv_c"], R["mix"], R["talk"]
    std_y, std_mods = meta["std_y"], meta["std_mods"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    vg_fit_g = splits["vg_fit"]
    tv_test_g = splits["tv_test_locked_offset"]
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, tv_fit_g]))

    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    tv_test_local = tv_test_g - (n_r1 + n_hm)

    with h5py.File(f"{feat_dir}/test_mvad.h5", "r") as f:
        zv_st, pa_st = f["z_v"][:], f["phys_aud"][:]
    sv5_st = extract_mc3d_and_multihorizon_v5(zv_st, np.load(f"{feat_dir}/test_mvad_ast32.npy"), pa_st, dict(np.load(f"{feat_dir}/test_mvad_surgical_dirB.npz")))

    with h5py.File(f"{feat_dir}/test_mvad_crf23.h5", "r") as f:
        zv_cr, pa_cr = f["z_v"][:], f["phys_aud"][:]
    sv5_cr = extract_mc3d_and_multihorizon_v5(zv_cr, np.load(f"{feat_dir}/test_mvad_crf23_ast32.npy"), pa_cr, dict(np.load(f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz")))

    with h5py.File(f"{feat_dir}/cross_unseen2026_base.h5", "r") as f:
        zv_un, ast_un, pa_un = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    sv5_un = extract_mc3d_and_multihorizon_v5(zv_un, ast_un, pa_un, dict(np.load(f"{feat_dir}/cross_unseen2026_dirB.npz")))

    fav_items = json.load(open(f"{root}/manifests/untouched_fakeavceleb_320.json"))
    zv_fv, ast_fv, pa_fv, bp_fv = extract_full_v4_features_for_windows(fav_items, f"{feat_dir}/untouched_fakeavceleb_320", root, device, use_win_start=False)
    ap_fv = dict(np.load(f"{feat_dir}/untouched_fakeavceleb_320_art25.npz"))
    sd_fv = extract_rich_world_features(zv_fv, ast_fv, pa_fv)
    sb_fv = build_surgical_dirB_tensors(zv_fv, ast_fv, pa_fv, bp_fv)
    sv5_fv = extract_mc3d_and_multihorizon_v5(zv_fv, ast_fv, pa_fv, bp_fv)
    t25_fv = build_cmvn_articulatory_tensors(ap_fv, bp_fv)
    gt_fv, wf_fv = compute_talking_and_fov_gates(ap_fv, sv5_fv["mc_X"])
    y_fav = np.array([it["label"] for it in fav_items], dtype=np.int64)
    mods_fav = np.array([it["modality_type"] for it in fav_items])
    cids_fav = np.array([it["celeb_id"] for it in fav_items])

    # Build R_fav with FULL-FIT Wav2Vec2 PCA (`pw_full` fit on `idx_full_fit` so real speech has 0 shift!)
    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_tv_safe = {k: v.copy() for k, v in art_tv_all.items()}
    for k in art_tv_safe:
        art_tv_safe[k][tv_test_local] = 0
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_safe[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    b_tv_zp = dirb_tv["za_proj64"].copy()
    b_tv_zp[tv_test_local] = 0
    t25_p2 = build_cmvn_articulatory_tensors(art_p2, {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)})
    g_talk_p2, _ = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])
    hm_fit_l, tv_fit_l = hm_fit_g - n_r1, tv_fit_g - n_r1
    talk_fit_l = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = talk_fit_l[g_talk_p2[talk_fit_l] >= 0.35]

    with torch.no_grad():
        mu_vjo, sd_vjo, P_vjo = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_ajo, sd_ajo, P_ajo = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dlo, sd_dlo, P_dlo = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"], dim=-1), F.normalize(s_all["a_static"], dim=-1)], dim=-1)[idx_full_fit].cuda(), dim=-1)

    pv_o = fit_single_pca_model(s_all["v_vec"][hm_fit_g], 128)
    pa_o = fit_single_pca_model(s_all["a_vec"][hm_fit_g], 128)
    ppa_o = fit_single_pca_model(s_all["pa_vec"][hm_fit_g], 20)
    pd_o = fit_single_pca_model(sb_all["d_lat_vec"][hm_fit_g], 128)
    pmh_o = fit_single_pca_model(sv5_all["mh_gv"][hm_fit_g], 128)
    pw_full = fit_single_pca_model(sb_all["w2v_vec"][idx_full_fit], 128)  # Deconfounded speech PCA!
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)
    pj_o = fit_single_pca_model(torch.cat([apply_whitener(s_all["v_vec"].cuda(), mu_vjo, sd_vjo, P_vjo).cpu(), apply_whitener(s_all["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu(), s_all["pa_vec"], s_all["av_sync"]], dim=-1)[hm_fit_g], 80)
    pj3_o = fit_single_pca_model(torch.cat([apply_whitener(sb_all["d_lat_vec"].cuda(), mu_dlo, sd_dlo, P_dlo).cpu(), sb_all["d_phys_sum"], s_all["pa_vec"], sb_all["d_av_sync"], apply_whitener(s_all["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu()[:, :64]], dim=-1)[hm_fit_g], 72)

    # Also update rwo/mwo in R splits with `pw_full` to check if speech-PCA deconfounding lowers HuMoSet w=1 FPR!
    rvo_fv, mvo_fv = eval_single_pca_raw(pv_o, sd_fv["v_vec"])
    rao_fv, mao_fv = eval_single_pca_raw(pa_o, sd_fv["a_vec"])
    rpao_fv, _ = eval_single_pca_raw(ppa_o, sd_fv["pa_vec"])
    rjo_fv, _ = eval_single_pca_raw(pj_o, torch.cat([apply_whitener(sd_fv["v_vec"].cuda(), mu_vjo, sd_vjo, P_vjo).cpu(), apply_whitener(sd_fv["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu(), sd_fv["pa_vec"], sd_fv["av_sync"]], dim=-1))
    rdo_fv, _ = eval_single_pca_raw(pd_o, sb_fv["d_lat_vec"])
    rj3o_fv, _ = eval_single_pca_raw(pj3_o, torch.cat([apply_whitener(sb_fv["d_lat_vec"].cuda(), mu_dlo, sd_dlo, P_dlo).cpu(), sb_fv["d_phys_sum"], sd_fv["pa_vec"], sb_fv["d_av_sync"], apply_whitener(sd_fv["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu()[:, :64]], dim=-1))
    rmho_fv, mmho_fv = eval_single_pca_raw(pmh_o, sv5_fv["mh_gv"])
    rwo_fv, mwo_fv = eval_single_pca_raw(pw_full, sb_fv["w2v_vec"])
    mcr_fv = predict_ridge_np(sv5_fv["mc_X"], mc_ridge) - sv5_fv["mc_Y"]
    rk25_fv, mk25_fv = eval_single_pca_raw(p_vkin25, t25_fv["vkin25_vec"])
    with torch.no_grad():
        st_q_fv = F.normalize(torch.cat([F.normalize(sd_fv["v_static"], dim=-1), F.normalize(sd_fv["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
        knn_f_fv = (1.0 - torch.topk(st_q_fv @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
    R_fav = {
        "rvo": rvo_fv, "mvo": mvo_fv, "rao": rao_fv, "mao": mao_fv, "rpao": rpao_fv,
        "rjo": rjo_fv, "rdo": rdo_fv, "rj3o": rj3o_fv, "rmho": rmho_fv, "mmho": mmho_fv,
        "rwo": rwo_fv, "mwo": mwo_fv, "mcr_f": mcr_fv, "rk25": rk25_fv, "mk25": mk25_fv,
        "bs25": t25_fv["bio25_scalars"].numpy(), "curv_g": np.asarray(sd_fv["curv_g"]),
        "curv_p": np.asarray(sd_fv["curv_p"]), "av_s": sd_fv["av_sync"][:, 1].numpy(),
        "knn_f": knn_f_fv, "gt": gt_fv, "wf": wf_fv, "far": ap_fv["face_area_ratio"],
        "vpan": sv5_fv["mc_X"][:, 0],
    }

    # Recompute rwo/mwo with pw_full on rhm, rtvc, rmx, R["std"], R["crf"], R["tv"], R["unseen"], R["lav"]
    rhm["rwo"], rhm["mwo"] = eval_single_pca_raw(pw_full, sb_all["w2v_vec"][hm_cal_g])
    rtvc["rwo"], rtvc["mwo"] = eval_single_pca_raw(pw_full, sb_all["w2v_vec"][tv_cal_g])
    rmx["rwo"], rmx["mwo"] = np.concatenate([rhm["rwo"], rtvc["rwo"]]), np.concatenate([rhm["mwo"], rtvc["mwo"]])
    R["std"]["rwo"], R["std"]["mwo"] = eval_single_pca_raw(pw_full, torch.from_numpy(np.load(f"{feat_dir}/test_mvad_surgical_dirB.npz")["w2v_vec"].astype(np.float32)))
    R["crf"]["rwo"], R["crf"]["mwo"] = eval_single_pca_raw(pw_full, torch.from_numpy(np.load(f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz")["w2v_vec"].astype(np.float32)))
    R["tv"]["rwo"], R["tv"]["mwo"] = eval_single_pca_raw(pw_full, torch.from_numpy(dirb_tv["w2v_vec"][tv_test_local].astype(np.float32)))
    R["unseen"]["rwo"], R["unseen"]["mwo"] = eval_single_pca_raw(pw_full, torch.from_numpy(np.load(f"{feat_dir}/cross_unseen2026_dirB.npz")["w2v_vec"].astype(np.float32)))
    lav_dirb = sorted(Path(feat_dir).glob("*lav*dirB.npz"))[0]
    R["lav"]["rwo"], R["lav"]["mwo"] = eval_single_pca_raw(pw_full, torch.from_numpy(np.load(lav_dirb)["w2v_vec"].astype(np.float32)))

    rhm["vpan"] = sv5_all["mc_X"][hm_cal_g, 0]
    rtvc["vpan"] = sv5_all["mc_X"][tv_cal_g, 0]
    rmx["vpan"] = np.concatenate([rhm["vpan"], rtvc["vpan"]])
    R["std"]["vpan"] = sv5_st["mc_X"][:, 0]
    R["crf"]["vpan"] = sv5_cr["mc_X"][:, 0]
    R["tv"]["vpan"] = sv5_all["mc_X"][tv_test_g, 0]
    R["unseen"]["vpan"] = sv5_un["mc_X"][:, 0]
    R["lav"]["vpan"] = np.zeros_like(R["lav"]["wf"])

    # Also add Crop-Invariant Static AV k-NN (`st_talk_bank` from `TalkVid_fit` + `HarmonySet_fit`) for Stratum 3 (`crop`)!
    # Notice `knn_f` (`V-JEPA2 + AST` static cosine k-NN) captures voice-face mismatch on `FakeAVCeleb F-F`!
    far_tv_fit = art_p2["face_area_ratio"][tv_fit_l]
    vpan_tv_fit = sv5_all["mc_X"][tv_fit_g, 0]
    tau_crop = float(np.quantile(far_tv_fit, 0.998))   # 0.2264
    tau_vpan = float(np.quantile(vpan_tv_fit, 0.90))   # 0.2008

    # Check 1: Pure w = 1 Global NMT-Deconf with `pw_full` (0 synthetic weights!)
    b_mx = compute_nmt_branches(rmx, rmx, rtc, use_rg=True)
    s_mx1 = np.sqrt(np.sum(softplus_np(b_mx["z_mat"], 1.5)**2, axis=1))
    t95_1 = float(np.quantile(s_mx1, 0.95))
    b_st = compute_nmt_branches(R["std"], rmx, rtc, use_rg=True)
    s_st1 = np.sqrt(np.sum(softplus_np(b_st["z_mat"], 1.5)**2, axis=1))
    b_hu = compute_nmt_branches(R["unseen"], rmx, rtc, use_rg=True)
    s_hu1 = np.sqrt(np.sum(softplus_np(b_hu["z_mat"], 1.5)**2, axis=1))[humo_m]
    b_tv = compute_nmt_branches(R["tv"], rmx, rtc, use_rg=True)
    s_tv1 = np.sqrt(np.sum(softplus_np(b_tv["z_mat"], 1.5)**2, axis=1))
    q1 = eval_mvad_quads(std_y, std_mods, s_st1)
    print(f"[Global w=1 with Speech-Deconf pw_full] MVAD={q1['auroc']:.2f}% (F-F={q1['F-F']:.2f}, R-F={q1['R-F']:.2f}, F-R={q1['F-R']:.2f}, TPR@5={q1['tpr5']:.2f}%) | FPR: UGC={100*(s_st1[std_y==0]>t95_1).mean():.2f}%, TV={100*(s_tv1>t95_1).mean():.2f}%, HuMo={100*(s_hu1>t95_1).mean():.2f}%", flush=True)

    # Check 2: 4-Stratum Exchangeable Mondrian Calibration (`0: Open Non-Talk`, `1: Handheld/Moving Talk`, `2: Studio Portrait`, `3: Tight Crop`)
    def get_reg4(dd):
        far = get_far(dd)
        c = far > tau_crop
        talk = (~c) & (dd["gt"] >= 0.35)
        studio = talk & (dd["vpan"] <= tau_vpan) & (far >= 0.032)
        moving_talk = talk & (~studio)
        return np.where(c, 3, np.where(studio, 2, np.where(moving_talk, 1, 0)))

    rg_hm = get_reg4(rhm)
    rg_tv = get_reg4(rtvc)
    rg_mx = get_reg4(rmx)
    print(f"4-Stratum Cal Sizes: S0(hm_open)={(rg_hm==0).sum()} | S1(hm_mov_talk)={(rg_hm==1).sum()} | S2(studio_port)={(rg_mx==2).sum()} | S3(crop_ref)={len(rtc['rk25'])}", flush=True)
    rg_st = get_reg4(R["std"])
    print(f"MVAD F-R Strata: S0={(rg_st[std_mods=='fake_real']==0).sum()}, S1={(rg_st[std_mods=='fake_real']==1).sum()}, S2={(rg_st[std_mods=='fake_real']==2).sum()}, S3={(rg_st[std_mods=='fake_real']==3).sum()}", flush=True)

    for crop_inc_knn in [False, True]:
        def raw_4strata(dd):
            b = compute_nmt_branches(dd, rmx, rtc, use_rg=True)
            zm = b["z_mat"]
            z_art = b["z_art25_ungated"]
            # S0 (Open Scene): equal norm of 7 macro branches
            s0 = np.sqrt(np.mean(softplus_np(zm[:, :7], 1.5)**2, axis=1))
            # S1 (Moving/Handheld Talk): equal norm of macro `s0` and `z_art`
            s1 = np.sqrt(0.5 * s0**2 + 0.5 * softplus_np(z_art, 1.5)**2)
            # S2 (Stationary Studio Portrait): 1:1 equal norm of `z_art` and `(aud+phon50+macro)`
            s2 = 0.65 * z_art + 0.35 * s0
            # S3 (Tight Crop): equal norm of `[aud, phon50, z_art]` (+ un-gated `knn_f` if crop_inc_knn!)
            if crop_inc_knn:
                z_knn_ug = rank_gauss_1s(rtc["knn_f"], dd["knn_f"])
                s3 = np.sqrt((softplus_np(zm[:, 1], 1.5)**2 + softplus_np(zm[:, 6], 1.5)**2 + softplus_np(z_art, 1.5)**2 + softplus_np(z_knn_ug, 1.5)**2) / 4.0)
            else:
                s3 = np.sqrt((softplus_np(zm[:, 1], 1.5)**2 + softplus_np(zm[:, 6], 1.5)**2 + softplus_np(z_art, 1.5)**2) / 3.0)
            return s0, s1, s2, s3

        s0_h, s1_h, _, _ = raw_4strata(rhm)
        ref0 = s0_h[rg_hm == 0]
        ref1 = s1_h[rg_hm == 1] if (rg_hm == 1).sum() >= 15 else s1_h[rg_hm <= 1]
        _, _, s2_m, _ = raw_4strata(rmx)
        ref2 = s2_m[rg_mx == 2]
        _, _, _, s3_tc = raw_4strata(rtc)
        ref3 = s3_tc

        def mond4(dd):
            rg = get_reg4(dd)
            s0, s1, s2, s3 = raw_4strata(dd)
            a0 = rank_gauss_1s(ref0, s0)
            a1 = rank_gauss_1s(ref1, s1)
            a2 = rank_gauss_1s(ref2, s2)
            a3 = rank_gauss_1s(ref3, s3)
            return np.select([rg == 0, rg == 1, rg == 2, rg == 3], [a0, a1, a2, a3])

        t95 = 1.6448536
        a_st = mond4(R["std"])
        a_cr = mond4(R["crf"])
        a_tv = mond4(R["tv"])
        a_un = mond4(R["unseen"])
        a_lv = mond4(R["lav"])
        a_fv = mond4(R_fav)

        qm = eval_mvad_quads(std_y, std_mods, a_st)
        qc = eval_mvad_quads(meta["crf_y"], meta["crf_mods"], a_cr)
        qf = eval_mvad_quads(y_fav, mods_fav, a_fv)
        wins = sum(1.0 if a_fv[np.where((cids_fav==c)&(mods_fav=="fake_real"))[0][0]] > a_fv[np.where((cids_fav==c)&(mods_fav=="real_real"))[0][0]] else 0.0 for c in sorted(set(cids_fav)))
        fav_p = 100.0 * wins / len(set(cids_fav))
        auc_ka = compute_binary_metrics(std_y[(std_y==0)|(meta["std_srcs"]=="KlingAvatar")], a_st[(std_y==0)|(meta["std_srcs"]=="KlingAvatar")])["auroc"]
        tpr_ka = 100.0 * (a_st[meta["std_srcs"]=="KlingAvatar"] > t95).mean()
        auc_w21 = compute_binary_metrics(std_y[(std_y==0)|(meta["std_srcs"]=="Wan2.1_A2V")], a_st[(std_y==0)|(meta["std_srcs"]=="Wan2.1_A2V")])["auroc"]
        tpr_w21 = 100.0 * (a_st[meta["std_srcs"]=="Wan2.1_A2V"] > t95).mean()
        pids = meta["parent_ids_np"]; vy = np.asarray(meta["lav_y"], dtype=int)
        vs = np.array([float(a_lv[pids==p].max()) for p in range(len(vy))])
        lv_auc = compute_binary_metrics(vy, vs)["auroc"]
        print(f"\n[Mondrian 4-Stratum | crop_knn={crop_inc_knn}]")
        print(f"  MVAD : All={qm['auroc']:5.2f}% (F-F={qm['F-F']:5.2f}, R-F={qm['R-F']:5.2f}, F-R={qm['F-R']:5.2f} | KA={auc_ka:5.2f}/TPR={tpr_ka:4.1f}%, W21={auc_w21:5.2f}/TPR={tpr_w21:4.1f}%) | TPR@5={qm['tpr5']:5.2f}% | TPR@1={qm['tpr1']:5.2f}% | TPR@t95={100*(a_st[std_y==1]>t95).mean():4.1f}%")
        print(f"  CRF23: All={qc['auroc']:5.2f}% (F-F={qc['F-F']:5.2f}, R-F={qc['R-F']:5.2f}, F-R={qc['F-R']:5.2f})")
        print(f"  5x Real FPR@tau95: UGC={100*(a_st[std_y==0]>t95).mean():4.2f}% | TV={100*(a_tv>t95).mean():4.2f}% | HuMo={100*(a_un[humo_m]>t95).mean():4.2f}% | LAV={100*(a_lv[meta['lav_real_first_win']]>t95).mean():4.2f}% (VidAUC={lv_auc:5.2f}%, VidTPR={100*(vs[vy==1]>t95).mean():4.1f}%) | FakeAV={100*(a_fv[y_fav==0]>t95).mean():4.2f}% (TPR={100*(a_fv[y_fav==1]>t95).mean():4.1f}%)")
        print(f"  FakeAV Deployed: All={qf['auroc']:5.2f}% (F-F={qf['F-F']:5.2f}, R-F={qf['R-F']:5.2f}, F-R={qf['F-R']:5.2f}, PairedFR={fav_p:5.2f}%)")


if __name__ == "__main__":
    main()
