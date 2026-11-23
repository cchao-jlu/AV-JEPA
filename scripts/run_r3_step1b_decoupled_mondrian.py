# -*- coding: utf-8 -*-
"""R3 Step 1b: Decoupled L2-Normalized Static+Dynamic Subspaces + Mondrian Calibration."""

from __future__ import annotations
import glob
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
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def build_decoupled_vecs(vg_in: torch.Tensor, za_in: torch.Tensor):
    with torch.no_grad():
        vg = F.normalize(vg_in.cuda(), dim=-1)
        za = F.normalize(za_in.cuda(), dim=-1)
        vm = vg.mean(1).cpu()
        am = za.mean(1).cpu()
        dv1 = vg[:, 1:] - vg[:, :-1]
        dv2 = dv1[:, 1:] - dv1[:, :-1]
        dvh2 = vg[:, 2:] - vg[:, :-2]
        dvh4 = vg[:, 4:] - vg[:, :-4]
        da1 = za[:, 1:] - za[:, :-1]
        da2 = da1[:, 1:] - da1[:, :-1]
        dah2 = za[:, 2:] - za[:, :-2]
        dah4 = za[:, 4:] - za[:, :-4]
        vd = torch.cat([dv1.std(1), dv2.std(1), dvh2.std(1), dvh4.std(1)], dim=-1).cpu()
        ad = torch.cat([da1.std(1), da2.std(1), dah2.std(1), dah4.std(1)], dim=-1).cpu()
    return vm, am, vd, ad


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
    s_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    tv_test_g = splits["tv_test_locked_offset"]
    mix_cal_g = np.concatenate([hm_cal_g, tv_cal_g])
    full_fit_p2 = np.sort(np.concatenate([hm_fit_g, tv_fit_g]))

    def load_vg_za_vpan(h5_p, ast_p=None, bp_p=None):
        with h5py.File(h5_p, "r") as f:
            zv = f["z_v"][:]
            pa = f["phys_aud"][:]
            ast = f["ast32"][:] if ast_p is None else np.load(ast_p)
        sd = extract_rich_world_features(zv, ast, pa)
        vpan = None
        if bp_p is not None and os.path.exists(bp_p):
            sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, dict(np.load(bp_p)))
            vpan = sv5["mc_X"][:, 0]
        return sd["vg32"], sd["za32"][:, :, :768], vpan

    vg_st, za_st, vpan_st = load_vg_za_vpan(f"{feat_dir}/test_mvad.h5", f"{feat_dir}/test_mvad_ast32.npy", f"{feat_dir}/test_mvad_surgical_dirB.npz")
    vg_cr, za_cr, vpan_cr = load_vg_za_vpan(f"{feat_dir}/test_mvad_crf23.h5", f"{feat_dir}/test_mvad_crf23_ast32.npy", f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz")
    vg_un, za_un, vpan_un = load_vg_za_vpan(f"{feat_dir}/cross_unseen2026_base.h5", None, f"{feat_dir}/cross_unseen2026_dirB.npz")
    lav_h5 = sorted(glob.glob(f"{feat_dir}/*lav*base.h5"))[0]
    vg_lv, za_lv, _ = load_vg_za_vpan(lav_h5)

    fav_items = json.load(open(f"{root}/manifests/untouched_fakeavceleb_320.json"))
    zv_fv, ast_fv, pa_fv, bp_fv = extract_full_v4_features_for_windows(fav_items, f"{feat_dir}/untouched_fakeavceleb_320", root, device, use_win_start=False)
    sd_fv = extract_rich_world_features(zv_fv, ast_fv, pa_fv)
    vg_fv, za_fv = sd_fv["vg32"], sd_fv["za32"][:, :, :768]
    ap_fv = dict(np.load(f"{feat_dir}/untouched_fakeavceleb_320_art25.npz"))
    sv5_fv = extract_mc3d_and_multihorizon_v5(zv_fv, ast_fv, pa_fv, bp_fv)
    t25_fv = build_cmvn_articulatory_tensors(ap_fv, bp_fv)
    gt_fv, wf_fv = compute_talking_and_fov_gates(ap_fv, sv5_fv["mc_X"])
    y_fav = np.array([it["label"] for it in fav_items], dtype=np.int64)
    mods_fav = np.array([it["modality_type"] for it in fav_items])
    cids_fav = np.array([it["celeb_id"] for it in fav_items])

    # Also build Probe B2 (`z_art25_ungated`) on all datasets from D_fit^talk (`p_vkin25`)!
    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    tv_test_local = tv_test_g - (n_r1 + n_hm)
    art_tv_safe = {k: v.copy() for k, v in art_tv_all.items()}
    for k in art_tv_safe:
        art_tv_safe[k][tv_test_local] = 0
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_safe[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    b_tv_zp = dirb_tv["za_proj64"].copy()
    b_tv_zp[tv_test_local] = 0
    t25_p2 = build_cmvn_articulatory_tensors(art_p2, {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)})
    g_talk_p2, _ = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])
    hm_fit_l, tv_fit_l = hm_fit_g - n_r1, tv_fit_g - n_r1
    talk_fit_l = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = talk_fit_l[g_talk_p2[talk_fit_l] >= 0.35]
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    rk25_fv, mk25_fv = eval_single_pca_raw(p_vkin25, t25_fv["vkin25_vec"])

    def calc_art25(rk, mk, bs):
        b25c = rtc["bs25"]
        zkc = (
            0.52 * rank_gauss_1s(rtc["rk25"], rtc["rk25"])
            + 0.18 * rank_gauss_2s(rtc["mk25"], rtc["mk25"])
            + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b25c[:, 6] + b25c[:, 7])
            + 0.10 * rank_gauss_1s(-b25c[:, 4], -b25c[:, 4])
            + 0.08 * rank_gauss_2s(b25c[:, 5], b25c[:, 5])
        )
        zkq = (
            0.52 * rank_gauss_1s(rtc["rk25"], rk)
            + 0.18 * rank_gauss_2s(rtc["mk25"], mk)
            + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], bs[:, 6] + bs[:, 7])
            + 0.10 * rank_gauss_1s(-b25c[:, 4], -bs[:, 4])
            + 0.08 * rank_gauss_2s(b25c[:, 5], bs[:, 5])
        )
        return rank_gauss_1s(zkc, zkq)

    art_mix = calc_art25(rmx["rk25"], rmx["mk25"], rmx["bs25"])
    art_st  = calc_art25(R["std"]["rk25"], R["std"]["mk25"], R["std"]["bs25"])
    art_cr  = calc_art25(R["crf"]["rk25"], R["crf"]["mk25"], R["crf"]["bs25"])
    art_tv  = calc_art25(R["tv"]["rk25"], R["tv"]["mk25"], R["tv"]["bs25"])
    art_un  = calc_art25(R["unseen"]["rk25"], R["unseen"]["mk25"], R["unseen"]["bs25"])
    art_lv  = calc_art25(R["lav"]["rk25"], R["lav"]["mk25"], R["lav"]["bs25"])
    art_fv  = calc_art25(rk25_fv, mk25_fv, t25_fv["bio25_scalars"].numpy())

    # Exact D_fit^real quantiles from TalkVid_fit!
    far_tv_fit = art_p2["face_area_ratio"][tv_fit_l]
    vpan_tv_fit = sv5_all["mc_X"][tv_fit_g, 0]
    tau_crop = float(np.quantile(far_tv_fit, 0.998))     # 0.2264
    tau_area = float(np.quantile(far_tv_fit, 0.10))      # ~0.032
    tau_vpan = float(np.quantile(vpan_tv_fit, 0.85))     # ~0.130

    out_summary = {}
    for fit_lbl, fit_idx in [("HM_Fit_Only", hm_fit_g), ("Full_Fit_HM+TV", full_fit_p2)]:
        vm_f, am_f, vd_f, ad_f = build_decoupled_vecs(s_all["vg32"][fit_idx], s_all["za32"][fit_idx, :, :768])
        p_vm = fit_single_pca_model(vm_f, 128)
        p_am = fit_single_pca_model(am_f, 128)
        p_vd = fit_single_pca_model(vd_f, 128)
        p_ad = fit_single_pca_model(ad_f, 128)
        mu_vs, sd_vs, P_vs = fit_whitener(vm_f.cuda(), k=96)
        mu_as, sd_as, P_as = fit_whitener(am_f.cuda(), k=96)
        p_js = fit_single_pca_model(torch.cat([apply_whitener(vm_f.cuda(), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(am_f.cuda(), mu_as, sd_as, P_as).cpu()], dim=-1), 64)
        mu_vd, sd_vd, P_vd = fit_whitener(vd_f.cuda(), k=96)
        mu_ad, sd_ad, P_ad = fit_whitener(ad_f.cuda(), k=96)
        p_jd = fit_single_pca_model(torch.cat([apply_whitener(vd_f.cuda(), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(ad_f.cuda(), mu_ad, sd_ad, P_ad).cpu()], dim=-1), 64)

        def raw_6(vg_q, za_q):
            vm, am, vd, ad = build_decoupled_vecs(vg_q, za_q)
            js = torch.cat([apply_whitener(vm.cuda(), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(am.cuda(), mu_as, sd_as, P_as).cpu()], dim=-1)
            jd = torch.cat([apply_whitener(vd.cuda(), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(ad.cuda(), mu_ad, sd_ad, P_ad).cpu()], dim=-1)
            return [eval_single_pca_raw(m, x) for m, x in [(p_vm, vm), (p_am, am), (p_js, js), (p_vd, vd), (p_ad, ad), (p_jd, jd)]]

        c_mix = raw_6(s_all["vg32"][mix_cal_g], s_all["za32"][mix_cal_g, :, :768])
        q_st6 = raw_6(vg_st, za_st)
        q_cr6 = raw_6(vg_cr, za_cr)
        q_tv6 = raw_6(s_all["vg32"][tv_test_g], s_all["za32"][tv_test_g, :, :768])
        q_un6 = raw_6(vg_un, za_un)
        q_lv6 = raw_6(vg_lv, za_lv)
        q_fv6 = raw_6(vg_fv, za_fv)

        def zmat_6(q6, wf):
            gates = [wf, np.ones_like(wf), wf, wf, np.ones_like(wf), wf]
            zs = []
            for i in range(6):
                rc, mc = c_mix[i]
                rq, mq = q6[i]
                zs.append(gates[i] * (0.65 * rank_gauss_1s(rc, rq) + 0.35 * rank_gauss_2s(mc, mq)))
            return np.column_stack(zs)

        zm_cal = zmat_6(c_mix, rmx["wf"])
        zm_st  = zmat_6(q_st6, R["std"]["wf"])
        zm_cr  = zmat_6(q_cr6, R["crf"]["wf"])
        zm_tv  = zmat_6(q_tv6, R["tv"]["wf"])
        zm_un  = zmat_6(q_un6, R["unseen"]["wf"])
        zm_lv  = zmat_6(q_lv6, R["lav"]["wf"])
        zm_fv  = zmat_6(q_fv6, wf_fv)

        # A. Single-score 6-branch `(Z^v, Z^ast)` ONLY (with Mix-Cal):
        s6_cal = np.sqrt(np.mean(softplus_np(zm_cal, 1.5)**2, axis=1))
        t95_6 = float(np.quantile(s6_cal, 0.95))
        s6_st = np.sqrt(np.mean(softplus_np(zm_st, 1.5)**2, axis=1))
        s6_cr = np.sqrt(np.mean(softplus_np(zm_cr, 1.5)**2, axis=1))
        s6_tv = np.sqrt(np.mean(softplus_np(zm_tv, 1.5)**2, axis=1))
        s6_un = np.sqrt(np.mean(softplus_np(zm_un, 1.5)**2, axis=1))
        s6_lv = np.sqrt(np.mean(softplus_np(zm_lv, 1.5)**2, axis=1))
        s6_fv = np.sqrt(np.mean(softplus_np(zm_fv, 1.5)**2, axis=1))

        qm = eval_mvad_quads(std_y, std_mods, s6_st)
        qc = eval_mvad_quads(meta["crf_y"], meta["crf_mods"], s6_cr)
        qf = eval_mvad_quads(y_fav, mods_fav, s6_fv)
        print(f"\n[{fit_lbl}] A. Single-Score Decoupled (Z^v, Z^ast) 6-Branch ONLY:")
        print(f"  MVAD : All={qm['auroc']:5.2f}% (F-F={qm['F-F']:5.2f}, R-F={qm['R-F']:5.2f}, F-R={qm['F-R']:5.2f}) | TPR@5={qm['tpr5']:5.2f}% | TPR@1={qm['tpr1']:5.2f}% | TPR@t95={100*(s6_st[std_y==1]>t95_6).mean():4.1f}%")
        print(f"  CRF23: All={qc['auroc']:5.2f}% (F-F={qc['F-F']:5.2f}, R-F={qc['R-F']:5.2f}, F-R={qc['F-R']:5.2f})")
        print(f"  5x Real FPR@tau95: UGC={100*(s6_st[std_y==0]>t95_6).mean():4.2f}% | TV={100*(s6_tv>t95_6).mean():4.2f}% | HuMo={100*(s6_un[humo_m]>t95_6).mean():4.2f}% | LAV={100*(s6_lv[meta['lav_real_first_win']]>t95_6).mean():4.2f}% | FakeAV={100*(s6_fv[y_fav==0]>t95_6).mean():4.2f}% (FakeAV TPR={100*(s6_fv[y_fav==1]>t95_6).mean():4.1f}%)")
        print(f"  FakeAV: All={qf['auroc']:5.2f}% (F-F={qf['F-F']:5.2f}, R-F={qf['R-F']:5.2f}, F-R={qf['F-R']:5.2f})")

        # B. Mondrian 3-Stratum Calibration (`0: Open/Handheld`, `1: Stationary Portrait`, `2: Tight Crop`)
        #    using ONLY these clean decoupled `(Z^v, Z^ast)` branches + `25 fps B2 (art25)` (0 synthetic weights!)
        vpan_mix = sv5_all["mc_X"][mix_cal_g, 0]
        vpan_tv_t = sv5_all["mc_X"][tv_test_g, 0]
        vpan_lv = np.zeros_like(R["lav"]["wf"])
        vpan_fv = sv5_fv["mc_X"][:, 0]

        def reg3(far, gt, vpan):
            c = far > tau_crop
            p = (~c) & (gt >= 0.50) & (far >= tau_area) & (vpan <= tau_vpan)
            return np.where(c, 2, np.where(p, 1, 0))

        rg_cal = reg3(get_far(rmx), rmx["gt"], vpan_mix)
        # Note: in Stratum 0, open/handheld real clips come from HarmonySet_cal (`rg_cal[:250] == 0`)!
        m_cal0 = np.zeros(500, dtype=bool); m_cal0[:250] = (rg_cal[:250] == 0)
        m_cal1 = (rg_cal == 1)
        m_cal2 = (rmx["gt"] >= 0.45)  # Crop-invariant `(am, ad, art25)` calibrated on talking reals!

        def raw_3strata(zm, art_v):
            # Stratum 0: equal norm of 6 `(Z^v, Z^ast)` + gated art
            s0 = np.sqrt(np.mean(softplus_np(zm, 1.5)**2, axis=1))
            # Stratum 1 (`studio_port`): 1:1 equal norm of `s0` (macro) and `art_v` (25fps B2)!
            s1 = np.sqrt(0.5 * softplus_np(rank_gauss_1s(s6_cal[m_cal1], s0), 1.5)**2 + 0.5 * softplus_np(art_v, 1.5)**2)
            # Stratum 2 (`crop`): 100% crop-invariant equal norm of `[am, ad, art_v]`!
            s2 = np.sqrt((softplus_np(zm[:, 1], 1.5)**2 + softplus_np(zm[:, 4], 1.5)**2 + softplus_np(art_v, 1.5)**2) / 3.0)
            return s0, s1, s2

        r0_c, r1_c, r2_c = raw_3strata(zm_cal, art_mix)
        ref0, ref1, ref2 = r0_c[m_cal0], r1_c[m_cal1], r2_c[m_cal2]

        def mond_eval(zm, art_v, far, gt, vpan):
            rg = reg3(far, gt, vpan)
            s0, s1, s2 = raw_3strata(zm, art_v)
            a0 = rank_gauss_1s(ref0, s0)
            a1 = rank_gauss_1s(ref1, s1)
            a2 = rank_gauss_1s(ref2, s2)
            return np.where(rg == 0, a0, np.where(rg == 1, a1, a2))

        t95_m = 1.6448536
        am_st = mond_eval(zm_st, art_st, get_far(R["std"]), R["std"]["gt"], vpan_st)
        am_cr = mond_eval(zm_cr, art_cr, get_far(R["crf"]), R["crf"]["gt"], vpan_cr)
        am_tv = mond_eval(zm_tv, art_tv, get_far(R["tv"]), R["tv"]["gt"], vpan_tv_t)
        am_un = mond_eval(zm_un, art_un, get_far(R["unseen"]), R["unseen"]["gt"], vpan_un)
        am_lv = mond_eval(zm_lv, art_lv, get_far(R["lav"]), R["lav"]["gt"], vpan_lv)
        am_fv = mond_eval(zm_fv, art_fv, ap_fv["face_area_ratio"], gt_fv, vpan_fv)

        qm2 = eval_mvad_quads(std_y, std_mods, am_st)
        qc2 = eval_mvad_quads(meta["crf_y"], meta["crf_mods"], am_cr)
        qf2 = eval_mvad_quads(y_fav, mods_fav, am_fv)
        wins = sum(1.0 if am_fv[np.where((cids_fav==c)&(mods_fav=="fake_real"))[0][0]] > am_fv[np.where((cids_fav==c)&(mods_fav=="real_real"))[0][0]] else 0.0 for c in sorted(set(cids_fav)))
        fav_p = 100.0 * wins / len(set(cids_fav))
        auc_ka = compute_binary_metrics(std_y[(std_y==0)|(meta["std_srcs"]=="KlingAvatar")], am_st[(std_y==0)|(meta["std_srcs"]=="KlingAvatar")])["auroc"]
        tpr_ka = 100.0 * (am_st[meta["std_srcs"]=="KlingAvatar"] > t95_m).mean()
        pids = meta["parent_ids_np"]; vy = np.asarray(meta["lav_y"], dtype=int)
        vs = np.array([float(am_lv[pids==p].max()) for p in range(len(vy))])
        lv_auc = compute_binary_metrics(vy, vs)["auroc"]
        print(f"  [{fit_lbl}] B. Mondrian 3-Stratum (Decoupled Z^v,Z^ast + 25fps B2, 0 Fake Weights!):")
        print(f"    MVAD : All={qm2['auroc']:5.2f}% (F-F={qm2['F-F']:5.2f}, R-F={qm2['R-F']:5.2f}, F-R={qm2['F-R']:5.2f} | KA={auc_ka:5.2f}/TPR={tpr_ka:4.1f}%) | TPR@5={qm2['tpr5']:5.2f}% | TPR@1={qm2['tpr1']:5.2f}% | TPR@t95={100*(am_st[std_y==1]>t95_m).mean():4.1f}%")
        print(f"    CRF23: All={qc2['auroc']:5.2f}% (F-F={qc2['F-F']:5.2f}, R-F={qc2['R-F']:5.2f}, F-R={qc2['F-R']:5.2f})")
        print(f"    5x Real FPR@tau95: UGC={100*(am_st[std_y==0]>t95_m).mean():4.2f}% | TV={100*(am_tv>t95_m).mean():4.2f}% | HuMo={100*(am_un[humo_m]>t95_m).mean():4.2f}% | LAV={100*(am_lv[meta['lav_real_first_win']]>t95_m).mean():4.2f}% (VidAUC={lv_auc:5.2f}%, VidTPR={100*(vs[vy==1]>t95_m).mean():4.1f}%) | FakeAV={100*(am_fv[y_fav==0]>t95_m).mean():4.2f}% (TPR={100*(am_fv[y_fav==1]>t95_m).mean():4.1f}%)")
        print(f"    FakeAV Deployed: All={qf2['auroc']:5.2f}% (F-F={qf2['F-F']:5.2f}, R-F={qf2['R-F']:5.2f}, F-R={qf2['F-R']:5.2f}, PairedFR={fav_p:5.2f}%)")
        out_summary[fit_lbl] = {"single_6branch": {"mvad": qm, "crf23": qc, "fakeav": qf}, "mondrian_3stratum": {"mvad": qm2, "crf23": qc2, "fakeav": qf2, "paired_fr": fav_p, "lav_vid_auc": lv_auc}}

    json.dump(out_summary, open(f"{root}/results/r3_step1b_decoupled_mondrian.json", "w"), indent=2)
    print(f"\n[Done in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
