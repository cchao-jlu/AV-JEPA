# -*- coding: utf-8 -*-
"""Fast 25-second Closed-Form Unified Configuration & Pareto Frontier Check (`run_r2_step1b_unified_check.py`)."""

from __future__ import annotations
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
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    extract_mc3d_and_multihorizon_v5,
    fit_ridge_np,
    predict_ridge_np,
)
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_surgical_dirB_v4 import build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["splits"]

    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_m = (sp2 == "TalkVid")
        zv_tv_raw, ast_tv_raw, pa_tv_raw = f["z_v"][tv_m], f["ast32"][tv_m], f["phys_aud"][tv_m]
    tv_test_local = splits["tv_test_locked_offset"] - (n_r1 + n_hm)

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

    hm_fit_g, hm_cal_g = splits["hm_fit"], splits["hm_cal"]
    tv_fit_g, tv_cal_g = splits["tv_fit"], splits["tv_cal"]
    vg_fit_g = splits["vg_fit"]
    hm_fit_l, hm_cal_l = hm_fit_g - n_r1, hm_cal_g - n_r1
    tv_fit_l, tv_cal_l = tv_fit_g - n_r1, tv_cal_g - n_r1
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, tv_fit_g]))
    idx_p2_fit = np.sort(np.concatenate([hm_fit_g, tv_fit_g]))
    idx_mix_cal_g = np.sort(np.concatenate([hm_cal_g, tv_cal_g]))
    idx_mix_cal_l = np.sort(np.concatenate([hm_cal_l, tv_cal_l]))
    cand_f = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = cand_f[g_talk_p2[cand_f] >= 0.35]
    cand_c = np.sort(np.concatenate([tv_cal_l, hm_cal_l]))
    talk_cal_l = cand_c[g_talk_p2[cand_c] >= 0.45]

    def _prep(h5_p, ast_p, dirb_p, art_p):
        with h5py.File(h5_p, "r") as f:
            zv, pa = f["z_v"][:], f["phys_aud"][:]
            y = f["label"][:].astype(np.int64) if "label" in f else np.zeros(len(zv), dtype=np.int64)
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]]) if "modality_type" in f else np.array(["real_real"] * len(zv))
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]]) if "source" in f else np.array(["ext"] * len(zv))
            ast = np.load(ast_p) if ast_p else f["ast32"][:]
        bp, ap = dict(np.load(dirb_p)), dict(np.load(art_p))
        sd = extract_rich_world_features(zv, ast, pa)
        sb = build_surgical_dirB_tensors(zv, ast, pa, bp)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        t25 = build_cmvn_articulatory_tensors(ap, bp)
        gt, wf = compute_talking_and_fov_gates(ap, sv5["mc_X"])
        return {"y": y, "mods": mods, "srcs": srcs, "ap": ap, "sd": sd, "sb": sb, "sv5": sv5, "t25": t25, "gt": gt, "wf": wf}

    te_std = _prep(f"{feat_dir}/test_mvad.h5", f"{feat_dir}/test_mvad_ast32.npy", f"{feat_dir}/test_mvad_surgical_dirB.npz", f"{feat_dir}/test_mvad_art25.npz")
    te_crf = _prep(f"{feat_dir}/test_mvad_crf23.h5", f"{feat_dir}/test_mvad_crf23_ast32.npy", f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz", f"{feat_dir}/test_mvad_crf23_art25.npz")

    unseen_specs = [
        ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
        ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
        ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 70),
        ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
        ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
        ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 22),
    ]
    u_it = [{"label": lb, "modality_type": mt, "source": sn} for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs) for p in fetch_remote_zip_subset(zp, f"{root}/data/cross_unseen2026/{sn}", max_files=cnt, seed=8100 + idx_u) if safe_video_duration(p) >= 1.5]
    te_unseen = _prep(f"{feat_dir}/cross_unseen2026_base.h5", None, f"{feat_dir}/cross_unseen2026_dirB.npz", f"{feat_dir}/cross_unseen2026_art25.npz")
    te_unseen["y"] = np.array([x["label"] for x in u_it], dtype=np.int64)
    te_unseen["srcs"] = np.array([x["source"] for x in u_it])
    humo_m = (te_unseen["srcs"] == "HumoSet_Real")

    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    _, parent_ids = build_sliding_windows_manifest(lav_items)
    parent_ids_np = np.array(parent_ids)
    y_lav = np.array([x["label"] for x in lav_items])
    lav_real_first_win = np.array([int(np.where(parent_ids_np == vi)[0][0]) for vi in np.where(y_lav == 0)[0]])
    te_lav = _prep(f"{feat_dir}/cross_lavdf_win_base.h5", None, f"{feat_dir}/cross_lavdf_win_dirB.npz", f"{feat_dir}/cross_lavdf_win_art25.npz")

    b_tv_t = {k: b_tv[k][tv_test_local] for k in b_tv}
    art_tv_t = {k: art_tv_all[k][tv_test_local] for k in art_tv_all}
    sv5_tv_t = extract_mc3d_and_multihorizon_v5(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local], b_tv_t)
    gt_tv_t, wf_tv_t = compute_talking_and_fov_gates(art_tv_t, sv5_tv_t["mc_X"])
    tv_test = {
        "ap": art_tv_t,
        "sd": extract_rich_world_features(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local]),
        "sb": build_surgical_dirB_tensors(zv_tv_raw[tv_test_local], ast_tv_raw[tv_test_local], pa_tv_raw[tv_test_local], b_tv_t),
        "sv5": sv5_tv_t,
        "t25": build_cmvn_articulatory_tensors(art_tv_t, b_tv_t),
        "gt": gt_tv_t,
        "wf": wf_tv_t,
    }

    def _mk_p2(gi, li):
        return {
            "ap": {k: v[li] for k, v in art_p2.items()},
            "sd": {k: (v[gi] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()},
            "sb": {k: v[gi] for k, v in sb_all.items()},
            "sv5": {k: v[gi] for k, v in sv5_all.items()},
            "t25": {k: v[li] for k, v in t25_p2.items()},
            "gt": g_talk_p2[li],
            "wf": w_fov_p2[li],
        }

    hm_cal, mix_cal, talk_cal = _mk_p2(hm_cal_g, hm_cal_l), _mk_p2(idx_mix_cal_g, idx_mix_cal_l), _mk_p2(n_r1 + talk_cal_l, talk_cal_l)

    with torch.no_grad():
        # Both Open-Fit AND Full-Fit whiteners/banks so we can compare cleanly!
        mu_vjo, sd_vjo, P_vjo = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_ajo, sd_ajo, P_ajo = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dlo, sd_dlo, P_dlo = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        mu_vjf, sd_vjf, P_vjf = fit_whitener(s_all["v_vec"][idx_full_fit].cuda(), k=128)
        mu_ajf, sd_ajf, P_ajf = fit_whitener(s_all["a_vec"][idx_full_fit].cuda(), k=128)
        mu_dlf, sd_dlf, P_dlf = fit_whitener(sb_all["d_lat_vec"][idx_full_fit].cuda(), k=96)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    pv_f = fit_single_pca_model(s_all["v_vec"][idx_full_fit], 128)
    pa_f = fit_single_pca_model(s_all["a_vec"][idx_full_fit], 128)
    ppa_f = fit_single_pca_model(s_all["pa_vec"][idx_p2_fit], 20)
    pd_f = fit_single_pca_model(sb_all["d_lat_vec"][idx_full_fit], 128)
    pmh_f = fit_single_pca_model(sv5_all["mh_gv"][idx_p2_fit], 128)
    pw_f = fit_single_pca_model(sb_all["w2v_vec"][idx_full_fit], 128)
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)

    def _mk_jf(sd_d):
        return torch.cat([apply_whitener(sd_d["v_vec"].cuda(), mu_vjf, sd_vjf, P_vjf).cpu(), apply_whitener(sd_d["a_vec"].cuda(), mu_ajf, sd_ajf, P_ajf).cpu(), sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)

    def _mk_j3f(sb_d, sd_d):
        return torch.cat([apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dlf, sd_dlf, P_dlf).cpu(), sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], apply_whitener(sd_d["a_vec"].cuda(), mu_ajf, sd_ajf, P_ajf).cpu()[:, :64]], dim=-1)

    pj_f = fit_single_pca_model(_mk_jf(s_all)[idx_p2_fit], 80)
    pj3_f = fit_single_pca_model(_mk_j3f(sb_all, s_all)[idx_p2_fit], 72)

    def _raw(pk):
        sd_d, sb_d, sv5_d, t25_d = pk["sd"], pk["sb"], pk["sv5"], pk["t25"]
        rv, mv = eval_single_pca_raw(pv_f, sd_d["v_vec"])
        ra, ma = eval_single_pca_raw(pa_f, sd_d["a_vec"])
        rpa, _ = eval_single_pca_raw(ppa_f, sd_d["pa_vec"])
        rj, _ = eval_single_pca_raw(pj_f, _mk_jf(sd_d))
        rd, _ = eval_single_pca_raw(pd_f, sb_d["d_lat_vec"])
        rj3, _ = eval_single_pca_raw(pj3_f, _mk_j3f(sb_d, sd_d))
        rmh, mmh = eval_single_pca_raw(pmh_f, sv5_d["mh_gv"])
        rw, mw = eval_single_pca_raw(pw_f, sb_d["w2v_vec"])
        mcr = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        rk25, mk25 = eval_single_pca_raw(p_vkin25, t25_d["vkin25_vec"])
        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        return {
            "rv": rv, "mv": mv, "ra": ra, "ma": ma, "rpa": rpa, "rj": rj,
            "rd": rd, "rj3": rj3, "rmh": rmh, "mmh": mmh, "rw": rw, "mw": mw,
            "mcr": mcr, "rk25": rk25, "mk25": mk25, "bs25": t25_d["bio25_scalars"].numpy(),
            "curv_g": np.asarray(sd_d["curv_g"]), "curv_p": np.asarray(sd_d["curv_p"]),
            "av_s": sd_d["av_sync"][:, 1].numpy(), "knn": knn, "gt": pk["gt"], "wf": pk["wf"],
            "far": pk["ap"]["face_area_ratio"],
        }

    R = {k: _raw(p) for k, p in [("hm", hm_cal), ("mix", mix_cal), ("talk", talk_cal), ("std", te_std), ("crf", te_crf), ("tv", tv_test), ("unseen", te_unseen), ("lav", te_lav)]}
    rmx, rtc = R["mix"], R["talk"]

    print("=== [A] Closed-Form Full-Fit + Mix-Cal Unified Detector Sweep ===", flush=True)
    for mode_name, use_dof_div, w_art in [
        ("FullFit + MixCal (No DoF Div, w_art=0.8)", False, 0.8),
        ("FullFit + MixCal (No DoF Div, w_art=1.2)", False, 1.2),
        ("FullFit + MixCal (Soft DoF p=0.5, w_art=1.2)", True, 1.2),
        ("FullFit + MixCal (Soft DoF p=0.5, w_art=1.8)", True, 1.8),
        ("FullFit + MixCal (Soft DoF p=0.5, w_art=2.5)", True, 2.5),
    ]:
        def _sc(d):
            wf, gt = d["wf"], d["gt"]
            zv = wf * (0.50 * rank_gauss_1s(rmx["rv"], d["rv"]) + 0.25 * rank_gauss_2s(rmx["mv"], d["mv"])) + wf * 0.25 * (0.6 * rank_gauss_1s(rmx["curv_g"], d["curv_g"]) + 0.4 * rank_gauss_1s(rmx["curv_p"], d["curv_p"]))
            za = 0.55 * rank_gauss_1s(rmx["ra"], d["ra"]) + 0.25 * rank_gauss_1s(rmx["rpa"], d["rpa"]) + 0.20 * rank_gauss_2s(rmx["ma"], d["ma"])
            zc = wf * (0.80 * rank_gauss_1s(rmx["rj"], d["rj"])) + 0.20 * rank_gauss_1s(rmx["av_s"], d["av_s"])
            z3 = wf * (0.35 * rank_gauss_1s(rmx["rd"], d["rd"]) + 0.25 * rank_gauss_1s(rmx["rj3"], d["rj3"]) + 0.25 * rank_gauss_1s(rmx["mcr"][:, 0], d["mcr"][:, 0]) + 0.15 * rank_gauss_1s(rmx["mcr"][:, 1], d["mcr"][:, 1]))
            zm = wf * (0.65 * rank_gauss_1s(rmx["rmh"], d["rmh"]) + 0.35 * rank_gauss_2s(rmx["mmh"], d["mmh"]))
            zk = wf * rank_gauss_1s(rmx["knn"], d["knn"])
            zw = 0.65 * rank_gauss_1s(rmx["rw"], d["rw"]) + 0.35 * rank_gauss_2s(rmx["mw"], d["mw"])
            b25c, b25 = rtc["bs25"], d["bs25"]
            zk25c = 0.52 * rank_gauss_1s(rtc["rk25"], rtc["rk25"]) + 0.18 * rank_gauss_2s(rtc["mk25"], rtc["mk25"]) + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b25c[:, 6] + b25c[:, 7]) + 0.10 * rank_gauss_1s(-b25c[:, 4], -b25c[:, 4]) + 0.08 * rank_gauss_2s(b25c[:, 5], b25c[:, 5])
            zk25 = 0.52 * rank_gauss_1s(rtc["rk25"], d["rk25"]) + 0.18 * rank_gauss_2s(rtc["mk25"], d["mk25"]) + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b25[:, 6] + b25[:, 7]) + 0.10 * rank_gauss_1s(-b25c[:, 4], -b25[:, 4]) + 0.08 * rank_gauss_2s(b25c[:, 5], b25[:, 5])
            zart = gt * rank_gauss_1s(zk25c, zk25)
            num = softplus_np(zv, 1.5)**2 + softplus_np(za, 1.5)**2 + softplus_np(zc, 1.5)**2 + softplus_np(z3, 1.5)**2 + softplus_np(zm, 1.5)**2 + softplus_np(zk, 1.5)**2 + (0.6 * softplus_np(zw, 1.5))**2 + (w_art * softplus_np(zart, 1.5))**2
            if use_dof_div:
                dof = wf**2 + 1.0 + (0.8 * wf + 0.2)**2 + wf**2 + wf**2 + wf**2 + 0.36 + (w_art * gt)**2
                return np.sqrt(num) / (dof ** 0.25)
            return np.sqrt(num)

        smx = _sc(R["mix"])
        t95 = float(np.quantile(smx, 0.95))
        sst, scr, stv, sun, slv = _sc(R["std"]), _sc(R["crf"]), _sc(R["tv"]), _sc(R["unseen"]), _sc(R["lav"])
        mq = eval_mvad_quads(te_std["y"], te_std["mods"], sst)
        cq = eval_mvad_quads(te_crf["y"], te_crf["mods"], scr)
        f_ugc = float((sst[te_std["y"] == 0] > t95).mean() * 100.0)
        f_tv = float((stv > t95).mean() * 100.0)
        f_hm = float((sun[humo_m] > t95).mean() * 100.0)
        f_lv = float((slv[lav_real_first_win] > t95).mean() * 100.0)
        h_tv = compute_binary_metrics(np.r_[np.zeros(300), np.ones(240)], np.r_[stv, sst[te_std["mods"] == "fake_real"]])["auroc"]
        h_ka = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[stv, sst[te_std["srcs"] == "KlingAvatar"]])["auroc"]
        h_w21 = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[stv, sst[te_std["srcs"] == "Wan2.1_A2V"]])["auroc"]
        h_hm = compute_binary_metrics(np.r_[np.zeros(200), np.ones(22)], np.r_[sun[humo_m], sun[te_unseen["srcs"] == "HunyuanAvatar"]])["auroc"]
        u_ind = compute_binary_metrics(np.r_[np.zeros(500), np.ones(int((te_unseen["y"] == 1).sum()))], np.r_[sun[humo_m], stv, sun[te_unseen["y"] == 1]])["auroc"]
        v_lav = np.array([float(slv[parent_ids_np == vi].max()) for vi in range(len(lav_items))])
        a_lav = compute_binary_metrics(y_lav, v_lav)["auroc"]
        print(
            f"  {mode_name:44s}\n"
            f"    MVAD={mq['auroc']:.2f}% (FF={mq['F-F']:.2f}, RF={mq['R-F']:.2f}, FR={mq['F-R']:.2f}, TPR5={mq['tpr5']:.2f}%, TPR1={mq['tpr1']:.2f}%) | CRF={cq['auroc']:.2f}% (FR={cq['F-R']:.2f}%)\n"
            f"    FPR@tau95: UGC={f_ugc:.2f}% | TalkVid={f_tv:.2f}% | HuMoSet={f_hm:.2f}% | LAV-DF={f_lv:.2f}%\n"
            f"    SysHomol : TV_vs_FR={h_tv:.2f}% (KA={h_ka:.2f}%, W21={h_w21:.2f}%) | HuMo_vs_HY={h_hm:.2f}% | Unseen26={u_ind:.2f}% | LAV_Vid={a_lav:.2f}%",
            flush=True,
        )

    print(f"\n[Done in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
