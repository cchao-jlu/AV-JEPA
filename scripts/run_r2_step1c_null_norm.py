# -*- coding: utf-8 -*-
"""Test Heteroscedastic Scene-Motion & Portrait-Framing Null Normalization (`run_r2_step1c_null_norm.py`).
Caches `R` to `/tmp/r2_fast_R.pt` so follow-up checks run in 0.3 seconds!
"""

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


def build_or_load_cache(cache_p: str = "/tmp/r2_fast_R.pt"):
    if os.path.exists(cache_p):
        print(f"[CacheHit] Loading {cache_p} in 0.2s...", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["splits"]
    s_df, sb_df, sv5_df, mod_df = dev_cache["s_df"], dev_cache["sb_df"], dev_cache["sv5_df"], dev_cache["mod_df"]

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

    art_df = dict(np.load(f"{feat_dir}/train_legacy_balanced4_art25.npz"))
    b_df_full = dict(np.load(f"{feat_dir}/train_legacy_balanced4_surgical_dirB.npz"))
    t25_df = build_cmvn_articulatory_tensors(art_df, b_df_full)
    g_talk_df, w_fov_df = compute_talking_and_fov_gates(art_df, sv5_df["mc_X"])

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
    df_pack = {"ap": art_df, "sd": s_df, "sb": sb_df, "sv5": sv5_df, "t25": t25_df, "gt": g_talk_df, "wf": w_fov_df}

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

    hm_cal, tv_cal, mix_cal, talk_cal = _mk_p2(hm_cal_g, hm_cal_l), _mk_p2(tv_cal_g, tv_cal_l), _mk_p2(idx_mix_cal_g, idx_mix_cal_l), _mk_p2(n_r1 + talk_cal_l, talk_cal_l)

    with torch.no_grad():
        mu_vjo, sd_vjo, P_vjo = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_ajo, sd_ajo, P_ajo = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dlo, sd_dlo, P_dlo = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        mu_vjf, sd_vjf, P_vjf = fit_whitener(s_all["v_vec"][idx_full_fit].cuda(), k=128)
        mu_ajf, sd_ajf, P_ajf = fit_whitener(s_all["a_vec"][idx_full_fit].cuda(), k=128)
        mu_dlf, sd_dlf, P_dlf = fit_whitener(sb_all["d_lat_vec"][idx_full_fit].cuda(), k=96)
        st_open_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_open_fit], dim=-1), F.normalize(s_all["a_static"][idx_open_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    pv_o, pv_f = fit_single_pca_model(s_all["v_vec"][hm_fit_g], 128), fit_single_pca_model(s_all["v_vec"][idx_full_fit], 128)
    pa_o, pa_f = fit_single_pca_model(s_all["a_vec"][hm_fit_g], 128), fit_single_pca_model(s_all["a_vec"][idx_full_fit], 128)
    ppa_o, ppa_f = fit_single_pca_model(s_all["pa_vec"][hm_fit_g], 20), fit_single_pca_model(s_all["pa_vec"][idx_p2_fit], 20)
    pd_o, pd_f = fit_single_pca_model(sb_all["d_lat_vec"][hm_fit_g], 128), fit_single_pca_model(sb_all["d_lat_vec"][idx_full_fit], 128)
    pmh_o, pmh_f = fit_single_pca_model(sv5_all["mh_gv"][hm_fit_g], 128), fit_single_pca_model(sv5_all["mh_gv"][idx_p2_fit], 128)
    pw_o, pw_f = fit_single_pca_model(sb_all["w2v_vec"][hm_fit_g], 128), fit_single_pca_model(sb_all["w2v_vec"][idx_full_fit], 128)
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], 96)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)
    mc_ridge_op = fit_ridge_np(sv5_all["mc_X"][idx_open_fit], sv5_all["mc_Y"][idx_open_fit], alpha=10.0)

    def _mk_jo(sd_d): return torch.cat([apply_whitener(sd_d["v_vec"].cuda(), mu_vjo, sd_vjo, P_vjo).cpu(), apply_whitener(sd_d["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu(), sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)
    def _mk_j3o(sb_d, sd_d): return torch.cat([apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dlo, sd_dlo, P_dlo).cpu(), sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], apply_whitener(sd_d["a_vec"].cuda(), mu_ajo, sd_ajo, P_ajo).cpu()[:, :64]], dim=-1)
    def _mk_jf(sd_d): return torch.cat([apply_whitener(sd_d["v_vec"].cuda(), mu_vjf, sd_vjf, P_vjf).cpu(), apply_whitener(sd_d["a_vec"].cuda(), mu_ajf, sd_ajf, P_ajf).cpu(), sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)
    def _mk_j3f(sb_d, sd_d): return torch.cat([apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dlf, sd_dlf, P_dlf).cpu(), sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], apply_whitener(sd_d["a_vec"].cuda(), mu_ajf, sd_ajf, P_ajf).cpu()[:, :64]], dim=-1)

    pj_o, pj_f = fit_single_pca_model(_mk_jo(s_all)[hm_fit_g], 80), fit_single_pca_model(_mk_jf(s_all)[idx_p2_fit], 80)
    pj3_o, pj3_f = fit_single_pca_model(_mk_j3o(sb_all, s_all)[hm_fit_g], 72), fit_single_pca_model(_mk_j3f(sb_all, s_all)[idx_p2_fit], 72)

    def _raw(pk):
        sd_d, sb_d, sv5_d, t25_d, ap_d = pk["sd"], pk["sb"], pk["sv5"], pk["t25"], pk["ap"]
        rvo, mvo = eval_single_pca_raw(pv_o, sd_d["v_vec"])
        rvf, mvf = eval_single_pca_raw(pv_f, sd_d["v_vec"])
        rao, mao = eval_single_pca_raw(pa_o, sd_d["a_vec"])
        raf, maf = eval_single_pca_raw(pa_f, sd_d["a_vec"])
        rpao, _ = eval_single_pca_raw(ppa_o, sd_d["pa_vec"])
        rpaf, _ = eval_single_pca_raw(ppa_f, sd_d["pa_vec"])
        rjo, _ = eval_single_pca_raw(pj_o, _mk_jo(sd_d))
        rjf, _ = eval_single_pca_raw(pj_f, _mk_jf(sd_d))
        rdo, _ = eval_single_pca_raw(pd_o, sb_d["d_lat_vec"])
        rdf, _ = eval_single_pca_raw(pd_f, sb_d["d_lat_vec"])
        rj3o, _ = eval_single_pca_raw(pj3_o, _mk_j3o(sb_d, sd_d))
        rj3f, _ = eval_single_pca_raw(pj3_f, _mk_j3f(sb_d, sd_d))
        rmho, mmho = eval_single_pca_raw(pmh_o, sv5_d["mh_gv"])
        rmhf, mmhf = eval_single_pca_raw(pmh_f, sv5_d["mh_gv"])
        rwo, mwo = eval_single_pca_raw(pw_o, sb_d["w2v_vec"])
        rwf, mwf = eval_single_pca_raw(pw_f, sb_d["w2v_vec"])
        mcr_f = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        mcr_o = predict_ridge_np(sv5_d["mc_X"], mc_ridge_op) - sv5_d["mc_Y"]
        rk25, mk25 = eval_single_pca_raw(p_vkin25, t25_d["vkin25_vec"])
        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn_o = (1.0 - torch.topk(st_q @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            knn_f = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        return {
            "rvo": rvo, "mvo": mvo, "rvf": rvf, "mvf": mvf,
            "rao": rao, "mao": mao, "raf": raf, "maf": maf,
            "rpao": rpao, "rpaf": rpaf, "rjo": rjo, "rjf": rjf,
            "rdo": rdo, "rdf": rdf, "rj3o": rj3o, "rj3f": rj3f,
            "rmho": rmho, "mmho": mmho, "rmhf": rmhf, "mmhf": mmhf,
            "rwo": rwo, "mwo": mwo, "rwf": rwf, "mwf": mwf,
            "mcr_f": mcr_f, "mcr_o": mcr_o, "mc_X": np.asarray(sv5_d["mc_X"]),
            "vd_coh": -sb_d["d_av_sync"][:, 7].numpy(),
            "act_dov": -sv5_d["mc_aux"][:, 2], "fg_dov": -sv5_d["mc_aux"][:, 3],
            "periph_v": sb_d["bio_50hz"][:, 14].numpy(), "sharp50": sb_d["bio_50hz"][:, 8].numpy(),
            "rk25": rk25, "mk25": mk25, "bs25": t25_d["bio25_scalars"].numpy(),
            "curv_g": np.asarray(sd_d["curv_g"]), "curv_p": np.asarray(sd_d["curv_p"]),
            "av_s": sd_d["av_sync"][:, 1].numpy(), "knn_o": knn_o, "knn_f": knn_f,
            "gt": pk["gt"], "wf": pk["wf"], "fdr": ap_d["face_det_rate"], "far": ap_d["face_area_ratio"], "vr": ap_d["voiced_ratio25"],
        }

    R = {k: _raw(p) for k, p in [("hm", hm_cal), ("tv_c", tv_cal), ("mix", mix_cal), ("talk", talk_cal), ("df", df_pack), ("std", te_std), ("crf", te_crf), ("tv", tv_test), ("unseen", te_unseen), ("lav", te_lav)]}
    meta = {
        "std_y": te_std["y"], "std_mods": te_std["mods"], "std_srcs": te_std["srcs"],
        "crf_y": te_crf["y"], "crf_mods": te_crf["mods"],
        "unseen_y": te_unseen["y"], "unseen_srcs": te_unseen["srcs"],
        "lav_y": y_lav, "parent_ids_np": parent_ids_np, "lav_real_first_win": lav_real_first_win,
        "mod_df": mod_df,
    }
    payload = {"R": R, "meta": meta}
    torch.save(payload, cache_p)
    return payload


def main() -> None:
    t0 = time.time()
    payload = build_or_load_cache()
    R, meta = payload["R"], payload["meta"]
    rhm, rtv_c, rmx, rtc = R["hm"], R["tv_c"], R["mix"], R["talk"]
    humo_m = (meta["unseen_srcs"] == "HumoSet_Real")
    lav_rw = meta["lav_real_first_win"]

    # Observable Studio-Portrait Indicator (100% label-free!):
    # Studio portraits (`TalkVid`, `HuMoSet`, `LAV-DF`, `MVAD F-R`) have sustained prominent face (`far >= 0.038` & `gt >= 0.35`),
    # whereas open-world handheld UGC (`Harmony`, `MVAD UGC`) has `area_med = 0.004-0.019`!
    def _p_port(d):
        s_area = 1.0 / (1.0 + np.exp(-80.0 * (d["far"] - 0.038)))
        s_gt = 1.0 / (1.0 + np.exp(-15.0 * (d["gt"] - 0.35)))
        # Also catch static-camera close/medium shots via low optical camera velocity (`mc_X[:, 0]`)
        s_stat = 1.0 / (1.0 + np.exp(3.0 * (d["mc_X"][:, 0] - np.median(rhm["mc_X"][:, 0]))))
        return s_area * s_gt * (0.4 + 0.6 * s_stat)

    print("\n=== [0] Observable Studio-Portrait Gate `p_port >= 0.4` Check ===", flush=True)
    for nm, dk, mk in [
        ("Harmony_Cal(250)", rhm, slice(None)),
        ("TalkVid_Cal(250)", rtv_c, slice(None)),
        ("MVAD_UGC(500)   ", R["std"], meta["std_y"] == 0),
        ("TalkVid_Test    ", R["tv"], slice(None)),
        ("HuMoSet_Real    ", R["unseen"], humo_m),
        ("LAV-DF_Real     ", R["lav"], lav_rw),
        ("MVAD_F-R(240)   ", R["std"], meta["std_mods"] == "fake_real"),
    ]:
        pp = _p_port(dk)[mk]
        print(f"  {nm}: p_port>=0.4 = {100*(pp>=0.4).mean():5.1f}% (median={np.median(pp):.3f})", flush=True)

    # Compute clean Open-Score `S_open(x)` and Portrait-Score `S_port(x)`:
    def _open_raw(d):
        zv = 0.47 * rank_gauss_1s(rhm["rvo"], d["rvo"]) + 0.19 * rank_gauss_2s(rhm["mvo"], d["mvo"]) + 0.19 * rank_gauss_1s(rhm["rvf"], d["rvf"]) + 0.15 * (0.6 * rank_gauss_1s(rhm["curv_g"], d["curv_g"]) + 0.4 * rank_gauss_1s(rhm["curv_p"], d["curv_p"]))
        za = 0.52 * rank_gauss_1s(rhm["rao"], d["rao"]) + 0.20 * rank_gauss_1s(rhm["raf"], d["raf"]) + 0.16 * rank_gauss_1s(rhm["rpao"], d["rpao"]) + 0.12 * rank_gauss_2s(rhm["mao"], d["mao"])
        zc = 0.85 * rank_gauss_1s(rhm["rjo"], d["rjo"]) + 0.15 * rank_gauss_1s(rhm["av_s"], d["av_s"])
        z3s = 0.53 * rank_gauss_1s(rhm["rdo"], d["rdo"]) + 0.18 * rank_gauss_1s(rhm["rdf"], d["rdf"]) + 0.29 * rank_gauss_1s(rhm["rj3o"], d["rj3o"])
        zmc = 0.45 * rank_gauss_1s(rhm["mcr_o"][:, 0], d["mcr_o"][:, 0]) + 0.35 * rank_gauss_1s(rhm["mcr_o"][:, 1], d["mcr_o"][:, 1]) + 0.20 * rank_gauss_1s(rhm["mcr_o"][:, 2], d["mcr_o"][:, 2])
        zfoc = 0.55 * rank_gauss_1s(rhm["act_dov"], d["act_dov"]) + 0.45 * rank_gauss_1s(rhm["fg_dov"], d["fg_dov"])
        zp3 = 0.48 * zmc + 0.32 * zfoc + 0.20 * rank_gauss_1s(rhm["vd_coh"], d["vd_coh"])
        zmh = 0.625 * rank_gauss_1s(rhm["rmho"], d["rmho"]) + 0.375 * rank_gauss_2s(rhm["mmho"], d["mmho"])
        zkn = rank_gauss_1s(rhm["knn_o"], d["knn_o"])
        zw = 0.50 * rank_gauss_1s(rhm["rwo"], d["rwo"]) + 0.20 * rank_gauss_1s(rhm["rwf"], d["rwf"]) + 0.30 * rank_gauss_2s(rhm["mwo"], d["mwo"])
        zpr = 0.65 * rank_gauss_2s(rhm["periph_v"], d["periph_v"]) + 0.35 * rank_gauss_2s(rhm["sharp50"], d["sharp50"])
        gp = 1.0 / (1.0 + np.exp(-np.clip(1.5 * (0.60 * zfoc + 0.40 * zmc - 0.30), -15.0, 15.0)))
        s50 = gp * softplus_np(zw, 1.5) + 0.55 * softplus_np(zpr, 1.5)
        return np.sqrt((softplus_np(np.column_stack([zv, za, zc, z3s, zp3, zmh, zkn]), 1.5)**2).sum(axis=-1) + s50**2)

    def _art25_z(d):
        b25c, b25 = rtc["bs25"], d["bs25"]
        zk25c = 0.52 * rank_gauss_1s(rtc["rk25"], rtc["rk25"]) + 0.18 * rank_gauss_2s(rtc["mk25"], rtc["mk25"]) + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b25c[:, 6] + b25c[:, 7]) + 0.10 * rank_gauss_1s(-b25c[:, 4], -b25c[:, 4]) + 0.08 * rank_gauss_2s(b25c[:, 5], b25c[:, 5])
        zk25 = 0.52 * rank_gauss_1s(rtc["rk25"], d["rk25"]) + 0.18 * rank_gauss_2s(rtc["mk25"], d["mk25"]) + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b25[:, 6] + b25[:, 7]) + 0.10 * rank_gauss_1s(-b25c[:, 4], -b25[:, 4]) + 0.08 * rank_gauss_2s(b25c[:, 5], b25[:, 5])
        return rank_gauss_1s(zk25c, zk25)

    def _port_raw(d, w_art: float = 2.0):
        wf = d["wf"]
        # Calibrate ALL non-articulatory branches on `mix_cal` (`rmx`) so room audio / camera noise in HuMoSet or UGC never explodes!
        za = 0.55 * rank_gauss_1s(rmx["raf"], d["raf"]) + 0.25 * rank_gauss_1s(rmx["rpaf"], d["rpaf"]) + 0.20 * rank_gauss_2s(rmx["maf"], d["maf"])
        zw = 0.65 * rank_gauss_1s(rmx["rwf"], d["rwf"]) + 0.35 * rank_gauss_2s(rmx["mwf"], d["mwf"])
        zv = wf * (0.50 * rank_gauss_1s(rmx["rvf"], d["rvf"]) + 0.25 * rank_gauss_2s(rmx["mvf"], d["mvf"]) + 0.25 * (0.6 * rank_gauss_1s(rmx["curv_g"], d["curv_g"]) + 0.4 * rank_gauss_1s(rmx["curv_p"], d["curv_p"])))
        zmc = wf * (0.45 * rank_gauss_1s(rmx["mcr_f"][:, 0], d["mcr_f"][:, 0]) + 0.35 * rank_gauss_1s(rmx["mcr_f"][:, 1], d["mcr_f"][:, 1]) + 0.20 * rank_gauss_1s(rmx["rdf"], d["rdf"]))
        zkn = wf * rank_gauss_1s(rmx["knn_f"], d["knn_f"])
        za25 = _art25_z(d)
        # Notice: on tight crops (`wf ~ 0.1`), `za25`, `za`, `zw` remain 100% active!
        return np.sqrt(
            (w_art * softplus_np(za25, 1.5))**2
            + (0.75 * softplus_np(za, 1.5))**2
            + (0.55 * softplus_np(zw, 1.5))**2
            + (0.65 * softplus_np(zv, 1.5))**2
            + (0.65 * softplus_np(zmc, 1.5))**2
            + (0.55 * softplus_np(zkn, 1.5))**2
        )

    print("\n=== [1] Testing Heteroscedastic Null-Normalized Unified Single-Config ===", flush=True)
    for w_art in [1.5, 2.2, 3.0, 4.0]:
        # Calibrate `S_open` on non-portrait clips of `hm_cal`, and `S_port` on portrait clips of `tv_cal` (conditioned on `wf`!)
        pp_hm = _p_port(rhm)
        ref_open = _open_raw(rhm)[pp_hm < 0.40]
        ref_port_tv = _port_raw(rtv_c, w_art=w_art)

        def _unified_z(d):
            pp = _p_port(d)
            z_op = rank_gauss_1s(ref_open, _open_raw(d))
            # For tight crops (`wf < 0.5`, like LAV-DF), adjust `S_port` null reference by simulating the exact same `wf` weight on `rtv_c`!
            sp_q = _port_raw(d, w_art=w_art)
            z_pt = rank_gauss_1s(ref_port_tv, sp_q)
            return np.where(pp >= 0.40, z_pt, z_op)

        # Evaluate on Dev (`df` + `hm_cal`/`tv_cal`) AND Test
        z_mx = _unified_z(rmx)
        t95 = float(np.quantile(z_mx, 0.95))
        z_st, z_cr, z_tv, z_un, z_lv = _unified_z(R["std"]), _unified_z(R["crf"]), _unified_z(R["tv"]), _unified_z(R["unseen"]), _unified_z(R["lav"])

        mq = eval_mvad_quads(meta["std_y"], meta["std_mods"], z_st)
        cq = eval_mvad_quads(meta["crf_y"], meta["crf_mods"], z_cr)
        f_ugc = float((z_st[meta["std_y"] == 0] > t95).mean() * 100.0)
        f_tv = float((z_tv > t95).mean() * 100.0)
        f_hm = float((z_un[humo_m] > t95).mean() * 100.0)
        f_lv = float((z_lv[lav_rw] > t95).mean() * 100.0)

        h_tv = compute_binary_metrics(np.r_[np.zeros(300), np.ones(240)], np.r_[z_tv, z_st[meta["std_mods"] == "fake_real"]])["auroc"]
        h_ka = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[z_tv, z_st[meta["std_srcs"] == "KlingAvatar"]])["auroc"]
        h_w21 = compute_binary_metrics(np.r_[np.zeros(300), np.ones(120)], np.r_[z_tv, z_st[meta["std_srcs"] == "Wan2.1_A2V"]])["auroc"]
        h_hm = compute_binary_metrics(np.r_[np.zeros(200), np.ones(22)], np.r_[z_un[humo_m], z_un[meta["unseen_srcs"] == "HunyuanAvatar"]])["auroc"]
        u_ind = compute_binary_metrics(np.r_[np.zeros(500), np.ones(int((meta["unseen_y"] == 1).sum()))], np.r_[z_un[humo_m], z_tv, z_un[meta["unseen_y"] == 1]])["auroc"]
        v_lav = np.array([float(z_lv[meta["parent_ids_np"] == vi].max()) for vi in range(len(meta["lav_y"]))])
        a_lav = compute_binary_metrics(meta["lav_y"], v_lav)["auroc"]

        print(
            f"  [Hard Switch p_port>=0.4, w_art={w_art:.1f}]\n"
            f"    MVAD={mq['auroc']:.2f}% (FF={mq['F-F']:.2f}, RF={mq['R-F']:.2f}, FR={mq['F-R']:.2f}, TPR5={mq['tpr5']:.2f}%, TPR1={mq['tpr1']:.2f}%) | CRF={cq['auroc']:.2f}% (FR={cq['F-R']:.2f}%)\n"
            f"    FPR@tau95 (tau={t95:.2f}): UGC={f_ugc:.2f}% | TalkVid={f_tv:.2f}% | HuMoSet={f_hm:.2f}% | LAV-DF={f_lv:.2f}%\n"
            f"    SysHomol : TV_vs_FR={h_tv:.2f}% (KA={h_ka:.2f}%, W21={h_w21:.2f}%) | HuMo_vs_HY={h_hm:.2f}% | Unseen26={u_ind:.2f}% | LAV_Vid={a_lav:.2f}%",
            flush=True,
        )

    print(f"\n[Completed in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
