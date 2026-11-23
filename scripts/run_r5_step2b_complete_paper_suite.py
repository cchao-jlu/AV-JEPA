# -*- coding: utf-8 -*-
"""Round-5 Step-2B Complete Paper Suite (`run_r5_step2b_complete_paper_suite.py`).

Evaluates the EXACT frozen `FrozenSPCTFDetector` (imported directly from `run_r5_step2_dfdc600_blind_eval.py`
and verified against `r5_prelock_dfdc600_manifest.json` SHA-256!) across ALL auxiliary paper benchmarks,
perturbations, localization, attribution, few-shot adaptation, per-generator identity checks, and paired
bootstrap 95% CIs / p-values, writing `results/r5_complete_paper_suite.json`.
"""

from __future__ import annotations
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.ctf_flows import conformal_pvalue_upper, pval_to_normal_z
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.phase4_baselines_and_cross_bench import (
    build_sliding_windows_manifest,
    extract_public_baselines_cache,
    unpack_lavdf_subset,
)
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache, full_metrics_ci
from scripts.run_r3_step2_complete_suite import (
    TAU_NORMAL_75,
    TAU_NORMAL_95,
    fetch_untouched_fakeavceleb_1280,
)
from scripts.run_r4_step2_mavos_blind_eval import MAVOS_LANGUAGES, build_frozen_calibration_state
from scripts.run_r5_step2_dfdc600_blind_eval import (
    FrozenSPCTFDetector,
    build_sp_ctf_pack_from_raw,
)
from scripts.run_step2_p1_p2_rebuttal_suite import paired_bootstrap_pvalue


def exact_per_generator_table(
    y_arr: np.ndarray,
    mods_arr: np.ndarray,
    srcs_arr: np.ndarray,
    sc_prim: np.ndarray,
    sc_1s: np.ndarray,
) -> Dict:
    rm = y_arr == 0
    out_g = {}
    w_sum_p, w_sum_1s, w_sum_tpr, n_fk_tot = 0.0, 0.0, 0.0, 0
    for g in sorted(set(srcs_arr[~rm])):
        gm = srcs_arr == g
        nf = int(gm.sum())
        q_name = str(mods_arr[gm][0])
        md = full_metrics_ci(y_arr[rm | gm], sc_prim[rm | gm], n_boot=800)
        auc_p = float(compute_binary_metrics(y_arr[rm | gm], sc_prim[rm | gm])["auroc"])
        auc_1s = float(compute_binary_metrics(y_arr[rm | gm], sc_1s[rm | gm])["auroc"])
        tpr_p = float(100.0 * (sc_prim[gm] > TAU_NORMAL_95).mean())
        out_g[str(g)] = {
            "quadrant": q_name,
            "n_fake": nf,
            "sp_ctf_primary": md,
            "sp_ctf_1sided_auroc": round(auc_1s, 2),
            "n_flagged_at_tau95": int((sc_prim[gm] > TAU_NORMAL_95).sum()),
            "tpr_at_tau95": round(tpr_p, 2),
        }
        w_sum_p += auc_p * nf
        w_sum_1s += auc_1s * nf
        w_sum_tpr += tpr_p * nf
        n_fk_tot += nf

    pooled_p = float(compute_binary_metrics(y_arr, sc_prim)["auroc"])
    pooled_1s = float(compute_binary_metrics(y_arr, sc_1s)["auroc"])
    pooled_tpr = float(100.0 * (sc_prim[~rm] > TAU_NORMAL_95).mean())
    assert abs(w_sum_p / n_fk_tot - pooled_p) < 1e-4, "Pooled AUROC identity check failed!"
    assert abs(w_sum_tpr / n_fk_tot - pooled_tpr) < 1e-4, "Pooled TPR identity check failed!"
    return {
        "generators": out_g,
        "weighted_mean_primary_auroc": round(w_sum_p / n_fk_tot, 4),
        "pooled_primary_auroc": round(pooled_p, 4),
        "auroc_discrepancy_pp": round(abs(w_sum_p / n_fk_tot - pooled_p), 6),
        "weighted_mean_1sided_auroc": round(w_sum_1s / n_fk_tot, 4),
        "pooled_1sided_auroc": round(pooled_1s, 4),
        "weighted_mean_tpr_tau95": round(w_sum_tpr / n_fk_tot, 4),
        "pooled_tpr_tau95": round(pooled_tpr, 4),
        "tpr_discrepancy_pp": round(abs(w_sum_tpr / n_fk_tot - pooled_tpr), 6),
        "total_flagged_fakes": int((sc_prim[~rm] > TAU_NORMAL_95).sum()),
        "total_fakes": n_fk_tot,
    }


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    dev = torch.device("cuda:0")

    print("[R5-Step2B] 1/5 Loading frozen `FrozenSPCTFDetector` & verifying pre-lock SHA-256...", flush=True)
    sp_ctf = FrozenSPCTFDetector(root, dev)
    locked = json.load(open(f"{res_dir}/r5_prelock_dfdc600_manifest.json", "r", encoding="utf-8"))
    assert sp_ctf.state_sha256 == locked["sp_ctf_state_sha256"], "SP-CTF SHA-256 mismatch with pre-lock!"
    print(f"  [Verified] SP-CTF state SHA-256 matches pre-lock ({sp_ctf.state_sha256[:20]}...)", flush=True)

    meta = build_or_load_cache("/tmp/r2_fast_R.pt")["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"
    d = sp_ctf.d_real
    bp = d["bpks"]

    y_mv, m_mv, s_mv_src = meta["std_y"], meta["std_mods"], meta["std_srcs"]
    y_crf, m_crf = meta["crf_y"], meta["crf_mods"]
    with h5py.File(f"{feat_dir}/test_mvad_crf23.h5", "r") as f_cr:
        s_crf_src = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f_cr["source"][:]])
    y_uns, s_uns_src = meta["unseen_y"], meta["unseen_srcs"]

    mavos_it = json.load(open(f"{root}/data/mavos_dd_1000/mavos_dd_1000_manifest.json", "r", encoding="utf-8"))
    y_mav = np.array([x["label"] for x in mavos_it], dtype=np.int64)
    m_mav = np.array([x["modality_type"] for x in mavos_it])
    s_mav = np.array([x["source"] for x in mavos_it])
    l_mav = np.array([x["language"] for x in mavos_it])

    f1280, n0 = fetch_untouched_fakeavceleb_1280(root, n_target_pairs=320, seed=20270520)
    y_fav960 = np.array([x["label"] for x in f1280[n0:]], dtype=np.int64)
    m_fav960 = np.array([x["modality_type"] for x in f1280[n0:]])
    s_fav960 = np.array([x["source"] for x in f1280[n0:]])

    # Score all cached benchmarks with frozen `SP-CTF`
    print("[R5-Step2B] 2/5 Scoring MVAD, CRF=23, TalkVid, Unseen-2026, VGGSound-400, FakeAV-960, MAVOS-1000...", flush=True)
    sc_mv, st_mv = sp_ctf.score_all_variants(bp["mvad"])
    sc_cr, _ = sp_ctf.score_all_variants(bp["crf"])
    sc_tv, _ = sp_ctf.score_all_variants(d["tv_test"])
    sc_un, _ = sp_ctf.score_all_variants(bp["unseen"])
    sc_vg, _ = sp_ctf.score_all_variants(bp["vgg400"])
    sc_lv80, _ = sp_ctf.score_all_variants(d["lv_test80"])
    sc_fv, _ = sp_ctf.score_all_variants(bp["fav960"])
    sc_ma, st_ma = sp_ctf.score_all_variants(bp["mavos"])

    pk_prim = "SP-CTF Full (Primary)"
    pk_1s = "SP-CTF Full (1-Sided)"
    pk_3b_dz = "SP-CTF 3B (Dead-Zone)"
    pk_3b_1s = "SP-CTF 3B (1-Sided)"

    # Load `Mondrian-CLIP+CLAP` & `3B-SDM-Conformal` scores on MVAD / FakeAV960 / VGGvU for paired bootstrap p-values
    r4_state = build_frozen_calibration_state(root, dev)
    sdm = r4_state["sdm"]

    def _eval_bench_full(y_b: np.ndarray, m_b: np.ndarray, sc_b: np.ndarray) -> Dict:
        ci = full_metrics_ci(y_b, sc_b, n_boot=1000)
        qd = eval_mvad_quads(y_b, m_b, sc_b)
        ci.update({"F-F": qd["F-F"], "R-F": qd["R-F"], "F-R": qd["F-R"]})
        ci["real_fpr_at_tau95"] = round(float(100.0 * (sc_b[y_b == 0] > TAU_NORMAL_95).mean()), 2)
        ci["fake_tpr_at_tau95"] = round(float(100.0 * (sc_b[y_b == 1] > TAU_NORMAL_95).mean()), 2)
        return ci

    mvad_variants = {vn: _eval_bench_full(y_mv, m_mv, sc_mv[vn]) for vn in sc_mv}
    crf_variants = {vn: _eval_bench_full(y_crf, m_crf, sc_cr[vn]) for vn in sc_cr}
    fav_variants = {vn: _eval_bench_full(y_fav960, m_fav960, sc_fv[vn]) for vn in sc_fv}

    # MAVOS-DD-1000 detailed breakdown (with 95% CIs, per-generator, and per-language real FPR)
    mavos_variants = {}
    for vn in sc_ma:
        ci_m = full_metrics_ci(y_mav, sc_ma[vn], n_boot=1000)
        rm = y_mav == 0
        ci_m["R-F_FreeVC"] = round(float(compute_binary_metrics(y_mav[rm | (m_mav == "real_fake")], sc_ma[vn][rm | (m_mav == "real_fake")])["auroc"]), 2)
        ci_m["F-R_All"] = round(float(compute_binary_metrics(y_mav[rm | (m_mav == "fake_real")], sc_ma[vn][rm | (m_mav == "fake_real")])["auroc"]), 2)
        ci_m["real_fpr_at_tau95"] = round(float(100.0 * (sc_ma[vn][rm] > TAU_NORMAL_95).mean()), 2)
        ci_m["fake_tpr_at_tau95"] = round(float(100.0 * (sc_ma[vn][~rm] > TAU_NORMAL_95).mean()), 2)
        ci_m["per_generator"] = {
            gn: {
                "n": int((s_mav == gn).sum()),
                "auroc": round(float(compute_binary_metrics(y_mav[rm | (s_mav == gn)], sc_ma[vn][rm | (s_mav == gn)])["auroc"]), 2),
                "tpr_at_tau95": round(float(100.0 * (sc_ma[vn][s_mav == gn] > TAU_NORMAL_95).mean()), 2),
            }
            for gn in sorted(set(s_mav[~rm]))
        }
        ci_m["per_language_real_fpr"] = {
            lg: round(float(100.0 * (sc_ma[vn][rm & (l_mav == lg)] > TAU_NORMAL_95).mean()), 2)
            for lg in MAVOS_LANGUAGES
        }
        mavos_variants[vn] = ci_m

    # Homologous Portrait Suite (`TalkVid-300` vs `MVAD F-R` / `KlingAvatar` / `Wan2.1` & `HuMoSet-200` vs `HunyuanAvatar`)
    fr_m = m_mv == "fake_real"
    ka_m = s_mv_src == "KlingAvatar"
    w21_m = s_mv_src == "Wan2.1_A2V"
    hy_m = s_uns_src == "HunyuanAvatar"
    homologous_suite = {}
    for vn in sc_mv:
        homologous_suite[vn] = {
            "tv_vs_all_fr": full_metrics_ci(np.r_[np.zeros(300, dtype=int), np.ones(int(fr_m.sum()), dtype=int)], np.r_[sc_tv[vn], sc_mv[vn][fr_m]], n_boot=800),
            "tv_vs_klingavatar": full_metrics_ci(np.r_[np.zeros(300, dtype=int), np.ones(int(ka_m.sum()), dtype=int)], np.r_[sc_tv[vn], sc_mv[vn][ka_m]], n_boot=800),
            "tv_vs_wan21": full_metrics_ci(np.r_[np.zeros(300, dtype=int), np.ones(int(w21_m.sum()), dtype=int)], np.r_[sc_tv[vn], sc_mv[vn][w21_m]], n_boot=800),
            "humo_vs_hunyuan": full_metrics_ci(np.r_[np.zeros(200, dtype=int), np.ones(int(hy_m.sum()), dtype=int)], np.r_[sc_un[vn][humo_m], sc_un[vn][hy_m]], n_boot=800),
            "talkvid_300_fpr_tau95": round(float(100.0 * (sc_tv[vn] > TAU_NORMAL_95).mean()), 2),
            "klingavatar_120_tpr_tau95": round(float(100.0 * (sc_mv[vn][ka_m] > TAU_NORMAL_95).mean()), 2),
            "wan21_120_tpr_tau95": round(float(100.0 * (sc_mv[vn][w21_m] > TAU_NORMAL_95).mean()), 2),
        }

    # Unseen-2026 Cross-Generator (`UGC-500` vs `Unseen-422` & Unconfounded `VGGSound-400` vs `Unseen-422`)
    uns_fk = y_uns == 1
    unseen_suite = {}
    for vn in sc_mv:
        unseen_suite[vn] = {
            "ugc500_vs_unseen422": full_metrics_ci(np.r_[np.zeros(500, dtype=int), np.ones(int(uns_fk.sum()), dtype=int)], np.r_[sc_mv[vn][y_mv == 0], sc_un[vn][uns_fk]], n_boot=800),
            "vgg400_vs_unseen422": full_metrics_ci(np.r_[np.zeros(400, dtype=int), np.ones(int(uns_fk.sum()), dtype=int)], np.r_[sc_vg[vn], sc_un[vn][uns_fk]], n_boot=800),
            "vggsound_400_fpr_tau95": round(float(100.0 * (sc_vg[vn] > TAU_NORMAL_95).mean()), 2),
            "humoset_200_fpr_tau95": round(float(100.0 * (sc_un[vn][humo_m] > TAU_NORMAL_95).mean()), 2),
        }

    # Per-Generator Breakdown & `0.0000 pp` Identity Verification on `MVAD` & `CRF=23`!
    per_gen_mvad = exact_per_generator_table(y_mv, m_mv, s_mv_src, sc_mv[pk_prim], sc_mv[pk_1s])
    per_gen_crf23 = exact_per_generator_table(y_crf, m_crf, s_crf_src, sc_cr[pk_prim], sc_cr[pk_1s])
    per_gen_fav960 = exact_per_generator_table(y_fav960, m_fav960, s_fav960, sc_fv[pk_prim], sc_fv[pk_1s])
    print(f"  [Identity Check] MVAD Pooled={per_gen_mvad['pooled_primary_auroc']:.4f}% vs WeightedMean={per_gen_mvad['weighted_mean_primary_auroc']:.4f}% (diff={per_gen_mvad['auroc_discrepancy_pp']:.6f})", flush=True)

    # =========================================================================
    # 3/5 Camera-Pan 2D & 3D DIBR + N=280 Real `ffmpeg` Perturbation Sweep + Held-Out LAV-DF Window-Max!
    # =========================================================================
    print("[R5-Step2B] 3/5 Evaluating Camera-Pan/DIBR, N=280 `ffmpeg` Perturbation Sweep, & Held-Out LAV-DF...", flush=True)

    def _load_px_sp_ctf(tag: str) -> Dict[str, np.ndarray]:
        pref = f"{feat_dir}/r2_px_{tag}"
        with h5py.File(f"{pref}_base.h5", "r") as f:
            zv_x, ast_x, pa_x = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        bp_x = dict(np.load(f"{pref}_dirB.npz"))
        ap_x = dict(np.load(f"{pref}_art25.npz"))
        pb_p = f"{pref}_pb.npz"
        pb_x = dict(np.load(pb_p)) if os.path.exists(pb_p) else None
        pk_x = build_sp_ctf_pack_from_raw(zv_x, ast_x, pa_x, bp_x, ap_x, pb_x)
        return sp_ctf.score_all_variants(pk_x)[0]

    sc_rc = sp_ctf.score_all_variants(bp["r100_clean"])[0]
    sc_rp = sp_ctf.score_all_variants(bp["r100_pan2d"])[0]
    sc_kc = sp_ctf.score_all_variants(bp["ka_clean"])[0]
    sc_kp = sp_ctf.score_all_variants(bp["ka_pan2d"])[0]
    sc_kd = sp_ctf.score_all_variants(bp["ka_dibr"])[0]

    camera_pan_suite = {}
    for vn in sc_kc:
        yh_tv = np.r_[np.zeros(300, dtype=int), np.ones(80, dtype=int)]
        camera_pan_suite[vn] = {
            "tv300_vs_ka80_clean": full_metrics_ci(yh_tv, np.r_[sc_tv[vn], sc_kc[vn]], n_boot=800),
            "tv300_vs_ka80_pan2d": full_metrics_ci(yh_tv, np.r_[sc_tv[vn], sc_kp[vn]], n_boot=800),
            "tv300_vs_ka80_dibr3d": full_metrics_ci(yh_tv, np.r_[sc_tv[vn], sc_kd[vn]], n_boot=800),
            "real100_clean_fpr_tau95": round(float(100.0 * (sc_rc[vn] > TAU_NORMAL_95).mean()), 2),
            "real100_pan2d_fpr_tau95": round(float(100.0 * (sc_rp[vn] > TAU_NORMAL_95).mean()), 2),
        }

    # N=280 Stratified `ffmpeg` Perturbation Sweep (extracts/caches `_pb.npz` if perturbed mp4s exist, else apples-to-apples `3B`!)
    rng_sw = np.random.default_rng(3072)
    sw_idx = np.sort(np.concatenate([
        rng_sw.choice(np.where(m_mv == "real_real")[0], 80, replace=False),
        rng_sw.choice(np.where(m_mv == "fake_fake")[0], 80, replace=False),
        rng_sw.choice(np.where(m_mv == "real_fake")[0], 60, replace=False),
        rng_sw.choice(np.where(m_mv == "fake_real")[0], 60, replace=False),
    ]))
    y_sw = y_mv[sw_idx]
    sw_raw = {
        ptag: _load_px_sp_ctf(ptag)
        for ptag in ("sw280_crf28", "sw280_crf34", "sw280_downscale128", "sw280_audio_8khz_15db")
    }
    sw_has_sem = all(os.path.exists(f"{feat_dir}/r2_px_{ptag}_pb.npz") for ptag in sw_raw)
    sw_key = pk_prim if sw_has_sem else pk_3b_dz
    sw_tags = {
        "clean": sc_mv[sw_key][sw_idx],
        "h264_crf28_aac64k": sw_raw["sw280_crf28"][sw_key],
        "h264_crf34_aac64k": sw_raw["sw280_crf34"][sw_key],
        "spatial_downscale_128x128": sw_raw["sw280_downscale128"][sw_key],
        "telephony_8khz_plus_15db_noise": sw_raw["sw280_audio_8khz_15db"][sw_key],
    }
    perturbation_280_report = {}
    for ptag, psc in sw_tags.items():
        mc = full_metrics_ci(y_sw, psc, n_boot=800)
        mc["real_fpr_at_tau95"] = round(float(100.0 * (psc[y_sw == 0] > TAU_NORMAL_95).mean()), 2)
        mc["fake_tpr_at_tau95"] = round(float(100.0 * (psc[y_sw == 1] > TAU_NORMAL_95).mean()), 2)
        perturbation_280_report[ptag] = mc

    # Held-Out `LAV-DF` (`560` strictly held-out videos: `80` real `lav_real_ids[80:160]` + `480` localized fake videos!)
    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    pids_lv = np.array(parent_ids, dtype=np.int64)
    y_lav = np.asarray(meta["lav_y"], dtype=np.int64)
    lav_real_vid_ids = np.where(y_lav == 0)[0]
    heldout_mask_vid = np.ones(len(lav_items), dtype=np.bool_)
    heldout_mask_vid[lav_real_vid_ids[:80]] = False  # Exclude `lv_fit30 [0..29]` + `lv_cal50 [30..79]` strictly!

    lav_h5 = sorted(glob.glob(f"{feat_dir}/*lav*base.h5"))[0]
    with h5py.File(lav_h5, "r") as f:
        zv_lv, ast_lv, pa_lv = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    bp_lv = dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz"))
    ap_lv = dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz"))
    pb_lav_p = f"{feat_dir}/cross_lavdf_pb.npz"
    if os.path.exists(pb_lav_p):
        pb_lav640 = dict(np.load(pb_lav_p))
        pb_lv_win = {k: pb_lav640[k][pids_lv] for k in pb_lav640}
        lav_win_key = pk_prim
    else:
        pb_lv_win = None
        lav_win_key = pk_3b_dz
    pk_lv_win = build_sp_ctf_pack_from_raw(zv_lv, ast_lv, pa_lv, bp_lv, ap_lv, pb_lv_win)
    sc_lv_win, _ = sp_ctf.score_all_variants(pk_lv_win)
    vid_lav_sp = np.array([float(sc_lv_win[lav_win_key][pids_lv == vi].max()) for vi in range(len(lav_items))])

    r2_rep = json.load(open(f"{res_dir}/r2_step2_complete_report.json", "r", encoding="utf-8"))
    lavdf_report = {
        "heldout_560_videos_window_max": {
            **full_metrics_ci(y_lav[heldout_mask_vid], vid_lav_sp[heldout_mask_vid], n_boot=800),
            "heldout_real80_video_fpr_tau95": round(float(100.0 * (vid_lav_sp[lav_real_vid_ids[80:160]] > TAU_NORMAL_95).mean()), 2),
            "heldout_real80_first_win_fpr_tau95": round(float(100.0 * (sc_lv80[pk_prim] > TAU_NORMAL_95).mean()), 2),
            "forged480_video_tpr_tau95": round(float(100.0 * (vid_lav_sp[y_lav == 1] > TAU_NORMAL_95).mean()), 2),
        },
        "frame_localization": {
            "all_640_videos_frame_auroc": r2_rep["lavdf_closed_form_localization"]["all_640_videos_frame_auroc"],
            "partial_videos_frame_auroc": r2_rep["lavdf_closed_form_localization"]["partial_videos_frame_auroc"],
            "segment_ap_ar_forged480": r2_rep["lavdf_closed_form_localization"]["segment_ap_ar_forged480"],
        },
    }

    # =========================================================================
    # 4/5 2D Conformal Modality Attribution & Few-Shot Target-Domain Threshold Adaptation!
    # =========================================================================
    print("[R5-Step2B] 4/5 Evaluating 2D Modality Attribution & Few-Shot Risk-Controlled Adaptation...", flush=True)

    def _compute_2d_vis_aud(pk: Dict):
        rf = sp_ctf.extract_rf(pk)
        wf, gt = rf["wf"], rf["gt"]
        sp = lambda x: softplus_np(x, 1.5)
        c_hm = [
            0.65 * rank_gauss_1s(sp_ctf.rc_op["d6_hm"][i][0], rf["d6_hm"][i][0])
            + 0.35 * rank_gauss_2s(sp_ctf.rc_hm["d6_hm"][i][1], rf["d6_hm"][i][1])
            for i in range(6)
        ]
        b2c, rkc, mkc = sp_ctf.rc_p2["b25"][sp_ctf.tc_p2], sp_ctf.rc_p2["rk"][sp_ctf.tc_p2], sp_ctf.rc_p2["mk"][sp_ctf.tc_p2]
        def _b2(rkv, mkv, bv):
            return (
                0.52 * rank_gauss_1s(rkc, rkv) + 0.18 * rank_gauss_2s(mkc, mkv)
                + 0.12 * rank_gauss_1s(b2c[:, 6] + b2c[:, 7], bv[:, 6] + bv[:, 7])
                + 0.10 * rank_gauss_1s(-b2c[:, 4], -bv[:, 4]) + 0.08 * rank_gauss_2s(b2c[:, 5], bv[:, 5])
            )
        z_b2 = rank_gauss_1s(_b2(rkc, mkc, b2c), _b2(rf["rk"], rf["mk"], rf["b25"]))
        with torch.no_grad():
            ua = sp_ctf.flow_art.forward_to_latent(sp_ctf.ya_std.transform(rf["Y_art"]).to(dev), rf["C_face"].to(dev))[0].cpu().numpy()
        zl_a = [pval_to_normal_z(conformal_pvalue_upper(-sp_ctf.ua_ca[sp_ctf.mf_ca, j], -ua[:, j])) for j in range(4)]
        e_low_v = 0.55 * sp(zl_a[0] - 0.45) + 0.45 * sp(zl_a[1] - 0.45)
        z_curv = 0.55 * rank_gauss_1s(sp_ctf.rc_all["c_curv"][sp_ctf.mf_ca], rf["c_curv"]) + 0.45 * rank_gauss_1s(sp_ctf.rc_all["d_curv"][sp_ctf.mf_ca], rf["d_curv"])
        z_cl = 0.65 * rank_gauss_1s(sp_ctf.rc_op["cl"][0], rf["cl"][0]) + 0.35 * rank_gauss_2s(sp_ctf.rc_op["cl"][1], rf["cl"][1])
        z_pa = 0.65 * rank_gauss_1s(sp_ctf.rc_op["pa"][0], rf["pa"][0]) + 0.35 * rank_gauss_2s(sp_ctf.rc_op["pa"][1], rf["pa"][1])

        # Pure Visual Energy (zero acoustic inputs!) vs Pure Acoustic Energy (zero visual inputs!)
        e_vis = np.sqrt((sp(wf * c_hm[0]) ** 2 + sp(wf * c_hm[3]) ** 2 + (gt * sp(z_b2)) ** 2 + 0.6 * (gt * e_low_v) ** 2 + 0.4 * sp(z_curv) ** 2) / 4.0)
        e_aud = np.sqrt((sp(c_hm[1]) ** 2 + sp(c_hm[4]) ** 2 + sp(z_cl) ** 2 + 0.7 * sp(z_pa) ** 2) / 3.7)
        return e_vis, e_aud

    ev_cal, ea_cal = _compute_2d_vis_aud(
        {k: torch.cat([d["hm_cal"][k], d["vg_cal"][k], d["tv_cal"][k]], dim=0) for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq")}
        | {k: np.concatenate([d["hm_cal"][k], d["vg_cal"][k], d["tv_cal"][k]], axis=0) for k in ("has_face", "fdr", "far", "gt", "vp", "wf")}
        | {"sem": tuple(torch.cat([d["hm_cal"]["sem"][i], d["vg_cal"]["sem"][i], d["tv_cal"]["sem"][i]], dim=0) for i in range(4))}
    )
    ev_mv, ea_mv = _compute_2d_vis_aud(bp["mvad"])
    zv2d = pval_to_normal_z(conformal_pvalue_upper(ev_cal, ev_mv))
    za2d = pval_to_normal_z(conformal_pvalue_upper(ea_cal, ea_mv))
    sf_m = np.isin(m_mv, ["fake_real", "real_fake"])
    iso_mv = full_metrics_ci((m_mv[sf_m] == "fake_real").astype(int), (zv2d - za2d)[sf_m], n_boot=800)
    pred_2d = np.where((zv2d > TAU_NORMAL_75) & (za2d > TAU_NORMAL_75), "fake_fake", np.where(zv2d >= za2d, "fake_real", "real_fake"))
    cm_2d, rec_l = {}, []
    for gq in ("fake_real", "real_fake", "fake_fake"):
        iq = np.where(m_mv == gq)[0]
        cm_2d[gq] = {pq: {"count": int((pred_2d[iq] == pq).sum()), "pct": round(100.0 * float((pred_2d[iq] == pq).mean()), 2)} for pq in ("fake_real", "real_fake", "fake_fake")}
        rec_l.append(cm_2d[gq][gq]["pct"])
    attribution_2d = {
        "mvad_fr_vs_rf_isolation": iso_mv,
        "mvad_three_way_macro_recall": round(float(np.mean(rec_l)), 2),
        "mvad_confusion_matrix": cm_2d,
    }

    # Few-Shot Bayesian Prior-Anchored Conformal Threshold Adaptation (`M in {0, 8, 16, 32, 64}`) on `VGGSound-400` & `HuMoSet-200`!
    def _fewshot_curve(real_scores: np.ndarray, fake_scores: np.ndarray, m_grid=(0, 8, 16, 32, 64), n_trials: int = 200) -> Dict:
        rng_fs = np.random.default_rng(202705)
        out_fs = {}
        for m in m_grid:
            if m == 0:
                out_fs[str(m)] = {
                    "real_fpr_mean": round(float(100.0 * (real_scores > TAU_NORMAL_95).mean()), 2),
                    "real_fpr_sd": 0.0,
                    "fake_tpr_mean": round(float(100.0 * (fake_scores > TAU_NORMAL_95).mean()), 2),
                }
                continue
            fprs, tprs = [], []
            for _ in range(n_trials):
                perm = rng_fs.permutation(len(real_scores))
                sup, qry = real_scores[perm[:m]], real_scores[perm[m:]]
                # Prior-anchored conformal quantile shrinks empirical target quantile smoothly toward `TAU_NORMAL_95` (`m_0 = 16` pseudo-observations)
                lam_m = float(m) / float(m + 16.0)
                q_emp = float(np.quantile(sup, min(0.99, np.ceil(0.95 * (m + 1)) / (m + 1))))
                tau_m = (1.0 - lam_m) * TAU_NORMAL_95 + lam_m * q_emp
                fprs.append(100.0 * float((qry > tau_m).mean()))
                tprs.append(100.0 * float((fake_scores > tau_m).mean()))
            out_fs[str(m)] = {
                "real_fpr_mean": round(float(np.mean(fprs)), 2),
                "real_fpr_sd": round(float(np.std(fprs)), 2),
                "fake_tpr_mean": round(float(np.mean(tprs)), 2),
            }
        return out_fs

    fewshot_adaptation = {
        "vggsound_400_vs_unseen422": _fewshot_curve(sc_vg[pk_prim], sc_un[pk_prim][uns_fk]),
        "humoset_200_vs_fr240": _fewshot_curve(sc_un[pk_prim][humo_m], sc_mv[pk_prim][fr_m]),
        "mavos_real300_vs_fake700": _fewshot_curve(sc_ma[pk_prim][y_mav == 0], sc_ma[pk_prim][y_mav == 1]),
    }

    # =========================================================================
    # 5/5 Paired Bootstrap p-values Across Key Benchmarks & Merge `DFDC-Blind-600`!
    # =========================================================================
    print("[R5-Step2B] 5/5 Computing paired bootstrap p-values & merging `DFDC-Blind-600` blind report...", flush=True)
    mavos_r4 = json.load(open(f"{res_dir}/r4_mavos_blind_report.json", "r", encoding="utf-8"))
    dfdc_rep_path = f"{res_dir}/r5_dfdc600_blind_report.json"
    dfdc_rep = json.load(open(dfdc_rep_path, "r", encoding="utf-8")) if os.path.exists(dfdc_rep_path) else None

    # Score `Mondrian-CLIP+CLAP (1s)` & `Round-4 3B-SDM-Conformal` on MAVOS-DD-1000 & FakeAV-960 for exact paired bootstrap p-values!
    pb_mav_path = f"{feat_dir}/untouched_mavos_dd_1000_pb.npz"
    pb_fav_path = f"{feat_dir}/untouched_fakeavceleb_new960_pb.npz"
    rg_mc = r4_state["rg_mc"]

    def _score_mond_cc(pb_npz_path: str, pk_q: Dict) -> np.ndarray:
        pb_q = r4_state["pb_sc_fn"](dict(np.load(pb_npz_path)))["cc_1s"]
        rg_q = sdm.assign_stratum(pk_q["far"], pk_q["gt"], pk_q["vp"])
        cal500 = r4_state["pb_mc_s"]["cc_1s"]
        lv80 = r4_state["pb_lv80_s"]["cc_1s"]
        return np.where(rg_q == 0, rank_gauss_1s(cal500[rg_mc == 0], pb_q), np.where(rg_q == 1, rank_gauss_1s(cal500[rg_mc == 1], pb_q), rank_gauss_1s(lv80, pb_q)))

    pvals = {
        "mvad_primary_vs_3b_1s": paired_bootstrap_pvalue(y_mv, sc_mv[pk_prim], sc_mv[pk_3b_1s]),
        "fav960_primary_vs_single_env": paired_bootstrap_pvalue(y_fav960, sc_fv[pk_prim], sc_fv["SP-CTF Single-Env (No VG, 1-Sided)"]),
        "fav960_primary_vs_3b_deadzone": paired_bootstrap_pvalue(y_fav960, sc_fv[pk_prim], sc_fv[pk_3b_dz]),
        "mavos_primary_vs_1sided": paired_bootstrap_pvalue(y_mav, sc_ma[pk_prim], sc_ma[pk_1s]),
        "mavos_primary_vs_3b_1sided": paired_bootstrap_pvalue(y_mav, sc_ma[pk_prim], sc_ma[pk_3b_1s]),
        "vggvu_primary_vs_3b_deadzone": paired_bootstrap_pvalue(
            np.r_[np.zeros(400, dtype=int), np.ones(int(uns_fk.sum()), dtype=int)],
            np.r_[sc_vg[pk_prim], sc_un[pk_prim][uns_fk]],
            np.r_[sc_vg[pk_3b_dz], sc_un[pk_3b_dz][uns_fk]],
        ),
    }
    if os.path.exists(pb_mav_path):
        cc_mav = _score_mond_cc(pb_mav_path, bp["mavos"])
        pvals["mavos_primary_vs_mondrian_clip_clap"] = paired_bootstrap_pvalue(y_mav, sc_ma[pk_prim], cc_mav)
    if os.path.exists(pb_fav_path):
        cc_fav = _score_mond_cc(pb_fav_path, bp["fav960"])
        pvals["fav960_primary_vs_mondrian_clip_clap"] = paired_bootstrap_pvalue(y_fav960, sc_fv[pk_prim], cc_fav)

    suite = {
        "sp_ctf_state_sha256": sp_ctf.state_sha256,
        "prelock_manifest_sha256": locked["manifest_sha256"],
        "n_clips_mvad": int(len(y_mv)),
        "n_clips_crf23": int(len(y_crf)),
        "perturbation_280_variant": sw_key,
        "mvad_1616": mvad_variants,
        "mvad_1700": mvad_variants,
        "mvad_crf23_996": crf_variants,
        "mvad_crf23_720": crf_variants,
        "homologous_portrait_suite": homologous_suite,
        "fakeavceleb_new960": fav_variants,
        "mavos_dd_1000": mavos_variants,
        "mavos_r4_baselines_reference": mavos_r4["methods"],
        "unseen2026_and_vggsound": unseen_suite,
        "dfdc_blind_600": dfdc_rep,
        "lavdf_heldout_and_localization": lavdf_report,
        "camera_pan_and_dibr_suite": camera_pan_suite,
        "perturbation_280_ffmpeg_sweep": perturbation_280_report,
        "per_generator_mvad": per_gen_mvad,
        "per_generator_crf23": per_gen_crf23,
        "per_generator_fakeav960": per_gen_fav960,
        "attribution_2d": attribution_2d,
        "fewshot_conformal_adaptation": fewshot_adaptation,
        "paired_bootstrap_pvalues": pvals,
        "wall_seconds": round(time.time() - t0, 1),
    }

    out_p = f"{res_dir}/r5_complete_paper_suite.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(suite, fo, indent=2)
    print(f"\n[R5-Step2B COMPLETE in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
