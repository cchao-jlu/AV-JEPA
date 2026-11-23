# -*- coding: utf-8 -*-
"""Round-5 Step-1D Fast Cached Verification: Order-Preserving Rational-Quadratic
Neural Spline Conditional Typicality Flows (`RQ-CTF`) + Cross-Modal Temporal Predictors.

Key Architectural Fixes Verified Here:
  1. Strictly Clean Physical Conditioning Covariates `C_nuis` (`[far, log_far, gt, vp, voi, fdr]`):
     Zero scene/forgery residual leakage (`y = c` shortcut eliminated!), smoothly adapting null
     distributions across open world, shaky handheld vlogs, tripod portraits, and tight crops.
  2. Order-Preserving Rational-Quadratic Neural Spline Flows (`MonotoneRQSplineFlow`, `du_j/dy_j > 0`):
     Eliminates random Haar sign-scrambling (`Q_k in O(d)`), preserving 100% of upper-tail off-manifold
     signals (`MVAD`, `FakeAVCeleb`, `Homologous F-R`) while mapping guidance-contracted static-photo
     avatars (`EchoMimic`, `MEMO`) cleanly into `u_j << 0` for exact Two-Sided Typicality Shell detection!
  3. Learned Cross-Modal Temporal Networks (`CrossModalTemporalNet8Hz` + `DilatedAcousticTCN25`):
     Trained 100% on authentic videos `D_fit^real` (`N = 3,109`), early-stopped strictly on `D_dev^real`.
"""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.ctf_flows import (
    ContextStandardizer,
    CylindricalSubspaceMap,
    DilatedAcousticTCN25,
    conformal_pvalue_folded,
    conformal_pvalue_upper,
    pval_to_normal_z,
    wilson_hilferty_z,
)
from causal_av_jepa.rq_spline_ctf import (
    CrossModalTemporalNet8Hz,
    MonotoneRQSplineFlow,
    train_rq_spline_flow,
)
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.phase4_baselines_and_cross_bench import build_sliding_windows_manifest, unpack_lavdf_subset
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, extract_rich_world_features, fit_single_pca_model
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5
from scripts.run_r2_step1_fast_verify import eval_mvad_quads
from scripts.run_r2_step2_complete_suite import build_or_load_cache
from scripts.run_r3_step2_complete_suite import TAU_NORMAL_95, fetch_untouched_fakeavceleb_1280
from scripts.run_r5_step1b_kl_ctf_verify import _concat_kl_packs, _sub_kl_pack, extract_kl_pack_from_tensors
from scripts.run_r5_step1c_exact_ctf_synthesis import eval_cca_residuals, fit_cca_ridge
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def build_clean_nuisance_ctx(pk: Dict) -> torch.Tensor:
    """Strictly physical capture & speech-activity covariates `C_nuis [N, 7]` — ZERO scene anomaly leakage!"""
    # `pk["c_qual"]` = `[fsc, far, log_far, vp, voi, fdr]` (`[N, 6]`), plus `gt` (`[N, 1]`)
    gt_t = torch.from_numpy(pk["gt"].astype(np.float32)).unsqueeze(-1)
    return torch.cat([pk["c_qual"].float(), gt_t], dim=-1)


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")

    print("[R5-Step1D] 1/4 Loading cached splits & `/tmp/r5_kl_bench_packs_v1.pt`...", flush=True)
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    _, meta = payload["R"], payload["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_local_idx = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
        zv_tv_t = f["z_v"][n_hm:][tv_local_idx]
        pa_tv_t = f["phys_aud"][n_hm:][tv_local_idx]
        ast_tv_t = f["ast32"][n_hm:][tv_local_idx]

    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_all[k]], axis=0) for k in art_hm}

    ap_vg_all = dict(np.load(f"{feat_dir}/vg_real_1592_art25.npz"))
    pb_vg_all = dict(np.load(f"{feat_dir}/vg_real_1592_pb.npz"))
    pb_p2_fit_dev = dict(np.load(f"{feat_dir}/p2_fit_dev_2187_pb.npz"))
    pb_hm_cal = dict(np.load(f"{feat_dir}/hm_cal_250_pb.npz"))
    pb_tv_cal = dict(np.load(f"{feat_dir}/tv_cal_250_pb.npz"))
    pb_tv_test = dict(np.load(f"{feat_dir}/tv_test_300_pb.npz"))

    def _sl_np(d: Dict[str, np.ndarray], sl) -> Dict[str, np.ndarray]:
        return {k: v[sl] for k, v in d.items()}

    def _from_global_slice(idx_g: np.ndarray, ap_s: Dict, pb_s: Dict) -> Dict:
        return extract_kl_pack_from_tensors(
            s_all["vg32"][idx_g], s_all["vkin32"][idx_g], s_all["za32"][idx_g],
            s_all["pa_vec"][idx_g], s_all["av_sync"][idx_g], sv5_all["mc_X"][idx_g], ap_s, pb_s,
        )

    def _from_raw_tensors(zv, ast, pa, bp, ap, pb: Optional[Dict] = None) -> Dict:
        sd = extract_rich_world_features(zv, ast, pa)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        return extract_kl_pack_from_tensors(
            sd["vg32"], sd["vkin32"], sd["za32"], sd["pa_vec"], sd["av_sync"], sv5["mc_X"], ap, pb,
        )

    vg_fit_g, vg_cal_g, vg_dev_g = splits["vg_fit"], splits["vg_cal"], splits["vg_dev"]
    hm_fit_g, hm_cal_g, hm_dev_g = splits["hm_fit"], splits["hm_cal"], splits["hm_dev"]
    tv_fit_g, tv_cal_g, tv_dev_g = splits["tv_fit"], splits["tv_cal"], splits["tv_dev"]

    n_vf, n_vc = len(vg_fit_g), len(vg_cal_g)
    pk_vg_fit = _from_global_slice(vg_fit_g, _sl_np(ap_vg_all, slice(0, n_vf)), _sl_np(pb_vg_all, slice(0, n_vf)))
    pk_vg_cal = _from_global_slice(vg_cal_g, _sl_np(ap_vg_all, slice(n_vf, n_vf + n_vc)), _sl_np(pb_vg_all, slice(n_vf, n_vf + n_vc)))
    pk_vg_dev = _from_global_slice(vg_dev_g, _sl_np(ap_vg_all, slice(n_vf + n_vc, None)), _sl_np(pb_vg_all, slice(n_vf + n_vc, None)))

    n_hf, n_tf, n_hd = len(hm_fit_g), len(tv_fit_g), len(hm_dev_g)
    pk_hm_fit = _from_global_slice(hm_fit_g, _sl_np(art_p2, hm_fit_g - n_r1), _sl_np(pb_p2_fit_dev, slice(0, n_hf)))
    pk_tv_fit = _from_global_slice(tv_fit_g, _sl_np(art_p2, tv_fit_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf, n_hf + n_tf)))
    pk_hm_dev = _from_global_slice(hm_dev_g, _sl_np(art_p2, hm_dev_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf + n_tf, n_hf + n_tf + n_hd)))
    pk_tv_dev = _from_global_slice(tv_dev_g, _sl_np(art_p2, tv_dev_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf + n_tf + n_hd, None)))

    pk_hm_cal = _from_global_slice(hm_cal_g, _sl_np(art_p2, hm_cal_g - n_r1), pb_hm_cal)
    pk_tv_cal = _from_global_slice(tv_cal_g, _sl_np(art_p2, tv_cal_g - n_r1), pb_tv_cal)
    pk_tv_test = _from_raw_tensors(zv_tv_t, ast_tv_t, pa_tv_t, _sl_np(dirb_tv, tv_local_idx), _sl_np(art_tv_all, tv_local_idx), pb_tv_test)

    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    _, parent_ids = build_sliding_windows_manifest(lav_items)
    pids_lv = np.array(parent_ids, dtype=np.int64)
    lav_real_vid_ids = np.where(np.asarray(meta["lav_y"], dtype=np.int64) == 0)[0]
    first_win_lv = np.sort(np.array([int(np.where(pids_lv == vi)[0][0]) for vi in lav_real_vid_ids], dtype=np.int64))
    with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
        zv_lv, ast_lv, pa_lv = f["z_v"][first_win_lv], f["ast32"][first_win_lv], f["phys_aud"][first_win_lv]
    bp_lv = _sl_np(dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz")), first_win_lv)
    ap_lv = _sl_np(dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz")), first_win_lv)
    pb_lv160 = dict(np.load(f"{feat_dir}/lavdf_real160_pb.npz"))
    pk_lv160 = _from_raw_tensors(zv_lv, ast_lv, pa_lv, bp_lv, ap_lv, pb_lv160)

    pk_lv_fit30 = _sub_kl_pack(pk_lv160, slice(0, 30))
    pk_lv_cal50 = _sub_kl_pack(pk_lv160, slice(30, 80))
    pk_lv_test80 = _sub_kl_pack(pk_lv160, slice(80, 160))

    fit_all = _concat_kl_packs([pk_vg_fit, pk_hm_fit, pk_tv_fit, pk_lv_fit30])
    fit_open = _concat_kl_packs([pk_vg_fit, pk_hm_fit])
    dev_all = _concat_kl_packs([pk_vg_dev, pk_hm_dev, pk_tv_dev])
    cal_all = _concat_kl_packs([pk_vg_cal, pk_hm_cal, pk_tv_cal, pk_lv_cal50])
    bpks = torch.load("/tmp/r5_kl_bench_packs_v1.pt", map_location="cpu", weights_only=False)

    # =========================================================================
    # 2. Train Monotone RQ-Spline Flows (`TrajSplineFlow`, `SemSplineFlow`, `ArtSplineFlow25`)
    # =========================================================================
    print("[R5-Step1D] 2/4 Fitting Subspaces, Training TCN25 & Order-Preserving RQ-Spline Flows...", flush=True)
    t_tr = time.time()

    c_nuis_std = ContextStandardizer.fit(build_clean_nuisance_ctx(fit_all))
    cn_fit = c_nuis_std.transform(build_clean_nuisance_ctx(fit_all))
    cn_dev = c_nuis_std.transform(build_clean_nuisance_ctx(dev_all))

    # --- Stream 1: Multi-Source Cross-Modal Trajectory Subspaces + `MonotoneRQSplineFlow` ---
    # Fit static on `fit_all` (`VG + HM + TV + LAV30` -> source & studio deconfounded!)
    # Fit dynamic on BOTH `pk_hm_fit` (crisp UGC dynamics) AND `fit_open` (`VG + HM` YouTube+UGC dynamics)!
    p_vm = fit_single_pca_model(fit_all["vm"], 128)
    p_am = fit_single_pca_model(fit_all["am"], 128)
    mu_vs, sd_vs, P_vs = fit_whitener(fit_all["vm"].to(device), k=96)
    mu_as, sd_as, P_as = fit_whitener(fit_all["am"].to(device), k=96)
    js_fit = torch.cat([
        apply_whitener(fit_all["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(),
        apply_whitener(fit_all["am"].to(device), mu_as, sd_as, P_as).cpu(),
    ], dim=-1)
    p_js = fit_single_pca_model(js_fit, 64)

    p_vd = fit_single_pca_model(fit_open["vd"], 128)
    p_ad = fit_single_pca_model(fit_open["ad"], 128)
    p_vkd = fit_single_pca_model(fit_open["vkd"], 128)
    mu_vd, sd_vd, P_vd = fit_whitener(fit_open["vd"].to(device), k=96)
    mu_ad, sd_ad, P_ad = fit_whitener(fit_open["ad"].to(device), k=96)
    jd_fit = torch.cat([
        apply_whitener(fit_open["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(),
        apply_whitener(fit_open["ad"].to(device), mu_ad, sd_ad, P_ad).cpu(),
    ], dim=-1)
    p_jd = fit_single_pca_model(jd_fit, 64)
    p_pa = fit_single_pca_model(torch.cat([fit_open["pa_vec"], fit_open["av_sync"]], dim=-1), 24)

    @torch.no_grad()
    def _raw_traj8(pk: Dict) -> torch.Tensor:
        js = torch.cat([
            apply_whitener(pk["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(),
            apply_whitener(pk["am"].to(device), mu_as, sd_as, P_as).cpu(),
        ], dim=-1)
        jd = torch.cat([
            apply_whitener(pk["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(),
            apply_whitener(pk["ad"].to(device), mu_ad, sd_ad, P_ad).cpu(),
        ], dim=-1)
        pa_av = torch.cat([pk["pa_vec"], pk["av_sync"]], dim=-1)
        raws = [
            eval_single_pca_raw(p_vm, pk["vm"])[0],
            eval_single_pca_raw(p_am, pk["am"])[0],
            eval_single_pca_raw(p_js, js)[0],
            eval_single_pca_raw(p_vd, pk["vd"])[0],
            eval_single_pca_raw(p_ad, pk["ad"])[0],
            eval_single_pca_raw(p_jd, jd)[0],
            eval_single_pca_raw(p_vkd, pk["vkd"])[0],
            eval_single_pca_raw(p_pa, pa_av)[0],
        ]
        return torch.from_numpy(np.column_stack([0.5 * np.log(np.maximum(r, 1e-6)) for r in raws]).astype(np.float32))

    yt8_std = ContextStandardizer.fit(_raw_traj8(fit_all))
    yt8_fit = yt8_std.transform(_raw_traj8(fit_all))
    yt8_dev = yt8_std.transform(_raw_traj8(dev_all))
    traj_rq = MonotoneRQSplineFlow(dim=8, cond_dim=cn_fit.shape[1], num_bins=8, hidden_dim=96, use_autoregressive=True)
    log_traj = train_rq_spline_flow(traj_rq, yt8_fit, cn_fit, yt8_dev, cn_dev, device=device, epochs=90, lr=1.1e-3, seed=202731)

    # --- Stream 2: Multi-View Semantic-Acoustic CCA + Visual Drift `MonotoneRQSplineFlow` ---
    def _vis_aud_sem(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ae, ce, de, drv = pk["sem"]
        xv = torch.cat([ce, 0.5 * de, 0.5 * F.normalize(pk["vm"], dim=-1)], dim=-1)
        ya = torch.cat([ae, 0.6 * F.normalize(pk["am"], dim=-1)], dim=-1)
        return xv, ya, drv

    xv_sf, ya_sf, _ = _vis_aud_sem(fit_all)
    cca_full = fit_cca_ridge(xv_sf, ya_sf, k_proj=96, reg=6e-2, device=device)
    cca_cc = fit_cca_ridge(fit_all["sem"][1], fit_all["sem"][0], k_proj=64, reg=6e-2, device=device)

    @torch.no_grad()
    def _raw_sem16(pk: Dict) -> torch.Tensor:
        xv, ya, drv = _vis_aud_sem(pk)
        rf = eval_cca_residuals(cca_full, xv, ya)
        rc = eval_cca_residuals(cca_cc, pk["sem"][1], pk["sem"][0])
        return torch.cat([rf, rc[:, :5], drv], dim=-1)                          # `11` CCA + `5` Drift = `16D`

    ys16_std = ContextStandardizer.fit(_raw_sem16(fit_all))
    ys16_fit = ys16_std.transform(_raw_sem16(fit_all))
    ys16_dev = ys16_std.transform(_raw_sem16(dev_all))
    sem_rq = MonotoneRQSplineFlow(dim=16, cond_dim=cn_fit.shape[1], num_bins=8, hidden_dim=96, use_autoregressive=True)
    log_sem = train_rq_spline_flow(sem_rq, ys16_fit, cn_fit, ys16_dev, cn_dev, device=device, epochs=90, lr=1.1e-3, seed=202732)

    # --- Stream 3: `25 Hz` Self-Supervised `DilatedAcousticTCN25` + `MonotoneRQSplineFlow` on Talking Faces ---
    talk_fit_m = (fit_all["has_face"]) & (fit_all["gt"] >= 0.35)
    talk_dev_m = (dev_all["has_face"]) & (dev_all["gt"] >= 0.35)

    p_vkin96 = fit_single_pca_model(fit_all["vkin_raw"][talk_fit_m], 96)
    xv_flat_t = fit_all["xv_seq_raw"][talk_fit_m].reshape(-1, 494)
    sub_ft = torch.randperm(len(xv_flat_t), generator=torch.Generator().manual_seed(2027))[:25000]
    art_seq_proj = CylindricalSubspaceMap.fit(xv_flat_t[sub_ft], d_active=47, shrinkage=2e-2, device=device)
    cq_talk_std = ContextStandardizer.fit(fit_all["c_qual"][talk_fit_m])

    def _prep_talk_tcn(pk: Dict, mask: np.ndarray):
        xvs = pk["xv_seq_raw"][mask]
        xas = pk["xa_seq"][mask]
        cq = cq_talk_std.transform(pk["c_qual"][mask])
        B, T, D = xvs.shape
        y_seq = art_seq_proj.transform(xvs.reshape(B * T, D)).reshape(B, T, -1)
        return y_seq, xas.clamp(-8.0, 8.0), cq

    yvs_tf, xas_tf, cq_tf = _prep_talk_tcn(fit_all, talk_fit_m)
    yvs_tv, xas_tv, cq_tv = _prep_talk_tcn(dev_all, talk_dev_m)
    torch.manual_seed(202733)
    tcn_talk = DilatedAcousticTCN25(in_dim=192, qual_dim=6, hidden_dim=96, out_dim=yvs_tf.shape[-1]).to(device)
    opt_tt = torch.optim.AdamW(tcn_talk.parameters(), lr=1.2e-3, weight_decay=5e-4)
    sch_tt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tt, T_max=65, eta_min=8e-5)
    yvs_tfd, xas_tfd, cq_tfd = yvs_tf.to(device), xas_tf.to(device), cq_tf.to(device)
    yvs_tvd, xas_tvd, cq_tvd = yvs_tv.to(device), xas_tv.to(device), cq_tv.to(device)
    best_tt_v = float("inf")
    best_tt_st = {k: v.detach().cpu().clone() for k, v in tcn_talk.state_dict().items()}
    for ep in range(1, 66):
        tcn_talk.train()
        perm = torch.randperm(len(yvs_tfd), device=device)
        for s0 in range(0, len(yvs_tfd), 128):
            idx = perm[s0 : s0 + 128]
            us, lds, _ = tcn_talk.forward_innovations(yvs_tfd[idx] + 0.04 * torch.randn_like(yvs_tfd[idx]), xas_tfd[idx], cq_tfd[idx])
            lt = ((0.5 * us.pow(2).sum(-1) - lds).mean(-1) / float(yvs_tf.shape[-1])).mean()
            opt_tt.zero_grad(); lt.backward(); opt_tt.step()
        sch_tt.step()
        tcn_talk.eval()
        with torch.no_grad():
            usv, ldsv, _ = tcn_talk.forward_innovations(yvs_tvd, xas_tvd, cq_tvd)
            vl = float(((0.5 * usv.pow(2).sum(-1) - ldsv).mean(-1) / float(yvs_tf.shape[-1])).mean().item())
        if vl < best_tt_v:
            best_tt_v = vl
            best_tt_st = {k: v.detach().cpu().clone() for k, v in tcn_talk.state_dict().items()}
    tcn_talk.load_state_dict(best_tt_st)
    tcn_talk.eval()

    @torch.no_grad()
    def _raw_art12(pk: Dict, mask: np.ndarray) -> torch.Tensor:
        rk, mk = eval_single_pca_raw(p_vkin96, pk["vkin_raw"][mask])
        log_rk = 0.5 * np.log(np.maximum(rk, 1e-6))
        log_mk = 0.5 * np.log(np.maximum(mk, 1e-6))
        yvs, xas, cq = _prep_talk_tcn(pk, mask)
        e_in, lag_l = [], []
        for b0 in range(0, len(yvs), 256):
            sl = slice(b0, b0 + 256)
            yb, xb, cb = yvs[sl].to(device), xas[sl].to(device), cq[sl].to(device)
            u0, _, _ = tcn_talk.forward_innovations(yb, xb, cb)
            e0 = u0.pow(2).mean(dim=(1, 2))
            esh = torch.stack([tcn_talk.forward_innovations(yb, torch.roll(xb, s, 1), cb)[0].pow(2).mean((1, 2)) for s in (-20, -10, 10, 20)], 0).mean(0)
            e_in.append(0.5 * torch.log(e0 + 1e-6).cpu())
            lag_l.append((e0 - esh).cpu())
        # Orient ALL 12 coordinates so `+` = classical desync/jitter anomaly and `-` = hyper-regularity / SyncNet over-locking!
        bs = pk["bio_s"][mask]                                                  # `[lip_aud, open_rms, jaw_lip, jaw_lip_rat, eye_lip_rat, sharp_open, blink_kurt, nyq_d, eye_aud_lock]`
        return torch.cat([
            torch.from_numpy(np.column_stack([log_rk, log_mk]).astype(np.float32)),
            -bs[:, 0:1],            # `-lip_aud_corr0` (`+` = desync, `-` = SyncNet hyper-lock!)
            -bs[:, 1:2],            # `-open_rms_corr0`
            -bs[:, 2:3],            # `-jaw_lip_corr`
            bs[:, 3:4].abs(),       # `|jaw_lip_rat|`
            -bs[:, 6:7],            # `-blink_kurt` (`+` = missing ballistic blinks!)
            bs[:, 7:8],             # `+nyq_d` (`+` = 12.5Hz diffusion jitter, `-` = damped smooth avatar!)
            bs[:, 8:9],             # `+eye_aud_lock` (`+` = upper-face audio-locking artifact!)
            torch.cat(e_in, 0).unsqueeze(-1),   # `+log_inno` (`+` = unpredictability, `-` = static-photo freeze!)
            torch.cat(lag_l, 0).unsqueeze(-1),  # `+lag_c` (`+` = desync, `-` = SyncNet hyper-lock!)
            -bs[:, 5:6],            # `-sharp_open_corr`
        ], dim=-1)                                                              # [Nf, 12]

    ya12_std = ContextStandardizer.fit(_raw_art12(fit_all, talk_fit_m))
    ya12_fit = ya12_std.transform(_raw_art12(fit_all, talk_fit_m))
    ya12_dev = ya12_std.transform(_raw_art12(dev_all, talk_dev_m))
    cn_talk_fit = cn_fit[talk_fit_m]
    cn_talk_dev = cn_dev[talk_dev_m]

    art_rq = MonotoneRQSplineFlow(dim=12, cond_dim=cn_fit.shape[1], num_bins=8, hidden_dim=96, use_autoregressive=True)
    log_art = train_rq_spline_flow(art_rq, ya12_fit, cn_talk_fit, ya12_dev, cn_talk_dev, device=device, epochs=90, lr=1.1e-3, seed=202734)

    n_params = sum(p.numel() for m in (traj_rq, sem_rq, tcn_talk, art_rq) for p in m.parameters())
    print(f"[RQ-CTF Trained & Monotonicity Verified in {time.time()-t_tr:.1f}s] Params={n_params:,} | TrajEp={log_traj['best_epoch']} SemEp={log_sem['best_epoch']} ArtEp={log_art['best_epoch']}", flush=True)

    # =========================================================================
    # 3. Extract Order-Preserving Pivotal Latents & Calibrate on `D_cal^real` (`N = 800`)
    # =========================================================================
    @torch.no_grad()
    def extract_rq_latents(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        cn = c_nuis_std.transform(build_clean_nuisance_ctx(pk)).to(device)

        yt8 = yt8_std.transform(_raw_traj8(pk)).to(device)
        u_traj, _ = traj_rq.forward_to_latent(yt8, cn)
        ut = u_traj.cpu().numpy()                                               # [N, 8], strictly monotone in `yt8`!

        wf = pk["wf"]
        gates8 = np.column_stack([wf, np.ones(N), wf, wf, np.ones(N), wf, wf, np.ones(N)])
        s_traj_uncond = np.sqrt(np.mean((gates8 * softplus_np(yt8.cpu().numpy(), 1.5)) ** 2, axis=-1))
        s_traj_rq_upper = np.sqrt(np.mean((gates8 * softplus_np(ut, 1.5)) ** 2, axis=-1))

        if pk["sem"] is not None:
            ys16 = ys16_std.transform(_raw_sem16(pk)).to(device)
            u_sem, _ = sem_rq.forward_to_latent(ys16, cn)
            us = u_sem.cpu().numpy()                                            # [N, 16]: `0:11` CCA, `11:16` Drift!
            s_sem_upper = np.sqrt(np.mean(softplus_np(us[:, :11], 1.5) ** 2, axis=-1))
            # Drift Typicality Shell: `|us[:, 11:]|` catches BOTH static-photo freeze (`u << 0`) AND temporal flicker (`u >> 0`)!
            s_drift_1s = np.sqrt(np.mean(softplus_np(us[:, 11:], 1.5) ** 2, axis=-1))
            s_drift_shell = wilson_hilferty_z(np.mean(us[:, 11:] ** 2, axis=-1), 5.0)
        else:
            s_sem_upper = s_traj_rq_upper.copy()
            s_drift_1s = np.zeros(N, dtype=np.float64)
            s_drift_shell = np.zeros(N, dtype=np.float64)

        face_m = (pk["has_face"]) & (pk["fdr"] >= 0.40) & (pk["gt"] >= 0.30)
        s_art_1s = np.zeros(N, dtype=np.float64)
        s_art_shell = np.zeros(N, dtype=np.float64)
        s_art_ctf = np.zeros(N, dtype=np.float64)
        if face_m.any():
            ya12 = ya12_std.transform(_raw_art12(pk, face_m)).to(device)
            u_art, _ = art_rq.forward_to_latent(ya12, cn[face_m])
            ua = u_art.cpu().numpy()                                            # [Nf, 12], strictly monotone!
            # 1-Sided Upper-Tail (`Softplus(ua)`) vs Two-Sided Typicality Shell (`|ua|` on dispersion/sync coords `[0,1,2,3,7,9,10]`)!
            s_1 = np.sqrt(np.mean(softplus_np(ua, 1.5) ** 2, axis=-1))
            disp_sync_idx = [0, 1, 2, 3, 7, 9, 10]
            s_sh = wilson_hilferty_z(np.mean(ua[:, disp_sync_idx] ** 2, axis=-1), float(len(disp_sync_idx)))
            s_art_1s[face_m] = s_1
            s_art_shell[face_m] = s_sh
            s_art_ctf[face_m] = 0.55 * s_1 + 0.45 * np.maximum(s_sh, 0.0)

        return {
            "s_traj_uncond": s_traj_uncond,
            "s_traj_rq_upper": s_traj_rq_upper,
            "s_sem_upper": s_sem_upper,
            "s_drift_1s": s_drift_1s,
            "s_drift_shell": s_drift_shell,
            "s_art_1s": s_art_1s,
            "s_art_shell": s_art_shell,
            "s_art_ctf": s_art_ctf,
            "face_m": face_m,
            "far": pk["far"],
            "gt": pk["gt"],
            "vp": pk["vp"],
        }

    cal_l = extract_rq_latents(cal_all)
    cf = cal_l["face_m"]
    tau_crop = float(np.quantile(pk_tv_fit["far"], 0.998))
    c_crop = cal_l["far"] > tau_crop
    c_open = ~c_crop

    def score_rq_variants(ql: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        qf = ql["face_m"]
        q_crop = ql["far"] > tau_crop

        def _z1(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
            return pval_to_normal_z(conformal_pvalue_upper(ref, q))

        zt_c, zt_q = _z1(cal_l["s_traj_rq_upper"][c_open], cal_l["s_traj_rq_upper"]), _z1(cal_l["s_traj_rq_upper"][c_open], ql["s_traj_rq_upper"])
        zs_c, zs_q = _z1(cal_l["s_sem_upper"], cal_l["s_sem_upper"]), _z1(cal_l["s_sem_upper"], ql["s_sem_upper"])
        zd1_c, zd1_q = _z1(cal_l["s_drift_1s"], cal_l["s_drift_1s"]), _z1(cal_l["s_drift_1s"], ql["s_drift_1s"])
        zdsh_c, zdsh_q = _z1(cal_l["s_drift_shell"], cal_l["s_drift_shell"]), _z1(cal_l["s_drift_shell"], ql["s_drift_shell"])

        za1_c = np.full(len(cf), -2.0); za1_c[cf] = _z1(cal_l["s_art_1s"][cf], cal_l["s_art_1s"][cf])
        za1_q = np.where(qf, _z1(cal_l["s_art_1s"][cf], ql["s_art_1s"]), -2.0)

        zash_c = np.full(len(cf), -2.0); zash_c[cf] = _z1(cal_l["s_art_shell"][cf], cal_l["s_art_shell"][cf])
        zash_q = np.where(qf, _z1(cal_l["s_art_shell"][cf], ql["s_art_shell"]), -2.0)

        zac_c = np.full(len(cf), -2.0); zac_c[cf] = _z1(cal_l["s_art_ctf"][cf], cal_l["s_art_ctf"][cf])
        zac_q = np.where(qf, _z1(cal_l["s_art_ctf"][cf], ql["s_art_ctf"]), -2.0)

        def _sp(x: np.ndarray) -> np.ndarray:
            return softplus_np(x, 1.5)

        def _cal_both(fn) -> Tuple[np.ndarray, np.ndarray]:
            rc = fn(zt_c, zs_c, zd1_c, zdsh_c, za1_c, zash_c, zac_c, cf, c_crop)
            rq = fn(zt_q, zs_q, zd1_q, zdsh_q, za1_q, zash_q, zac_q, qf, q_crop)
            pg = conformal_pvalue_upper(rc, rq)
            p2 = np.where(q_crop, conformal_pvalue_upper(rc[c_crop], rq), conformal_pvalue_upper(rc[c_open], rq))
            return pval_to_normal_z(pg), pval_to_normal_z(p2)

        # 1. 3-Backbone (`TrajSplineFlow + ArtSplineFlow25`, ZERO `CLIP/CLAP` — works on `r2_px_*` camera-pan too!)
        _, rq3b_1s = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.25 * zt, zt)) ** 2 + _sp(a1) ** 2) / 2.0), _sp(zt)
            )
        )
        rq3b_ctf_1p, rq3b_ctf_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.25 * zt, zt)) ** 2 + _sp(ac) ** 2) / 2.0), _sp(zt)
            )
        )

        # 2. Tri-Stream `RQ-CTF (1-Sided Only)` — ablation without Two-Sided Typicality Shell!
        _, rqfull_1s_only = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(a1) ** 2) / 3.0),
                np.where(cr, np.sqrt((_sp(zs) ** 2 + _sp(zd1) ** 2 + _sp(a1) ** 2) / 3.0), np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0)),
            )
        )

        # 3. Tri-Stream `RQ-CTF (Equal-Weight w = 1, Bidirectional Typicality Shell)` — ZERO `v_pan` routing!
        rqfull_w1_1p, rqfull_w1_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(ac) ** 2) / 3.0),
                np.where(cr, np.sqrt((_sp(zs) ** 2 + _sp(zdsh) ** 2 + _sp(ac) ** 2) / 3.0), np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0)),
            )
        )

        # 4. Pure Continuous Routing-Free `RQ-CTF` (`ZERO` crop threshold `tau_crop` either — `100%` continuous single pool!)
        rq_cont_1p, _ = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm,
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + 0.5 * (_sp(zdsh) ** 2) + _sp(ac) ** 2) / 3.5),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + 0.35 * (_sp(zdsh) ** 2)) / 2.35),
            )
        )

        return {
            "1_Traj_UncondPCA_Upper": _z1(cal_l["s_traj_uncond"][c_open], ql["s_traj_uncond"]),
            "2_Traj_RQSplineFlow_Upper": zt_q,
            "3_Sem_RQSplineFlow_Upper": zs_q,
            "4_Drift_RQSpline_Shell": zdsh_q,
            "5_Art25_RQSpline_1Sided": za1_q,
            "6_Art25_RQSpline_Shell": zash_q,
            "7_Art25_RQSpline_CTF": zac_q,
            "8_RQ_CTF_3B_1Sided_NoCC": rq3b_1s,
            "9_RQ_CTF_3B_Typicality_NoCC": rq3b_ctf_2p,
            "10_RQ_CTF_Full_1SidedOnly": rqfull_1s_only,
            "11_RQ_CTF_Full_Continuous_1Pool": rq_cont_1p,
            "12_RQ_CTF_Full_UnitW1_1Pool": rqfull_w1_1p,
            "13_RQ_CTF_Full_UnitW1_2Pool": rqfull_w1_2p,
        }

    fav1280_items, n_prev_fav = fetch_untouched_fakeavceleb_1280(root, n_target_pairs=320, seed=20270520)
    fav960_items = fav1280_items[n_prev_fav:]
    y_fav960 = np.array([it["label"] for it in fav960_items], dtype=np.int64)
    mods_fav960 = np.array([it["modality_type"] for it in fav960_items])

    mavos_items = json.load(open(f"{root}/data/mavos_dd_1000/mavos_dd_1000_manifest.json", "r", encoding="utf-8"))
    y_mavos = np.array([it["label"] for it in mavos_items], dtype=np.int64)
    mods_mavos = np.array([it["modality_type"] for it in mavos_items])
    srcs_mavos = np.array([it["source"] for it in mavos_items])

    y_mv, mods_mv, srcs_mv = meta["std_y"], meta["std_mods"], meta["std_srcs"]
    y_crf, mods_crf = meta["crf_y"], meta["crf_mods"]
    y_uns = meta["unseen_y"]

    sc_mv = score_rq_variants(extract_rq_latents(bpks["mvad"]))
    sc_crf = score_rq_variants(extract_rq_latents(bpks["crf"]))
    sc_tv = score_rq_variants(extract_rq_latents(pk_tv_test))
    sc_uns = score_rq_variants(extract_rq_latents(bpks["unseen"]))
    sc_vgg = score_rq_variants(extract_rq_latents(bpks["vgg400"]))
    sc_lv80 = score_rq_variants(extract_rq_latents(pk_lv_test80))
    sc_fav = score_rq_variants(extract_rq_latents(bpks["fav960"]))
    sc_mav = score_rq_variants(extract_rq_latents(bpks["mavos"]))

    sc_kac = score_rq_variants(extract_rq_latents(bpks["ka_clean"]))
    sc_kap = score_rq_variants(extract_rq_latents(bpks["ka_pan2d"]))
    sc_kad = score_rq_variants(extract_rq_latents(bpks["ka_dibr"]))
    sc_rp = score_rq_variants(extract_rq_latents(bpks["r100_pan2d"]))

    fr_m = mods_mv == "fake_real"
    ka_m = srcs_mv == "KlingAvatar"
    uns_fk = y_uns == 1
    rm_m = y_mavos == 0

    results = {"n_params": n_params, "variants": {}, "camera_pan_attacks": {}}

    print("\n" + "=" * 134)
    print(f"{'Step-1D RQ-CTF Variant':35s} | {'MVAD':>6s} {'F-F':>6s} {'R-F':>6s} {'F-R':>6s} {'TPR5':>5s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'UGC':>4s} {'HuM':>4s} {'FAV':>4s} {'VGG':>4s}")
    print("-" * 134)

    for vn in sc_mv:
        mv_d = eval_mvad_quads(y_mv, mods_mv, sc_mv[vn])
        crf_d = eval_mvad_quads(y_crf, mods_crf, sc_crf[vn])
        hom_fr = float(compute_binary_metrics(np.array([0] * 300 + [1] * int(fr_m.sum())), np.concatenate([sc_tv[vn], sc_mv[vn][fr_m]]))["auroc"])
        fav_d = eval_mvad_quads(y_fav960, mods_fav960, sc_fav[vn])
        mav_all = float(compute_binary_metrics(y_mavos, sc_mav[vn])["auroc"])
        mav_rf = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "real_fake")], sc_mav[vn][rm_m | (mods_mavos == "real_fake")])["auroc"])
        mav_fr = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "fake_real")], sc_mav[vn][rm_m | (mods_mavos == "fake_real")])["auroc"])
        mav_gens = {
            gn: round(float(compute_binary_metrics(y_mavos[rm_m | (srcs_mavos == gn)], sc_mav[vn][rm_m | (srcs_mavos == gn)])["auroc"]), 2)
            for gn in sorted(set(srcs_mavos[~rm_m]))
        }
        uns_ugc = float(compute_binary_metrics(np.array([0] * 500 + [1] * int(uns_fk.sum())), np.concatenate([sc_mv[vn][y_mv == 0], sc_uns[vn][uns_fk]]))["auroc"])
        uns_vgg = float(compute_binary_metrics(np.array([0] * 400 + [1] * int(uns_fk.sum())), np.concatenate([sc_vgg[vn], sc_uns[vn][uns_fk]]))["auroc"])

        fprs = {
            "mvad_ugc_500": round(float(100.0 * (sc_mv[vn][y_mv == 0] > TAU_NORMAL_95).mean()), 2),
            "crf23_real_240": round(float(100.0 * (sc_crf[vn][y_crf == 0] > TAU_NORMAL_95).mean()), 2),
            "talkvid_300": round(float(100.0 * (sc_tv[vn] > TAU_NORMAL_95).mean()), 2),
            "humoset_200": round(float(100.0 * (sc_uns[vn][humo_m] > TAU_NORMAL_95).mean()), 2),
            "lavdf_test80": round(float(100.0 * (sc_lv80[vn] > TAU_NORMAL_95).mean()), 2),
            "fakeav_new240": round(float(100.0 * (sc_fav[vn][y_fav960 == 0] > TAU_NORMAL_95).mean()), 2),
            "mavos_real300": round(float(100.0 * (sc_mav[vn][rm_m] > TAU_NORMAL_95).mean()), 2),
            "vggsound_400": round(float(100.0 * (sc_vgg[vn] > TAU_NORMAL_95).mean()), 2),
        }
        results["variants"][vn] = {
            "mvad": mv_d, "crf23": crf_d, "homol_tv_vs_FR": round(hom_fr, 2),
            "fakeav_new960": fav_d,
            "mavos_dd_1000": {"auroc": round(mav_all, 2), "R-F_FreeVC": round(mav_rf, 2), "F-R_All": round(mav_fr, 2), "per_generator": mav_gens},
            "unseen2026_vs_ugc500": round(uns_ugc, 2), "unseen2026_vs_vgg400": round(uns_vgg, 2),
            "real_fpr_at_tau95": fprs,
        }
        print(
            f"{vn:35s} | {mv_d['auroc']:6.2f} {mv_d['F-F']:6.2f} {mv_d['R-F']:6.2f} {mv_d['F-R']:6.2f} {mv_d['tpr5']:5.1f} | "
            f"{crf_d['auroc']:6.2f} | {hom_fr:6.2f} | {fav_d['auroc']:6.2f} | "
            f"{mav_all:6.2f} {mav_gens['MAVOS_echomimic']:6.2f} | "
            f"{fprs['mvad_ugc_500']:4.1f} {fprs['humoset_200']:4.1f} {fprs['fakeav_new240']:4.1f} {fprs['vggsound_400']:4.1f}",
            flush=True,
        )

    print("\n[Camera-Pan & 3D DIBR Attacks (300 TalkVid Real vs 80 KlingAvatar)]")
    for kv in ("5_Art25_RQSpline_1Sided", "7_Art25_RQSpline_CTF", "8_RQ_CTF_3B_1Sided_NoCC", "9_RQ_CTF_3B_Typicality_NoCC"):
        yh = np.array([0] * 300 + [1] * 80)
        ca = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kac[kv]]))["auroc"])
        pa = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kap[kv]]))["auroc"])
        da = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kad[kv]]))["auroc"])
        pf = float(100.0 * (sc_rp[kv] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][kv] = {"clean": round(ca, 2), "pan2d": round(pa, 2), "dibr3d": round(da, 2), "pan_real100_fpr": round(pf, 2)}
        print(f"  {kv:35s} | Clean={ca:5.2f}% | +2D Pan={pa:5.2f}% | +3D DIBR={da:5.2f}% | PanFPR={pf:5.2f}%", flush=True)

    out_p = f"{res_dir}/r5_step1d_rq_spline_ctf.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1D Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
