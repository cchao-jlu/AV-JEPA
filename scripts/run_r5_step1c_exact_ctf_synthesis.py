# -*- coding: utf-8 -*-
"""Round-5 Step-1C Fast Cached Verification (~35s): Exact Tri-Stream Conditional Typicality Flows (`CTF`).

Resolves the exact geometric distinction discovered in Step 1A/1B:
  1. Off-Manifold Cross-Modal Residual Flow (`TrajFlow`, `V-JEPA 2 <-> AST` including Joint `js` & `jd`):
     Models the log-residual vector `y_res = log ||P_perp(x - mu)||` across static, multi-horizon dynamic,
     and JOINT cross-modal subspaces via a Conditional Coupling Flow `u_traj = f_theta(y_res | c_ctx)`.
     Scored in the UPPER tail `Softplus(u_traj)` because authentic videos bound off-manifold leakage from above
     (whereas prototypical T2AV scenes have smaller in-subspace norm than wild UGC!).
  2. Cross-Modal Semantic Conditional Flow (`SemFlow-CCA`, `(CLIP, DINOv2, V-JEPA 2) -> (CLAP, AST)`):
     Heteroscedastic conditional flow over cross-modal canonical projections & conditional acoustic density,
     catching voice-face/scene-audio mismatches (`FakeAVCeleb`, `FreeVC`, `MVAD F-F/R-F`) with source-invariant FPR.
  3. Bidirectional Articulatory & Drift Typicality Shell (`ArtFlow-25Hz`, `|u_art|`):
     Trained strictly on talking faces (`g_talk >= 0.35`), conditioned on capture quality `c_qual` (`v_pan`,
     `face_area`, `face_score`), and scored via the TWO-SIDED Typicality Shell `|u|` (Theorem 3.1), simultaneously
     catching over-jittered diffusion avatars (`Wan2.1`, `KlingAvatar`, pan-invariant!) AND guidance-contracted
     static-photo avatars (`EchoMimic`, `MEMO`!).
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
    ConditionalCouplingFlow,
    ContextStandardizer,
    CylindricalSubspaceMap,
    DilatedAcousticTCN25,
    conformal_pvalue_folded,
    conformal_pvalue_upper,
    pval_to_normal_z,
    train_conditional_flow,
    wilson_hilferty_z,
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
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def fit_cca_ridge(X: torch.Tensor, Y: torch.Tensor, k_proj: int = 96, reg: float = 5e-2, device: torch.device = torch.device("cpu")) -> Dict[str, torch.Tensor]:
    """Fit regularized bidirectional cross-modal canonical ridge projections strictly on `D_fit^real`."""
    Xd = F.normalize(X.to(device=device, dtype=torch.float32), dim=-1)
    Yd = F.normalize(Y.to(device=device, dtype=torch.float32), dim=-1)
    mx, my = Xd.mean(dim=0, keepdim=True), Yd.mean(dim=0, keepdim=True)
    Xc = F.normalize(Xd - mx, dim=-1)
    Yc = F.normalize(Yd - my, dim=-1)
    N = float(Xc.shape[0])
    Cxx = (Xc.T @ Xc) / N + reg * torch.eye(Xc.shape[1], device=device)
    Cyy = (Yc.T @ Yc) / N + reg * torch.eye(Yc.shape[1], device=device)
    Cxy = (Xc.T @ Yc) / N

    ix = torch.linalg.inv(torch.linalg.cholesky(Cxx))
    iy = torch.linalg.inv(torch.linalg.cholesky(Cyy))
    M = ix.T @ Cxy @ iy
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    k = min(k_proj, U.shape[1], Vh.shape[0])
    Wx = (ix @ U[:, :k]).cpu()
    Wy = (iy @ Vh[:k, :].T).cpu()
    # Also fit direct ridge `X -> Y` and `Y -> X`
    B_x2y = torch.linalg.solve(Cxx, Cxy).cpu()
    B_y2x = torch.linalg.solve(Cyy, Cxy.T).cpu()
    return {"mx": mx.cpu(), "my": my.cpu(), "Wx": Wx, "Wy": Wy, "s_val": S[:k].cpu(), "B_x2y": B_x2y, "B_y2x": B_y2x}


@torch.no_grad()
def eval_cca_residuals(cca: Dict[str, torch.Tensor], X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Compute multi-band canonical cosine mismatch + bidirectional ridge residuals `[N, 6]`."""
    Xf = F.normalize(X.float(), dim=-1)
    Yf = F.normalize(Y.float(), dim=-1)
    Xc = F.normalize(Xf - cca["mx"], dim=-1)
    Yc = F.normalize(Yf - cca["my"], dim=-1)
    Zx = F.normalize(Xc @ cca["Wx"], dim=-1)
    Zy = F.normalize(Yc @ cca["Wy"], dim=-1)
    Zx32 = F.normalize((Xc @ cca["Wx"])[:, :32], dim=-1)
    Zy32 = F.normalize((Yc @ cca["Wy"])[:, :32], dim=-1)
    Zx16 = F.normalize((Xc @ cca["Wx"])[:, :16], dim=-1)
    Zy16 = F.normalize((Yc @ cca["Wy"])[:, :16], dim=-1)

    d_full = 1.0 - (Zx * Zy).sum(dim=-1)
    d_32 = 1.0 - (Zx32 * Zy32).sum(dim=-1)
    d_16 = 1.0 - (Zx16 * Zy16).sum(dim=-1)
    r_x2y = 0.5 * torch.log((Yc - Xc @ cca["B_x2y"]).pow(2).mean(dim=-1) + 1e-6)
    r_y2x = 0.5 * torch.log((Xc - Yc @ cca["B_y2x"]).pow(2).mean(dim=-1) + 1e-6)
    raw_cos = 1.0 - (Xf[:, :min(Xf.shape[1], Yf.shape[1])] * Yf[:, :min(Xf.shape[1], Yf.shape[1])]).sum(dim=-1)
    return torch.stack([d_16, d_32, d_full, r_x2y, r_y2x, raw_cos], dim=-1)


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")

    print("[R5-Step1C] 1/4 Loading cached splits & `/tmp/r5_kl_bench_packs_v1.pt`...", flush=True)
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
    cal_p2 = _concat_kl_packs([pk_hm_cal, pk_tv_cal, pk_lv_cal50])

    bpks = torch.load("/tmp/r5_kl_bench_packs_v1.pt", map_location="cpu", weights_only=False)
    print(f"[Loaded in {time.time()-t0:.1f}s] fit_all={len(fit_all['far'])}, dev_all={len(dev_all['far'])}, cal_all={len(cal_all['far'])}", flush=True)

    # =========================================================================
    # 2. Stream 1: Exact 8-Coordinate Cross-Modal Subspace Residual Vector + Conditional Flow!
    # =========================================================================
    t_tr = time.time()
    # Fit decoupled static subspaces on `fit_all` (studio + open + YouTube -> zero backdrop/source shortcut!)
    # and dynamic subspaces on BOTH `pk_hm_fit` (high-SNR UGC dynamics) and `fit_open` (`VG_fit + HM_fit`)!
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

    ctx_vm16 = CylindricalSubspaceMap.fit(fit_all["vm"], d_active=15, shrinkage=3e-2, device=device)
    ctx_am16 = CylindricalSubspaceMap.fit(fit_all["am"], d_active=15, shrinkage=3e-2, device=device)

    @torch.no_grad()
    def _extract_traj_res8(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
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
        log_r8 = torch.from_numpy(np.column_stack([0.5 * np.log(np.maximum(r, 1e-6)) for r in raws]).astype(np.float32))
        meta_c = torch.from_numpy(np.column_stack([
            pk["far"], np.log(pk["far"] + 1e-3), pk["gt"], pk["vp"], pk["wf"]
        ]).astype(np.float32))
        c_ctx = torch.cat([ctx_vm16.transform(pk["vm"]), ctx_am16.transform(pk["am"]), meta_c], dim=-1)
        return log_r8, c_ctx

    yr8_fit_raw, ct8_fit_raw = _extract_traj_res8(fit_all)
    yr8_dev_raw, ct8_dev_raw = _extract_traj_res8(dev_all)
    yr8_std = ContextStandardizer.fit(yr8_fit_raw)
    ct8_std = ContextStandardizer.fit(ct8_fit_raw)
    yr8_fit, ct8_fit = yr8_std.transform(yr8_fit_raw), ct8_std.transform(ct8_fit_raw)
    yr8_dev, ct8_dev = yr8_std.transform(yr8_dev_raw), ct8_std.transform(ct8_dev_raw)

    # Note: Base diagonal location-scale flow + gentle coupling (`lr=8e-4, wd=1e-3, hidden=96`) prevents 1-epoch overfit on 8D!
    traj_flow = ConditionalCouplingFlow(dim=8, cond_dim=ct8_fit.shape[1], num_layers=3, hidden_dim=96, scale_bound_coupling=0.45, seed=202721)
    log_traj = train_conditional_flow(traj_flow, yr8_fit, ct8_fit, yr8_dev, ct8_dev, device=device, epochs=90, lr=7e-4, weight_decay=1e-3, jitter_std=0.06, seed=202721)

    # =========================================================================
    # 3. Stream 2: Cross-Modal Semantic-Acoustic CCA + Conditional Flow (`SemFlow-CCA`)!
    # =========================================================================
    # Fit regularized multi-view CCA between Visual `(CLIP, DINOv2, V-JEPA 2)` and Audio `(CLAP, AST)` on `fit_all`!
    def _vis_aud_sem(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ae, ce, de, drv = pk["sem"]
        xv = torch.cat([ce, 0.5 * de, 0.5 * F.normalize(pk["vm"], dim=-1)], dim=-1)
        ya = torch.cat([ae, 0.6 * F.normalize(pk["am"], dim=-1)], dim=-1)
        return xv, ya, drv

    xv_sf, ya_sf, drv_sf = _vis_aud_sem(fit_all)
    xv_sv, ya_sv, drv_sv = _vis_aud_sem(dev_all)
    cca_full = fit_cca_ridge(xv_sf, ya_sf, k_proj=96, reg=6e-2, device=device)
    cca_cc_only = fit_cca_ridge(fit_all["sem"][1], fit_all["sem"][0], k_proj=64, reg=6e-2, device=device)

    def _extract_sem_vec16(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        xv, ya, drv = _vis_aud_sem(pk)
        r_full6 = eval_cca_residuals(cca_full, xv, ya)
        r_cc6 = eval_cca_residuals(cca_cc_only, pk["sem"][1], pk["sem"][0])
        # `6 + 6 + 4 = 16D` semantic mismatch + visual temporal drift vector!
        y16 = torch.cat([r_full6, r_cc6[:, :5], drv], dim=-1)
        meta_c = torch.from_numpy(np.column_stack([pk["far"], np.log(pk["far"] + 1e-3), pk["gt"], pk["vp"]]).astype(np.float32))
        c_sem = torch.cat([ctx_vm16.transform(pk["vm"]), ctx_am16.transform(pk["am"]), meta_c], dim=-1)
        return y16, c_sem

    ys16_fit_raw, cs16_fit_raw = _extract_sem_vec16(fit_all)
    ys16_dev_raw, cs16_dev_raw = _extract_sem_vec16(dev_all)
    ys16_std = ContextStandardizer.fit(ys16_fit_raw)
    cs16_std = ContextStandardizer.fit(cs16_fit_raw)
    ys16_fit, cs16_fit = ys16_std.transform(ys16_fit_raw), cs16_std.transform(cs16_fit_raw)
    ys16_dev, cs16_dev = ys16_std.transform(ys16_dev_raw), cs16_std.transform(cs16_dev_raw)

    sem_cca_flow = ConditionalCouplingFlow(dim=ys16_fit.shape[1], cond_dim=cs16_fit.shape[1], num_layers=3, hidden_dim=96, scale_bound_coupling=0.45, seed=202722)
    log_sem = train_conditional_flow(sem_cca_flow, ys16_fit, cs16_fit, ys16_dev, cs16_dev, device=device, epochs=90, lr=7e-4, weight_decay=1e-3, jitter_std=0.06, seed=202722)

    # =========================================================================
    # 4. Stream 3: `ArtFlow-25Hz` Fit Strictly on REAL TALKING FACES (`g_talk >= 0.35`, NOT silent background faces!)
    # =========================================================================
    talk_fit_m = (fit_all["has_face"]) & (fit_all["gt"] >= 0.35)
    talk_dev_m = (dev_all["has_face"]) & (dev_all["gt"] >= 0.35)
    print(f"  [Talking-Face Split] talk_fit={int(talk_fit_m.sum())}, talk_dev={int(talk_dev_m.sum())}", flush=True)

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
    torch.manual_seed(202723)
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
    def _extract_art12(pk: Dict, mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        rk, mk = eval_single_pca_raw(p_vkin96, pk["vkin_raw"][mask])
        log_rk = 0.5 * np.log(np.maximum(rk, 1e-6))
        log_mk = 0.5 * np.log(np.maximum(mk, 1e-6))
        yvs, xas, cq = _prep_talk_tcn(pk, mask)
        e_in, lag_l, hp_l = [], [], []
        for b0 in range(0, len(yvs), 256):
            sl = slice(b0, b0 + 256)
            yb, xb, cb = yvs[sl].to(device), xas[sl].to(device), cq[sl].to(device)
            u0, _, hp = tcn_talk.forward_innovations(yb, xb, cb)
            e0 = u0.pow(2).mean(dim=(1, 2))
            esh = torch.stack([tcn_talk.forward_innovations(yb, torch.roll(xb, s, 1), cb)[0].pow(2).mean((1, 2)) for s in (-20, -10, 10, 20)], 0).mean(0)
            e_in.append(0.5 * torch.log(e0 + 1e-6).cpu())
            lag_l.append((e0 - esh).cpu())
            hp_l.append(hp[:, :32].cpu())
        # `2 + 8 + 2 = 12D` compact, zero-redundancy articulatory-phonetic vector!
        y12 = torch.cat([
            torch.from_numpy(np.column_stack([log_rk, log_mk]).astype(np.float32)),
            pk["bio_s"][mask][:, :8].float(),
            torch.cat(e_in, 0).unsqueeze(-1),
            torch.cat(lag_l, 0).unsqueeze(-1),
        ], dim=-1)
        c_a = torch.cat([torch.cat(hp_l, 0), cq], dim=-1)
        return y12, c_a

    ya12_fit_raw, ca12_fit_raw = _extract_art12(fit_all, talk_fit_m)
    ya12_dev_raw, ca12_dev_raw = _extract_art12(dev_all, talk_dev_m)
    ya12_std = ContextStandardizer.fit(ya12_fit_raw)
    ca12_std = ContextStandardizer.fit(ca12_fit_raw)
    ya12_fit, ca12_fit = ya12_std.transform(ya12_fit_raw), ca12_std.transform(ca12_fit_raw)
    ya12_dev, ca12_dev = ya12_std.transform(ya12_dev_raw), ca12_std.transform(ca12_dev_raw)

    art12_flow = ConditionalCouplingFlow(dim=12, cond_dim=ca12_fit.shape[1], num_layers=3, hidden_dim=96, scale_bound_coupling=0.45, seed=202724)
    log_art12 = train_conditional_flow(art12_flow, ya12_fit, ca12_fit, ya12_dev, ca12_dev, device=device, epochs=90, lr=7e-4, weight_decay=1e-3, jitter_std=0.06, seed=202724)

    n_params = sum(p.numel() for m in (traj_flow, sem_cca_flow, tcn_talk, art12_flow) for p in m.parameters())
    print(f"[Step-1C Flows Trained in {time.time()-t_tr:.1f}s] Params={n_params:,} | TrajEp={log_traj['best_epoch']} SemEp={log_sem['best_epoch']} ArtEp={log_art12['best_epoch']}", flush=True)

    # =========================================================================
    # 5. Extract Exact Signed & Shell Coordinates Across Calibration & Benchmarks!
    # =========================================================================
    @torch.no_grad()
    def extract_step1c_coords(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        yr8_r, ct8_r = _extract_traj_res8(pk)
        yr8 = yr8_std.transform(yr8_r).to(device)
        ct8 = ct8_std.transform(ct8_r).to(device)
        u_traj, _ = traj_flow.forward_to_latent(yr8, ct8)
        u_traj_np = u_traj.cpu().numpy()                                # [N, 8]

        # Notice the CRUCIAL geometric test:
        # - `traj_upper`: Softplus(u_traj) RMS -> tests UPPER-tail off-manifold residual leakage (`u_j > 0`)!
        # - `traj_2sided`: ||u_traj||^2 -> tests two-sided norm (which gets diluted when T2AV has `u_j < 0`!)
        wf = pk["wf"][:, None]
        gates8 = np.column_stack([pk["wf"], np.ones(N), pk["wf"], pk["wf"], np.ones(N), pk["wf"], pk["wf"], np.ones(N)])
        traj_raw_uncond = np.sqrt(np.mean((gates8 * softplus_np(yr8.cpu().numpy(), 1.5)) ** 2, axis=-1))
        traj_flow_upper = np.sqrt(np.mean((gates8 * softplus_np(u_traj_np, 1.5)) ** 2, axis=-1))
        traj_flow_2sided = wilson_hilferty_z(np.mean(u_traj_np ** 2, axis=-1), 8.0)

        if pk["sem"] is not None:
            ys16_r, cs16_r = _extract_sem_vec16(pk)
            ys16 = ys16_std.transform(ys16_r).to(device)
            cs16 = cs16_std.transform(cs16_r).to(device)
            u_sem, _ = sem_cca_flow.forward_to_latent(ys16, cs16)
            u_sem_np = u_sem.cpu().numpy()                              # [N, 16]: `0:11` = CCA mismatch (upper-tail!), `11:16` = visual drift (two-sided shell!)
            sem_cca_upper = np.sqrt(np.mean(softplus_np(u_sem_np[:, :11], 1.5) ** 2, axis=-1))
            sem_drift_shell = wilson_hilferty_z(np.mean(u_sem_np[:, 11:] ** 2, axis=-1), 5.0)
            sem_raw_cca = ys16_r[:, :6].mean(dim=-1).numpy()
        else:
            sem_cca_upper = traj_flow_upper.copy()
            sem_drift_shell = np.zeros(N, dtype=np.float64)
            sem_raw_cca = np.zeros(N, dtype=np.float64)

        face_m = (pk["has_face"]) & (pk["fdr"] >= 0.40) & (pk["gt"] >= 0.30)
        art_1sided = np.zeros(N, dtype=np.float64)
        art_shell = np.zeros(N, dtype=np.float64)
        if face_m.any():
            ya12_r, ca12_r = _extract_art12(pk, face_m)
            ya12 = ya12_std.transform(ya12_r).to(device)
            ca12 = ca12_std.transform(ca12_r).to(device)
            u_art, _ = art12_flow.forward_to_latent(ya12, ca12)
            ua = u_art.cpu().numpy()                                    # [Nf, 12]
            # Compare 1-Sided Upper-Tail (`Softplus(ua)`) vs Two-Sided Typicality Shell (`||ua||^2` / `|Z_WH|`)!
            # Note: In `ya12`, `0,1,10` are log-residuals (high = jitter, low = hyper-regular), `2,3,4` are correlations (low = desync, high = SyncNet lock)!
            signs_1s = np.array([1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
            art_1sided[face_m] = np.sqrt(np.mean(softplus_np(ua * signs_1s, 1.5) ** 2, axis=-1))
            art_shell[face_m] = wilson_hilferty_z(np.mean(ua ** 2, axis=-1), 12.0)

        return {
            "traj_raw_uncond": traj_raw_uncond,
            "traj_flow_2sided": traj_flow_2sided,
            "traj_flow_upper": traj_flow_upper,
            "sem_raw_cca": sem_raw_cca,
            "sem_cca_upper": sem_cca_upper,
            "sem_drift_shell": sem_drift_shell,
            "art_1sided": art_1sided,
            "art_shell": art_shell,
            "face_m": face_m,
            "has_sem": pk["sem"] is not None,
            "far": pk["far"],
            "gt": pk["gt"],
            "vp": pk["vp"],
        }

    cal_c = extract_step1c_coords(cal_all)
    cf = cal_c["face_m"]
    tau_crop = float(np.quantile(pk_tv_fit["far"], 0.998))
    tau_area = float(np.quantile(pk_tv_fit["far"], 0.15))
    c_crop = cal_c["far"] > tau_crop
    c_open = ~c_crop

    def score_all(qc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        qf = qc["face_m"]
        q_crop = qc["far"] > tau_crop

        def _z1(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
            return pval_to_normal_z(conformal_pvalue_upper(ref, q))

        zt_unc_q = _z1(cal_c["traj_raw_uncond"][c_open], qc["traj_raw_uncond"])
        zt_2s_q = _z1(cal_c["traj_flow_2sided"][c_open], qc["traj_flow_2sided"])
        zt_up_c = _z1(cal_c["traj_flow_upper"][c_open], cal_c["traj_flow_upper"])
        zt_up_q = _z1(cal_c["traj_flow_upper"][c_open], qc["traj_flow_upper"])

        zs_up_c = _z1(cal_c["sem_cca_upper"], cal_c["sem_cca_upper"])
        zs_up_q = _z1(cal_c["sem_cca_upper"], qc["sem_cca_upper"])
        zd_sh_c = _z1(cal_c["sem_drift_shell"], cal_c["sem_drift_shell"])
        zd_sh_q = _z1(cal_c["sem_drift_shell"], qc["sem_drift_shell"])

        za_1s_c = np.full(len(cf), -2.0); za_1s_c[cf] = _z1(cal_c["art_1sided"][cf], cal_c["art_1sided"][cf])
        za_1s_q = np.where(qf, _z1(cal_c["art_1sided"][cf], qc["art_1sided"]), -2.0)

        za_sh_c = np.full(len(cf), -2.0); za_sh_c[cf] = _z1(cal_c["art_shell"][cf], cal_c["art_shell"][cf])
        za_sh_q = np.where(qf, _z1(cal_c["art_shell"][cf], qc["art_shell"]), -2.0)

        # Hybrid Asymmetric-Shell Articulatory Score: max(1-sided biomechanical violation, two-sided typicality shell)!
        za_hyb_raw_c = np.maximum(za_1s_c, za_sh_c)
        za_hyb_raw_q = np.maximum(za_1s_q, za_sh_q)
        za_hyb_c = np.full(len(cf), -2.0); za_hyb_c[cf] = _z1(za_hyb_raw_c[cf], za_hyb_raw_c[cf])
        za_hyb_q = np.where(qf, _z1(za_hyb_raw_c[cf], za_hyb_raw_q), -2.0)

        def _sp(x: np.ndarray) -> np.ndarray:
            return softplus_np(x, 1.5)

        def _conformalize(fn) -> Tuple[np.ndarray, np.ndarray]:
            rc = fn(zt_up_c, zs_up_c, zd_sh_c, za_1s_c, za_sh_c, za_hyb_c, cf, c_crop, cal_c["far"])
            rq = fn(zt_up_q, zs_up_q, zd_sh_q, za_1s_q, za_sh_q, za_hyb_q, qf, q_crop, qc["far"])
            pg = conformal_pvalue_upper(rc, rq)
            p2 = np.where(q_crop, conformal_pvalue_upper(rc[c_crop], rq), conformal_pvalue_upper(rc[c_open], rq))
            return pval_to_normal_z(pg), pval_to_normal_z(p2)

        # 3-Backbone CTF (`TrajFlow + ArtFlow25`, ZERO `CLIP/CLAP` — works on `r2_px_*` camera-pan too!)
        _, ctf3b_1s = _conformalize(
            lambda zt, zs, zd, a1, ash, ahy, fm, cr, far: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.2 * zt, zt)) ** 2 + _sp(a1) ** 2) / 2.0), _sp(zt)
            )
        )
        _, ctf3b_hyb = _conformalize(
            lambda zt, zs, zd, a1, ash, ahy, fm, cr, far: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.2 * zt, zt)) ** 2 + _sp(ahy) ** 2) / 2.0), _sp(zt)
            )
        )

        # Full Tri-Stream `CTF` (`TrajFlow + SemFlow-CCA + ArtFlow25` — ZERO `v_pan` routing! Unit weights `w = 1`!)
        ctf_eq_1pool, ctf_eq_2pool = _conformalize(
            lambda zt, zs, zd, a1, ash, ahy, fm, cr, far: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.25 * zt, zt)) ** 2 + _sp(zs) ** 2 + 0.5 * (_sp(zd) ** 2) + _sp(ahy) ** 2) / 3.5),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + 0.35 * (_sp(zd) ** 2)) / 2.35),
            )
        )

        # Pure Equal-Weight `w = 1` (`1/3` Non-Face: `Traj, Sem, Drift`? Or `1/2` Non-Face `Traj + Sem` & `1/3` Face `Traj + Sem + Art`!)
        ctf_pure_w1_1p, ctf_pure_w1_2p = _conformalize(
            lambda zt, zs, zd, a1, ash, ahy, fm, cr, far: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(ahy) ** 2) / 3.0),
                np.where(
                    cr,
                    np.sqrt((_sp(zs) ** 2 + _sp(zd) ** 2 + _sp(ahy) ** 2) / 3.0),
                    np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0),
                ),
            )
        )

        # Compare against 1-Sided Only `CTF` (NO typicality shell on `Art` or `Drift`!) — proves Theorem 3.1 directly!
        _, ctf_1sided_only = _conformalize(
            lambda zt, zs, zd, a1, ash, ahy, fm, cr, far: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(a1) ** 2) / 3.0),
                np.where(
                    cr,
                    np.sqrt((_sp(zs) ** 2 + _sp(a1) ** 2) / 2.0),
                    np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0),
                ),
            )
        )

        return {
            "A1_Traj_UncondPCA_Upper": zt_unc_q,
            "A2_Traj_CondFlow_2Sided_Diluted": zt_2s_q,
            "A3_Traj_CondFlow_Upper_Exact": zt_up_q,
            "B1_ArtFlow25_1Sided_TalkFace": za_1s_q,
            "B2_ArtFlow25_Shell_TalkFace": za_sh_q,
            "B3_ArtFlow25_Hybrid_TalkFace": za_hyb_q,
            "C1_SemFlowCCA_Upper_Alone": zs_up_q,
            "D1_CTF_3B_1Sided_NoCC": ctf3b_1s,
            "D2_CTF_3B_Typicality_NoCC": ctf3b_hyb,
            "E1_CTF_TriStream_1SidedOnly": ctf_1sided_only,
            "E2_CTF_TriStream_PureW1_SinglePool": ctf_pure_w1_1p,
            "E3_CTF_TriStream_PureW1_2Pool": ctf_pure_w1_2p,
            "E4_CTF_TriStream_WithDrift_2Pool": ctf_eq_2pool,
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

    sc_mv = score_all(extract_step1c_coords(bpks["mvad"]))
    sc_crf = score_all(extract_step1c_coords(bpks["crf"]))
    sc_tv = score_all(extract_step1c_coords(pk_tv_test))
    sc_uns = score_all(extract_step1c_coords(bpks["unseen"]))
    sc_vgg = score_all(extract_step1c_coords(bpks["vgg400"]))
    sc_lv80 = score_all(extract_step1c_coords(pk_lv_test80))
    sc_fav = score_all(extract_step1c_coords(bpks["fav960"]))
    sc_mav = score_all(extract_step1c_coords(bpks["mavos"]))

    sc_kac = score_all(extract_step1c_coords(bpks["ka_clean"]))
    sc_kap = score_all(extract_step1c_coords(bpks["ka_pan2d"]))
    sc_kad = score_all(extract_step1c_coords(bpks["ka_dibr"]))
    sc_rp = score_all(extract_step1c_coords(bpks["r100_pan2d"]))

    fr_m = mods_mv == "fake_real"
    ka_m = srcs_mv == "KlingAvatar"
    uns_fk = y_uns == 1
    rm_m = y_mavos == 0

    results = {"n_params": n_params, "variants": {}, "camera_pan_attacks": {}}

    print("\n" + "=" * 134)
    print(f"{'Step-1C CTF Variant':35s} | {'MVAD':>6s} {'F-F':>6s} {'R-F':>6s} {'F-R':>6s} {'TPR5':>5s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'UGC':>4s} {'HuM':>4s} {'FAV':>4s} {'VGG':>4s}")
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
    for kv in ("B1_ArtFlow25_1Sided_TalkFace", "B3_ArtFlow25_Hybrid_TalkFace", "D1_CTF_3B_1Sided_NoCC", "D2_CTF_3B_Typicality_NoCC"):
        yh = np.array([0] * 300 + [1] * 80)
        ca = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kac[kv]]))["auroc"])
        pa = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kap[kv]]))["auroc"])
        da = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kad[kv]]))["auroc"])
        pf = float(100.0 * (sc_rp[kv] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][kv] = {"clean": round(ca, 2), "pan2d": round(pa, 2), "dibr3d": round(da, 2), "pan_real100_fpr": round(pf, 2)}
        print(f"  {kv:35s} | Clean={ca:5.2f}% | +2D Pan={pa:5.2f}% | +3D DIBR={da:5.2f}% | PanFPR={pf:5.2f}%", flush=True)

    out_p = f"{res_dir}/r5_step1c_exact_ctf_synthesis.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1C Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
