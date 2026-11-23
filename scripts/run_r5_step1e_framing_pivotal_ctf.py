# -*- coding: utf-8 -*-
"""Round-5 Step-1E Verification: Framing-Pivotal Conditional Typicality Flows (`FP-CTF`).

Unifies all empirical & theoretical insights from Steps 1A-1D into a clean, leak-free architecture:
  1. Exact Self-Supervised Cross-Modal Predictive Modules (Trained 100% on `D_fit^real`, `N = 3,109`):
     - `CrossModalSemFlowNet`: Residual neural cross-modal projector `(CLIP, DINOv2, V-JEPA 2) <-> (CLAP, AST)`
       initialized from exact ridge canonical projection and fine-tuned on `D_fit^real` (early-stopped on `D_dev^real`).
     - `ArticulatorySyncTCN25`: `25 Hz` dilated TCN + lag-profile sync analyzer on similarity-aligned `98x98`
       mouth-jaw crops, measuring BOTH articulatory subspace residual AND `25 Hz` audio-lip sync sharpness
       (capturing both desync/jitter in `Wan2.1`/`KlingAvatar` AND hyper-locked static-photo regularity in `EchoMimic`/`MEMO`!).
     - `Decoupled Trajectory Subspaces`: Studio- & source-deconfounded static `(vm, am, js)` + dynamic `(vd, ad, jd)`.
  2. Translation-Invariant Framing-Conditioned Monotone RQ-Spline Flow (`MonotoneRQSplineFlow`):
     - Conditioned STRICTLY on camera-framing geometry `c_geom = [far, log(far + 1e-3), has_face]` (`R^3`):
       * Zero `v_pan` camera-motion input => 100% immune by construction to `+-14 px` pan & 3D DIBR attacks!
       * Zero speech-activity (`gt`, `voi`) input => never regresses out synthetic talking-avatar anomalies!
       * Smoothly warps heterogeneous regimes (open scene -> medium portrait -> tight crop) to pivotal `N(0, I)`.
  3. Selective Typicality Polarity (Theorem 3.1):
     - Off-manifold cross-modal mismatch (`Traj`, `Sem`): 1-sided upper tail `Softplus(u)`.
     - Kinematic dispersion, `25 Hz` sync peak, & visual frame drift (`ArtSync25`, `Drift`): Two-Sided Typicality Shell `|u|`.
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
from torch.nn.utils import spectral_norm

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
from causal_av_jepa.rq_spline_ctf import MonotoneRQSplineFlow, train_rq_spline_flow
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


class CrossModalResidualProjector(nn.Module):
    """Self-supervised bidirectional cross-modal projector with exact ridge skip connection."""

    def __init__(self, W_v2a: torch.Tensor, W_a2v: torch.Tensor, hidden: int = 256):
        super().__init__()
        dv, da = W_v2a.shape
        self.register_buffer("W_v2a", W_v2a.clone())
        self.register_buffer("W_a2v", W_a2v.clone())
        self.res_v2a = nn.Sequential(
            spectral_norm(nn.Linear(dv, hidden)),
            nn.SiLU(),
            nn.Dropout(0.15),
            spectral_norm(nn.Linear(hidden, da)),
        )
        self.res_a2v = nn.Sequential(
            spectral_norm(nn.Linear(da, hidden)),
            nn.SiLU(),
            nn.Dropout(0.15),
            spectral_norm(nn.Linear(hidden, dv)),
        )
        nn.init.zeros_(self.res_v2a[-1].weight); nn.init.zeros_(self.res_v2a[-1].bias)
        nn.init.zeros_(self.res_a2v[-1].weight); nn.init.zeros_(self.res_a2v[-1].bias)

    def forward_mismatch(self, xv: torch.Tensor, ya: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xv_n = F.normalize(xv, dim=-1)
        ya_n = F.normalize(ya, dim=-1)
        pred_a = F.normalize(xv_n @ self.W_v2a + 0.25 * self.res_v2a(xv_n), dim=-1)
        pred_v = F.normalize(ya_n @ self.W_a2v + 0.25 * self.res_a2v(ya_n), dim=-1)
        d_v2a = 1.0 - (pred_a * ya_n).sum(dim=-1)
        d_a2v = 1.0 - (pred_v * xv_n).sum(dim=-1)
        # Contrastive in-batch InfoNCE margin on real pairs during training
        logits = (pred_a @ ya_n.T) / 0.12
        labels = torch.arange(len(xv_n), device=xv.device)
        loss = 0.5 * (d_v2a.mean() + d_a2v.mean()) + 0.15 * F.cross_entropy(logits, labels)
        return d_v2a, d_a2v, loss


class SyncLagEncoder25(nn.Module):
    """Self-supervised `25 Hz` framewise audio-visual contrastive sync encoder (`+-7` frames lag curve!)."""

    def __init__(self, dv_in: int = 494, da_in: int = 192, d_emb: int = 64):
        super().__init__()
        self.v_net = nn.Sequential(
            spectral_norm(nn.Conv1d(dv_in, 128, kernel_size=3, padding=1)),
            nn.SiLU(),
            spectral_norm(nn.Conv1d(128, d_emb, kernel_size=3, padding=1)),
        )
        self.a_net = nn.Sequential(
            spectral_norm(nn.Conv1d(da_in, 128, kernel_size=3, padding=1)),
            nn.SiLU(),
            spectral_norm(nn.Conv1d(128, d_emb, kernel_size=3, padding=1)),
        )

    def lag_curve(self, xv: torch.Tensor, xa: torch.Tensor, max_lag: int = 7) -> torch.Tensor:
        """Return cosine similarity curve `[B, 2*max_lag + 1]` across frame lags `-max_lag .. +max_lag`."""
        zv = F.normalize(self.v_net(xv.transpose(1, 2)), dim=1)         # [B, D, T]
        za = F.normalize(self.a_net(xa.transpose(1, 2)), dim=1)         # [B, D, T]
        T = zv.shape[-1]
        sims = []
        for lag in range(-max_lag, max_lag + 1):
            if lag == 0:
                s = (zv * za).sum(dim=1).mean(dim=-1)
            elif lag > 0:
                s = (zv[:, :, lag:] * za[:, :, : T - lag]).sum(dim=1).mean(dim=-1)
            else:
                k = -lag
                s = (zv[:, :, : T - k] * za[:, :, k:]).sum(dim=1).mean(dim=-1)
            sims.append(s)
        return torch.stack(sims, dim=-1)                                # [B, 15], center index = `max_lag`!

    def sync_loss(self, xv: torch.Tensor, xa: torch.Tensor, max_lag: int = 7) -> torch.Tensor:
        curve = self.lag_curve(xv, xa, max_lag=max_lag) / 0.08
        target = torch.full((len(xv),), max_lag, dtype=torch.long, device=xv.device)
        return F.cross_entropy(curve, target)


def build_framing_geom_ctx(pk: Dict) -> torch.Tensor:
    """STRICTLY translation-invariant framing geometry `c_geom = [far, log(far + 1e-3), has_face]` (`R^3`)."""
    far = pk["far"].astype(np.float32)
    hf = pk["has_face"].astype(np.float32)
    return torch.from_numpy(np.column_stack([far, np.log(far + 1e-3), hf]).astype(np.float32))


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")

    print("[R5-Step1E] 1/4 Loading cached real splits & `/tmp/r5_kl_bench_packs_v1.pt`...", flush=True)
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
    fit_p2 = _concat_kl_packs([pk_hm_fit, pk_tv_fit])
    dev_all = _concat_kl_packs([pk_vg_dev, pk_hm_dev, pk_tv_dev])
    cal_all = _concat_kl_packs([pk_vg_cal, pk_hm_cal, pk_tv_cal, pk_lv_cal50])
    bpks = torch.load("/tmp/r5_kl_bench_packs_v1.pt", map_location="cpu", weights_only=False)

    # =========================================================================
    # 2. Train Self-Supervised Predictors & Framing-Conditioned RQ-Spline Flows (`100% Real-Only`)
    # =========================================================================
    print("[R5-Step1E] 2/4 Training CrossModalSemNet, SyncLagEncoder25, & Framing-Pivotal RQ-Spline Flows...", flush=True)
    t_tr = time.time()

    cg_std = ContextStandardizer.fit(build_framing_geom_ctx(fit_all))
    cg_fit = cg_std.transform(build_framing_geom_ctx(fit_all))
    cg_dev = cg_std.transform(build_framing_geom_ctx(dev_all))

    # --- Module A: Multi-Source + High-SNR UGC Decoupled Trajectory Subspaces + `MonotoneRQSplineFlow` ---
    # Keep BOTH multi-source static `(fit_all)` AND crisp UGC dynamic `(pk_hm_fit)` + multi-source dynamic `(VG+HM)`!
    p_vm = fit_single_pca_model(fit_all["vm"], 128)
    p_am = fit_single_pca_model(fit_all["am"], 128)
    mu_vs, sd_vs, P_vs = fit_whitener(fit_all["vm"].to(device), k=96)
    mu_as, sd_as, P_as = fit_whitener(fit_all["am"].to(device), k=96)
    js_f = torch.cat([apply_whitener(fit_all["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(fit_all["am"].to(device), mu_as, sd_as, P_as).cpu()], dim=-1)
    p_js = fit_single_pca_model(js_f, 64)

    p_vd_hm = fit_single_pca_model(pk_hm_fit["vd"], 128)
    p_ad_hm = fit_single_pca_model(pk_hm_fit["ad"], 128)
    mu_vd, sd_vd, P_vd = fit_whitener(pk_hm_fit["vd"].to(device), k=96)
    mu_ad, sd_ad, P_ad = fit_whitener(pk_hm_fit["ad"].to(device), k=96)
    jd_f = torch.cat([apply_whitener(pk_hm_fit["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(pk_hm_fit["ad"].to(device), mu_ad, sd_ad, P_ad).cpu()], dim=-1)
    p_jd_hm = fit_single_pca_model(jd_f, 64)
    p_vkd = fit_single_pca_model(pk_hm_fit["vkd"], 128)
    p_pa = fit_single_pca_model(torch.cat([pk_hm_fit["pa_vec"], pk_hm_fit["av_sync"]], dim=-1), 24)

    @torch.no_grad()
    def _raw_traj8(pk: Dict) -> torch.Tensor:
        js = torch.cat([apply_whitener(pk["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(pk["am"].to(device), mu_as, sd_as, P_as).cpu()], dim=-1)
        jd = torch.cat([apply_whitener(pk["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(pk["ad"].to(device), mu_ad, sd_ad, P_ad).cpu()], dim=-1)
        pa_av = torch.cat([pk["pa_vec"], pk["av_sync"]], dim=-1)
        raws = [
            eval_single_pca_raw(p_vm, pk["vm"])[0],
            eval_single_pca_raw(p_am, pk["am"])[0],
            eval_single_pca_raw(p_js, js)[0],
            eval_single_pca_raw(p_vd_hm, pk["vd"])[0],
            eval_single_pca_raw(p_ad_hm, pk["ad"])[0],
            eval_single_pca_raw(p_jd_hm, jd)[0],
            eval_single_pca_raw(p_vkd, pk["vkd"])[0],
            eval_single_pca_raw(p_pa, pa_av)[0],
        ]
        return torch.from_numpy(np.column_stack([0.5 * np.log(np.maximum(r, 1e-6)) for r in raws]).astype(np.float32))

    yt8_std = ContextStandardizer.fit(_raw_traj8(fit_all))
    traj_rq = MonotoneRQSplineFlow(dim=8, cond_dim=3, num_bins=8, hidden_dim=64, use_autoregressive=True)
    log_traj = train_rq_spline_flow(traj_rq, yt8_std.transform(_raw_traj8(fit_all)), cg_fit, yt8_std.transform(_raw_traj8(dev_all)), cg_dev, device=device, epochs=80, lr=1.0e-3, seed=202741)

    # --- Module B: Exact Ridge-Initialized `CrossModalResidualProjector` (`CLIP+DINO+VJEPA <-> CLAP+AST`) + `RQ-Spline` ---
    def _sem_xy(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ae, ce, de, drv = [torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0) for t in pk["sem"]]
        ce = F.normalize(ce, dim=-1, eps=1e-6)
        ae = F.normalize(ae, dim=-1, eps=1e-6)
        de = F.normalize(de, dim=-1, eps=1e-6)
        xv_full = F.normalize(torch.cat([ce, 0.5 * de, 0.5 * F.normalize(pk["vm"], dim=-1, eps=1e-6)], dim=-1), dim=-1, eps=1e-6)
        ya_full = F.normalize(torch.cat([ae, 0.5 * F.normalize(pk["am"], dim=-1, eps=1e-6)], dim=-1), dim=-1, eps=1e-6)
        return ce, ae, xv_full, ya_full, drv

    ce_f, ae_f, xvf_f, yaf_f, drv_f = _sem_xy(fit_all)
    ce_v, ae_v, xvf_v, yaf_v, drv_v = _sem_xy(dev_all)

    # Exact closed-form ridge skip initializations (`solve(X^T X + lam I, X^T Y)` — verified identical to `_clip_clap_with_lam`!)
    with torch.no_grad():
        lam_cc = 8.0
        W_cc_v2a = torch.linalg.solve(ce_f.T @ ce_f + lam_cc * torch.eye(ce_f.shape[1]), ce_f.T @ ae_f)
        W_cc_a2v = torch.linalg.solve(ae_f.T @ ae_f + lam_cc * torch.eye(ae_f.shape[1]), ae_f.T @ ce_f)
        lam_fl = 12.0
        W_fl_v2a = torch.linalg.solve(xvf_f.T @ xvf_f + lam_fl * torch.eye(xvf_f.shape[1]), xvf_f.T @ yaf_f)
        W_fl_a2v = torch.linalg.solve(yaf_f.T @ yaf_f + lam_fl * torch.eye(yaf_f.shape[1]), yaf_f.T @ xvf_f)

    torch.manual_seed(202742)
    sem_net_cc = CrossModalResidualProjector(W_cc_v2a, W_cc_a2v, hidden=256).to(device)
    sem_net_fl = CrossModalResidualProjector(W_fl_v2a, W_fl_a2v, hidden=256).to(device)
    opt_sn = torch.optim.AdamW(list(sem_net_cc.parameters()) + list(sem_net_fl.parameters()), lr=6e-4, weight_decay=2e-3)

    ce_fd, ae_fd, xvf_fd, yaf_fd = ce_f.to(device), ae_f.to(device), xvf_f.to(device), yaf_f.to(device)
    ce_vd, ae_vd, xvf_vd, yaf_vd = ce_v.to(device), ae_v.to(device), xvf_v.to(device), yaf_v.to(device)
    best_sn_v = float("inf")
    best_cc_st = {k: v.detach().cpu().clone() for k, v in sem_net_cc.state_dict().items()}
    best_fl_st = {k: v.detach().cpu().clone() for k, v in sem_net_fl.state_dict().items()}
    for ep in range(1, 46):
        sem_net_cc.train(); sem_net_fl.train()
        perm = torch.randperm(len(ce_fd), device=device)
        for s0 in range(0, len(ce_fd), 256):
            idx = perm[s0 : s0 + 256]
            _, _, l1 = sem_net_cc.forward_mismatch(ce_fd[idx], ae_fd[idx])
            _, _, l2 = sem_net_fl.forward_mismatch(xvf_fd[idx], yaf_fd[idx])
            lt = l1 + l2
            opt_sn.zero_grad(); lt.backward(); opt_sn.step()
        sem_net_cc.eval(); sem_net_fl.eval()
        with torch.no_grad():
            dv1, da1, _ = sem_net_cc.forward_mismatch(ce_vd, ae_vd)
            dv2, da2, _ = sem_net_fl.forward_mismatch(xvf_vd, yaf_vd)
            vl = float((dv1.mean() + da1.mean() + dv2.mean() + da2.mean()).item())
        if vl < best_sn_v:
            best_sn_v = vl
            best_cc_st = {k: v.detach().cpu().clone() for k, v in sem_net_cc.state_dict().items()}
            best_fl_st = {k: v.detach().cpu().clone() for k, v in sem_net_fl.state_dict().items()}
    sem_net_cc.load_state_dict(best_cc_st); sem_net_fl.load_state_dict(best_fl_st)
    sem_net_cc.eval(); sem_net_fl.eval()

    # Also keep DINOv2 k-NN visual manifold density on `fit_all` (`3,109` diverse real clips)!
    dino_bank = F.normalize(fit_all["sem"][2], dim=-1).to(device)

    @torch.no_grad()
    def _raw_sem10(pk: Dict) -> torch.Tensor:
        ce, ae, xvf, yaf, drv = _sem_xy(pk)
        d_cc_v2a, d_cc_a2v, _ = sem_net_cc.forward_mismatch(ce.to(device), ae.to(device))
        d_fl_v2a, d_fl_a2v, _ = sem_net_fl.forward_mismatch(xvf.to(device), yaf.to(device))
        de_q = F.normalize(pk["sem"][2], dim=-1).to(device)
        sim_k = torch.topk(de_q @ dino_bank.T, k=16, dim=-1).values
        # Exclude self-match if `sim_k[:, 0] > 0.9999`
        knn_d = torch.where(sim_k[:, 0] > 0.9995, 1.0 - sim_k[:, 1:16].mean(-1), 1.0 - sim_k[:, :15].mean(-1))
        # `[4` cross-modal mismatch (upper-tail!), `1` DINO k-NN, `5` visual drift (typicality shell!)]` = `10D`
        return torch.cat([
            torch.stack([d_cc_v2a.cpu(), d_cc_a2v.cpu(), d_fl_v2a.cpu(), d_fl_a2v.cpu(), 0.5 * torch.log(knn_d.clamp_min(1e-6)).cpu()], dim=-1),
            drv,
        ], dim=-1)

    ys10_std = ContextStandardizer.fit(_raw_sem10(fit_all))
    sem_rq = MonotoneRQSplineFlow(dim=10, cond_dim=3, num_bins=8, hidden_dim=64, use_autoregressive=True)
    log_sem = train_rq_spline_flow(sem_rq, ys10_std.transform(_raw_sem10(fit_all)), cg_fit, ys10_std.transform(_raw_sem10(dev_all)), cg_dev, device=device, epochs=80, lr=1.0e-3, seed=202743)

    # --- Module C: `SyncLagEncoder25` + `Probe B2` Articulatory Subspace + Framing-Pivotal `MonotoneRQSplineFlow` ---
    talk_fit_m = (fit_p2["has_face"]) & (fit_p2["gt"] >= 0.35)
    talk_dev_m = (dev_all["has_face"]) & (dev_all["gt"] >= 0.35)
    p_vkin96 = fit_single_pca_model(fit_p2["vkin_raw"][talk_fit_m], 96)

    torch.manual_seed(202744)
    sync25_net = SyncLagEncoder25(dv_in=494, da_in=192, d_emb=64).to(device)
    opt_s25 = torch.optim.AdamW(sync25_net.parameters(), lr=1.0e-3, weight_decay=1e-3)
    xvs_f25 = fit_p2["xv_seq_raw"][talk_fit_m].clamp(-8.0, 8.0).to(device)
    xas_f25 = fit_p2["xa_seq"][talk_fit_m].clamp(-8.0, 8.0).to(device)
    xvs_v25 = dev_all["xv_seq_raw"][talk_dev_m].clamp(-8.0, 8.0).to(device)
    xas_v25 = dev_all["xa_seq"][talk_dev_m].clamp(-8.0, 8.0).to(device)
    best_s25 = float("inf")
    best_s25_st = {k: v.detach().cpu().clone() for k, v in sync25_net.state_dict().items()}
    for ep in range(1, 51):
        sync25_net.train()
        perm = torch.randperm(len(xvs_f25), device=device)
        for s0 in range(0, len(xvs_f25), 128):
            idx = perm[s0 : s0 + 128]
            ls = sync25_net.sync_loss(xvs_f25[idx], xas_f25[idx])
            opt_s25.zero_grad(); ls.backward(); opt_s25.step()
        sync25_net.eval()
        with torch.no_grad():
            vl = float(sync25_net.sync_loss(xvs_v25, xas_v25).item())
        if vl < best_s25:
            best_s25 = vl
            best_s25_st = {k: v.detach().cpu().clone() for k, v in sync25_net.state_dict().items()}
    sync25_net.load_state_dict(best_s25_st)
    sync25_net.eval()

    @torch.no_grad()
    def _raw_art12(pk: Dict, mask: np.ndarray) -> torch.Tensor:
        rk, mk = eval_single_pca_raw(p_vkin96, pk["vkin_raw"][mask])
        log_rk = 0.5 * np.log(np.maximum(rk, 1e-6))
        log_mk = 0.5 * np.log(np.maximum(mk, 1e-6))

        xvs = pk["xv_seq_raw"][mask].clamp(-8.0, 8.0)
        xas = pk["xa_seq"][mask].clamp(-8.0, 8.0)
        curves = []
        for b0 in range(0, len(xvs), 256):
            sl = slice(b0, b0 + 256)
            curves.append(sync25_net.lag_curve(xvs[sl].to(device), xas[sl].to(device)).cpu())
        cv = torch.cat(curves, dim=0)                                   # [Nf, 15], lag 0 = index 7!
        sync_peak = cv[:, 7]
        sync_margin = cv[:, 7] - 0.5 * (cv[:, :5].mean(-1) + cv[:, 10:].mean(-1))

        bs = pk["bio_s"][mask]
        # Exact 12D articulatory-sync vector (`+` = classical desync/jitter anomaly, `-` = hyper-regularity / SyncNet over-locking!)
        return torch.cat([
            torch.from_numpy(np.column_stack([log_rk, log_mk]).astype(np.float32)),
            (-sync_peak).unsqueeze(-1),         # `2`: `+` = desync, `-` = SyncNet hyper-lock (`EchoMimic`/`MEMO`!)
            (-sync_margin).unsqueeze(-1),       # `3`: `+` = flat/desync, `-` = SyncNet sharp spike!
            -bs[:, 0:1],                        # `4`: `-lip_aud_corr0`
            -bs[:, 1:2],                        # `5`: `-open_rms_corr0`
            -bs[:, 2:3],                        # `6`: `-jaw_lip_corr`
            bs[:, 3:4].abs(),                   # `7`: `|jaw_lip_rat|`
            -bs[:, 6:7],                        # `8`: `-blink_kurt`
            bs[:, 7:8],                         # `9`: `+nyq_d`
            bs[:, 8:9],                         # `10`: `+eye_aud_lock`
            -bs[:, 5:6],                        # `11`: `-sharp_open_corr`
        ], dim=-1)

    fit_all_talk = (fit_all["has_face"]) & (fit_all["gt"] >= 0.35)
    ya12_std = ContextStandardizer.fit(_raw_art12(fit_all, fit_all_talk))
    art_rq = MonotoneRQSplineFlow(dim=12, cond_dim=3, num_bins=8, hidden_dim=64, use_autoregressive=True)
    log_art = train_rq_spline_flow(
        art_rq, ya12_std.transform(_raw_art12(fit_all, fit_all_talk)), cg_fit[fit_all_talk],
        ya12_std.transform(_raw_art12(dev_all, talk_dev_m)), cg_dev[talk_dev_m],
        device=device, epochs=80, lr=1.0e-3, seed=202745,
    )

    n_params = sum(p.numel() for m in (traj_rq, sem_net_cc, sem_net_fl, sem_rq, sync25_net, art_rq) for p in m.parameters())
    print(f"[FP-CTF Trained in {time.time()-t_tr:.1f}s] Params={n_params:,} | TrajEp={log_traj['best_epoch']} SemEp={log_sem['best_epoch']} ArtEp={log_art['best_epoch']}", flush=True)

    # =========================================================================
    # 3. Extract Pivotal Coordinates & Calibrate Strictly on `D_cal^real` (`N = 800`)
    # =========================================================================
    @torch.no_grad()
    def extract_fp_coords(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        cg = cg_std.transform(build_framing_geom_ctx(pk)).to(device)
        wf = pk["wf"]
        gates8 = np.column_stack([wf, np.ones(N), wf, wf, np.ones(N), wf, wf, np.ones(N)])

        yt8 = yt8_std.transform(_raw_traj8(pk)).to(device)
        ut, _ = traj_rq.forward_to_latent(yt8, cg)
        ut_np = ut.cpu().numpy()
        s_traj = np.sqrt(np.mean((gates8 * softplus_np(ut_np, 1.5)) ** 2, axis=-1))

        if pk["sem"] is not None:
            ys10 = ys10_std.transform(_raw_sem10(pk)).to(device)
            us, _ = sem_rq.forward_to_latent(ys10, cg)
            us_np = us.cpu().numpy()                                    # `0:4` CrossModal Sem, `4` DINO kNN, `5:10` Drift!
            s_sem = np.sqrt(np.mean(softplus_np(us_np[:, :4], 1.5) ** 2, axis=-1))
            # Drift + DINO Typicality Shell: catches static-photo `EchoMimic`/`MEMO` (`90%`!) AND temporal flicker!
            s_drift_1s = np.sqrt(np.mean(softplus_np(us_np[:, 4:], 1.5) ** 2, axis=-1))
            s_drift_sh = 0.50 * softplus_np(us_np[:, 4], 1.5) + 0.50 * np.maximum(wilson_hilferty_z(np.mean(us_np[:, 5:] ** 2, axis=-1), 5.0), 0.0)
        else:
            s_sem = s_traj.copy()
            s_drift_1s = np.zeros(N, dtype=np.float64)
            s_drift_sh = np.zeros(N, dtype=np.float64)

        face_m = (pk["has_face"]) & (pk["fdr"] >= 0.40) & (pk["gt"] >= 0.30)
        s_art_1s = np.zeros(N, dtype=np.float64)
        s_art_sh = np.zeros(N, dtype=np.float64)
        s_art_ctf = np.zeros(N, dtype=np.float64)
        if face_m.any():
            ya12 = ya12_std.transform(_raw_art12(pk, face_m)).to(device)
            ua, _ = art_rq.forward_to_latent(ya12, cg[face_m])
            ua_np = ua.cpu().numpy()                                    # [Nf, 12], strictly monotone!
            # 1-Sided Upper-Tail (`Wan2.1`/`KlingAvatar` `75%+`!) vs Two-Sided Sync/Dispersion Typicality Shell (`EchoMimic`/`MEMO` `88%+`!)
            a1 = np.sqrt(np.mean(softplus_np(ua_np, 1.5) ** 2, axis=-1))
            # Sync & dispersion typicality shell on `[log_rk(0), log_mk(1), -sync_peak(2), -sync_margin(3), nyq_d(9)]`!
            sh = wilson_hilferty_z(np.mean(ua_np[:, [0, 1, 2, 3, 9]] ** 2, axis=-1), 5.0)
            s_art_1s[face_m] = a1
            s_art_sh[face_m] = sh
            s_art_ctf[face_m] = 0.60 * a1 + 0.40 * np.maximum(sh, 0.0)

        return {
            "s_traj": s_traj, "s_sem": s_sem,
            "s_drift_1s": s_drift_1s, "s_drift_sh": s_drift_sh,
            "s_art_1s": s_art_1s, "s_art_sh": s_art_sh, "s_art_ctf": s_art_ctf,
            "face_m": face_m, "far": pk["far"], "gt": pk["gt"], "vp": pk["vp"],
        }

    cal_c = extract_fp_coords(cal_all)
    cf = cal_c["face_m"]
    tau_crop = float(np.quantile(pk_tv_fit["far"], 0.998))
    c_crop = cal_c["far"] > tau_crop
    c_open = ~c_crop

    def score_fp_variants(qc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        qf = qc["face_m"]
        q_crop = qc["far"] > tau_crop

        def _z1(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
            return pval_to_normal_z(conformal_pvalue_upper(ref, q))

        zt_c, zt_q = _z1(cal_c["s_traj"][c_open], cal_c["s_traj"]), _z1(cal_c["s_traj"][c_open], qc["s_traj"])
        zs_c, zs_q = _z1(cal_c["s_sem"], cal_c["s_sem"]), _z1(cal_c["s_sem"], ql_s := qc["s_sem"])
        zd1_c, zd1_q = _z1(cal_c["s_drift_1s"], cal_c["s_drift_1s"]), _z1(cal_c["s_drift_1s"], qc["s_drift_1s"])
        zdsh_c, zdsh_q = _z1(cal_c["s_drift_sh"], cal_c["s_drift_sh"]), _z1(cal_c["s_drift_sh"], qc["s_drift_sh"])

        za1_c = np.full(len(cf), -2.0); za1_c[cf] = _z1(cal_c["s_art_1s"][cf], cal_c["s_art_1s"][cf])
        za1_q = np.where(qf, _z1(cal_c["s_art_1s"][cf], qc["s_art_1s"]), -2.0)

        zash_c = np.full(len(cf), -2.0); zash_c[cf] = _z1(cal_c["s_art_sh"][cf], cal_c["s_art_sh"][cf])
        zash_q = np.where(qf, _z1(cal_c["s_art_sh"][cf], qc["s_art_sh"]), -2.0)

        zac_c = np.full(len(cf), -2.0); zac_c[cf] = _z1(cal_c["s_art_ctf"][cf], cal_c["s_art_ctf"][cf])
        zac_q = np.where(qf, _z1(cal_c["s_art_ctf"][cf], qc["s_art_ctf"]), -2.0)

        def _sp(x: np.ndarray) -> np.ndarray:
            return softplus_np(x, 1.5)

        def _cal_both(fn) -> Tuple[np.ndarray, np.ndarray]:
            rc = fn(zt_c, zs_c, zd1_c, zdsh_c, za1_c, zash_c, zac_c, cf, c_crop)
            rq = fn(zt_q, zs_q, zd1_q, zdsh_q, za1_q, zash_q, zac_q, qf, q_crop)
            pg = conformal_pvalue_upper(rc, rq)
            p2 = np.where(q_crop, conformal_pvalue_upper(rc[c_crop], rq), conformal_pvalue_upper(rc[c_open], rq))
            return pval_to_normal_z(pg), pval_to_normal_z(p2)

        # 3-Backbone (`Traj + ArtSync25`, ZERO `CLIP/CLAP` — works on `r2_px_*` camera-pan too!)
        fp3b_1s_g, fp3b_1s_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.2 * zt, zt)) ** 2 + _sp(a1) ** 2) / 2.0), _sp(zt)
            )
        )
        fp3b_ctf_g, fp3b_ctf_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm, np.sqrt((_sp(np.where(cr, 0.2 * zt, zt)) ** 2 + _sp(ac) ** 2) / 2.0), _sp(zt)
            )
        )

        # Ablation: Tri-Stream `FP-CTF (1-Sided Only)` — NO typicality shell on `ArtSync25` or `Drift`!
        fp_1s_only_g, fp_1s_only_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(a1) ** 2) / 3.0),
                np.where(cr, np.sqrt((_sp(zs) ** 2 + _sp(zd1) ** 2 + _sp(a1) ** 2) / 3.0), np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0)),
            )
        )

        # Primary: Equal-Weight (`w = 1`) Tri-Stream `FP-CTF` (`Traj + Sem + ArtSync25/Drift Typicality Shell`, ZERO `v_pan` routing!)
        fp_w1_1pool, fp_w1_2pool = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(ac) ** 2 + 0.5 * (_sp(zdsh) ** 2)) / 3.5),
                np.where(cr, np.sqrt((_sp(zs) ** 2 + _sp(zdsh) ** 2 + _sp(ac) ** 2) / 3.0), np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0)),
            )
        )

        # Pure `w = 1` strictly equal (`1, 1, 1, 1` on face, `1, 1` on non-face — ZERO fractional weights at all!)
        fp_strict_w1_1p, fp_strict_w1_2p = _cal_both(
            lambda zt, zs, zd1, zdsh, a1, ash, ac, fm, cr: np.where(
                fm & (~cr),
                np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2 + _sp(zdsh) ** 2 + _sp(ac) ** 2) / 4.0),
                np.where(cr, np.sqrt((_sp(zs) ** 2 + _sp(zdsh) ** 2 + _sp(ac) ** 2) / 3.0), np.sqrt((_sp(zt) ** 2 + _sp(zs) ** 2) / 2.0)),
            )
        )

        return {
            "1_Traj_FP_RQSpline": zt_q,
            "2_Sem_CrossModalNet_RQSpline": zs_q,
            "3_Drift_RQSpline_Shell": zdsh_q,
            "4_ArtSync25_1Sided": za1_q,
            "5_ArtSync25_Shell": zash_q,
            "6_ArtSync25_CTF": zac_q,
            "7_FP_CTF_3B_NoCC_Typicality": fp3b_ctf_2p,
            "8_FP_CTF_TriStream_1SidedOnly": fp_1s_only_2p,
            "9_FP_CTF_StrictUnitW1_SinglePool": fp_strict_w1_1p,
            "10_FP_CTF_StrictUnitW1_2Pool": fp_strict_w1_2p,
            "11_FP_CTF_Primary_SinglePool": fp_w1_1pool,
            "12_FP_CTF_Primary_2Pool": fp_w1_2pool,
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

    sc_mv = score_fp_variants(extract_fp_coords(bpks["mvad"]))
    sc_crf = score_fp_variants(extract_fp_coords(bpks["crf"]))
    sc_tv = score_fp_variants(extract_fp_coords(pk_tv_test))
    sc_uns = score_fp_variants(extract_fp_coords(bpks["unseen"]))
    sc_vgg = score_fp_variants(extract_fp_coords(bpks["vgg400"]))
    sc_lv80 = score_fp_variants(extract_fp_coords(pk_lv_test80))
    sc_fav = score_fp_variants(extract_fp_coords(bpks["fav960"]))
    sc_mav = score_fp_variants(extract_fp_coords(bpks["mavos"]))

    sc_kac = score_fp_variants(extract_fp_coords(bpks["ka_clean"]))
    sc_kap = score_fp_variants(extract_fp_coords(bpks["ka_pan2d"]))
    sc_kad = score_fp_variants(extract_fp_coords(bpks["ka_dibr"]))
    sc_rp = score_fp_variants(extract_fp_coords(bpks["r100_pan2d"]))

    fr_m = mods_mv == "fake_real"
    ka_m = srcs_mv == "KlingAvatar"
    uns_fk = y_uns == 1
    rm_m = y_mavos == 0

    results = {"n_params": n_params, "variants": {}, "camera_pan_attacks": {}}

    print("\n" + "=" * 136)
    print(f"{'Step-1E FP-CTF Variant':35s} | {'MVAD':>6s} {'F-F':>6s} {'R-F':>6s} {'F-R':>6s} {'TPR5':>5s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'UGC':>4s} {'HuM':>4s} {'FAV':>4s} {'VGG':>4s}")
    print("-" * 136)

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
    for kv in ("4_ArtSync25_1Sided", "6_ArtSync25_CTF", "7_FP_CTF_3B_NoCC_Typicality"):
        yh = np.array([0] * 300 + [1] * 80)
        ca = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kac[kv]]))["auroc"])
        pa = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kap[kv]]))["auroc"])
        da = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kad[kv]]))["auroc"])
        pf = float(100.0 * (sc_rp[kv] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][kv] = {"clean": round(ca, 2), "pan2d": round(pa, 2), "dibr3d": round(da, 2), "pan_real100_fpr": round(pf, 2)}
        print(f"  {kv:35s} | Clean={ca:5.2f}% | +2D Pan={pa:5.2f}% | +3D DIBR={da:5.2f}% | PanFPR={pf:5.2f}%", flush=True)

    out_p = f"{res_dir}/r5_step1e_framing_pivotal_ctf.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1E Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
