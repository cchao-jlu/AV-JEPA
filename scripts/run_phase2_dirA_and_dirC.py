# -*- coding: utf-8 -*-
"""Phase-2 Execution:
  1. Direction A — Causal AV-JEPA v3 (100% Zero-Fake Multi-Regime Authentic World Manifold):
     - Expands real world prior with `MVAD train/real_real` (`HarmonySet` + `TalkVid`, 0 fake clips!)
       alongside `Greatest Hits` + `VGGSound` (~5,500+ total authentic audio-visual clips).
     - Solves Multi-Domain Mean-Blur via **Multi-Regime Authentic Subspaces** (source regimes +
       unsupervised spherical K-Means physical regimes calibrated per-regime on disjoint `Val_Real`),
       paired with `FrozenTargetCausalAVJEPA v3`, Joint Cross-Modal Co-Occurrence Subspace, and
       Micro-Lag Contact-to-Onset Causality Probes.
     - Evaluates Zero-Fake (`K=0`) on BOTH `MVAD Official Test (1,616 clips)` AND
       `MVAD CRF=23 + AAC 128k Codec-Matched Stress Test (996 clips)`.
  2. Direction C — Cross-Generator Few-Shot Generalization Curve (`K in {0, 4, 8, 16, 32, 64, 128}`):
     - Trains strictly on `MVAD train/` legacy fake sources (`Kling 1.6`, `Pika+FoleyCrafter`,
       `InternVid+FoleyCrafter`, `Humo` — 0% overlap with `test_mvad`!).
     - Compares Static Backbone Linear Probe vs. Scratch Spatiotemporal Probe vs.
       Prior-Anchored Causal AV-JEPA v3 across 20 random seeds on all 10 test generators,
       the 9 Strictly Unseen Frontier Generators (`Veo 3`, `Sora 2`, `Seedance 2.0`, `Wan 2.6`,
       `Kling 3.0`, `MMAudio`, `HunyuanFoley`, `Wan 2.1`, `KlingAvatar`), and `CRF=23` stress test.
  3. Automated Post-Direction-A Residual Bottleneck Diagnostic (Decision Gate for Direction B):
     - Quantifies whether remaining false negatives concentrate in tiny spatial-footprint motion
       (`<10%` active patches -> High-Res ROI crop) or scene-depth/DRR reverberation ambiguity
       (`-> Depth Anything V2` 3D physical probe).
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
from tabulate import tabulate
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.upgrade_v2_ast_and_eval import (
    FrozenTargetCausalAVJEPA,
    apply_whitener,
    fit_whitener,
    z_cal_1s,
)


@torch.no_grad()
def extract_rich_world_features(
    zv_np: np.ndarray,
    ast_np: np.ndarray,
    pa_np: np.ndarray,
    bs: int = 256,
) -> Dict[str, torch.Tensor]:
    """Stream mini-batches on GPU to extract spatiotemporal kinematics, AST transients, and AV micro-lag sync."""
    curv_g_l, curv_p_l = [], []
    v_static_l, a_static_l = [], []
    v_vec_l, a_vec_l, pa_vec_l, av_sync_l = [], [], [], []
    za32_l, vg32_l, vkin32_l = [], [], []
    active_area_l, drr_mean_l, hflf_mean_l = [], [], []

    N = zv_np.shape[0]
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()      # [B, 32, 64, 1024]
        ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()    # [B, 32, 768]
        pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()      # [B, 200, 8]

        pa32 = F.adaptive_avg_pool1d(pa.transpose(1, 2), 32).transpose(1, 2)    # [B, 32, 8]
        za32 = torch.cat([ast, pa32], dim=-1)                                   # [B, 32, 776]

        vg = zv.mean(dim=2)                                                     # [B, 32, 1024]
        dz = zv[:, 1:] - zv[:, :-1]                                             # [B, 31, 64, 1024]
        d2z = dz[:, 1:] - dz[:, :-1]                                            # [B, 30, 64, 1024]

        cg = torch.acos(
            F.cosine_similarity(vg[:, 1:-1] - vg[:, :-2], vg[:, 2:] - vg[:, 1:-1], dim=-1).clamp(-0.9999, 0.9999)
        ).mean(dim=-1)
        cp = torch.acos(
            F.cosine_similarity(dz[:, :-1], dz[:, 1:], dim=-1).clamp(-0.9999, 0.9999)
        ).mean(dim=(1, 2))

        # Patchwise motion energy [B, 31, 64]
        patch_mot = dz.norm(dim=-1)                                             # [B, 31, 64]
        patch_med = patch_mot.median(dim=-1, keepdim=True).values + 1e-4
        active_frac = (patch_mot > 1.8 * patch_med).float().mean(dim=(1, 2))    # fraction of active focal patches
        top4_mot = torch.topk(patch_mot, k=4, dim=-1).values.mean(dim=-1)       # [B, 31] focal contact/lip velocity
        glob_mot = patch_mot.mean(dim=-1)                                       # [B, 31]

        v_static = vg.mean(dim=1)                                               # [B, 1024]
        a_static = ast.mean(dim=1)                                              # [B, 768]

        v_summary = torch.cat([
            v_static,                                  # 1024: scene/material prior
            zv.std(dim=2).mean(dim=1),                 # 1024: spatial patch coherence
            dz.std(dim=(1, 2)),                        # 1024: 1st-order velocity spectrum
            d2z.std(dim=(1, 2)),                       # 1024: 2nd-order acceleration spectrum
        ], dim=-1)                                     # [B, 4096]

        dast = ast[:, 1:] - ast[:, :-1]                                         # [B, 31, 768]
        d2ast = dast[:, 1:] - dast[:, :-1]                                      # [B, 30, 768]
        a_summary = torch.cat([
            a_static,                                  # 768: AudioSet 527-class physical event prior
            ast.std(dim=1),                            # 768: temporal modulation
            dast.std(dim=1),                           # 768: 1st-order acoustic transition spectrum
            d2ast.std(dim=1),                          # 768: 2nd-order acoustic transient spectrum
        ], dim=-1)                                     # [B, 3072]

        dpa = pa[:, 1:] - pa[:, :-1]
        pa_summary = torch.cat([
            pa.mean(dim=1),
            pa.std(dim=1),
            torch.quantile(pa, 0.90, dim=1) - torch.quantile(pa, 0.10, dim=1),
            dpa.std(dim=1),
        ], dim=-1)                                     # [B, 32]

        # Explicit Micro-Lag Cross-Modal Synchronization & Pre-Ringing Features [B, 18]
        # Compare visual focal velocity `top4_mot` [B, 31] & `glob_mot` [B, 31] with:
        # (a) AST spectral change `ast_vel` [B, 31], (b) 50Hz pooled RMS `pa32[:, 1:, 0]`, (c) onset flux `pa32[:, 1:, 1]`
        ast_vel = dast.norm(dim=-1)                    # [B, 31]
        rms_31 = pa32[:, 1:, 0]                        # [B, 31]
        flux_31 = pa32[:, 1:, 1]                       # [B, 31]

        def _norm_t(s: torch.Tensor) -> torch.Tensor:
            return (s - s.mean(dim=-1, keepdim=True)) / (s.std(dim=-1, keepdim=True) + 1e-4)

        m_top = _norm_t(top4_mot)
        m_glb = _norm_t(glob_mot)
        a_signals = [_norm_t(ast_vel), _norm_t(rms_31), _norm_t(flux_31)]

        sync_feats = []
        for m_sig in [m_top, m_glb]:
            for a_sig in a_signals:
                # Lags: -2, -1 (audio precedes visual motion = acausal pre-ringing), 0, +1, +2 (causal acoustic arrival)
                c_neg2 = (m_sig[:, 2:] * a_sig[:, :-2]).mean(dim=-1)
                c_neg1 = (m_sig[:, 1:] * a_sig[:, :-1]).mean(dim=-1)
                c_zero = (m_sig * a_sig).mean(dim=-1)
                c_pos1 = (m_sig[:, :-1] * a_sig[:, 1:]).mean(dim=-1)
                c_pos2 = (m_sig[:, :-2] * a_sig[:, 2:]).mean(dim=-1)
                causal_peak = torch.maximum(c_zero, c_pos1)
                acausal_pre = torch.maximum(c_neg2, c_neg1) - causal_peak
                sync_feats.extend([causal_peak, acausal_pre, c_pos2])
        av_sync = torch.stack(sync_feats, dim=-1)      # [B, 18]

        vkin32 = torch.zeros_like(vg)
        vkin32[:, 1:] = dz.norm(dim=2)

        curv_g_l.append(cg.cpu())
        curv_p_l.append(cp.cpu())
        v_static_l.append(v_static.cpu())
        a_static_l.append(a_static.cpu())
        v_vec_l.append(v_summary.cpu())
        a_vec_l.append(a_summary.cpu())
        pa_vec_l.append(pa_summary.cpu())
        av_sync_l.append(av_sync.cpu())
        za32_l.append(za32.cpu())
        vg32_l.append(vg.cpu())
        vkin32_l.append(vkin32.cpu())
        active_area_l.append(active_frac.cpu())
        # pa channels: [0:rms_db, 1:flux, 2:centroid, 3:hf_lf, 4:drr, ...]
        hflf_mean_l.append(pa[:, :, 3].mean(dim=1).cpu())
        drr_mean_l.append(pa[:, :, 4].mean(dim=1).cpu())

    return {
        "curv_g": torch.cat(curv_g_l).numpy(),
        "curv_p": torch.cat(curv_p_l).numpy(),
        "v_static": torch.cat(v_static_l),
        "a_static": torch.cat(a_static_l),
        "v_vec": torch.cat(v_vec_l),
        "a_vec": torch.cat(a_vec_l),
        "pa_vec": torch.cat(pa_vec_l),
        "av_sync": torch.cat(av_sync_l),
        "za32": torch.cat(za32_l),
        "vg32": torch.cat(vg32_l),
        "vkin32": torch.cat(vkin32_l),
        "active_area": torch.cat(active_area_l).numpy(),
        "hflf_mean": torch.cat(hflf_mean_l).numpy(),
        "drr_mean": torch.cat(drr_mean_l).numpy(),
    }


def robust_z1(val_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    med = np.median(val_ref)
    iqr = max((np.percentile(val_ref, 75) - np.percentile(val_ref, 25)) / 1.349, 1e-5)
    return np.clip((x - med) / iqr, -3.0, 25.0)


def robust_z2(val_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    med = np.median(val_ref)
    iqr = max((np.percentile(val_ref, 75) - np.percentile(val_ref, 25)) / 1.349, 1e-5)
    dv = np.abs(val_ref - med) / iqr
    dx = np.abs(x - med) / iqr
    d_med = np.median(dv)
    d_iqr = max((np.percentile(dv, 75) - np.percentile(dv, 25)) / 1.349, 1e-5)
    return np.clip((dx - d_med) / d_iqr, -3.0, 25.0)


@torch.no_grad()
def fit_single_pca_model(X_fit: torch.Tensor, k: int = 96) -> Dict[str, torch.Tensor]:
    Xf = X_fit.cuda()
    mu = Xf.mean(dim=0, keepdim=True)
    sd = Xf.std(dim=0, keepdim=True) + 1e-4
    Zf = (Xf - mu) / sd
    _, S, Vh = torch.linalg.svd(Zf, full_matrices=False)
    k_eff = min(k, Vh.shape[0], max(16, Xf.shape[0] // 4))
    Vk = Vh[:k_eff].T.contiguous()
    eig = (S[:k_eff] ** 2) / float(max(Zf.shape[0] - 1, 1)) + 0.05
    return {"mu": mu, "sd": sd, "Vk": Vk, "eig": eig}


@torch.no_grad()
def eval_single_pca_raw(pca_mod: Dict[str, torch.Tensor], X: torch.Tensor, bs: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    mu, sd, Vk, eig = pca_mod["mu"], pca_mod["sd"], pca_mod["Vk"], pca_mod["eig"]
    res_l, maha_l = [], []
    for i in range(0, X.shape[0], bs):
        Z = (X[i : i + bs].cuda() - mu) / sd
        p = Z @ Vk
        res = (Z - p @ Vk.T).pow(2).mean(dim=-1)
        maha = ((p ** 2) / eig.unsqueeze(0)).mean(dim=-1)
        res_l.append(res.cpu().numpy())
        maha_l.append(maha.cpu().numpy())
    return np.concatenate(res_l), np.concatenate(maha_l)


@torch.no_grad()
def spherical_kmeans_real(X_fit: torch.Tensor, n_clusters: int = 6, iters: int = 25, seed: int = 3072) -> torch.Tensor:
    """Pure-GPU Spherical K-Means on Fit_Real scene+audio embeddings (100% Zero-Fake!)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    Xn = F.normalize(X_fit.cuda(), dim=-1)
    perm = torch.randperm(Xn.shape[0], generator=g, device="cuda")[:n_clusters]
    centers = Xn[perm].clone()
    for _ in range(iters):
        sim = Xn @ centers.T
        assign = sim.argmax(dim=-1)
        for c in range(n_clusters):
            m = (assign == c)
            if int(m.sum()) >= 8:
                centers[c] = F.normalize(Xn[m].mean(dim=0), dim=-1)
    return centers  # [C, D]


class MultiRegimeSubspaceBank:
    """Models Authentic Reality as a Union of Physical Regimes (Sources + Unsupervised Semantic Clusters).

    Each regime fits its own local PCA subspace on `Fit_Real` clips in that regime and calibrates
    null residuals on disjoint `Val_Real` clips in that regime. Test clips are scored via Soft-Min
    across regimes (plus per-regime vector outputs for Direction C!).
    """

    def __init__(
        self,
        X_fit: torch.Tensor,
        src_fit: np.ndarray,
        clust_fit: np.ndarray,
        X_val: torch.Tensor,
        src_val: np.ndarray,
        clust_val: np.ndarray,
        k_pca: int = 96,
        tau_min: float = 0.70,
    ):
        self.tau_min = tau_min
        self.regimes: List[Tuple[str, Dict[str, torch.Tensor], np.ndarray, np.ndarray]] = []

        # 1. Source-domain authentic regimes (open-world + daily harmony + human speech + combined UGC-like)
        regime_defs: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for s_name in ["VGGSound", "HarmonySet", "TalkVid"]:
            mf = (src_fit == s_name)
            mv = (src_val == s_name)
            if int(mf.sum()) >= 120 and int(mv.sum()) >= 30:
                regime_defs.append((f"src:{s_name}", mf, mv))

        # Combined modern human+daily real regime (HarmonySet + TalkVid)
        mf_ht = np.isin(src_fit, ["HarmonySet", "TalkVid"])
        mv_ht = np.isin(src_val, ["HarmonySet", "TalkVid"])
        if int(mf_ht.sum()) >= 200 and int(mv_ht.sum()) >= 50:
            regime_defs.append(("src:Harmony+TalkVid", mf_ht, mv_ht))

        # Global open-world regime (VGGSound + HarmonySet + TalkVid)
        regime_defs.append(("src:GlobalOpenReal", np.ones(len(src_fit), dtype=bool), np.ones(len(src_val), dtype=bool)))

        # 2. Unsupervised spherical K-Means physical regimes
        for c_id in sorted(set(clust_fit.tolist())):
            mf = (clust_fit == c_id)
            mv = (clust_val == c_id)
            if int(mf.sum()) >= 100 and int(mv.sum()) >= 20:
                regime_defs.append((f"kmeans:{c_id}", mf, mv))

        for r_name, mf, mv in regime_defs:
            k_r = min(k_pca, max(24, int(mf.sum()) // 6))
            pmod = fit_single_pca_model(X_fit[mf], k=k_r)
            rv, mv_raw = eval_single_pca_raw(pmod, X_val[mv])
            self.regimes.append((r_name, pmod, rv, mv_raw))

    def score(self, X_query: torch.Tensor) -> Dict[str, np.ndarray]:
        z_res_all = []
        z_maha_all = []
        global_res, global_maha = None, None
        ht_res, ht_maha = None, None

        for r_name, pmod, rv_ref, mv_ref in self.regimes:
            rq, mq = eval_single_pca_raw(pmod, X_query)
            zr = robust_z1(rv_ref, rq)
            zm = 0.60 * robust_z1(mv_ref, mq) + 0.40 * robust_z2(mv_ref, mq)
            if r_name == "src:GlobalOpenReal":
                global_res, global_maha = zr, zm
            else:
                z_res_all.append(zr)
                z_maha_all.append(zm)
            if r_name == "src:Harmony+TalkVid":
                ht_res, ht_maha = zr, zm

        Z_res_mat = np.stack(z_res_all, axis=-1)   # [N, R]
        Z_maha_mat = np.stack(z_maha_all, axis=-1) # [N, R]

        # Soft-Min across authentic regimes: low if compatible with AT LEAST ONE authentic regime!
        tau = self.tau_min
        R = Z_res_mat.shape[-1]
        softmin_res = -tau * (
            np.log(np.mean(np.exp(np.clip(-Z_res_mat / tau, -25.0, 20.0)), axis=-1) + 1e-12)
        )
        softmin_maha = -tau * (
            np.log(np.mean(np.exp(np.clip(-Z_maha_mat / tau, -25.0, 20.0)), axis=-1) + 1e-12)
        )
        # Blend regime Soft-Min with Harmony+TalkVid/Global manifold continuity
        if ht_res is not None:
            mix_res = 0.65 * softmin_res + 0.35 * ht_res
            mix_maha = 0.65 * softmin_maha + 0.35 * ht_maha
        else:
            mix_res, mix_maha = softmin_res, softmin_maha

        return {
            "mix_res": mix_res,
            "mix_maha": mix_maha,
            "global_res": global_res if global_res is not None else softmin_res,
            "global_maha": global_maha if global_maha is not None else softmin_maha,
            "per_regime_res": Z_res_mat,
            "per_regime_maha": Z_maha_mat,
        }


def fit_prior_anchored_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    prior_tr: Optional[np.ndarray],
    l2_reg: float = 1.0,
    steps: int = 250,
    lr: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """Convex L2-Regularized Balanced Binary Cross-Entropy (optionally MAP-anchored on Zero-Fake prior!)."""
    device = torch.device("cuda:0")
    Xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    pt = torch.from_numpy(prior_tr.astype(np.float32)).to(device) if prior_tr is not None else torch.zeros_like(yt)

    # Class-balanced sample weights so K=4 fake vs 200 real has exact 50/50 gradient mass
    n_pos = max(float((yt == 1).sum().item()), 1.0)
    n_neg = max(float((yt == 0).sum().item()), 1.0)
    w_sample = torch.where(yt == 1, 0.5 / n_pos, 0.5 / n_neg)

    D = Xt.shape[1]
    w = torch.zeros(D, device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    alpha = torch.ones(1, device=device, requires_grad=(prior_tr is not None))

    params = [w, b, alpha] if prior_tr is not None else [w, b]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = (alpha * pt if prior_tr is not None else 0.0) + (Xt @ w) + b
        bce = (F.binary_cross_entropy_with_logits(logits, yt, reduction="none") * w_sample).sum()
        reg = l2_reg * (w.pow(2).sum()) + (0.5 * (alpha - 1.0).pow(2).sum() if prior_tr is not None else 0.0)
        loss = bce + reg
        loss.backward()
        opt.step()

    w_np = w.detach().cpu().numpy()
    b_val = float(b.detach().cpu().item())
    a_val = float(alpha.detach().cpu().item()) if prior_tr is not None else 0.0
    return np.append(w_np, [b_val, a_val]), a_val


def predict_logreg(pack: np.ndarray, X_te: np.ndarray, prior_te: Optional[np.ndarray]) -> np.ndarray:
    w = pack[:-2]
    b = pack[-2]
    a = pack[-1]
    base = a * prior_te if prior_te is not None else 0.0
    return base + (X_te @ w) + b


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    print("==================================================================", flush=True)
    print("[Phase-2] Loading Cached MVP Real + MVAD Real Expansion + Test H5s", flush=True)
    print("==================================================================", flush=True)

    # 1. Load MVP Real (GreatestHits + VGGSound)
    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        zv_r1 = f["z_v"][:]
        pa_r1 = f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))

    # 2. Load Phase-2 MVAD Real Expansion (HarmonySet + TalkVid — 100% Zero-Fake!)
    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        zv_r2 = f["z_v"][:]
        ast_r2 = f["ast32"][:]
        pa_r2 = f["phys_aud"][:]
        src_r2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])

    zv_tr = np.concatenate([zv_r1, zv_r2], axis=0)
    ast_tr = np.concatenate([ast_r1, ast_r2], axis=0)
    pa_tr = np.concatenate([pa_r1, pa_r2], axis=0)
    srcs_tr = np.concatenate([src_r1, src_r2], axis=0)
    del zv_r1, zv_r2, ast_r1, ast_r2, pa_r1, pa_r2

    src_counts = {s: int((srcs_tr == s).sum()) for s in sorted(set(srcs_tr.tolist()))}
    print(f"[Real Corpus] Total={len(srcs_tr)} Zero-Fake clips | Breakdown={src_counts}", flush=True)

    # Strictly disjoint Fit_Real vs Val_Real split stratified across open-world/human real sources
    rng = np.random.default_rng(3072)
    gh_idx = np.where(srcs_tr == "GreatestHits")[0]
    fit_open_parts, val_open_parts = [], []
    for s_name in ["VGGSound", "HarmonySet", "TalkVid"]:
        s_idx = np.where(srcs_tr == s_name)[0]
        s_perm = rng.permutation(s_idx)
        n_v = int(len(s_perm) * 0.20)
        val_open_parts.append(np.sort(s_perm[:n_v]))
        fit_open_parts.append(np.sort(s_perm[n_v:]))

    fit_open_idx = np.sort(np.concatenate(fit_open_parts))
    val_idx = np.sort(np.concatenate(val_open_parts))
    fit_all_idx = np.sort(np.concatenate([gh_idx, fit_open_idx]))
    # Modern UGC-aligned calibration subset inside Val_Real (HarmonySet + TalkVid + 50% VGGSound weight via balanced sampling)
    val_ht_mask_in_val = np.isin(srcs_tr[val_idx], ["HarmonySet", "TalkVid"])
    print(
        f"[Split] Fit_All={len(fit_all_idx)} (GH={len(gh_idx)} + Fit_Open={len(fit_open_idx)}), "
        f"Disjoint Val_Real={len(val_idx)} (Harmony+TalkVid in Val={int(val_ht_mask_in_val.sum())})",
        flush=True,
    )

    tr_sum = extract_rich_world_features(zv_tr, ast_tr, pa_tr)

    # Unsupervised Spherical K-Means on Fit_Open scene+audio static embeddings (0 fake!)
    joint_scene_tr = torch.cat([
        F.normalize(tr_sum["v_static"], dim=-1),
        F.normalize(tr_sum["a_static"], dim=-1),
    ], dim=-1)
    km_centers = spherical_kmeans_real(joint_scene_tr[fit_open_idx], n_clusters=6, seed=3072)

    @torch.no_grad()
    def assign_clusters(v_st: torch.Tensor, a_st: torch.Tensor) -> np.ndarray:
        jn = F.normalize(torch.cat([F.normalize(v_st, dim=-1), F.normalize(a_st, dim=-1)], dim=-1).cuda(), dim=-1)
        return (jn @ km_centers.T).argmax(dim=-1).cpu().numpy()

    clust_tr = assign_clusters(tr_sum["v_static"], tr_sum["a_static"])

    # Fit Multi-Regime Subspace Banks on Fit_Open & Calibrate per-regime on Disjoint Val_Real
    print("[Dir-A] Fitting Multi-Regime Authentic Visual, Acoustic & Joint Co-Occurrence Subspaces...", flush=True)
    vis_bank = MultiRegimeSubspaceBank(
        tr_sum["v_vec"][fit_open_idx], srcs_tr[fit_open_idx], clust_tr[fit_open_idx],
        tr_sum["v_vec"][val_idx], srcs_tr[val_idx], clust_tr[val_idx],
        k_pca=96, tau_min=0.70,
    )
    aud_bank = MultiRegimeSubspaceBank(
        tr_sum["a_vec"][fit_open_idx], srcs_tr[fit_open_idx], clust_tr[fit_open_idx],
        tr_sum["a_vec"][val_idx], srcs_tr[val_idx], clust_tr[val_idx],
        k_pca=96, tau_min=0.70,
    )

    # Joint Cross-Modal Scene-Kinematics-Acoustics Co-Occurrence Bank
    # First compress v_vec (4096->128) and a_vec (3072->128) on Fit_Open, then model joint [v128, a128, pa32, av_sync18] = 306-D!
    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(tr_sum["v_vec"][fit_open_idx].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(tr_sum["a_vec"][fit_open_idx].cuda(), k=128)

        def build_joint_av_vec(s_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            vw = apply_whitener(s_dict["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(s_dict["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, s_dict["pa_vec"], s_dict["av_sync"]], dim=-1)  # [N, 306]

        joint_av_tr = build_joint_av_vec(tr_sum)

    joint_bank = MultiRegimeSubspaceBank(
        joint_av_tr[fit_open_idx], srcs_tr[fit_open_idx], clust_tr[fit_open_idx],
        joint_av_tr[val_idx], srcs_tr[val_idx], clust_tr[val_idx],
        k_pca=64, tau_min=0.75,
    )
    pa_pmod = fit_single_pca_model(tr_sum["pa_vec"][fit_open_idx], k=20)
    pa_rv_ref, pa_mv_ref = eval_single_pca_raw(pa_pmod, tr_sum["pa_vec"][val_idx])

    # Static embedding PCA whitener (for Direction C Static Baseline!)
    with torch.no_grad():
        static_tr = torch.cat([tr_sum["v_static"], tr_sum["a_static"]], dim=-1)  # [N, 1792]
        mu_st, sd_st, P_st = fit_whitener(static_tr[fit_open_idx].cuda(), k=128)

    # 3. Train Upgraded Frozen-Target CausalAVJEPA v3 on All ~4,600 Fit_All Real Clips
    print("[Dir-A] Training Frozen-Target CausalAVJEPA v3 on Expanded Zero-Fake Real Corpus...", flush=True)
    with torch.no_grad():
        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()
        ya_raw_tr = tr_sum["za32"].cuda()
        # Fit target whitener on Fit_Open so studio drumsticks do not skew target mean!
        mu_vt, sd_vt, P_vt = fit_whitener(yv_raw_tr[fit_open_idx].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_raw_tr[fit_open_idx].reshape(-1, 776), k=128)
        yv_tr_w = apply_whitener(yv_raw_tr, mu_vt, sd_vt, P_vt).cpu()
        ya_tr_w = apply_whitener(ya_raw_tr, mu_at, sd_at, P_at).cpu()
        del yv_raw_tr, ya_raw_tr

    model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=320).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 24
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loader = DataLoader(TensorDataset(torch.from_numpy(fit_all_idx)), batch_size=64, shuffle=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for (b_idx_t,) in loader:
            b_idx = b_idx_t.numpy()
            zv_b = torch.from_numpy(zv_tr[b_idx].astype(np.float32)).to(device, non_blocking=True)
            za_b = tr_sum["za32"][b_idx].to(device, non_blocking=True)
            yv_b = yv_tr_w[b_idx].to(device, non_blocking=True)
            ya_b = ya_tr_w[b_idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(zv_b, za_b, yv_b, ya_b)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(out["loss"].item()))
        sched.step()
        if ep in (1, 6, 12, 18, 24):
            print(f"  [Train v3] Epoch {ep:02d}/{epochs} | loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_dir, "causal_av_jepa_v3_weights.pt"))

    @torch.no_grad()
    def infer_neural_world_scores(zv_arr: np.ndarray, za32_t: torch.Tensor) -> Dict[str, np.ndarray]:
        s_v2a_l, s_a2v_l, s_v2v_l = [], [], []
        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = za32_t[i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b)
            dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)
            o = model(zv_b, za_b, yv_b, ya_b)
            s_v2a_l.append(o["s_v2a"].cpu().numpy())
            s_a2v_l.append(o["s_a2v"].cpu().numpy())
            s_v2v_l.append(o["s_v2v"].cpu().numpy())
        return {
            "s_v2a": np.concatenate(s_v2a_l),
            "s_a2v": np.concatenate(s_a2v_l),
            "s_v2v": np.concatenate(s_v2v_l),
        }

    # Score Val_Real first so ALL composite branches have exact zero-median unit-IQR calibration on Val_Real!
    def compute_all_representations_and_scores(
        zv_arr: np.ndarray,
        ast_arr: np.ndarray,
        pa_arr: np.ndarray,
        pre_sum: Optional[Dict[str, torch.Tensor]] = None,
        val_ref_bundle: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        s_d = pre_sum if pre_sum is not None else extract_rich_world_features(zv_arr, ast_arr, pa_arr)
        m_sc = infer_neural_world_scores(zv_arr, s_d["za32"])
        j_vec = build_joint_av_vec(s_d)

        vb = vis_bank.score(s_d["v_vec"])
        ab = aud_bank.score(s_d["a_vec"])
        jb = joint_bank.score(j_vec)
        pa_rq, pa_mq = eval_single_pca_raw(pa_pmod, s_d["pa_vec"])
        pa_res_z = robust_z1(pa_rv_ref, pa_rq)
        pa_maha_z = 0.6 * robust_z1(pa_mv_ref, pa_mq) + 0.4 * robust_z2(pa_mv_ref, pa_mq)

        # Calibrate scalar curvature & neural prediction scores against Val_Real
        ref_cg = s_d["curv_g"] if val_ref_bundle is None else val_ref_bundle["raw_cg"]
        ref_cp = s_d["curv_p"] if val_ref_bundle is None else val_ref_bundle["raw_cp"]
        ref_v2a = m_sc["s_v2a"] if val_ref_bundle is None else val_ref_bundle["raw_v2a"]
        ref_a2v = m_sc["s_a2v"] if val_ref_bundle is None else val_ref_bundle["raw_a2v"]
        ref_v2v = m_sc["s_v2v"] if val_ref_bundle is None else val_ref_bundle["raw_v2v"]
        ref_pre = s_d["av_sync"][:, 1].numpy() if val_ref_bundle is None else val_ref_bundle["raw_pre"]

        z_cg = robust_z1(ref_cg, s_d["curv_g"])
        z_cp = robust_z1(ref_cp, s_d["curv_p"])
        z_v2v = robust_z1(ref_v2v, m_sc["s_v2v"])
        z_v2a = robust_z1(ref_v2a, m_sc["s_v2a"])
        z_a2v = robust_z1(ref_a2v, m_sc["s_a2v"])
        z_pre = robust_z1(ref_pre, s_d["av_sync"][:, 1].numpy())

        # Single-Global Subspace Baseline (Ablation A2: naive pooling without Multi-Regime Bank)
        S_vis_global = 0.45 * vb["global_res"] + 0.25 * vb["global_maha"] + 0.20 * (0.6 * z_cg + 0.4 * z_cp) + 0.10 * z_v2v
        S_aud_global = 0.45 * ab["global_res"] + 0.25 * ab["global_maha"] + 0.15 * pa_res_z + 0.15 * pa_maha_z
        S_cross_global = 0.40 * jb["global_res"] + 0.30 * z_v2a + 0.20 * z_a2v + 0.10 * z_pre
        tau = 1.15
        S_naive_global = tau * np.log(
            np.exp(np.clip(S_vis_global / tau, -8, 22))
            + np.exp(np.clip(S_aud_global / tau, -8, 22))
            + np.exp(np.clip(0.90 * S_cross_global / tau, -8, 22))
        )

        # Multi-Regime Authentic Manifold Branches (Causal AV-JEPA v3!)
        S_vis_raw = 0.50 * vb["mix_res"] + 0.22 * vb["mix_maha"] + 0.18 * (0.6 * z_cg + 0.4 * z_cp) + 0.10 * z_v2v
        S_aud_raw = 0.52 * ab["mix_res"] + 0.23 * ab["mix_maha"] + 0.13 * pa_res_z + 0.12 * pa_maha_z
        S_cross_raw = 0.48 * jb["mix_res"] + 0.15 * jb["mix_maha"] + 0.20 * z_v2a + 0.12 * z_a2v + 0.05 * z_pre

        # Re-standardize the 3 composite branches on UGC-like Val_Real so Soft-OR has exact unit scale across branches!
        if val_ref_bundle is None:
            S_vis = robust_z1(S_vis_raw[val_ht_mask_in_val], S_vis_raw)
            S_aud = robust_z1(S_aud_raw[val_ht_mask_in_val], S_aud_raw)
            S_cross = robust_z1(S_cross_raw[val_ht_mask_in_val], S_cross_raw)
        else:
            S_vis = robust_z1(val_ref_bundle["S_vis_ht"], S_vis_raw)
            S_aud = robust_z1(val_ref_bundle["S_aud_ht"], S_aud_raw)
            S_cross = robust_z1(val_ref_bundle["S_cross_ht"], S_cross_raw)

        S_linear = (S_vis + S_aud + 0.90 * S_cross) / 2.90
        S_soft_or = 0.65 * tau * np.log(
            np.exp(np.clip(S_vis / tau, -8, 22))
            + np.exp(np.clip(S_aud / tau, -8, 22))
            + np.exp(np.clip(0.90 * S_cross / tau, -8, 22))
        ) + 0.35 * S_linear

        # Feature packs for Direction C (Cross-Generator Few-Shot):
        with torch.no_grad():
            st_cat = torch.cat([s_d["v_static"], s_d["a_static"]], dim=-1).cuda()
            phi_static = apply_whitener(st_cat, mu_st, sd_st, P_st).cpu().numpy()  # [N, 128]
            phi_dyn = j_vec.numpy()                                                # [N, 306]

        phi_world = np.column_stack([
            S_vis, S_aud, S_cross, S_soft_or,
            vb["mix_res"], vb["mix_maha"], ab["mix_res"], ab["mix_maha"],
            jb["mix_res"], jb["mix_maha"], pa_res_z, pa_maha_z,
            z_cg, z_cp, z_v2v, z_v2a, z_a2v, z_pre,
            vb["per_regime_res"], ab["per_regime_res"], jb["per_regime_res"],
        ])

        out_b = {
            "S_naive_global": S_naive_global,
            "S_vis": S_vis,
            "S_aud": S_aud,
            "S_cross": S_cross,
            "S_linear": S_linear,
            "S_v3": S_soft_or,
            "phi_static": phi_static,
            "phi_dyn": phi_dyn,
            "phi_full_v3": np.concatenate([phi_world, phi_dyn], axis=-1),
            "active_area": s_d["active_area"],
            "hflf_mean": s_d["hflf_mean"],
            "drr_mean": s_d["drr_mean"],
        }
        if val_ref_bundle is None:
            out_b.update({
                "raw_cg": s_d["curv_g"],
                "raw_cp": s_d["curv_p"],
                "raw_v2a": m_sc["s_v2a"],
                "raw_a2v": m_sc["s_a2v"],
                "raw_v2v": m_sc["s_v2v"],
                "raw_pre": s_d["av_sync"][:, 1].numpy(),
                "S_vis_ht": S_vis_raw[val_ht_mask_in_val],
                "S_aud_ht": S_aud_raw[val_ht_mask_in_val],
                "S_cross_ht": S_cross_raw[val_ht_mask_in_val],
            })
        return out_b

    val_sub_sum = {k: (v[val_idx] if isinstance(v, (torch.Tensor, np.ndarray)) else v) for k, v in tr_sum.items()}
    val_bundle = compute_all_representations_and_scores(
        zv_tr[val_idx], ast_tr[val_idx], pa_tr[val_idx], pre_sum=val_sub_sum, val_ref_bundle=None
    )

    # Free training large arrays before loading test & legacy sets
    del zv_tr, ast_tr, pa_tr

    # Load Official Test & CRF=23 Test
    def load_eval_set(h5_path: str, ast_npy_path: str) -> Dict:
        with h5py.File(h5_path, "r") as f:
            zv = f["z_v"][:]
            pa = f["phys_aud"][:]
            y = f["label"][:]
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        ast = np.load(ast_npy_path)
        b = compute_all_representations_and_scores(zv, ast, pa, pre_sum=None, val_ref_bundle=val_bundle)
        b.update({"y": y, "mods": mods, "srcs": srcs})
        return b

    te_std = load_eval_set(
        os.path.join(feat_dir, "test_mvad.h5"),
        os.path.join(feat_dir, "test_mvad_ast32.npy"),
    )
    te_crf = load_eval_set(
        os.path.join(feat_dir, "test_mvad_crf23.h5"),
        os.path.join(feat_dir, "test_mvad_crf23_ast32.npy"),
    )

    # Load previous v2 report for side-by-side delta comparison
    v2_rep_path = os.path.join(root, "checkpoints", "v2_ast_frozen_target", "v2_mvad_report.json")
    v2_rep = json.load(open(v2_rep_path, "r", encoding="utf-8")) if os.path.exists(v2_rep_path) else {}

    full_report = {"direction_A_zero_fake": {}, "direction_C_few_shot": {}, "direction_B_residual_diagnosis": {}}

    # ==================== EVALUATE DIRECTION A (100% ZERO-FAKE!) ====================
    for tag, eb in [
        ("MVAD Official Test (1,616 clips)", te_std),
        ("MVAD CRF=23 Codec-Matched Stress Test (996 clips)", te_crf),
    ]:
        y, mods, srcs = eb["y"], eb["mods"], eb["srcs"]
        real_m = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", real_m | (mods == "fake_fake")),
            ("R-F (V2A)", real_m | (mods == "real_fake")),
            ("F-R (A2V)", real_m | (mods == "fake_real")),
        ]
        ablations = {
            "A1. Single-Global Real PCA (Naive Pooling w/o Regimes)": eb["S_naive_global"],
            "A2. Multi-Regime Visual World Only (S_vis_v3)": eb["S_vis"],
            "A3. Multi-Regime AudioSet Physical Only (S_aud_v3)": eb["S_aud"],
            "A4. Cross-Modal Joint Subspace + World Predictor (S_cross_v3)": eb["S_cross"],
            "A5. Linear Average (S_vis + S_aud + S_cross)": eb["S_linear"],
            "A6. Full Causal AV-JEPA v3 (Zero-Fake Multi-Regime Soft-OR)": eb["S_v3"],
        }

        rows = []
        sec_json = {"ablations": {}, "per_generator": {}}
        for m_name, sc in ablations.items():
            r = [m_name]
            sec_json["ablations"][m_name] = {}
            for q_lbl, q_m in quads:
                auc, lo, hi = bootstrap_auroc_ci(y[q_m], sc[q_m], n_boot=500)
                ap = compute_binary_metrics(y[q_m], sc[q_m])["ap"]
                sec_json["ablations"][m_name][q_lbl] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)

        print(f"\n==================== [Direction A: 100% Zero-Fake] {tag} ====================", flush=True)
        print(tabulate(rows, headers=["Model / Ablation", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"), flush=True)

        gen_rows = []
        for g in sorted(set(srcs[y == 1])):
            gm = real_m | (srcs == g)
            auc, lo, hi = bootstrap_auroc_ci(y[gm], eb["S_v3"][gm], n_boot=500)
            ap = compute_binary_metrics(y[gm], eb["S_v3"][gm])["ap"]
            mt = str(mods[srcs == g][0])
            nf = int((srcs == g).sum())
            v2_g = v2_rep.get("per_generator", {}).get(g, {}).get("auroc", None) if "Official" in tag else None
            delta_str = f"{auc - v2_g:+.2f} pp" if v2_g is not None else "-"
            sec_json["per_generator"][g] = {
                "modality_type": mt, "n_fake": nf, "v2_auroc": v2_g,
                "v3_auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2),
                "delta_vs_v2": round(auc - v2_g, 2) if v2_g is not None else None,
            }
            gen_rows.append([g, mt, nf, f"{v2_g:.2f}%" if v2_g else "-", f"{auc:.2f}% [{lo:.1f}, {hi:.1f}]", delta_str])

        print(tabulate(gen_rows, headers=["Generator", "Quadrant", "N_Fake", "v2 (GH+VGG)", "v3 (+Harmony+TalkVid)", "Delta"], tablefmt="github"), flush=True)
        key_tag = "official_mvad" if "Official" in tag else "crf23_mvad"
        full_report["direction_A_zero_fake"][key_tag] = sec_json

    # ==================== EVALUATE DIRECTION C (CROSS-GENERATOR FEW-SHOT!) ====================
    print("\n==================================================================", flush=True)
    print("[Direction C] Cross-Generator Few-Shot Curve (MVAD train/ Legacy -> Unseen 2025-2026 Test)", flush=True)
    print("==================================================================", flush=True)

    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_dirC.h5"), "r") as f:
        zv_leg = f["z_v"][:]
        ast_leg = f["ast32"][:]
        pa_leg = f["phys_aud"][:]
        src_leg = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])

    leg_bundle = compute_all_representations_and_scores(zv_leg, ast_leg, pa_leg, pre_sum=None, val_ref_bundle=val_bundle)
    leg_sources = sorted(set(src_leg.tolist()))
    leg_counts = {s: int((src_leg == s).sum()) for s in leg_sources}
    print(f"[Legacy Fake Pool] Total={len(src_leg)} clips | Sources={leg_counts}", flush=True)

    # Standardize phi_full_v3 and phi_dyn using Val_Real mean/std so L2 regularization is isotropic!
    f_full_mu = val_bundle["phi_full_v3"].mean(axis=0, keepdims=True)
    f_full_sd = val_bundle["phi_full_v3"].std(axis=0, keepdims=True) + 1e-3
    f_dyn_mu = val_bundle["phi_dyn"].mean(axis=0, keepdims=True)
    f_dyn_sd = val_bundle["phi_dyn"].std(axis=0, keepdims=True) + 1e-3

    def _norm_f(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        return np.clip((arr - mu) / sd, -8.0, 8.0)

    X_real_st = val_bundle["phi_static"]
    X_real_dy = _norm_f(val_bundle["phi_dyn"], f_dyn_mu, f_dyn_sd)
    X_real_v3 = _norm_f(val_bundle["phi_full_v3"], f_full_mu, f_full_sd)
    P_real_v3 = val_bundle["S_v3"]

    X_leg_st = leg_bundle["phi_static"]
    X_leg_dy = _norm_f(leg_bundle["phi_dyn"], f_dyn_mu, f_dyn_sd)
    X_leg_v3 = _norm_f(leg_bundle["phi_full_v3"], f_full_mu, f_full_sd)
    P_leg_v3 = leg_bundle["S_v3"]

    X_te_st = te_std["phi_static"]
    X_te_dy = _norm_f(te_std["phi_dyn"], f_dyn_mu, f_dyn_sd)
    X_te_v3 = _norm_f(te_std["phi_full_v3"], f_full_mu, f_full_sd)
    P_te_v3 = te_std["S_v3"]

    X_crf_v3 = _norm_f(te_crf["phi_full_v3"], f_full_mu, f_full_sd)
    P_crf_v3 = te_crf["S_v3"]

    y_std, mods_std, srcs_std = te_std["y"], te_std["mods"], te_std["srcs"]
    # 9 Strictly Unseen Generator Families (excluding FoleyCrafter since InternVid+FoleyCrafter is in legacy source!)
    unseen9_mask = (y_std == 0) | (srcs_std != "FoleyCrafter")

    shot_budgets = [0, 4, 8, 16, 32, 64, 128]
    c_rows = []
    dirC_json = {}

    for K in shot_budgets:
        if K == 0:
            auc_all = compute_binary_metrics(y_std, P_te_v3)["auroc"]
            auc_u9 = compute_binary_metrics(y_std[unseen9_mask], P_te_v3[unseen9_mask])["auroc"]
            auc_crf = compute_binary_metrics(te_crf["y"], P_crf_v3)["auroc"]
            dirC_json["K=0 (Zero-Fake)"] = {
                "static_probe_all": None,
                "scratch_dyn_probe_all": None,
                "ours_v3_all": round(auc_all, 2),
                "ours_v3_unseen9": round(auc_u9, 2),
                "ours_v3_crf23": round(auc_crf, 2),
            }
            c_rows.append([
                "K=0 (100% Zero-Fake)", "-", "-",
                f"{auc_all:.2f}%", f"{auc_u9:.2f}%", f"{auc_crf:.2f}%"
            ])
            continue

        per_src_k = max(1, K // len(leg_sources))
        n_seeds = 20
        st_aucs, dy_aucs, v3_aucs, v3_u9_aucs, v3_crf_aucs = [], [], [], [], []
        last_v3_scores_accum = np.zeros_like(P_te_v3, dtype=np.float64)

        # Regularization scales smoothly as 1/sqrt(K) so tiny shots stay anchored to Zero-Fake world prior!
        reg_v3 = 18.0 / math.sqrt(float(K))
        reg_base = 8.0 / math.sqrt(float(K))

        for sd_i in range(n_seeds):
            s_rng = np.random.default_rng(7000 + K * 31 + sd_i)
            chosen_f = []
            for s_name in leg_sources:
                cand = np.where(src_leg == s_name)[0]
                chosen_f.append(s_rng.choice(cand, size=min(per_src_k, len(cand)), replace=False))
            f_idx = np.concatenate(chosen_f)
            # Sample real clips from Val_Real
            n_r_take = min(len(X_real_v3), max(120, K * 4))
            r_idx = s_rng.choice(len(X_real_v3), size=n_r_take, replace=False)

            yk = np.concatenate([np.zeros(len(r_idx)), np.ones(len(f_idx))])

            # 1. Baseline C1: Static Backbone Probe (V-JEPA 2 Mean + AST Mean)
            w_st, _ = fit_prior_anchored_logreg(
                np.concatenate([X_real_st[r_idx], X_leg_st[f_idx]], axis=0),
                yk, prior_tr=None, l2_reg=reg_base,
            )
            sc_st = predict_logreg(w_st, X_te_st, prior_te=None)
            st_aucs.append(compute_binary_metrics(y_std, sc_st)["auroc"])

            # 2. Baseline C2: Spatiotemporal Feature Probe (w/o Zero-Fake World Prior)
            w_dy, _ = fit_prior_anchored_logreg(
                np.concatenate([X_real_dy[r_idx], X_leg_dy[f_idx]], axis=0),
                yk, prior_tr=None, l2_reg=reg_base,
            )
            sc_dy = predict_logreg(w_dy, X_te_dy, prior_te=None)
            dy_aucs.append(compute_binary_metrics(y_std, sc_dy)["auroc"])

            # 3. Ours C3: Prior-Anchored Causal AV-JEPA v3
            w_v3, _ = fit_prior_anchored_logreg(
                np.concatenate([X_real_v3[r_idx], X_leg_v3[f_idx]], axis=0),
                yk,
                prior_tr=np.concatenate([P_real_v3[r_idx], P_leg_v3[f_idx]], axis=0),
                l2_reg=reg_v3,
            )
            sc_v3 = predict_logreg(w_v3, X_te_v3, prior_te=P_te_v3)
            sc_crf = predict_logreg(w_v3, X_crf_v3, prior_te=P_crf_v3)
            v3_aucs.append(compute_binary_metrics(y_std, sc_v3)["auroc"])
            v3_u9_aucs.append(compute_binary_metrics(y_std[unseen9_mask], sc_v3[unseen9_mask])["auroc"])
            v3_crf_aucs.append(compute_binary_metrics(te_crf["y"], sc_crf)["auroc"])
            last_v3_scores_accum += sc_v3 / float(n_seeds)

        dirC_json[f"K={K}"] = {
            "static_probe_all": [round(float(np.mean(st_aucs)), 2), round(float(np.std(st_aucs)), 2)],
            "scratch_dyn_probe_all": [round(float(np.mean(dy_aucs)), 2), round(float(np.std(dy_aucs)), 2)],
            "ours_v3_all": [round(float(np.mean(v3_aucs)), 2), round(float(np.std(v3_aucs)), 2)],
            "ours_v3_unseen9": [round(float(np.mean(v3_u9_aucs)), 2), round(float(np.std(v3_u9_aucs)), 2)],
            "ours_v3_crf23": [round(float(np.mean(v3_crf_aucs)), 2), round(float(np.std(v3_crf_aucs)), 2)],
        }
        if K in (16, 64, 128):
            per_g_k = {}
            for g in sorted(set(srcs_std[y_std == 1])):
                gm = (y_std == 0) | (srcs_std == g)
                per_g_k[g] = round(compute_binary_metrics(y_std[gm], last_v3_scores_accum[gm])["auroc"], 2)
            dirC_json[f"K={K}"]["per_generator_ensemble_mean"] = per_g_k

        c_rows.append([
            f"K={K} ({per_src_k}/src)",
            f"{np.mean(st_aucs):.2f} ± {np.std(st_aucs):.2f}%",
            f"{np.mean(dy_aucs):.2f} ± {np.std(dy_aucs):.2f}%",
            f"{np.mean(v3_aucs):.2f} ± {np.std(v3_aucs):.2f}%",
            f"{np.mean(v3_u9_aucs):.2f} ± {np.std(v3_u9_aucs):.2f}%",
            f"{np.mean(v3_crf_aucs):.2f} ± {np.std(v3_crf_aucs):.2f}%",
        ])

    print(tabulate(
        c_rows,
        headers=[
            "Legacy Fake Shots",
            "Static V-JEPA2+AST",
            "Scratch Dynamics",
            "Ours v3 (All 10 Test)",
            "Ours v3 (9 Unseen Gen)",
            "Ours v3 (CRF=23 Norm)",
        ],
        tablefmt="github",
    ), flush=True)
    full_report["direction_C_few_shot"] = dirC_json

    # ==================== AUTOMATED RESIDUAL BOTTLENECK DIAGNOSTIC (FOR DIRECTION B!) ====================
    print("\n==================================================================", flush=True)
    print("[Residual Bottleneck Diagnostic] Evaluating Need for Direction B (3D Depth / High-Res ROI)", flush=True)
    print("==================================================================", flush=True)

    real_med_thr = float(np.percentile(te_std["S_v3"][y_std == 0], 80))
    fake_m = (y_std == 1)
    fn_mask = fake_m & (te_std["S_v3"] < real_med_thr)
    tp_mask = fake_m & (~fn_mask)

    area_med = float(np.median(te_std["active_area"][fake_m]))
    small_roi_m = fake_m & (te_std["active_area"] < area_med)
    large_roi_m = fake_m & (te_std["active_area"] >= area_med)

    auc_small_roi = compute_binary_metrics(
        np.concatenate([y_std[y_std == 0], y_std[small_roi_m]]),
        np.concatenate([te_std["S_v3"][y_std == 0], te_std["S_v3"][small_roi_m]]),
    )["auroc"]
    auc_large_roi = compute_binary_metrics(
        np.concatenate([y_std[y_std == 0], y_std[large_roi_m]]),
        np.concatenate([te_std["S_v3"][y_std == 0], te_std["S_v3"][large_roi_m]]),
    )["auroc"]

    hardest_gens = sorted(
        [(g, full_report["direction_A_zero_fake"]["official_mvad"]["per_generator"][g]["v3_auroc"]) for g in set(srcs_std[fake_m])],
        key=lambda x: x[1],
    )[:4]

    diag_info = {
        "small_focal_motion_area_auroc": round(auc_small_roi, 2),
        "large_focal_motion_area_auroc": round(auc_large_roi, 2),
        "roi_resolution_gap_pp": round(auc_large_roi - auc_small_roi, 2),
        "fn_mean_active_patch_frac": round(float(te_std["active_area"][fn_mask].mean()), 4),
        "tp_mean_active_patch_frac": round(float(te_std["active_area"][tp_mask].mean()), 4),
        "fn_mean_drr": round(float(te_std["drr_mean"][fn_mask].mean()), 4),
        "tp_mean_drr": round(float(te_std["drr_mean"][tp_mask].mean()), 4),
        "hardest_remaining_generators_zero_fake": hardest_gens,
    }
    full_report["direction_B_residual_diagnosis"] = diag_info
    print(json.dumps(diag_info, indent=2, ensure_ascii=False), flush=True)

    out_json_path = os.path.join(out_dir, "v3_phase2_dirA_dirC_report.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved Full Phase-2 Report] -> {out_json_path}", flush=True)


if __name__ == "__main__":
    main()
