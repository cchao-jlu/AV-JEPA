# -*- coding: utf-8 -*-
"""Priority-2 Complete Upgrade (`Causal AV-JEPA v5` — 100% Zero-Fake):

Upgrades `Causal AV-JEPA v4` along two principled, zero-fake physical axes:
  1. **Motion-Conditioned 3D Parallax Law (`MC-3D`, R^2 = 0.78 on held-out real clips)**:
     - Conditions pixelwise 3D parallax evolution (`log P_3D`), 2nd-order 3D depth warp (`log W_3D`),
       and 8x8 patch depth velocity on frame-independent DINOv2 optical-geometric velocities
       (`||Std_t(Delta g_t)||`, `||Std_t(Delta^2 g_t)||`) and 3D scene relief (`Std(D)`, `||grad D||`,
       `||Lap D||`, `Popout`) via closed-form Ridge regression fit strictly on authentic open-world
       clips (`open_fit`, zero synthetic labels).
     - Cuts tripod-mounted authentic portrait false alarms on `HumoSet_Real` by 7.4x (`70.0% -> 9.5%`
       at `z > 1.5`) while boosting open-world `F-F` and `F-R` detection.

  2. **Multi-Horizon Cross-Modal & Kinematic World Rollout (`Delta t in {125, 250, 500} ms`, `h in {1, 2, 4}`)**:
     - Trains `MultiHorizonCausalAVJEPA` strictly on authentic clips (`0` fake labels) across horizons
       `h in {1, 2, 4}` (`125, 250, 500 ms`) with `SIGReg` anti-collapse regularization and 4-step
       iterative rollout self-consistency.
     - Combines progressive cross-modal rollout surprise (`sav_h1 -> sav_h2 -> sav_h4`), `250/500 ms`
       visual dispersion & ODE smoothness (`sv_h2`, `slope_v41`, `-roll_vs_direct`), multi-horizon
       kinematic/acoustic/3D subspaces, and portrait-gated focal-patch multi-horizon trajectories via
       Softplus-Rectified Euclidean Disjunction (Proposition 3.1, zero intra-branch linear dilution).
"""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.sigreg import SIGRegLoss
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_prior_anchored_logreg,
    fit_single_pca_model,
    predict_logreg,
    robust_z1,
    robust_z2,
)
from scripts.run_surgical_dirB_v4 import (
    FACE_PATCH_IDX,
    SurgicalDualProbeNet,
    build_surgical_dirB_tensors,
)
from scripts.upgrade_v2_ast_and_eval import (
    FrozenTargetCausalAVJEPA,
    apply_whitener,
    fit_whitener,
)


HORIZONS = (1, 2, 4)  # {125 ms, 250 ms, 500 ms} on T_v = 32 (4.0s @ 8Hz latent step grid)


def fast_bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Exact stratified Mann-Whitney bootstrap AUROC & 95% CI (vectorized via bilinear count matrix for N <= 3000)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    s0 = s[y == 0]
    s1 = s[y == 1]
    n0, n1 = len(s0), len(s1)
    if n0 == 0 or n1 == 0:
        return 50.0, 50.0, 50.0
    if n0 * n1 > 2_500_000:
        return bootstrap_auroc_ci(y, s, n_boot=400, seed=seed)

    M = (s1[:, None] > s0[None, :]).astype(np.float64) + 0.5 * (s1[:, None] == s0[None, :]).astype(np.float64)
    auc = float(M.mean() * 100.0)

    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, n1, size=(n_boot, n1))
    i0 = rng.integers(0, n0, size=(n_boot, n0))
    W1 = np.zeros((n_boot, n1), dtype=np.float64)
    W0 = np.zeros((n_boot, n0), dtype=np.float64)
    np.add.at(W1, (np.arange(n_boot)[:, None], i1), 1.0)
    np.add.at(W0, (np.arange(n_boot)[:, None], i0), 1.0)
    boot_aucs = ((W1 @ M) * W0).sum(axis=1) * (100.0 / float(n0 * n1))
    lo, hi = np.percentile(boot_aucs, [2.5, 97.5])
    return auc, float(lo), float(hi)


# =============================================================================
# 1. Multi-Horizon Causal AV-JEPA (`Delta t in {125, 250, 500} ms`)
# =============================================================================
class MultiHorizonCausalAVJEPA(nn.Module):
    """Zero-Fake Multi-Horizon Cross-Modal Physical World Model (`h in {1, 2, 4}`)."""

    def __init__(self, v_dim: int = 128, a_dim: int = 128, d3d_dim: int = 64, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.v_dim = v_dim
        self.a_dim = a_dim
        self.d3d_dim = d3d_dim

        self.v_enc = nn.Sequential(nn.Linear(v_dim * 3, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.a_enc = nn.Sequential(nn.Linear(a_dim * 3, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.d_enc = nn.Sequential(nn.Linear(d3d_dim * 2, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 32, latent_dim) * 0.02)

        def _make_causal_tr(n_layers: int = 3) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=latent_dim, nhead=8, dim_feedforward=latent_dim * 4,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            return nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

        self.vis_dyn = _make_causal_tr(3)
        self.av_dyn = _make_causal_tr(3)
        self.d3d_dyn = _make_causal_tr(2)

        self.v_mu = nn.ModuleDict({str(h): nn.Linear(latent_dim, v_dim) for h in HORIZONS})
        self.v_lv = nn.ModuleDict({str(h): nn.Linear(latent_dim, v_dim) for h in HORIZONS})

        self.v2a_mu = nn.ModuleDict({str(h): nn.Linear(latent_dim, a_dim) for h in HORIZONS})
        self.v2a_lv = nn.ModuleDict({str(h): nn.Linear(latent_dim, a_dim) for h in HORIZONS})

        self.a2v_mu = nn.ModuleDict({str(h): nn.Linear(latent_dim, v_dim) for h in HORIZONS})
        self.a2v_lv = nn.ModuleDict({str(h): nn.Linear(latent_dim, v_dim) for h in HORIZONS})

        self.d_mu = nn.ModuleDict({str(h): nn.Linear(latent_dim, d3d_dim) for h in HORIZONS})
        self.d_lv = nn.ModuleDict({str(h): nn.Linear(latent_dim, d3d_dim) for h in HORIZONS})

        self.lat_step = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim)
        )
        self.sigreg = SIGRegLoss(num_projections=512)

    @staticmethod
    def _hetero_nll(mu: torch.Tensor, lv: torch.Tensor, target: torch.Tensor):
        lv_c = torch.clamp(lv, -4.0, 4.0)
        inv_v = torch.exp(-lv_c)
        sq = (mu - target).pow(2)
        loss = 0.5 * (sq * inv_v + lv_c).mean()
        step_surp = (sq * inv_v).mean(dim=-1)
        raw_mse = sq.mean(dim=(1, 2))
        return loss, step_surp.mean(dim=-1), raw_mse, step_surp

    def forward(self, yv: torch.Tensor, ya: torch.Tensor, yd: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = yv.shape
        dv = torch.zeros_like(yv); dv[:, 1:] = yv[:, 1:] - yv[:, :-1]
        d2v = torch.zeros_like(yv); d2v[:, 1:-1] = yv[:, 2:] - 2 * yv[:, 1:-1] + yv[:, :-2]

        da = torch.zeros_like(ya); da[:, 1:] = ya[:, 1:] - ya[:, :-1]
        d2a = torch.zeros_like(ya); d2a[:, 1:-1] = ya[:, 2:] - 2 * ya[:, 1:-1] + ya[:, :-2]

        dd = torch.zeros_like(yd); dd[:, 1:] = yd[:, 1:] - yd[:, :-1]

        uv = F.layer_norm(self.v_enc(torch.cat([yv, dv, d2v], dim=-1)), (self.latent_dim,))
        ua = F.layer_norm(self.a_enc(torch.cat([ya, da, d2a], dim=-1)), (self.latent_dim,))
        ud = F.layer_norm(self.d_enc(torch.cat([yd, dd], dim=-1)), (self.latent_dim,))

        c_mask = nn.Transformer.generate_square_subsequent_mask(T, device=yv.device)
        hv = self.vis_dyn(uv + self.pos_emb, mask=c_mask)
        hav = self.av_dyn(uv + ua + 0.5 * ud + self.pos_emb, mask=c_mask)
        hd = self.d3d_dyn(ud + 0.5 * uv + self.pos_emb, mask=c_mask)

        total_loss = 0.0
        out: Dict[str, torch.Tensor] = {}
        step_mh_acc = torch.zeros(B, T, device=yv.device)

        for h in HORIZONS:
            hk = str(h)
            tgt_v = (yv[:, h:] - 0.5 * yv[:, :-h]).detach()
            tgt_a = ya[:, h:].detach()
            tgt_d = (yd[:, h:] - 0.5 * yd[:, :-h]).detach()

            lv_h, sv_h, msev_h, st_v = self._hetero_nll(self.v_mu[hk](hv[:, :-h]), self.v_lv[hk](hv[:, :-h]), tgt_v)
            lv2a_h, sv2a_h, _, st_v2a = self._hetero_nll(self.v2a_mu[hk](hav[:, :-h]), self.v2a_lv[hk](hav[:, :-h]), tgt_a)
            la2v_h, sa2v_h, _, st_a2v = self._hetero_nll(self.a2v_mu[hk](hav[:, :-h]), self.a2v_lv[hk](hav[:, :-h]), tgt_v)
            ld_h, sd_h, msed_h, st_d = self._hetero_nll(self.d_mu[hk](hd[:, :-h]), self.d_lv[hk](hd[:, :-h]), tgt_d)

            total_loss = total_loss + lv_h + 0.7 * (lv2a_h + la2v_h) + 0.6 * ld_h
            out[f"sv_h{h}"] = sv_h.detach()
            out[f"msev_h{h}"] = msev_h.detach()
            out[f"sav_h{h}"] = (0.5 * sv2a_h + 0.5 * sa2v_h).detach()
            out[f"sd_h{h}"] = sd_h.detach()
            out[f"msed_h{h}"] = msed_h.detach()

            st_comb = 0.40 * st_v + 0.45 * (0.5 * st_v2a + 0.5 * st_a2v) + 0.15 * st_d
            step_mh_acc[:, h:] = step_mh_acc[:, h:] + st_comb.detach() / 3.0

        h_roll = hv[:, :-4]
        for _ in range(4):
            h_roll = h_roll + 0.5 * self.lat_step(h_roll)
        pred_roll4 = self.v_mu["4"](h_roll)
        tgt_v4 = (yv[:, 4:] - 0.5 * yv[:, :-4]).detach()
        roll_err = (pred_roll4 - tgt_v4).pow(2).mean(dim=(1, 2))
        roll_vs_direct = (pred_roll4 - self.v_mu["4"](hv[:, :-4]).detach()).pow(2).mean(dim=(1, 2))
        total_loss = total_loss + 0.4 * roll_err.mean() + 0.05 * (self.sigreg(uv) + self.sigreg(ua))

        out["loss"] = total_loss
        out["roll4_err"] = roll_err.detach()
        out["roll_vs_direct"] = roll_vs_direct.detach()
        out["step_mh"] = step_mh_acc.detach()
        return out


# =============================================================================
# 2. Motion-Conditioned 3D Parallax (`R^2 = 0.78`) & Multi-Horizon Tensors
# =============================================================================
@torch.no_grad()
def extract_mc3d_and_multihorizon_v5(
    zv_np: np.ndarray,
    ast_np: np.ndarray,
    pa_np: np.ndarray,
    b_pack: Dict[str, np.ndarray],
    bs: int = 256,
) -> Dict[str, np.ndarray | torch.Tensor]:
    """Extract:
      (A) Frame-independent DINOv2-conditioned 3D Parallax Law covariates (`mc_X`, `mc_Y`);
      (B) Global + Focal Multi-Horizon (`{125, 250, 500} ms`) visual, acoustic, and 3D trajectories.
    """
    face_idx_t = torch.tensor(FACE_PATCH_IDX, device="cuda", dtype=torch.long)

    mh_gv_l, mh_fv_l, mh_a_l, mh_d_l, mh_scal_l = [], [], [], [], []
    mc_X_l, mc_Y_l, mc_aux_l = [], [], []

    N = zv_np.shape[0]
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()                # [B, 32, 64, 1024]
        ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()              # [B, 32, 768]
        pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()                # [B, 200, 8]
        dg = torch.from_numpy(b_pack["d_grid"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 64]
        dp = torch.from_numpy(b_pack["d_phys"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 12]
        dl = torch.from_numpy(b_pack["d_lat_vec"][i : i + bs].astype(np.float32)).cuda()  # [B, 1536]
        B = zv.shape[0]

        vg = zv.mean(dim=2)                                                               # [B, 32, 1024]
        pa32 = F.adaptive_avg_pool1d(pa.transpose(1, 2), 32).transpose(1, 2)              # [B, 32, 8]

        # Global & Focal Multi-Horizon Visual Displacements ({125, 250, 500} ms)
        dv1 = zv[:, 1:] - zv[:, :-1]
        dv2 = zv[:, 2:] - zv[:, :-2]
        dv4 = zv[:, 4:] - zv[:, :-4]
        patch_v1 = dv1.norm(dim=-1)                                                       # [B, 31, 64]
        top8_idx = torch.topk(patch_v1.mean(dim=1), k=8, dim=-1).indices                  # [B, 8]
        zv_focal = torch.gather(zv, dim=2, index=top8_idx.view(B, 1, 8, 1).expand(B, 32, 8, 1024)).mean(dim=2)

        mh_gv = torch.cat([
            (vg[:, 1:] - vg[:, :-1]).std(dim=1),
            (vg[:, 2:] - vg[:, :-2]).std(dim=1),
            (vg[:, 4:] - vg[:, :-4]).std(dim=1),
        ], dim=-1)                                                                        # [B, 3072]

        mh_fv = torch.cat([
            (zv_focal[:, 1:] - zv_focal[:, :-1]).std(dim=1),
            (zv_focal[:, 2:] - zv_focal[:, :-2]).std(dim=1),
            (zv_focal[:, 4:] - zv_focal[:, :-4]).std(dim=1),
        ], dim=-1)                                                                        # [B, 3072]

        da1, da2, da4 = ast[:, 1:] - ast[:, :-1], ast[:, 2:] - ast[:, :-2], ast[:, 4:] - ast[:, :-4]
        mh_a = torch.cat([
            da1.std(dim=1), da2.std(dim=1), da4.std(dim=1),
            (pa32[:, 2:] - pa32[:, :-2]).std(dim=1),
            (pa32[:, 4:] - pa32[:, :-4]).std(dim=1),
        ], dim=-1)                                                                        # [B, 2320]

        d3_cat = torch.cat([dg, dp], dim=-1)                                              # [B, 32, 76]
        mh_d = torch.cat([
            (d3_cat[:, 1:] - d3_cat[:, :-1]).std(dim=1),
            (d3_cat[:, 2:] - d3_cat[:, :-2]).std(dim=1),
            (d3_cat[:, 4:] - d3_cat[:, :-4]).std(dim=1),
        ], dim=-1)                                                                        # [B, 228]

        # Multi-Horizon Ballistic Scaling Ratios (250ms/125ms & 500ms/125ms)
        nv1 = patch_v1.mean(dim=(1, 2)) + 1e-4
        nv2 = dv2.norm(dim=-1).mean(dim=(1, 2)) + 1e-4
        nv4 = dv4.norm(dim=-1).mean(dim=(1, 2)) + 1e-4
        curv1 = (zv[:, 2:] - 2.0 * zv[:, 1:-1] + zv[:, :-2]).norm(dim=-1).mean(dim=(1, 2)) + 1e-4
        curv2 = (zv[:, 4:] - 2.0 * zv[:, 2:-2] + zv[:, :-4]).norm(dim=-1).mean(dim=(1, 2)) + 1e-4
        curv4 = (zv[:, 8:] - 2.0 * zv[:, 4:-4] + zv[:, :-8]).norm(dim=-1).mean(dim=(1, 2)) + 1e-4
        mh_scal = torch.stack([
            torch.log(nv2 / nv1), torch.log(nv4 / nv1),
            torch.log(curv2 / curv1), torch.log(curv4 / curv1),
            torch.log((da4.norm(dim=-1).mean(dim=1) + 1e-4) / (da1.norm(dim=-1).mean(dim=1) + 1e-4)),
        ], dim=-1)                                                                        # [B, 5]

        # Frame-Independent DINOv2 Motion -> 3D Parallax Physical Expectation Law (`R^2 = 0.78`)
        v_opt1 = torch.log(dl[:, 768:1152].norm(dim=-1) + 1e-4)
        v_opt2 = torch.log(dl[:, 1152:1536].norm(dim=-1) + 1e-4)
        sp_disp = torch.log(dl[:, 384:768].norm(dim=-1) + 1e-4)
        d_std = dp[:, :, 5].mean(dim=1)
        d_grad = dp[:, :, 6].mean(dim=1)
        d_lap = dp[:, :, 8].mean(dim=1)
        d_pop = dp[:, :, 9].mean(dim=1)
        d_pop_sd = dp[:, :, 9].std(dim=1)

        mc_X = torch.stack([v_opt1, v_opt2, sp_disp, d_std, d_grad, d_lap, d_pop, d_pop_sd], dim=-1)

        pd1 = (dg[:, 1:] - dg[:, :-1]).abs()
        log_flick = torch.log(dp[:, :, 10].mean(dim=1) + 1e-4)
        log_warp = torch.log(dp[:, :, 11].mean(dim=1) + 1e-4)
        log_dg1 = torch.log(pd1.mean(dim=(1, 2)) + 1e-4)
        mc_Y = torch.stack([log_flick, log_warp, log_dg1], dim=-1)

        # Voiced portrait indicator & active focal-patch 3D-to-2D articulation ratio
        voiced_ratio = (pa[:, :, 0] > -35.0).float().mean(dim=1)
        top8_v = torch.gather(patch_v1, dim=2, index=top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        top8_d = torch.gather(pd1, dim=2, index=top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        act_d_over_v = torch.log((top8_d + 1e-4) / (top8_v + 1e-3))
        fg_v = patch_v1[:, :, face_idx_t].mean(dim=(1, 2))
        fg_d = pd1[:, :, face_idx_t].mean(dim=(1, 2))
        fg_d_over_v = torch.log((fg_d + 1e-4) / (fg_v + 1e-3))
        mc_aux = torch.stack([d_pop, voiced_ratio, act_d_over_v, fg_d_over_v], dim=-1)

        mh_gv_l.append(mh_gv.cpu())
        mh_fv_l.append(mh_fv.cpu())
        mh_a_l.append(mh_a.cpu())
        mh_d_l.append(mh_d.cpu())
        mh_scal_l.append(mh_scal.cpu())
        mc_X_l.append(mc_X.cpu().numpy())
        mc_Y_l.append(mc_Y.cpu().numpy())
        mc_aux_l.append(mc_aux.cpu().numpy())

    return {
        "mh_gv": torch.cat(mh_gv_l, dim=0),
        "mh_fv": torch.cat(mh_fv_l, dim=0),
        "mh_a": torch.cat(mh_a_l, dim=0),
        "mh_d": torch.cat(mh_d_l, dim=0),
        "mh_scal": torch.cat(mh_scal_l, dim=0),
        "mc_X": np.concatenate(mc_X_l, axis=0),
        "mc_Y": np.concatenate(mc_Y_l, axis=0),
        "mc_aux": np.concatenate(mc_aux_l, axis=0),
    }


def fit_ridge_np(X: np.ndarray, Y: np.ndarray, alpha: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-5
    Xn = (X - mu) / sd
    Xb = np.concatenate([Xn, np.ones((Xn.shape[0], 1), dtype=Xn.dtype)], axis=1)
    reg = alpha * np.eye(Xb.shape[1], dtype=Xn.dtype)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
    return mu, sd, W


def predict_ridge_np(X: np.ndarray, model_tup: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    mu, sd, W = model_tup
    Xn = (X - mu) / sd
    Xb = np.concatenate([Xn, np.ones((Xn.shape[0], 1), dtype=Xn.dtype)], axis=1)
    return Xb @ W


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main() -> None:
    t_start = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v5_priority2_mc3d_mh")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    device = torch.device("cuda:0")

    torch.manual_seed(3072)
    np.random.seed(3072)

    print("==================================================================", flush=True)
    print("[Causal AV-JEPA v5] Loading Cached Authentic Real Corpus (0 Fake!)", flush=True)
    print("==================================================================", flush=True)

    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        zv_r1, pa_r1 = f["z_v"][:], f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))
    b_r1 = dict(np.load(os.path.join(feat_dir, "train_real_surgical_dirB.npz")))

    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        hm_m = (src_p2 == "HarmonySet")
        zv_hm, ast_hm, pa_hm, src_hm = f["z_v"][hm_m], f["ast32"][hm_m], f["phys_aud"][hm_m], src_p2[hm_m]
    b_hm = dict(np.load(os.path.join(feat_dir, "harmony_real_surgical_dirB.npz")))

    zv_tr = np.concatenate([zv_r1, zv_hm], axis=0)
    ast_tr = np.concatenate([ast_r1, ast_hm], axis=0)
    pa_tr = np.concatenate([pa_r1, pa_hm], axis=0)
    srcs_tr = np.concatenate([src_r1, src_hm], axis=0)
    b_tr = {k: np.concatenate([b_r1[k], b_hm[k]], axis=0) for k in b_r1.keys()}
    del zv_r1, zv_hm, ast_r1, ast_hm, pa_r1, pa_hm, b_r1, b_hm

    rng = np.random.default_rng(3072)
    vg_perm = rng.permutation(np.where(srcs_tr == "VGGSound")[0])
    hm_perm = rng.permutation(np.where(srcs_tr == "HarmonySet")[0])
    hm_val, hm_fit = np.sort(hm_perm[:300]), np.sort(hm_perm[300:])
    vg_val, vg_fit = np.sort(vg_perm[:300]), np.sort(vg_perm[300:])
    open_fit = np.sort(np.concatenate([hm_fit, vg_fit]))
    open_val = np.sort(np.concatenate([hm_val, vg_val]))

    tr_sum = extract_rich_world_features(zv_tr, ast_tr, pa_tr)
    tr_b = build_surgical_dirB_tensors(zv_tr, ast_tr, pa_tr, b_tr)
    tr_v5 = extract_mc3d_and_multihorizon_v5(zv_tr, ast_tr, pa_tr, b_tr)

    # Fit Base v4 + New v5 Multi-Horizon Authentic Subspaces strictly on real splits (`hm_fit`, `open_fit`)
    pv_hm = fit_single_pca_model(tr_sum["v_vec"][hm_fit], k=128)
    pa_hm = fit_single_pca_model(tr_sum["a_vec"][hm_fit], k=128)
    pv_op = fit_single_pca_model(tr_sum["v_vec"][open_fit], k=128)
    pa_op = fit_single_pca_model(tr_sum["a_vec"][open_fit], k=128)
    ppa_hm = fit_single_pca_model(tr_sum["pa_vec"][hm_fit], k=20)
    pd_lat_hm = fit_single_pca_model(tr_b["d_lat_vec"][hm_fit], k=128)
    pd_lat_op = fit_single_pca_model(tr_b["d_lat_vec"][open_fit], k=128)
    pw2v_hm = fit_single_pca_model(tr_b["w2v_vec"][hm_fit], k=128)
    pw2v_op = fit_single_pca_model(tr_b["w2v_vec"][open_fit], k=128)

    # Multi-Horizon (`{125, 250, 500} ms`) Authentic Trajectory Subspaces!
    pmhgv_hm = fit_single_pca_model(tr_v5["mh_gv"][hm_fit], k=128)
    pmhgv_op = fit_single_pca_model(tr_v5["mh_gv"][open_fit], k=128)
    pmhfv_hm = fit_single_pca_model(tr_v5["mh_fv"][hm_fit], k=128)
    pmha_hm = fit_single_pca_model(tr_v5["mh_a"][hm_fit], k=128)
    pmhd_hm = fit_single_pca_model(tr_v5["mh_d"][hm_fit], k=64)

    # Fit Zero-Fake Motion-Conditioned 3D Parallax Law on `open_fit` (R^2 = 0.78 on `hm_val`!)
    mc3d_ridge = fit_ridge_np(tr_v5["mc_X"][open_fit], tr_v5["mc_Y"][open_fit], alpha=10.0)
    yh_val_mc = predict_ridge_np(tr_v5["mc_X"][hm_val], mc3d_ridge)
    yt_val_mc = tr_v5["mc_Y"][hm_val]
    r2_mc = 1.0 - ((yt_val_mc - yh_val_mc) ** 2).sum(axis=0) / (((yt_val_mc - yt_val_mc.mean(axis=0)) ** 2).sum(axis=0) + 1e-6)
    print(f"[MC-3D Physical Law R^2 on Held-Out Real hm_val] log_flicker={r2_mc[0]:.4f}, log_warp={r2_mc[1]:.4f}, log_dg1={r2_mc[2]:.4f}", flush=True)

    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(tr_sum["v_vec"][open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(tr_sum["a_vec"][open_fit].cuda(), k=128)
        mu_dl, sd_dl, P_dl = fit_whitener(tr_b["d_lat_vec"][open_fit].cuda(), k=96)
        mu_st, sd_st, P_st = fit_whitener(torch.cat([tr_sum["v_static"][open_fit], tr_sum["a_static"][open_fit]], dim=-1).cuda(), k=128)

        def make_v3_joint(sd_d):
            vw = apply_whitener(sd_d["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)

        def make_3d_joint(sb_d, sd_d):
            dlw = apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64]
            return torch.cat([dlw, sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], aw], dim=-1)

        joint_tr = make_v3_joint(tr_sum)
        j3d_tr = make_3d_joint(tr_b, tr_sum)
        pj_hm = fit_single_pca_model(joint_tr[hm_fit], k=80)
        pj3d_hm = fit_single_pca_model(j3d_tr[hm_fit], k=72)

        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()
        ya_raw_tr = tr_sum["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_raw_tr[open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_raw_tr[open_fit].reshape(-1, 776), k=128)

        mu_d3t, sd_d3t, P_d3t = fit_whitener(tr_b["d3d_raw"][open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(tr_b["a32_raw"][open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(tr_b["v50_raw"][open_fit].cuda().reshape(-1, 108), k=64)
        xd3_mu = tr_b["x_d3d"][open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = tr_b["x_d3d"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = tr_b["x_a50"][open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = tr_b["x_a50"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

        st_open_fit = F.normalize(
            torch.cat([F.normalize(tr_sum["v_static"][open_fit], dim=-1), F.normalize(tr_sum["a_static"][open_fit], dim=-1)], dim=-1).cuda(),
            dim=-1,
        )
        st_hm_val = F.normalize(
            torch.cat([F.normalize(tr_sum["v_static"][hm_val], dim=-1), F.normalize(tr_sum["a_static"][hm_val], dim=-1)], dim=-1).cuda(),
            dim=-1,
        )
        ref_knn_val = (1.0 - torch.topk(st_hm_val @ st_open_fit.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

        yv_w_fit = apply_whitener(yv_raw_tr[open_fit], mu_vt, sd_vt, P_vt).cpu()
        ya_w_fit = apply_whitener(ya_raw_tr[open_fit], mu_at, sd_at, P_at).cpu()
        yd_w_fit = apply_whitener(tr_b["d3d_raw"][open_fit].cuda(), mu_d3t, sd_d3t, P_d3t).cpu()
        del yv_raw_tr, ya_raw_tr

    mh_ckpt = os.path.join(out_dir, "multihorizon_av_jepa_v5.pt")
    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    if os.path.exists(mh_ckpt):
        mh_model.load_state_dict(torch.load(mh_ckpt, map_location=device))
        print(f"[MH-WorldModel] Loaded cached zero-fake checkpoint {mh_ckpt}", flush=True)
    else:
        dl_mh = DataLoader(TensorDataset(yv_w_fit, ya_w_fit, yd_w_fit), batch_size=64, shuffle=True)
        opt = torch.optim.AdamW(mh_model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)
        mh_model.train()
        for _ in range(28):
            for yvb, yab, ydb in dl_mh:
                opt.zero_grad(set_to_none=True)
                out_m = mh_model(yvb.to(device), yab.to(device), ydb.to(device))
                out_m["loss"].backward()
                torch.nn.utils.clip_grad_norm_(mh_model.parameters(), 1.0)
                opt.step()
            sched.step()
        torch.save(mh_model.state_dict(), mh_ckpt)
    mh_model.eval()

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "causal_av_jepa_v3_openworld.pt"), map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v4_surgical_dirB", "surgical_dual_probe_v4.pt"), map_location=device))
    probe_net.eval()

    @torch.no_grad()
    def infer_all_neural_v5(zv_arr: np.ndarray, sd: Dict[str, torch.Tensor], sb: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        acc: Dict[str, List[np.ndarray]] = {}
        def _push(k: str, v: np.ndarray):
            acc.setdefault(k, []).append(v)

        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = sd["za32"][i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b)
            dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)
            yd_b = apply_whitener(sb["d3d_raw"][i : i + 64].to(device), mu_d3t, sd_d3t, P_d3t)

            B, T, _, _ = zv_b.shape
            dz4 = torch.zeros_like(zv_b); dz4[:, 1:] = zv_b[:, 1:] - zv_b[:, :-1]; dz4[:, 0] = dz4[:, 1]
            d2z4 = torch.zeros_like(zv_b); d2z4[:, 1:-1] = zv_b[:, 2:] - 2 * zv_b[:, 1:-1] + zv_b[:, :-2]
            vs = v3_model.v_state_enc(zv_b)
            vk = v3_model.v_kin_enc(torch.cat([dz4, d2z4], dim=-1))
            ac = F.layer_norm(v3_model.a_ctx_enc(za_b), (v3_model.latent_dim,))
            vg_l = F.layer_norm(vs.mean(dim=2), (v3_model.latent_dim,))
            da = torch.zeros_like(ac); da[:, 1:] = ac[:, 1:] - ac[:, :-1]
            attn = F.softmax((v3_model.q_proj(ac + da).unsqueeze(2) * v3_model.k_proj(vs + vk)).sum(-1) / math.sqrt(v3_model.latent_dim), dim=-1)
            vc = F.layer_norm((attn.unsqueeze(-1) * v3_model.v_proj(vk + vs)).sum(2), (v3_model.latent_dim,))

            hv2a = v3_model.v2a_net(vg_l + vc + v3_model.pos_emb)
            lv_v2a = torch.clamp(v3_model.v2a_logvar(hv2a), -4.0, 4.0)
            st_v2a = ((v3_model.v2a_mu(hv2a) - ya_b).pow(2) * torch.exp(-lv_v2a)).mean(dim=-1)

            ha2v = v3_model.a2v_net(ac + v3_model.pos_emb)
            lv_a2v = torch.clamp(v3_model.a2v_logvar(ha2v), -4.0, 4.0)
            st_a2v = ((v3_model.a2v_mu(ha2v) - yv_b).pow(2) * torch.exp(-lv_a2v)).mean(dim=-1)

            cm = nn.Transformer.generate_square_subsequent_mask(T - 1, device=device)
            hv2v = v3_model.v2v_net(vg_l[:, :-1] + vc[:, :-1] + v3_model.pos_emb[:, :-1], mask=cm)
            lv_v2v = torch.clamp(v3_model.v2v_logvar(hv2v), -4.0, 4.0)
            st_v2v_sub = ((v3_model.v2v_mu(hv2v) - yv_b[:, 1:]).pow(2) * torch.exp(-lv_v2v)).mean(dim=-1)
            st_v2v = F.pad(st_v2v_sub, (1, 0), mode="replicate")

            v_step_kin = d2z4.norm(dim=-1).mean(dim=-1) + 0.5 * st_v2v
            da_raw = torch.zeros_like(za_b); da_raw[:, 1:] = za_b[:, 1:] - za_b[:, :-1]
            d2a_raw = torch.zeros_like(za_b); d2a_raw[:, 1:-1] = za_b[:, 2:] - 2 * za_b[:, 1:-1] + za_b[:, :-2]
            a_step_kin = d2a_raw.norm(dim=-1) + 0.5 * da_raw.norm(dim=-1)

            _push("s_v2a", st_v2a.mean(-1).cpu().numpy())
            _push("s_a2v", st_a2v.mean(-1).cpu().numpy())
            _push("s_v2v", st_v2v_sub.mean(-1).cpu().numpy())
            _push("step_cross", (0.55 * st_v2a + 0.45 * st_a2v).cpu().numpy())
            _push("step_vis", v_step_kin.cpu().numpy())
            _push("step_aud", a_step_kin.cpu().numpy())

            xd = ((sb["x_d3d"][i : i + 64] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb["a32_raw"][i : i + 64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb["x_a50"][i : i + 64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb["v50_raw"][i : i + 64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd_b, ya3, xa5, yv5)
            _push("s_d2a", ob["s_d2a"].cpu().numpy())
            _push("s_p50", ob["s_p50"].cpu().numpy())

            om = mh_model(yv_b, ya_b, yd_b)
            for h in HORIZONS:
                _push(f"sv_h{h}", om[f"sv_h{h}"].cpu().numpy())
                _push(f"msev_h{h}", om[f"msev_h{h}"].cpu().numpy())
                _push(f"sav_h{h}", om[f"sav_h{h}"].cpu().numpy())
                _push(f"sd_h{h}", om[f"sd_h{h}"].cpu().numpy())
                _push(f"msed_h{h}", om[f"msed_h{h}"].cpu().numpy())
            _push("roll4_err", om["roll4_err"].cpu().numpy())
            _push("roll_vs_direct", om["roll_vs_direct"].cpu().numpy())
            _push("step_mh", om["step_mh"].cpu().numpy())

        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    # -------------------------------------------------------------------------
    # Zero-Fake Calibration Statistics on Held-Out Real (`hm_val` & `open_val`)
    # -------------------------------------------------------------------------
    rv_vhm, mv_vhm = eval_single_pca_raw(pv_hm, tr_sum["v_vec"][hm_val])
    rv_vop, _ = eval_single_pca_raw(pv_op, tr_sum["v_vec"][open_val])
    rv_ahm, mv_ahm = eval_single_pca_raw(pa_hm, tr_sum["a_vec"][hm_val])
    rv_aop, _ = eval_single_pca_raw(pa_op, tr_sum["a_vec"][open_val])
    rv_pa, _ = eval_single_pca_raw(ppa_hm, tr_sum["pa_vec"][hm_val])
    rv_jhm, _ = eval_single_pca_raw(pj_hm, joint_tr[hm_val])
    rv_dlhm, _ = eval_single_pca_raw(pd_lat_hm, tr_b["d_lat_vec"][hm_val])
    rv_dlop, _ = eval_single_pca_raw(pd_lat_op, tr_b["d_lat_vec"][open_val])
    rv_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d_tr[hm_val])
    rv_w2vhm, mv_w2vhm = eval_single_pca_raw(pw2v_hm, tr_b["w2v_vec"][hm_val])
    rv_w2vop, _ = eval_single_pca_raw(pw2v_op, tr_b["w2v_vec"][open_val])

    rv_mhgv_hm, mv_mhgv_hm = eval_single_pca_raw(pmhgv_hm, tr_v5["mh_gv"][hm_val])
    rv_mhgv_op, _ = eval_single_pca_raw(pmhgv_op, tr_v5["mh_gv"][open_val])
    rv_mhfv_hm, mv_mhfv_hm = eval_single_pca_raw(pmhfv_hm, tr_v5["mh_fv"][hm_val])
    rv_mha_hm, _ = eval_single_pca_raw(pmha_hm, tr_v5["mh_a"][hm_val])
    rv_mhd_hm, _ = eval_single_pca_raw(pmhd_hm, tr_v5["mh_d"][hm_val])

    val_ns = infer_all_neural_v5(
        zv_tr[hm_val],
        {k: (v[hm_val] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in tr_sum.items()},
        {k: v[hm_val] for k, v in tr_b.items()},
    )
    ref_cg, ref_cp = tr_sum["curv_g"][hm_val], tr_sum["curv_p"][hm_val]
    ref_pre = tr_sum["av_sync"][hm_val, 1].numpy()
    ref_vd_coh = tr_b["d_av_sync"][hm_val, 7].numpy()
    ref_parallax = tr_b["d_av_sync"][hm_val, 12].numpy()
    ref_warp = tr_b["d_av_sync"][hm_val, 13].numpy()
    ref_periph_v = tr_b["bio_50hz"][hm_val, 14].numpy()
    ref_sharp50 = tr_b["bio_50hz"][hm_val, 8].numpy()

    ref_mc_res = yh_val_mc - yt_val_mc
    ref_dpop = tr_v5["mc_aux"][hm_val, 0]
    ref_act_dov = tr_v5["mc_aux"][hm_val, 2]
    ref_fg_dov = tr_v5["mc_aux"][hm_val, 3]

    ref_mh_av = 0.20 * val_ns["sav_h1"] + 0.35 * val_ns["sav_h2"] + 0.45 * val_ns["sav_h4"]
    ref_mh_vis = 0.35 * val_ns["sv_h1"] + 0.65 * val_ns["sv_h2"]
    ref_slope_v41 = np.log((val_ns["msev_h4"] + 1e-4) / (val_ns["msev_h1"] + 1e-4))
    ref_disp41 = tr_v5["mh_scal"][hm_val, 1].numpy()

    def score_all_versions(
        zv_arr: np.ndarray, ast_arr: np.ndarray, pa_arr: np.ndarray, b_pack: Dict[str, np.ndarray],
        pre_sum=None, pre_b=None, pre_v5=None,
    ) -> Dict[str, np.ndarray]:
        sd = pre_sum if pre_sum is not None else extract_rich_world_features(zv_arr, ast_arr, pa_arr)
        sb = pre_b if pre_b is not None else build_surgical_dirB_tensors(zv_arr, ast_arr, pa_arr, b_pack)
        sv5 = pre_v5 if pre_v5 is not None else extract_mc3d_and_multihorizon_v5(zv_arr, ast_arr, pa_arr, b_pack)
        ns = infer_all_neural_v5(zv_arr, sd, sb)

        jv = make_v3_joint(sd)
        j3d = make_3d_joint(sb, sd)

        rt_vhm, mt_vhm = eval_single_pca_raw(pv_hm, sd["v_vec"])
        rt_vop, _ = eval_single_pca_raw(pv_op, sd["v_vec"])
        rt_ahm, mt_ahm = eval_single_pca_raw(pa_hm, sd["a_vec"])
        rt_aop, _ = eval_single_pca_raw(pa_op, sd["a_vec"])
        rt_pa, _ = eval_single_pca_raw(ppa_hm, sd["pa_vec"])
        rt_jhm, _ = eval_single_pca_raw(pj_hm, jv)

        S_vis_v3 = (
            0.44 * robust_z1(rv_vhm, rt_vhm)
            + 0.18 * robust_z1(rv_vop, rt_vop)
            + 0.18 * robust_z2(mv_vhm, mt_vhm)
            + 0.14 * (0.6 * robust_z1(ref_cg, sd["curv_g"]) + 0.4 * robust_z1(ref_cp, sd["curv_p"]))
            + 0.06 * robust_z1(val_ns["s_v2v"], ns["s_v2v"])
        )
        S_aud_v3 = (
            0.52 * robust_z1(rv_ahm, rt_ahm)
            + 0.20 * robust_z1(rv_aop, rt_aop)
            + 0.16 * robust_z1(rv_pa, rt_pa)
            + 0.12 * robust_z2(mv_ahm, mt_ahm)
        )
        S_cross_v3 = (
            0.55 * robust_z1(rv_jhm, rt_jhm)
            + 0.22 * robust_z1(val_ns["s_v2a"], ns["s_v2a"])
            + 0.15 * robust_z1(val_ns["s_a2v"], ns["s_a2v"])
            + 0.08 * robust_z1(ref_pre, sd["av_sync"][:, 1].numpy())
        )
        S_v3 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
        )

        # --- Base v4 Components ---
        rt_dlhm, _ = eval_single_pca_raw(pd_lat_hm, sb["d_lat_vec"])
        rt_dlop, _ = eval_single_pca_raw(pd_lat_op, sb["d_lat_vec"])
        rt_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d)
        z_dlhm = robust_z1(rv_dlhm, rt_dlhm)
        z_dlop = robust_z1(rv_dlop, rt_dlop)
        z_j3d = robust_z1(rv_j3d, rt_j3d)
        z_d2a = robust_z1(val_ns["s_d2a"], ns["s_d2a"])

        z_par_uncond = (
            0.45 * robust_z1(-ref_parallax, -sb["d_av_sync"][:, 12].numpy())
            + 0.30 * robust_z1(-ref_warp, -sb["d_av_sync"][:, 13].numpy())
            + 0.25 * robust_z1(-ref_vd_coh, -sb["d_av_sync"][:, 7].numpy())
        )
        S_3d_surf_reverb = 0.45 * z_dlhm + 0.15 * z_dlop + 0.25 * z_j3d + 0.15 * z_d2a

        rt_w2vhm, mt_w2vhm = eval_single_pca_raw(pw2v_hm, sb["w2v_vec"])
        rt_w2vop, _ = eval_single_pca_raw(pw2v_op, sb["w2v_vec"])
        z_w2vhm = robust_z1(rv_w2vhm, rt_w2vhm)
        z_w2vop = robust_z1(rv_w2vop, rt_w2vop)
        zm_w2vhm = robust_z2(mv_w2vhm, mt_w2vhm)
        z_periph_rig = 0.65 * robust_z2(ref_periph_v, sb["bio_50hz"][:, 14].numpy()) + 0.35 * robust_z2(
            ref_sharp50, sb["bio_50hz"][:, 8].numpy()
        )
        S_50hz_phon = 0.50 * z_w2vhm + 0.20 * z_w2vop + 0.30 * zm_w2vhm
        g_portrait_v4 = sigmoid_np(1.5 * (z_par_uncond - 0.35))
        S_50hz_gated_v4 = g_portrait_v4 * softplus_np(S_50hz_phon, beta=1.5) + 0.55 * softplus_np(z_periph_rig, beta=1.5)

        with torch.no_grad():
            st_q = F.normalize(
                torch.cat([F.normalize(sd["v_static"], dim=-1), F.normalize(sd["a_static"], dim=-1)], dim=-1).cuda(),
                dim=-1,
            )
            knn_dist = (1.0 - torch.topk(st_q @ st_open_fit.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            phi_static = apply_whitener(torch.cat([sd["v_static"], sd["a_static"]], dim=-1).cuda(), mu_st, sd_st, P_st).cpu().numpy()
            dl_w = apply_whitener(sb["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu().numpy()
        z_knn_open = robust_z1(ref_knn_val, knn_dist)

        S_v4 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_uncond, beta=1.5) ** 2
            + (0.55 * S_50hz_gated_v4) ** 2
            + softplus_np(0.55 * z_knn_open, beta=1.5) ** 2
        )

        # =====================================================================
        # PRIORITY-2 UPGRADE 1: Motion-Conditioned 3D Parallax Law (`MC-3D`, R^2=0.78)
        # =====================================================================
        yh_mc = predict_ridge_np(sv5["mc_X"], mc3d_ridge)
        mc_res = yh_mc - sv5["mc_Y"]
        z_mc_law = (
            0.45 * robust_z1(ref_mc_res[:, 0], mc_res[:, 0])
            + 0.35 * robust_z1(ref_mc_res[:, 1], mc_res[:, 1])
            + 0.20 * robust_z1(ref_mc_res[:, 2], mc_res[:, 2])
        )
        z_focal_3d2d = 0.55 * robust_z1(-ref_act_dov, -sv5["mc_aux"][:, 2]) + 0.45 * robust_z1(-ref_fg_dov, -sv5["mc_aux"][:, 3])
        z_vd_coh = robust_z1(-ref_vd_coh, -sb["d_av_sync"][:, 7].numpy())

        # Combines frame-independent DINOv2-conditioned 3D Parallax Law (`z_mc_law`, cutting HumoSet_Real tripod
        # FP@1.5z from 70.0% -> 9.5%!) with focal active-patch 3D/2D articulation coupling (`z_focal_3d2d`):
        z_par_mc3d = 0.48 * z_mc_law + 0.32 * z_focal_3d2d + 0.20 * z_vd_coh
        g_port_mc = sigmoid_np(1.5 * (0.60 * z_focal_3d2d + 0.40 * z_mc_law - 0.30))
        S_50hz_gated_mc = g_port_mc * softplus_np(S_50hz_phon, beta=1.5) + 0.55 * softplus_np(z_periph_rig, beta=1.5)
        S_B1_mc3d_alone = 0.50 * S_3d_surf_reverb + 0.50 * z_par_mc3d

        # =====================================================================
        # PRIORITY-2 UPGRADE 2: Multi-Horizon Rollout (`{125, 250, 500} ms`)
        # =====================================================================
        rt_mhgv_hm, mt_mhgv_hm = eval_single_pca_raw(pmhgv_hm, sv5["mh_gv"])
        rt_mhgv_op, _ = eval_single_pca_raw(pmhgv_op, sv5["mh_gv"])
        rt_mhfv_hm, mt_mhfv_hm = eval_single_pca_raw(pmhfv_hm, sv5["mh_fv"])
        rt_mha_hm, _ = eval_single_pca_raw(pmha_hm, sv5["mh_a"])
        rt_mhd_hm, _ = eval_single_pca_raw(pmhd_hm, sv5["mh_d"])

        z_mhgv = 0.65 * robust_z1(rv_mhgv_hm, rt_mhgv_hm) + 0.35 * robust_z1(rv_mhgv_op, rt_mhgv_op)
        z_mhgv_typ = robust_z2(mv_mhgv_hm, mt_mhgv_hm)
        z_mha = robust_z1(rv_mha_hm, rt_mha_hm)
        z_mhd = robust_z1(rv_mhd_hm, rt_mhd_hm)

        z_mh_av = robust_z1(ref_mh_av, 0.20 * ns["sav_h1"] + 0.35 * ns["sav_h2"] + 0.45 * ns["sav_h4"])
        z_mh_vis = robust_z1(ref_mh_vis, 0.35 * ns["sv_h1"] + 0.65 * ns["sv_h2"])
        z_mh_ode = robust_z1(-val_ns["roll_vs_direct"], -ns["roll_vs_direct"])
        z_mh_slope = 0.55 * robust_z1(ref_slope_v41, np.log((ns["msev_h4"] + 1e-4) / (ns["msev_h1"] + 1e-4))) + 0.45 * robust_z2(
            ref_disp41, sv5["mh_scal"][:, 1].numpy()
        )
        z_dpop = robust_z1(ref_dpop, sv5["mc_aux"][:, 0])
        g_port_geom = sigmoid_np(1.4 * (0.55 * z_dpop + 0.45 * z_focal_3d2d - 0.35)) * sigmoid_np(4.0 * (sv5["mc_aux"][:, 1] - 0.20))
        z_mhfv_port = g_port_geom * softplus_np(0.55 * robust_z1(rv_mhfv_hm, rt_mhfv_hm) + 0.45 * robust_z2(mv_mhfv_hm, mt_mhfv_hm), beta=1.5)

        S_MH_open = (
            0.30 * z_mh_av
            + 0.20 * z_mhgv
            + 0.10 * z_mhgv_typ
            + 0.14 * z_mh_vis
            + 0.12 * z_mh_ode
            + 0.08 * z_mh_slope
            + 0.06 * (0.6 * z_mha + 0.4 * z_mhd)
        )
        S_MH_alone = S_MH_open + 0.45 * z_mhfv_port

        # Ablation 1: v4 + Motion-Conditioned 3D Parallax Only (`v4_mc3d`)
        S_v4_mc3d = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_mc3d, beta=1.5) ** 2
            + (0.55 * S_50hz_gated_mc) ** 2
            + softplus_np(0.55 * z_knn_open, beta=1.5) ** 2
        )

        # Ablation 2: v4 + Multi-Horizon Rollout `{125, 250, 500}ms` Only (`v4_mh`)
        S_v4_mh = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_uncond, beta=1.5) ** 2
            + (0.55 * S_50hz_gated_v4) ** 2
            + softplus_np(0.55 * z_knn_open, beta=1.5) ** 2
            + softplus_np(0.38 * S_MH_alone, beta=1.5) ** 2
        )

        # Full Causal AV-JEPA v5 (`MC-3D Law + Multi-Horizon {125, 250, 500}ms Rollout`)
        S_v5 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_mc3d, beta=1.5) ** 2
            + (0.55 * S_50hz_gated_mc) ** 2
            + softplus_np(0.55 * z_knn_open, beta=1.5) ** 2
            + softplus_np(0.38 * S_MH_alone, beta=1.5) ** 2
        )

        # Clean Orthogonal Zero-Fake Modality Attribution Coordinates (`Z_V3D` vs `Z_AUD`):
        Z_V3D_raw = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.50 * z_dlhm, beta=1.5) ** 2
            + softplus_np(0.65 * z_par_mc3d, beta=1.5) ** 2
            + (0.55 * S_50hz_gated_mc) ** 2
            + (0.35 * z_mhfv_port) ** 2
        )
        Z_AUD_raw = np.sqrt(
            softplus_np(S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.25 * z_mha, beta=1.5) ** 2
        )

        phi_world_v5 = np.column_stack([
            S_vis_v3, S_aud_v3, S_cross_v3, S_3d_surf_reverb, z_par_mc3d, S_50hz_gated_mc,
            S_MH_alone, z_knn_open, S_v5,
            z_mc_law, z_mh_av, z_mh_ode, z_mh_vis, z_mhgv, z_mhfv_port,
            z_dlhm, z_j3d, z_d2a, z_w2vhm, z_periph_rig,
        ])
        phi_dyn_v5 = np.concatenate([jv.numpy(), dl_w, sb["d_av_sync"].numpy(), sb["bio_50hz"].numpy()], axis=-1)

        return {
            "S_v3": S_v3,
            "S_v4": S_v4,
            "S_B1_mc3d_alone": S_B1_mc3d_alone,
            "S_MH_alone": S_MH_alone,
            "S_v4_mc3d": S_v4_mc3d,
            "S_v4_mh": S_v4_mh,
            "S_v5": S_v5,
            "z_par_uncond_flick": robust_z1(-yt_val_mc[:, 0], -sv5["mc_Y"][:, 0]),
            "z_mc_law_only": z_mc_law,
            "z_par_mc3d": z_par_mc3d,
            "Z_V3D_raw": Z_V3D_raw,
            "Z_AUD_raw": Z_AUD_raw,
            "phi_static": phi_static,
            "phi_dyn_v5": phi_dyn_v5,
            "phi_full_v5": np.concatenate([phi_world_v5, phi_dyn_v5], axis=-1),
            "step_vis": ns["step_vis"],
            "step_aud": ns["step_aud"],
            "step_cross": ns["step_cross"],
            "step_mh": ns["step_mh"],
        }

    val_v5_ref = score_all_versions(
        zv_tr[hm_val], ast_tr[hm_val], pa_tr[hm_val],
        {k: v[hm_val] for k, v in b_tr.items()},
        pre_sum={k: (v[hm_val] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in tr_sum.items()},
        pre_b={k: v[hm_val] for k, v in tr_b.items()},
        pre_v5={k: v[hm_val] for k, v in tr_v5.items()},
    )
    val_open_ref = score_all_versions(
        zv_tr[open_val], ast_tr[open_val], pa_tr[open_val],
        {k: v[open_val] for k, v in b_tr.items()},
        pre_sum={k: (v[open_val] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in tr_sum.items()},
        pre_b={k: v[open_val] for k, v in tr_b.items()},
        pre_v5={k: v[open_val] for k, v in tr_v5.items()},
    )

    report: Dict = {
        "mc3d_real_physics_law_r2": {
            "log_flicker_r2": round(float(r2_mc[0]), 4),
            "log_warp_r2": round(float(r2_mc[1]), 4),
            "log_dgrid_vel_r2": round(float(r2_mc[2]), 4),
        },
        "priority2_v5_mvad": {},
        "cross_benchmark_unseen2026": {},
        "cross_benchmark_lavdf": {},
        "zero_shot_modality_attribution": {},
        "fewshot_dirC_v5": {},
    }

    def load_and_score_split(h5_p: str, ast_p: str, dirb_p: str):
        with h5py.File(h5_p, "r") as f:
            zv = f["z_v"][:]
            pa = f["phys_aud"][:]
            y = f["label"][:].astype(np.int64)
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
            paths = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]) if "path" in f else None
        ast = np.load(ast_p)
        bp = dict(np.load(dirb_p))
        sc = score_all_versions(zv, ast, pa, bp)
        return y, mods, srcs, paths, sc

    mvad_std = load_and_score_split(
        os.path.join(feat_dir, "test_mvad.h5"),
        os.path.join(feat_dir, "test_mvad_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_surgical_dirB.npz"),
    )
    mvad_crf = load_and_score_split(
        os.path.join(feat_dir, "test_mvad_crf23.h5"),
        os.path.join(feat_dir, "test_mvad_crf23_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_crf23_surgical_dirB.npz"),
    )

    for tag, (y, mods, srcs, _, sc_d) in [("official_mvad", mvad_std), ("crf23_mvad", mvad_crf)]:
        rm = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", rm | (mods == "fake_fake")),
            ("R-F (V2A)", rm | (mods == "real_fake")),
            ("F-R (A2V)", rm | (mods == "fake_real")),
        ]
        abls = [
            ("0. Causal AV-JEPA v3 (Dir-A Baseline)", sc_d["S_v3"]),
            ("1. Causal AV-JEPA v4 (Uncond. 3D + Single-Step 125ms)", sc_d["S_v4"]),
            ("2. MC-3D Probe B1+ Alone (Motion-Conditioned 3D Law)", sc_d["S_B1_mc3d_alone"]),
            ("3. Multi-Horizon Rollout Alone ({125,250,500}ms)", sc_d["S_MH_alone"]),
            ("4. v4 + Motion-Conditioned 3D Parallax (MC-3D Only)", sc_d["S_v4_mc3d"]),
            ("5. v4 + Multi-Horizon Rollout ({125,250,500}ms Only)", sc_d["S_v4_mh"]),
            ("6. Full Causal AV-JEPA v5 (MC-3D + Multi-Horizon Rollout)", sc_d["S_v5"]),
        ]
        sec = {"ablations": {}, "per_generator": {}}
        rows = []
        for aname, vec in abls:
            r = [aname]
            sec["ablations"][aname] = {}
            for ql, qm in quads:
                auc, lo, hi = fast_bootstrap_auroc_ci(y[qm], vec[qm], n_boot=1000)
                ap = compute_binary_metrics(y[qm], vec[qm])["ap"]
                sec["ablations"][aname][ql] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)
        print(f"\n==================== [Priority-2 Ablations: {tag}] ====================", flush=True)
        print(tabulate(rows, headers=["Configuration (100% Zero-Fake!)", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"), flush=True)

        g_rows = []
        for g in sorted(set(srcs[~rm])):
            gm = rm | (srcs == g)
            mtype = str(mods[srcs == g][0])
            a4 = compute_binary_metrics(y[gm], sc_d["S_v4"][gm])["auroc"]
            amc = compute_binary_metrics(y[gm], sc_d["S_v4_mc3d"][gm])["auroc"]
            amh = compute_binary_metrics(y[gm], sc_d["S_v4_mh"][gm])["auroc"]
            a5, lo5, hi5 = fast_bootstrap_auroc_ci(y[gm], sc_d["S_v5"][gm], n_boot=1000)
            sec["per_generator"][g] = {
                "modality_type": mtype,
                "n_fake": int((srcs == g).sum()),
                "v4_auroc": round(a4, 2),
                "v4_mc3d_auroc": round(amc, 2),
                "v4_mh_auroc": round(amh, 2),
                "v5_auroc": round(a5, 2),
                "ci95": [round(lo5, 2), round(hi5, 2)],
                "delta_vs_v4": round(a5 - a4, 2),
            }
            g_rows.append([g, mtype, int((srcs == g).sum()), f"{a4:.2f}", f"{amc:.2f}", f"{amh:.2f}", f"{a5:.2f} [{lo5:.1f}, {hi5:.1f}]", f"{a5-a4:+.2f}"])
        print(f"\n--- Per-Generator Breakdown ({tag}) ---", flush=True)
        print(tabulate(g_rows, headers=["Generator", "Quadrant", "N_fake", "v4", "v4+MC3D", "v4+MH", "v5 (Full)", "Delta(v5-v4)"], tablefmt="github"), flush=True)
        report["priority2_v5_mvad"][tag] = sec

    # =========================================================================
    # Cross-Benchmark #1: Cached `MVAD-Unseen-2026` (0 Remote Zip Calls!)
    # =========================================================================
    u_h5 = os.path.join(feat_dir, "cross_unseen2026_base.h5")
    u_npz = os.path.join(feat_dir, "cross_unseen2026_dirB.npz")
    if os.path.exists(u_h5) and os.path.exists(u_npz):
        from scripts.phase4_baselines_and_cross_bench import fetch_remote_zip_subset, safe_video_duration
        data_dir = os.path.join(root, "data")
        unseen_specs = [
            ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
            ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
            ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 70),
            ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
            ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
            ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 22),
        ]
        unseen_items = []
        for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs):
            ps = fetch_remote_zip_subset(zp, os.path.join(data_dir, "cross_unseen2026", sn), max_files=cnt, seed=8100 + idx_u)
            for p in ps:
                if safe_video_duration(p) >= 1.5:
                    unseen_items.append({"path": p, "label": lb, "modality_type": mt, "source": sn})

        with h5py.File(u_h5, "r") as f:
            zv_u, ast_u, pa_u = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        bp_u = dict(np.load(u_npz))
        sc_u = score_all_versions(zv_u, ast_u, pa_u, bp_u)

        y_u = np.array([it["label"] for it in unseen_items], dtype=np.int64)
        src_u = np.array([it["source"] for it in unseen_items])
        y_std, _, srcs_std, _, sc_std = mvad_std
        r_ugc_m = (y_std == 0)
        f_u_mask = (y_u == 1)
        humo_m = (src_u == "HumoSet_Real")

        humo_par_v4 = float(sc_u["z_par_uncond_flick"][humo_m].mean())
        humo_par_mc = float(sc_u["z_mc_law_only"][humo_m].mean())
        humo_fp_v4 = float((sc_u["z_par_uncond_flick"][humo_m] > 1.5).mean() * 100.0)
        humo_fp_mc = float((sc_u["z_mc_law_only"][humo_m] > 1.5).mean() * 100.0)

        y_u_open = np.concatenate([np.zeros(int((y_u == 0).sum()) + int(r_ugc_m.sum()), dtype=np.int64), np.ones(int(f_u_mask.sum()), dtype=np.int64)])
        src_u_open = np.concatenate([src_u[y_u == 0], srcs_std[r_ugc_m], src_u[f_u_mask]])

        s_u_v4 = np.concatenate([sc_u["S_v4"][y_u == 0], sc_std["S_v4"][r_ugc_m], sc_u["S_v4"][f_u_mask]])
        s_u_mc = np.concatenate([sc_u["S_v4_mc3d"][y_u == 0], sc_std["S_v4_mc3d"][r_ugc_m], sc_u["S_v4_mc3d"][f_u_mask]])
        s_u_mh = np.concatenate([sc_u["S_v4_mh"][y_u == 0], sc_std["S_v4_mh"][r_ugc_m], sc_u["S_v4_mh"][f_u_mask]])
        s_u_v5 = np.concatenate([sc_u["S_v5"][y_u == 0], sc_std["S_v5"][r_ugc_m], sc_u["S_v5"][f_u_mask]])

        auc4, _, _ = fast_bootstrap_auroc_ci(y_u_open, s_u_v4, n_boot=1000)
        aucmc, _, _ = fast_bootstrap_auroc_ci(y_u_open, s_u_mc, n_boot=1000)
        aucmh, _, _ = fast_bootstrap_auroc_ci(y_u_open, s_u_mh, n_boot=1000)
        auc5, lo5, hi5 = fast_bootstrap_auroc_ci(y_u_open, s_u_v5, n_boot=1000)
        print(f"\n==================== [Frozen Cross-Benchmark #1: MVAD-Unseen-2026] ====================", flush=True)
        print(f"  [Tripod HumoSet_Real Parallax z-score] Uncond Flicker = {humo_par_v4:+.2f} (FP@1.5z={humo_fp_v4:.1f}%)  ->  MC-3D Law = {humo_par_mc:+.2f} (FP@1.5z={humo_fp_mc:.1f}%)", flush=True)
        print(f"  v4 Overall = {auc4:.2f}%  |  v4+MC-3D = {aucmc:.2f}%  |  v4+MH = {aucmh:.2f}%  |  Full v5 = {auc5:.2f}% [{lo5:.1f}, {hi5:.1f}] ({auc5-auc4:+.2f} pp)", flush=True)

        u_pg = {}
        for g in sorted(set(src_u[f_u_mask])):
            gm = (y_u_open == 0) | (src_u_open == g)
            g4 = compute_binary_metrics(y_u_open[gm], s_u_v4[gm])["auroc"]
            gmc = compute_binary_metrics(y_u_open[gm], s_u_mc[gm])["auroc"]
            g5, glo, ghi = fast_bootstrap_auroc_ci(y_u_open[gm], s_u_v5[gm], n_boot=1000)
            u_pg[g] = {
                "n_fake": int((src_u_open == g).sum()),
                "v4_auroc": round(g4, 2),
                "v4_mc3d_auroc": round(gmc, 2),
                "v5_auroc": round(g5, 2),
                "ci95": [round(glo, 2), round(ghi, 2)],
                "delta": round(g5 - g4, 2),
            }
            print(f"    -> {g:18s}: v4={g4:.2f}% | v4+MC3D={gmc:.2f}% | v5={g5:.2f}% [{glo:.1f}, {ghi:.1f}] ({g5-g4:+.2f} pp)", flush=True)
        report["cross_benchmark_unseen2026"] = {
            "humoset_tripod_parallax_z_v4": round(humo_par_v4, 3),
            "humoset_tripod_parallax_z_v5": round(humo_par_mc, 3),
            "humoset_tripod_fp15_v4": round(humo_fp_v4, 2),
            "humoset_tripod_fp15_v5": round(humo_fp_mc, 2),
            "v4_overall": round(auc4, 2),
            "v4_mc3d_overall": round(aucmc, 2),
            "v4_mh_overall": round(aucmh, 2),
            "v5_overall": round(auc5, 2),
            "v5_ci95": [round(lo5, 2), round(hi5, 2)],
            "per_generator": u_pg,
        }

    # =========================================================================
    # Cross-Benchmark #2 & `125 ms` Frame Localization: Official `LAV-DF`
    # =========================================================================
    l_h5 = os.path.join(feat_dir, "cross_lavdf_win_base.h5")
    l_npz = os.path.join(feat_dir, "cross_lavdf_win_dirB.npz")
    if os.path.exists(l_h5) and os.path.exists(l_npz):
        from scripts.phase4_baselines_and_cross_bench import build_sliding_windows_manifest, unpack_lavdf_subset
        lav_items = unpack_lavdf_subset(os.path.join(root, "data", "lavdf_raw"), os.path.join(root, "data", "lavdf_videos"), per_quad=160, seed=3072)
        win_items, parent_ids = build_sliding_windows_manifest(lav_items)
        parent_ids_np = np.array(parent_ids, dtype=np.int64)

        with h5py.File(l_h5, "r") as f:
            zv_l, ast_l, pa_l = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        bp_l = dict(np.load(l_npz))
        sc_l = score_all_versions(zv_l, ast_l, pa_l, bp_l)

        step_c_z = (sc_l["step_cross"] - val_v5_ref["step_cross"].mean()) / (val_v5_ref["step_cross"].std() + 1e-4)
        step_v_z = (sc_l["step_vis"] - val_v5_ref["step_vis"].mean()) / (val_v5_ref["step_vis"].std() + 1e-4)
        step_a_z = (sc_l["step_aud"] - val_v5_ref["step_aud"].mean()) / (val_v5_ref["step_aud"].std() + 1e-4)
        step_m_z = (sc_l["step_mh"] - val_v5_ref["step_mh"].mean()) / (val_v5_ref["step_mh"].std() + 1e-4)
        step_total_v5 = 0.30 * step_v_z + 0.30 * step_a_z + 0.20 * step_c_z + 0.20 * step_m_z

        val_step_tot = (
            0.30 * (val_v5_ref["step_vis"] - val_v5_ref["step_vis"].mean()) / (val_v5_ref["step_vis"].std() + 1e-4)
            + 0.30 * (val_v5_ref["step_aud"] - val_v5_ref["step_aud"].mean()) / (val_v5_ref["step_aud"].std() + 1e-4)
            + 0.20 * (val_v5_ref["step_cross"] - val_v5_ref["step_cross"].mean()) / (val_v5_ref["step_cross"].std() + 1e-4)
            + 0.20 * (val_v5_ref["step_mh"] - val_v5_ref["step_mh"].mean()) / (val_v5_ref["step_mh"].std() + 1e-4)
        )
        win_spike = np.percentile(step_total_v5, 94, axis=-1) - np.percentile(step_total_v5, 25, axis=-1)
        val_spike = np.percentile(val_step_tot, 94, axis=-1) - np.percentile(val_step_tot, 25, axis=-1)
        z_spike = robust_z1(val_spike, win_spike)

        n_vids = len(lav_items)
        y_lav = np.array([it["label"] for it in lav_items], dtype=np.int64)
        mods_lav = np.array([it["modality_type"] for it in lav_items])
        s_lav_v5 = np.array([float((sc_l["S_v5"] + 0.45 * softplus_np(z_spike, beta=1.5))[parent_ids_np == vi].max()) for vi in range(n_vids)])

        rm_l = (y_lav == 0)
        lav_v = {}
        for ql, qm in [("Overall", np.ones_like(y_lav, dtype=bool)), ("F-F", rm_l | (mods_lav == "fake_fake")), ("R-F", rm_l | (mods_lav == "real_fake")), ("F-R", rm_l | (mods_lav == "fake_real"))]:
            auc, lo, hi = fast_bootstrap_auroc_ci(y_lav[qm], s_lav_v5[qm], n_boot=1000)
            lav_v[ql] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)]}

        gt_steps_all, pred_steps_v5 = [], []
        for w_i, wit in enumerate(win_items):
            if wit["label"] == 0 or not wit["fake_periods"]:
                continue
            w0 = float(wit["win_start"])
            m_gt = np.zeros(32, dtype=np.int64)
            for seg in wit["fake_periods"]:
                ts, te_s = float(seg[0]), float(seg[1])
                for ti in range(32):
                    t_mid = w0 + (ti + 0.5) * (4.0 / 32.0)
                    if (ts - 0.125) <= t_mid <= (te_s + 0.125):
                        m_gt[ti] = 1
            if 2 <= int(m_gt.sum()) <= 28:
                sm_c = np.convolve(np.pad(step_total_v5[w_i], (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
                gt_steps_all.append(m_gt)
                pred_steps_v5.append((sm_c - sm_c.mean()) / (sm_c.std() + 1e-4))
        f_auc, f_lo, f_hi = bootstrap_auroc_ci(np.concatenate(gt_steps_all), np.concatenate(pred_steps_v5), n_boot=500)
        print(f"\n==================== [Frozen Cross-Benchmark #2: Official LAV-DF] ====================", flush=True)
        print(f"  Video-Level v5 Overall = {lav_v['Overall']['auroc']:.2f}% [{lav_v['Overall']['ci95'][0]:.1f}, {lav_v['Overall']['ci95'][1]:.1f}] (F-F: {lav_v['F-F']['auroc']:.2f}%, R-F: {lav_v['R-F']['auroc']:.2f}%, F-R: {lav_v['F-R']['auroc']:.2f}%)", flush=True)
        print(f"  125ms Frame Localization v5 AUROC = {f_auc:.2f}% [{f_lo:.1f}, {f_hi:.1f}]", flush=True)
        report["cross_benchmark_lavdf"] = {"video_level": lav_v, "frame_localization_auroc": round(f_auc, 2), "frame_ci95": [round(f_lo, 2), round(f_hi, 2)]}

    # =========================================================================
    # Zero-Shot Modality Attribution (`F-R` vs `R-F` + 3-Way Confusion Matrix)
    # =========================================================================
    y_m, mods_m, srcs_m, paths_m, sc_m = mvad_std
    z_v3d_te = robust_z1(val_v5_ref["Z_V3D_raw"], sc_m["Z_V3D_raw"])
    z_aud_te = robust_z1(val_v5_ref["Z_AUD_raw"], sc_m["Z_AUD_raw"])
    delta_mod = z_v3d_te - z_aud_te

    sf = np.isin(mods_m, ["fake_real", "real_fake"])
    iso_auc, iso_lo, iso_hi = fast_bootstrap_auroc_ci((mods_m[sf] == "fake_real").astype(np.int64), delta_mod[sf], n_boot=1000)

    pred_q = np.where(delta_mod > 0.75, "fake_real", np.where(delta_mod < -0.75, "real_fake", "fake_fake"))
    cm_dict = {}
    recalls = []
    for gt_q in ["fake_real", "real_fake", "fake_fake"]:
        idx_q = np.where(mods_m == gt_q)[0]
        n_q = len(idx_q)
        row_d = {}
        for pr_q in ["fake_real", "real_fake", "fake_fake"]:
            cnt = int((pred_q[idx_q] == pr_q).sum())
            row_d[pr_q] = {"count": cnt, "pct": round(100.0 * cnt / max(n_q, 1), 2)}
        cm_dict[gt_q] = row_d
        recalls.append(row_d[gt_q]["pct"])
    macro_rec = round(float(np.mean(recalls)), 2)

    print(f"\n[Zero-Shot Modality Attribution v5] F-R vs R-F Isolation AUROC = {iso_auc:.2f}% [{iso_lo:.1f}, {iso_hi:.1f}] | 3-Way Macro Recall = {macro_rec:.2f}%", flush=True)
    for gt_q in ["fake_real", "real_fake", "fake_fake"]:
        print(f"  GT {gt_q:10s}: -> Pred F-R={cm_dict[gt_q]['fake_real']['pct']:.2f}% ({cm_dict[gt_q]['fake_real']['count']}) | Pred R-F={cm_dict[gt_q]['real_fake']['pct']:.2f}% ({cm_dict[gt_q]['real_fake']['count']}) | Pred F-F={cm_dict[gt_q]['fake_fake']['pct']:.2f}% ({cm_dict[gt_q]['fake_fake']['count']})", flush=True)

    report["zero_shot_modality_attribution"] = {
        "visual_vs_audio_isolation_auroc": round(iso_auc, 2),
        "ci95": [round(iso_lo, 2), round(iso_hi, 2)],
        "three_way_macro_recall": macro_rec,
        "confusion_matrix": cm_dict,
    }
    np.savez(os.path.join(out_dir, "v5_attribution_coords_mvad.npz"), z_v3d=z_v3d_te, z_aud=z_aud_te, mods=mods_m, srcs=srcs_m, s_v5=sc_m["S_v5"])
    if paths_m is not None:
        np.savez(
            os.path.join(out_dir, "v5_mvad_step_curves.npz"),
            paths=paths_m, srcs=srcs_m, mods=mods_m, s_v5=sc_m["S_v5"],
            step_vis=sc_m["step_vis"], step_aud=sc_m["step_aud"], step_cross=sc_m["step_cross"], step_mh=sc_m["step_mh"],
        )

    # =========================================================================
    # 20-Seed Cross-Generator Few-Shot Calibration (`Direction C` on v5)
    # =========================================================================
    leg_h5 = os.path.join(feat_dir, "train_legacy_fake_balanced4.h5")
    leg_npz = os.path.join(feat_dir, "train_legacy_balanced4_surgical_dirB.npz")
    if os.path.exists(leg_h5) and os.path.exists(leg_npz):
        print("\n[Few-Shot Dir-C] Loading cached train_legacy_fake_balanced4.h5...", flush=True)
        with h5py.File(leg_h5, "r") as f:
            zv_leg, ast_leg, pa_leg = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
            mod_leg = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
        bp_leg = dict(np.load(leg_npz))
        sc_leg = score_all_versions(zv_leg, ast_leg, pa_leg, bp_leg)

        f_mu = val_open_ref["phi_full_v5"].mean(axis=0, keepdims=True)
        f_sd = val_open_ref["phi_full_v5"].std(axis=0, keepdims=True) + 1e-3
        d_mu = val_open_ref["phi_dyn_v5"].mean(axis=0, keepdims=True)
        d_sd = val_open_ref["phi_dyn_v5"].std(axis=0, keepdims=True) + 1e-3

        def _nf(a, m, s):
            return np.clip((a - m) / s, -8.0, 8.0)

        X_r_st, X_r_dy, X_r_v5, P_r_v5 = val_open_ref["phi_static"], _nf(val_open_ref["phi_dyn_v5"], d_mu, d_sd), _nf(val_open_ref["phi_full_v5"], f_mu, f_sd), val_open_ref["S_v5"]
        X_f_st, X_f_dy, X_f_v5, P_f_v5 = sc_leg["phi_static"], _nf(sc_leg["phi_dyn_v5"], d_mu, d_sd), _nf(sc_leg["phi_full_v5"], f_mu, f_sd), sc_leg["S_v5"]
        X_t_st, X_t_dy, X_t_v5, P_t_v5 = sc_m["phi_static"], _nf(sc_m["phi_dyn_v5"], d_mu, d_sd), _nf(sc_m["phi_full_v5"], f_mu, f_sd), sc_m["S_v5"]
        y_c, _, _, _, sc_c_d = mvad_crf
        X_c_v5, P_c_v5 = _nf(sc_c_d["phi_full_v5"], f_mu, f_sd), sc_c_d["S_v5"]

        unseen9_m = (y_m == 0) | (srcs_m != "FoleyCrafter")
        quad_types = ["fake_fake", "real_fake", "fake_real"]
        dirC_v5 = {}
        c_rows = []
        for K in [0, 6, 12, 24, 48, 96]:
            if K == 0:
                a_all = compute_binary_metrics(y_m, P_t_v5)["auroc"]
                a_u9 = compute_binary_metrics(y_m[unseen9_m], P_t_v5[unseen9_m])["auroc"]
                a_crf = compute_binary_metrics(y_c, P_c_v5)["auroc"]
                dirC_v5["K=0 (Zero-Fake)"] = {"ours_v5_all": round(a_all, 2), "ours_v5_unseen9": round(a_u9, 2), "ours_v5_crf23": round(a_crf, 2)}
                c_rows.append(["K=0 (Zero-Fake)", "-", "-", f"{a_all:.2f}%", f"{a_u9:.2f}%", f"{a_crf:.2f}%"])
                continue

            per_q = K // 3
            st_l, dy_l, v5_l, u9_l, crf_l = [], [], [], [], []
            reg_v5 = 16.0 / math.sqrt(float(K))
            reg_b = 8.0 / math.sqrt(float(K))
            for sd_i in range(20):
                srng = np.random.default_rng(9000 + K * 37 + sd_i)
                f_idx = np.concatenate([srng.choice(np.where(mod_leg == qt)[0], size=min(per_q, int((mod_leg == qt).sum())), replace=False) for qt in quad_types])
                r_idx = srng.choice(len(X_r_v5), size=min(len(X_r_v5), max(150, K * 3)), replace=False)
                yk = np.concatenate([np.zeros(len(r_idx)), np.ones(len(f_idx))])

                w_st, _ = fit_prior_anchored_logreg(np.concatenate([X_r_st[r_idx], X_f_st[f_idx]]), yk, None, l2_reg=reg_b)
                st_l.append(compute_binary_metrics(y_m, predict_logreg(w_st, X_t_st, None))["auroc"])

                w_dy, _ = fit_prior_anchored_logreg(np.concatenate([X_r_dy[r_idx], X_f_dy[f_idx]]), yk, None, l2_reg=reg_b)
                dy_l.append(compute_binary_metrics(y_m, predict_logreg(w_dy, X_t_dy, None))["auroc"])

                w_v5, _ = fit_prior_anchored_logreg(
                    np.concatenate([X_r_v5[r_idx], X_f_v5[f_idx]]), yk,
                    prior_tr=np.concatenate([P_r_v5[r_idx], P_f_v5[f_idx]]), l2_reg=reg_v5,
                )
                sc_t = predict_logreg(w_v5, X_t_v5, P_t_v5)
                sc_c = predict_logreg(w_v5, X_c_v5, P_c_v5)
                v5_l.append(compute_binary_metrics(y_m, sc_t)["auroc"])
                u9_l.append(compute_binary_metrics(y_m[unseen9_m], sc_t[unseen9_m])["auroc"])
                crf_l.append(compute_binary_metrics(y_c, sc_c)["auroc"])

            dirC_v5[f"K={K} ({per_q}/quad)"] = {
                "static_probe_all": [round(float(np.mean(st_l)), 2), round(float(np.std(st_l)), 2)],
                "scratch_dyn_all": [round(float(np.mean(dy_l)), 2), round(float(np.std(dy_l)), 2)],
                "ours_v5_all": [round(float(np.mean(v5_l)), 2), round(float(np.std(v5_l)), 2)],
                "ours_v5_unseen9": [round(float(np.mean(u9_l)), 2), round(float(np.std(u9_l)), 2)],
                "ours_v5_crf23": [round(float(np.mean(crf_l)), 2), round(float(np.std(crf_l)), 2)],
            }
            c_rows.append([
                f"K={K} ({per_q}/quad)",
                f"{np.mean(st_l):.2f} ± {np.std(st_l):.2f}%",
                f"{np.mean(dy_l):.2f} ± {np.std(dy_l):.2f}%",
                f"{np.mean(v5_l):.2f} ± {np.std(v5_l):.2f}%",
                f"{np.mean(u9_l):.2f} ± {np.std(u9_l):.2f}%",
                f"{np.mean(crf_l):.2f} ± {np.std(crf_l):.2f}%",
            ])
        print("\n==================== [20-Seed Cross-Generator Few-Shot: Causal AV-JEPA v5] ====================", flush=True)
        print(tabulate(c_rows, headers=["Shots K", "Static Probe", "Scratch Dyn", "Ours v5 (All-10)", "Ours v5 (Unseen-9)", "Ours v5 (CRF=23)"], tablefmt="github"), flush=True)
        report["fewshot_dirC_v5"] = dirC_v5

    out_json = os.path.join(root, "results", "v5_priority2_complete_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[ALL PRIORITY-2 v5 EXPERIMENTS COMPLETED in {time.time()-t_start:.1f}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
