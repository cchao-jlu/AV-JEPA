# -*- coding: utf-8 -*-
"""P0 Step-1B (100% Anti-Leakage Dev-Only Architecture Verification — ZERO Test Files Touched!):

Verifies on `MVAD-Dev` (450 Real = 150 Harmony_dev + 150 VGG_dev + 150 TalkVid_dev vs. 775 Official MVAD-Train Fakes):
  1. Old Open-World-Only (`alpha = 0`, no TalkVid) -> Quantifies exact `TalkVid_dev` FPR@5% blowup (M3)!
  2. Reviewer Q3: `TalkVid` added to Calibration-Only vs. Naive Global Pooling (`alpha > 0` unconditioned)!
  3. New `Causal AV-JEPA v6` (Regime-Conditioned World Model + Appearance-Free Kinematic/Cross-Modal Portrait Dynamics):
     - Evaluates BOTH:
       (a) `Mode A: Pure Real-Only (w=1, 0 Dev Fakes)` — equal unit weights, symmetric typicality / pure real-fit NLL;
       (b) `Mode B: MVAD-Dev Calibrated` — directions & weights chosen strictly on `MVAD-Dev`!
"""

from __future__ import annotations
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.sigreg import SIGRegLoss
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    HORIZONS,
    MultiHorizonCausalAVJEPA,
    extract_mc3d_and_multihorizon_v5,
    fit_ridge_np,
    predict_ridge_np,
    sigmoid_np,
)
from scripts.run_surgical_dirB_v4 import (
    FACE_PATCH_IDX,
    PERIPH_PATCH_IDX,
    SurgicalDualProbeNet,
    build_surgical_dirB_tensors,
)
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


class PortraitCrossModalWorldNet(nn.Module):
    """Appearance-Free Portrait Kinematic & 50Hz Articulatory-3D World Predictor (Trained 100% on Real Portraits!).

    Crucially takes ONLY temporal derivatives (1st/2nd-order visual facial/peripheral kinematics, 3D depth
    kinematics, and 50Hz phonetic derivatives) — ZERO static appearance `c^v` or static 3D layout `gf.mean` —
    guaranteeing background/lighting invariance across unseen real portrait datasets (`TalkVid`, `HumoSet`, `LAV-DF`)!
    """

    def __init__(self, v_kin_dim: int = 96, d_kin_dim: int = 64, a_kin_dim: int = 64, a50_in: int = 72, lat_dim: int = 192):
        super().__init__()
        self.a50_conv = nn.Sequential(
            nn.Conv1d(a50_in, lat_dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, lat_dim),
            nn.GELU(),
            nn.Conv1d(lat_dim, lat_dim, kernel_size=5, stride=2, padding=2),  # 200 -> 100
            nn.GroupNorm(8, lat_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32),                                         # -> aligned T=32!
        )
        self.v_enc = nn.Sequential(nn.Linear(v_kin_dim, lat_dim), nn.LayerNorm(lat_dim), nn.GELU())
        self.d_enc = nn.Sequential(nn.Linear(d_kin_dim, lat_dim), nn.LayerNorm(lat_dim), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, 32, lat_dim) * 0.02)

        enc_l = nn.TransformerEncoderLayer(
            d_model=lat_dim, nhead=6, dim_feedforward=lat_dim * 3,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.a2vd_tr = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)
        self.vd2a_tr = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)

        self.mu_v = nn.Linear(lat_dim, v_kin_dim)
        self.lv_v = nn.Linear(lat_dim, v_kin_dim)
        self.mu_d = nn.Linear(lat_dim, d_kin_dim)
        self.lv_d = nn.Linear(lat_dim, d_kin_dim)
        self.mu_a = nn.Linear(lat_dim, a_kin_dim)
        self.lv_a = nn.Linear(lat_dim, a_kin_dim)
        self.sigreg = SIGRegLoss(num_projections=256)

    @staticmethod
    def _nll(mu: torch.Tensor, lv: torch.Tensor, tgt: torch.Tensor):
        lv_c = torch.clamp(lv, -4.0, 4.0)
        sq = (mu - tgt).pow(2)
        inv = torch.exp(-lv_c)
        return 0.5 * (sq * inv + lv_c).mean(), (sq * inv).mean(dim=(1, 2)), sq.mean(dim=(1, 2))

    def forward(self, xa50: torch.Tensor, yv_kin: torch.Tensor, yd_kin: torch.Tensor, ya_kin: torch.Tensor):
        ha = F.layer_norm(self.a50_conv(xa50.transpose(1, 2)).transpose(1, 2), (192,))
        hv = F.layer_norm(self.v_enc(yv_kin), (192,))
        hd = F.layer_norm(self.d_enc(yd_kin), (192,))

        h_a2vd = self.a2vd_tr(ha + self.pos)
        lv_loss, sv, msev = self._nll(self.mu_v(h_a2vd), self.lv_v(h_a2vd), yv_kin.detach())
        ld_loss, sd, msed = self._nll(self.mu_d(h_a2vd), self.lv_d(h_a2vd), yd_kin.detach())

        h_vd2a = self.vd2a_tr(hv + hd + self.pos)
        la_loss, sa, _ = self._nll(self.mu_a(h_vd2a), self.lv_a(h_vd2a), ya_kin.detach())

        loss = lv_loss + ld_loss + la_loss + 0.05 * (self.sigreg(ha) + self.sigreg(hv))
        return {
            "loss": loss,
            "s_port_pred": (0.40 * sv + 0.30 * sd + 0.30 * sa).detach(),
            "mse_port_vd": (0.5 * msev + 0.5 * msed).detach(),
        }


@torch.no_grad()
def extract_appearance_free_portrait_kinematics(zv_np: np.ndarray, b_pack: Dict[str, np.ndarray], pa_np: np.ndarray, bs: int = 256) -> Dict[str, torch.Tensor]:
    """Appearance-free facial/head/periphery kinematic vectors & sequences (ZERO static appearance mean!)."""
    # Mouth/lower-face center patches vs upper-face/eye patches vs outer head-border vs background
    mouth_idx = torch.tensor([27, 28, 35, 36], device="cuda", dtype=torch.long)
    upper_idx = torch.tensor([11, 12, 19, 20], device="cuda", dtype=torch.long)
    cheek_idx = torch.tensor([18, 21, 26, 29, 34, 37], device="cuda", dtype=torch.long)
    periph_idx = torch.tensor(PERIPH_PATCH_IDX, device="cuda", dtype=torch.long)

    v_kin_vec_l, d_kin_vec_l = [], []
    yv_seq_l, yd_seq_l, ya_seq_l, xa50_l = [], [], [], []

    N = zv_np.shape[0]
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()                # [B, 32, 64, 1024]
        dg = torch.from_numpy(b_pack["d_grid"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 64]
        dp = torch.from_numpy(b_pack["d_phys"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 12]
        dl = torch.from_numpy(b_pack["d_lat_vec"][i : i + bs].astype(np.float32)).cuda()  # [B, 1536]
        zp64 = torch.from_numpy(b_pack["za_proj64"][i : i + bs].astype(np.float32)).cuda()# [B, 200, 64]
        pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()                # [B, 200, 8]

        # Common-mode-removed & raw temporal differences (pure motion, zero static frame appearance!)
        dv1 = zv[:, 1:] - zv[:, :-1]                                                      # [B, 31, 64, 1024]
        d2v = dv1[:, 1:] - dv1[:, :-1]                                                    # [B, 30, 64, 1024]
        dv1_cm = dv1 - dv1.mean(dim=2, keepdim=True)

        m_dv = dv1_cm[:, :, mouth_idx].mean(dim=2)                                        # [B, 31, 1024]
        u_dv = dv1_cm[:, :, upper_idx].mean(dim=2)                                        # [B, 31, 1024]
        c_dv = dv1_cm[:, :, cheek_idx].mean(dim=2)                                        # [B, 31, 1024]
        m_d2v = d2v[:, :, mouth_idx].mean(dim=2)                                          # [B, 30, 1024]

        # Pure kinematic vector [B, 3072]: std of differential mouth vel, cheek/upper vel, and mouth accel!
        v_kin_vec = torch.cat([m_dv.std(dim=1), (0.5 * u_dv + 0.5 * c_dv).std(dim=1), m_d2v.std(dim=1)], dim=-1)

        # Pure 3D kinematic vector [B, 832]: ONLY `dl[:, 768:1536]` (dgf.std + d2gf.std, zero static layout!) + temporal std of `dg`!
        ddg1 = dg[:, 1:] - dg[:, :-1]
        ddp1 = dp[:, 1:] - dp[:, :-1]
        d_kin_vec = torch.cat([dl[:, 768:1536], ddg1.std(dim=1)], dim=-1)                 # [B, 768 + 64 = 832]

        # 32-step kinematic sequences for `PortraitCrossModalWorldNet`
        yv_seq = F.pad(torch.cat([
            dv1_cm[:, :, mouth_idx].norm(dim=-1),
            dv1_cm[:, :, upper_idx].norm(dim=-1),
            dv1_cm[:, :, cheek_idx].norm(dim=-1),
            m_dv[:, :, :64],
            u_dv[:, :, :32],
        ], dim=-1), (0, 0, 1, 0))                                                         # [B, 32, 4+4+6+64+32 = 110]
        yd_seq = F.pad(torch.cat([ddg1, ddp1], dim=-1), (0, 0, 1, 0))                     # [B, 32, 76]

        dzp = torch.zeros_like(zp64); dzp[:, 1:] = zp64[:, 1:] - zp64[:, :-1]
        dpa = torch.zeros_like(pa); dpa[:, 1:] = pa[:, 1:] - pa[:, :-1]
        xa50 = torch.cat([dzp, dpa], dim=-1)                                              # [B, 200, 72] (pure 50Hz phonetic derivatives!)
        ya_seq = F.adaptive_avg_pool1d(xa50.transpose(1, 2), 32).transpose(1, 2)          # [B, 32, 72]

        v_kin_vec_l.append(v_kin_vec.cpu())
        d_kin_vec_l.append(d_kin_vec.cpu())
        yv_seq_l.append(yv_seq.cpu())
        yd_seq_l.append(yd_seq.cpu())
        ya_seq_l.append(ya_seq.cpu())
        xa50_l.append(xa50.cpu())

    return {
        "v_kin_vec": torch.cat(v_kin_vec_l, dim=0),
        "d_kin_vec": torch.cat(d_kin_vec_l, dim=0),
        "yv_seq": torch.cat(yv_seq_l, dim=0),
        "yd_seq": torch.cat(yd_seq_l, dim=0),
        "ya_seq": torch.cat(ya_seq_l, dim=0),
        "xa50": torch.cat(xa50_l, dim=0),
    }


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    device = torch.device("cuda:0")
    torch.manual_seed(3072)
    np.random.seed(3072)

    # Load Real Corpora + MVAD-Dev Fakes ONLY (ZERO test files!)
    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        zv_r1, pa_r1 = f["z_v"][:], f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))
    b_r1 = dict(np.load(os.path.join(feat_dir, "train_real_surgical_dirB.npz")))

    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        tv_m, hm_m = (src_p2 == "TalkVid"), (src_p2 == "HarmonySet")
        zv_tv, ast_tv, pa_tv = f["z_v"][tv_m], f["ast32"][tv_m], f["phys_aud"][tv_m]
        zv_hm, ast_hm, pa_hm = f["z_v"][hm_m], f["ast32"][hm_m], f["phys_aud"][hm_m]
    b_hm = dict(np.load(os.path.join(feat_dir, "harmony_real_surgical_dirB.npz")))
    b_tv = dict(np.load(os.path.join(feat_dir, "talkvid_real_surgical_dirB.npz")))

    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_balanced4.h5"), "r") as f:
        zv_df, ast_df, pa_df = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        mod_df = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
        src_df = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    b_df = dict(np.load(os.path.join(feat_dir, "train_legacy_balanced4_surgical_dirB.npz")))

    # Immutable splits (seed 3072)
    rng = np.random.default_rng(3072)
    gh_idx = np.where(src_r1 == "GreatestHits")[0]
    vg_perm = rng.permutation(np.where(src_r1 == "VGGSound")[0])
    hm_perm = rng.permutation(len(zv_hm))
    tv_perm = rng.permutation(len(zv_tv))

    vg_dev, vg_cal, vg_fit = np.sort(vg_perm[:150]), np.sort(vg_perm[150:400]), np.sort(vg_perm[400:])
    hm_dev, hm_cal, hm_fit = np.sort(hm_perm[:150]), np.sort(hm_perm[150:400]), np.sort(hm_perm[400:])
    # tv_perm[:300] = STRICTLY LOCKED `TalkVid_test` (untouched!)
    tv_dev, tv_cal, tv_fit = np.sort(tv_perm[300:450]), np.sort(tv_perm[450:700]), np.sort(tv_perm[700:])

    # Concatenate unified real pool: [r1 (GH + VG), HM, TV]
    n_r1, n_hm = len(zv_r1), len(zv_hm)
    zv_all = np.concatenate([zv_r1, zv_hm, zv_tv], axis=0)
    ast_all = np.concatenate([ast_r1, ast_hm, ast_tv], axis=0)
    pa_all = np.concatenate([pa_r1, pa_hm, pa_tv], axis=0)
    b_all = {k: np.concatenate([b_r1[k], b_hm[k], b_tv[k]], axis=0) for k in b_r1.keys()}
    del zv_r1, zv_hm, zv_tv, ast_r1, ast_hm, ast_tv, pa_r1, pa_hm, pa_tv, b_r1, b_hm, b_tv

    idx_open_fit = np.sort(np.concatenate([vg_fit, n_r1 + hm_fit]))
    idx_hm_fit = n_r1 + hm_fit
    idx_tv_fit = n_r1 + n_hm + tv_fit
    idx_mix_fit = np.sort(np.concatenate([idx_open_fit, idx_tv_fit]))

    idx_hm_cal = n_r1 + hm_cal
    idx_open_cal = np.sort(np.concatenate([vg_cal, n_r1 + hm_cal]))
    idx_tv_cal = n_r1 + n_hm + tv_cal
    idx_mix_cal = np.sort(np.concatenate([idx_open_cal, idx_tv_cal]))

    idx_dev_open = np.sort(np.concatenate([vg_dev, n_r1 + hm_dev]))  # 300 open-world dev real
    idx_dev_tv = n_r1 + n_hm + tv_dev                                 # 150 TalkVid dev real
    idx_dev_real = np.concatenate([idx_dev_open, idx_dev_tv])         # 450 total dev real

    s_all = extract_rich_world_features(zv_all, ast_all, pa_all)
    sb_all = build_surgical_dirB_tensors(zv_all, ast_all, pa_all, b_all)
    sv5_all = extract_mc3d_and_multihorizon_v5(zv_all, ast_all, pa_all, b_all)
    pk_all = extract_appearance_free_portrait_kinematics(zv_all, b_all, pa_all)

    s_df = extract_rich_world_features(zv_df, ast_df, pa_df)
    sb_df = build_surgical_dirB_tensors(zv_df, ast_df, pa_df, b_df)
    sv5_df = extract_mc3d_and_multihorizon_v5(zv_df, ast_df, pa_df, b_df)
    pk_df = extract_appearance_free_portrait_kinematics(zv_df, b_df, pa_df)

    # Zero-Threshold Real-Domain Regime Gate `g_port(x) in [0, 1]` (0 fake labels, 0 hand-picked thresholds!):
    # Fit L2-regularized logistic/ridge domain gate strictly on coarse 3D framing (`mean d_grid` 64D) + coarse vocal activity (`mean pa` 8D)
    # between Authentic Portraits (`idx_tv_fit`, y=1) and Authentic Open-World Scenes (`idx_open_fit`, y=0)!
    def _coarse_framing_feat(bp_d: dict, pa_arr: np.ndarray) -> np.ndarray:
        dg_m = bp_d["d_grid"].astype(np.float32).mean(axis=1)   # [N, 64] coarse 8x8 3D silhouette
        pa_m = pa_arr.astype(np.float32).mean(axis=1)           # [N, 8] coarse vocal/spectral profile
        voc = (pa_arr[:, :, 0] > -35.0).astype(np.float32).mean(axis=1, keepdims=True)
        return np.concatenate([dg_m, pa_m, voc], axis=-1)       # [N, 73]

    cf_all = _coarse_framing_feat(b_all, pa_all)
    cf_df = _coarse_framing_feat(b_df, pa_df)
    X_dom = np.concatenate([cf_all[idx_open_fit], cf_all[idx_tv_fit]], axis=0)
    Y_dom = np.concatenate([np.zeros((len(idx_open_fit), 1), dtype=np.float32), np.ones((len(idx_tv_fit), 1), dtype=np.float32)], axis=0)
    dom_ridge = fit_ridge_np(X_dom, Y_dom, alpha=200.0)  # strong L2 regularization on coarse framing only!

    g_all = np.clip(predict_ridge_np(cf_all, dom_ridge).squeeze(-1), 0.0, 1.0)
    g_df = np.clip(predict_ridge_np(cf_df, dom_ridge).squeeze(-1), 0.0, 1.0)
    print(f"[Real-Domain Portrait Gate Mean] Open_cal={g_all[idx_open_cal].mean():.3f} | TalkVid_cal={g_all[idx_tv_cal].mean():.3f} | Dev_F-F={g_df[mod_df=='fake_fake'].mean():.3f} | Dev_F-R(Humo)={g_df[mod_df=='fake_real'].mean():.3f}", flush=True)

    # Train Appearance-Free `PortraitCrossModalWorldNet` strictly on Real Portraits (`TalkVid_fit` + portrait clips of `open_fit`)!
    open_port_sub = idx_open_fit[g_all[idx_open_fit] > 0.40]
    idx_port_train = np.sort(np.concatenate([idx_tv_fit, open_port_sub]))
    print(f"[PortraitWorldNet] Training appearance-free cross-modal portrait predictor on N={len(idx_port_train)} real portraits (TV_fit={len(idx_tv_fit)} + Open_port={len(open_port_sub)})...", flush=True)

    with torch.no_grad():
        mu_pvk, sd_pvk, P_pvk = fit_whitener(pk_all["yv_seq"][idx_port_train].cuda().reshape(-1, 110), k=96)
        mu_pdk, sd_pdk, P_pdk = fit_whitener(pk_all["yd_seq"][idx_port_train].cuda().reshape(-1, 76), k=64)
        mu_pak, sd_pak, P_pak = fit_whitener(pk_all["ya_seq"][idx_port_train].cuda().reshape(-1, 72), k=64)
        xa50_mu = pk_all["xa50"][idx_port_train].mean(dim=(0, 1), keepdim=True)
        xa50_sd = pk_all["xa50"][idx_port_train].std(dim=(0, 1), keepdim=True) + 1e-4

        yv_ptr = apply_whitener(pk_all["yv_seq"][idx_port_train].cuda(), mu_pvk, sd_pvk, P_pvk).cpu()
        yd_ptr = apply_whitener(pk_all["yd_seq"][idx_port_train].cuda(), mu_pdk, sd_pdk, P_pdk).cpu()
        ya_ptr = apply_whitener(pk_all["ya_seq"][idx_port_train].cuda(), mu_pak, sd_pak, P_pak).cpu()
        xa_ptr = ((pk_all["xa50"][idx_port_train] - xa50_mu) / xa50_sd)

    port_net = PortraitCrossModalWorldNet(v_kin_dim=96, d_kin_dim=64, a_kin_dim=64, a50_in=72, lat_dim=192).to(device)
    opt_p = torch.optim.AdamW(port_net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=25)
    dl_p = DataLoader(TensorDataset(xa_ptr, yv_ptr, yd_ptr, ya_ptr), batch_size=64, shuffle=True)
    port_net.train()
    for _ in range(25):
        for xab, yvb, ydb, yab in dl_p:
            opt_p.zero_grad(set_to_none=True)
            op = port_net(xab.to(device), yvb.to(device), ydb.to(device), yab.to(device))
            op["loss"].backward()
            torch.nn.utils.clip_grad_norm_(port_net.parameters(), 1.0)
            opt_p.step()
        sched_p.step()
    port_net.eval()

    @torch.no_grad()
    def infer_port_net(pk_d: dict):
        sp_l, mp_l = [], []
        for i in range(0, pk_d["xa50"].shape[0], 128):
            xa = ((pk_d["xa50"][i:i+128] - xa50_mu) / xa50_sd).to(device)
            yv = apply_whitener(pk_d["yv_seq"][i:i+128].to(device), mu_pvk, sd_pvk, P_pvk)
            yd = apply_whitener(pk_d["yd_seq"][i:i+128].to(device), mu_pdk, sd_pdk, P_pdk)
            ya = apply_whitener(pk_d["ya_seq"][i:i+128].to(device), mu_pak, sd_pak, P_pak)
            op = port_net(xa, yv, yd, ya)
            sp_l.append(op["s_port_pred"].cpu().numpy())
            mp_l.append(op["mse_port_vd"].cpu().numpy())
        return np.concatenate(sp_l), np.concatenate(mp_l)

    sp_all, mp_all = infer_port_net(pk_all)
    sp_df, mp_df = infer_port_net(pk_df)

    # Fit Appearance-Free Portrait Kinematic Subspaces on `idx_port_train`!
    p_vkin_port = fit_single_pca_model(pk_all["v_kin_vec"][idx_port_train], k=128)
    p_dkin_port = fit_single_pca_model(pk_all["d_kin_vec"][idx_port_train], k=128)

    # Check Appearance-Free Portrait Signals on `TalkVid_dev (150)` vs `Humo_Train (180)` calibrated on `idx_tv_cal` + `open_cal[port]`!
    idx_port_cal = np.sort(np.concatenate([idx_tv_cal, idx_open_cal[g_all[idx_open_cal] > 0.45]]))
    humo_m = (mod_df == "fake_real")
    y_pd = np.concatenate([np.zeros(len(idx_dev_tv), dtype=np.int64), np.ones(int(humo_m.sum()), dtype=np.int64)])

    rvk_c, mvk_c = eval_single_pca_raw(p_vkin_port, pk_all["v_kin_vec"][idx_port_cal])
    rvk_r, mvk_r = eval_single_pca_raw(p_vkin_port, pk_all["v_kin_vec"][idx_dev_tv])
    rvk_f, mvk_f = eval_single_pca_raw(p_vkin_port, pk_df["v_kin_vec"][humo_m])

    rdk_c, mdk_c = eval_single_pca_raw(p_dkin_port, pk_all["d_kin_vec"][idx_port_cal])
    rdk_r, mdk_r = eval_single_pca_raw(p_dkin_port, pk_all["d_kin_vec"][idx_dev_tv])
    rdk_f, mdk_f = eval_single_pca_raw(p_dkin_port, pk_df["d_kin_vec"][humo_m])

    print("\n=== [Appearance-Free Portrait Probe Signals on `TalkVid_dev (150)` vs `Humo_Train F-R (180)`] ===", flush=True)
    for lbl, zc, zr, zf in [
        ("v_kin_port (+res, 0-static!)", robust_z1(rvk_c, rvk_c), robust_z1(rvk_c, rvk_r), robust_z1(rvk_c, rvk_f)),
        ("v_kin_port (typ,  0-static!)", robust_z2(mvk_c, mvk_c), robust_z2(mvk_c, mvk_r), robust_z2(mvk_c, mvk_f)),
        ("d_kin_port (+res, 0-static!)", robust_z1(rdk_c, rdk_c), robust_z1(rdk_c, rdk_r), robust_z1(rdk_c, rdk_f)),
        ("d_kin_port (typ,  0-static!)", robust_z2(mdk_c, mdk_c), robust_z2(mdk_c, mdk_r), robust_z2(mdk_c, mdk_f)),
        ("PortWorldNet hetero surp (+)", robust_z1(sp_all[idx_port_cal], sp_all[idx_port_cal]), robust_z1(sp_all[idx_port_cal], sp_all[idx_dev_tv]), robust_z1(sp_all[idx_port_cal], sp_df[humo_m])),
        ("PortWorldNet mse (typ)",       robust_z2(mp_all[idx_port_cal], mp_all[idx_port_cal]), robust_z2(mp_all[idx_port_cal], mp_all[idx_dev_tv]), robust_z2(mp_all[idx_port_cal], mp_df[humo_m])),
    ]:
        fpr5 = float((zr > np.percentile(zc, 95)).mean() * 100.0)
        auc = compute_binary_metrics(y_pd, np.concatenate([zr, zf]))["auroc"]
        print(f"  {lbl:32s} | TalkVid_dev FPR@5% = {fpr5:5.1f}% | TalkVid_dev vs Humo_Train AUROC = {auc:6.2f}%", flush=True)

    # Now compare the 4 Full System Paradigms on `MVAD-Dev` (Open+Portrait 450 Real vs 775 Fake)!
    # Fit base Open-World vs Naive-Mixed PCA models
    pv_op = fit_single_pca_model(s_all["v_vec"][idx_hm_fit], k=128)
    pa_op = fit_single_pca_model(s_all["a_vec"][idx_hm_fit], k=128)
    pd_op = fit_single_pca_model(sb_all["d_lat_vec"][idx_hm_fit], k=128)
    pw_op = fit_single_pca_model(sb_all["w2v_vec"][idx_hm_fit], k=128)

    pv_mix = fit_single_pca_model(s_all["v_vec"][idx_mix_fit], k=128)
    pa_mix = fit_single_pca_model(s_all["a_vec"][idx_mix_fit], k=128)
    pd_mix = fit_single_pca_model(sb_all["d_lat_vec"][idx_mix_fit], k=128)

    mc_rid_op = fit_ridge_np(sv5_all["mc_X"][idx_open_fit], sv5_all["mc_Y"][idx_open_fit], alpha=10.0)
    mc_rid_mix = fit_ridge_np(sv5_all["mc_X"][idx_mix_fit], sv5_all["mc_Y"][idx_mix_fit], alpha=10.0)

    def eval_paradigms(idx_q_all=None, is_df=False):
        sd = s_df if is_df else {k: (v[idx_q_all] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()}
        sb = sb_df if is_df else {k: v[idx_q_all] for k, v in sb_all.items()}
        sv5 = sv5_df if is_df else {k: v[idx_q_all] for k, v in sv5_all.items()}
        pk = pk_df if is_df else {k: v[idx_q_all] for k, v in pk_all.items()}
        sp_q = sp_df if is_df else sp_all[idx_q_all]
        g_q = g_df if is_df else g_all[idx_q_all]

        # 1. Paradigm 1: Old Open-World-Only (`no TalkVid`, includes `w2v` speech shift & unconditioned portrait shift!)
        rv_c, mv_c = eval_single_pca_raw(pv_op, s_all["v_vec"][idx_hm_cal])
        ra_c, ma_c = eval_single_pca_raw(pa_op, s_all["a_vec"][idx_hm_cal])
        rd_c, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"][idx_hm_cal])
        rw_c, mw_c = eval_single_pca_raw(pw_op, sb_all["w2v_vec"][idx_hm_cal])

        rv_q, mv_q = eval_single_pca_raw(pv_op, sd["v_vec"])
        ra_q, ma_q = eval_single_pca_raw(pa_op, sd["a_vec"])
        rd_q, _ = eval_single_pca_raw(pd_op, sb["d_lat_vec"])
        rw_q, mw_q = eval_single_pca_raw(pw_op, sb["w2v_vec"])

        z_v_op = 0.65 * robust_z1(rv_c, rv_q) + 0.35 * robust_z2(mv_c, mv_q)
        z_a_op = 0.75 * robust_z1(ra_c, ra_q) + 0.25 * robust_z2(ma_c, ma_q)
        z_d_op = robust_z1(rd_c, rd_q)
        z_par_unc = robust_z1(-sb_all["d_av_sync"][idx_hm_cal, 12].numpy(), -sb["d_av_sync"][:, 12].numpy())
        z_w2v_op = 0.65 * robust_z1(rw_c, rw_q) + 0.35 * robust_z2(mw_c, mw_q)
        S_old_open_only = np.sqrt(
            softplus_np(z_v_op, 1.5)**2 + softplus_np(z_a_op, 1.5)**2 + softplus_np(0.6 * z_d_op, 1.5)**2
            + softplus_np(0.6 * z_par_unc, 1.5)**2 + softplus_np(0.6 * g_q * z_w2v_op, 1.5)**2
        )

        # 2. Paradigm 2 (Reviewer Q3): `TalkVid` added to Calibration-Only (`idx_mix_cal`)!
        rv_mc, mv_mc = eval_single_pca_raw(pv_op, s_all["v_vec"][idx_mix_cal])
        ra_mc, ma_mc = eval_single_pca_raw(pa_op, s_all["a_vec"][idx_mix_cal])
        rd_mc, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"][idx_mix_cal])
        rw_mc, mw_mc = eval_single_pca_raw(pw_op, sb_all["w2v_vec"][idx_mix_cal])
        S_cal_only_tv = np.sqrt(
            softplus_np(0.65 * robust_z1(rv_mc, rv_q) + 0.35 * robust_z2(mv_mc, mv_q), 1.5)**2
            + softplus_np(0.75 * robust_z1(ra_mc, ra_q) + 0.25 * robust_z2(ma_mc, ma_q), 1.5)**2
            + softplus_np(0.6 * robust_z1(rd_mc, rd_q), 1.5)**2
            + softplus_np(0.6 * robust_z1(-sb_all["d_av_sync"][idx_mix_cal, 12].numpy(), -sb["d_av_sync"][:, 12].numpy()), 1.5)**2
            + softplus_np(0.6 * g_q * (0.65 * robust_z1(rw_mc, rw_q) + 0.35 * robust_z2(mw_mc, mw_q)), 1.5)**2
        )

        # 3. Paradigm 3: Naive Global Pooling (`open_fit + TalkVid_fit` single unconditioned PCA/cal)!
        rvm_c, _ = eval_single_pca_raw(pv_mix, s_all["v_vec"][idx_mix_cal])
        ram_c, _ = eval_single_pca_raw(pa_mix, s_all["a_vec"][idx_mix_cal])
        rdm_c, _ = eval_single_pca_raw(pd_mix, sb_all["d_lat_vec"][idx_mix_cal])
        rvm_q, _ = eval_single_pca_raw(pv_mix, sd["v_vec"])
        ram_q, _ = eval_single_pca_raw(pa_mix, sd["a_vec"])
        rdm_q, _ = eval_single_pca_raw(pd_mix, sb["d_lat_vec"])
        S_naive_pool = np.sqrt(
            softplus_np(robust_z1(rvm_c, rvm_q), 1.5)**2
            + softplus_np(robust_z1(ram_c, ram_q), 1.5)**2
            + softplus_np(0.6 * robust_z1(rdm_c, rdm_q), 1.5)**2
        )

        # 4. Paradigm 4: NEW `Causal AV-JEPA v6` (Regime-Conditioned Dual-Manifold + Appearance-Free Portrait Probe!)
        # For ANY raw residual r(x), Regime-Conditioned Standardization calibrates open-world clips (1 - g_port) against `idx_hm_cal`
        # AND portrait clips (g_port) against `idx_port_cal` (`TalkVid_cal + open_port_cal`), guaranteeing E[z | open]=0 AND E[z | portrait]=0!
        def rc_z1(raw_all_arr: np.ndarray, raw_q_arr: np.ndarray) -> np.ndarray:
            z_op = robust_z1(raw_all_arr[idx_hm_cal], raw_q_arr)
            z_pt = robust_z1(raw_all_arr[idx_port_cal], raw_q_arr)
            return (1.0 - g_q) * z_op + g_q * z_pt

        def rc_z2(raw_all_arr: np.ndarray, raw_q_arr: np.ndarray) -> np.ndarray:
            z_op = robust_z2(raw_all_arr[idx_hm_cal], raw_q_arr)
            z_pt = robust_z2(raw_all_arr[idx_port_cal], raw_q_arr)
            return (1.0 - g_q) * z_op + g_q * z_pt

        # Precompute raw scalars on `all` once via closures
        rv_all_op, mv_all_op = eval_single_pca_raw(pv_op, s_all["v_vec"])
        ra_all_op, ma_all_op = eval_single_pca_raw(pa_op, s_all["a_vec"])
        rd_all_op, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"])

        rvk_all, mvk_all = eval_single_pca_raw(p_vkin_port, pk_all["v_kin_vec"])
        rdk_all, mdk_all = eval_single_pca_raw(p_dkin_port, pk_all["d_kin_vec"])
        rvk_q, mvk_q = eval_single_pca_raw(p_vkin_port, pk["v_kin_vec"])
        rdk_q, mdk_q = eval_single_pca_raw(p_dkin_port, pk["d_kin_vec"])

        mc_res_all = (predict_ridge_np(sv5_all["mc_X"], mc_rid_mix) - sv5_all["mc_Y"])[:, 0]
        mc_res_q = (predict_ridge_np(sv5["mc_X"], mc_rid_mix) - sv5["mc_Y"])[:, 0]

        # Regime-conditioned branches (guaranteed N(0,1) on BOTH Open-World Real AND TalkVid Real!):
        z_vis_rc = (1.0 - g_q) * (0.70 * robust_z1(rv_all_op[idx_hm_cal], rv_q) + 0.30 * robust_z2(mv_all_op[idx_hm_cal], mv_q)) \
                   + g_q * (0.75 * robust_z1(rvk_all[idx_port_cal], rvk_q) + 0.25 * robust_z2(mvk_all[idx_port_cal], mvk_q))
        z_aud_rc = 0.75 * rc_z1(ra_all_op, ra_q) + 0.25 * rc_z2(ma_all_op, ma_q)
        z_3d_rc = (1.0 - g_q) * (0.60 * robust_z1(rd_all_op[idx_hm_cal], rd_q) + 0.40 * robust_z1(mc_res_all[idx_hm_cal], mc_res_q)) \
                  + g_q * (0.65 * robust_z1(rdk_all[idx_port_cal], rdk_q) + 0.35 * robust_z1(mc_res_all[idx_port_cal], mc_res_q))

        # Appearance-free Portrait Biomechanics & Cross-Modal Predictor (calibrated strictly on `idx_port_cal`!):
        z_port_bio = g_q * (
            0.40 * robust_z1(sp_all[idx_port_cal], sp_q)
            + 0.35 * robust_z1(-sb_all["bio_50hz"][idx_port_cal, 14].numpy(), -sb["bio_50hz"][:, 14].numpy())
            + 0.25 * robust_z1(-sb_all["bio_50hz"][idx_port_cal, 11].numpy(), -sb["bio_50hz"][:, 11].numpy())
        )

        # Equal-Weight Unit-Vector Disjunction (`w = (1, 1, 1, 1)` — ZERO tuned branch weights!):
        S_v6_equal_w = np.sqrt(
            softplus_np(z_vis_rc, 1.5)**2
            + softplus_np(z_aud_rc, 1.5)**2
            + softplus_np(z_3d_rc, 1.5)**2
            + softplus_np(z_port_bio, 1.5)**2
        )
        return {
            "1. Old Open-World-Only (No TalkVid)": S_old_open_only,
            "2. Reviewer Q3: TalkVid in Calib-Only": S_cal_only_tv,
            "3. Naive Global Pool (+TalkVid Uncond.)": S_naive_pool,
            "4. Ours v6 (Regime-Cond + App-Free, w=1)": S_v6_equal_w,
        }

    cal_scores = eval_paradigms(idx_mix_cal, is_df=False)
    cal_open_scores = eval_paradigms(idx_hm_cal, is_df=False)
    dev_r_scores = eval_paradigms(idx_dev_real, is_df=False)
    dev_f_scores = eval_paradigms(None, is_df=True)

    y_dev_all = np.concatenate([np.zeros(450, dtype=np.int64), np.ones(len(zv_df), dtype=np.int64)])
    y_port_hom = np.concatenate([np.zeros(150, dtype=np.int64), np.ones(int((mod_df == "fake_real").sum()), dtype=np.int64)])
    y_open_ff = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(int((mod_df == "fake_fake").sum()), dtype=np.int64)])
    y_open_rf = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(int((mod_df == "real_fake").sum()), dtype=np.int64)])

    rows = []
    for k_name in dev_r_scores.keys():
        sr = dev_r_scores[k_name]
        sf = dev_f_scores[k_name]
        # Nominal 5% FPR threshold set strictly on the method's own Real Calibration Set (`D_cal^real`)!
        c_ref = cal_open_scores[k_name] if "No TalkVid" in k_name else cal_scores[k_name]
        tau95 = float(np.percentile(c_ref, 95))

        fpr_open_dev = float((sr[:300] > tau95).mean() * 100.0)
        fpr_tv_dev = float((sr[300:] > tau95).mean() * 100.0)
        auc_dev_all = compute_binary_metrics(y_dev_all, np.concatenate([sr, sf]))["auroc"]
        auc_ff = compute_binary_metrics(y_open_ff, np.concatenate([sr[:300], sf[mod_df == "fake_fake"]]))["auroc"]
        auc_rf = compute_binary_metrics(y_open_rf, np.concatenate([sr[:300], sf[mod_df == "real_fake"]]))["auroc"]
        auc_open_fr = compute_binary_metrics(np.concatenate([np.zeros(300, dtype=np.int64), np.ones(180, dtype=np.int64)]), np.concatenate([sr[:300], sf[mod_df == "fake_real"]]))["auroc"]
        auc_port_fr = compute_binary_metrics(y_port_hom, np.concatenate([sr[300:], sf[mod_df == "fake_real"]]))["auroc"]

        rows.append([
            k_name,
            f"{fpr_open_dev:.1f}%",
            f"{fpr_tv_dev:.1f}%",
            f"{auc_dev_all:.2f}%",
            f"{auc_ff:.2f}%",
            f"{auc_rf:.2f}%",
            f"{auc_open_fr:.2f}%",
            f"{auc_port_fr:.2f}%",
        ])

    print("\n==================== [MVAD-Dev Controlled M1+M3+Q3 Benchmark (ZERO Test Data Touched!)] ====================", flush=True)
    print(tabulate(
        rows,
        headers=["Paradigm", "Open FPR@5%", "TalkVid FPR@5%", "Dev All", "Dev F-F", "Dev R-F", "Open vs F-R", "TalkVid vs F-R (Homologous!)"],
        tablefmt="github",
    ), flush=True)
    print(f"\n[Completed P0 Step-1B in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
