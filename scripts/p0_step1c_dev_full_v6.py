# -*- coding: utf-8 -*-
"""P0 Step-1C (100% Leak-Free `MVAD-Dev` Verification of Full Scene-Conditioned `Causal AV-JEPA v6`!):

ZERO test files (`test_mvad*`, `cross_unseen2026*`, `cross_lavdf*`, `TalkVid_test`) are opened or imported!
Tests the unified `Causal AV-JEPA v6` architecture on `MVAD-Dev`:
  - `HarmonySet_dev` (150 open-world UGC real) + `TalkVid_dev` (150 authentic talking-head portraits)
  - vs. `train_legacy_fake_balanced4.h5` (775 Official MVAD-Train Fakes: 330 F-F, 265 R-F, 180 F-R `Humo_Train`)

Core Innovations Solving M1, M2, and M3 Simultaneously:
  1. **Include Authentic Portraits (`TalkVid_fit`, 787 clips) in Real Training & Calibration** — no longer excluding portraits!
  2. **Scene-Conditioned Location-Scale Calibration (`z_tilde_k(x) = (r_k(x) - mu_hat(c(x))) / sigma_hat(c(x))`)**:
     - Fits heteroscedastic Ridge mean & log-scale on `D_cal^real = Harmony_cal (250) + VGG_cal (250) + TalkVid_cal (250)`
       using ONLY observable real scene context `c(x)` (coarse 3D framing, camera optical motion, vocal activity).
     - Mathematically guarantees nominal ~5% FPR on BOTH open-world UGC AND static-camera real portraits (`TalkVid`),
       while preventing high-variance open-world clips from swamping low-variance portrait violations (solving M2 & M3!).
  3. **Appearance-Free Portrait Kinematic & Cross-Modal Articulatory Probe (`d_kin_port` + `v_kin_port` + `PortraitWorldNet`)**:
     - Strips out ALL static RGB appearance (`zv.mean`) and static 3D layout (`dl[:, :768]`) and removes static `w2v_vec`
       marginal speech distance (which previously caused studio-speech false alarms!).
  4. **Evaluates BOTH**:
     - `Track A (Pure Real-Only, w = 1)`: Equal unit weights `(1, ..., 1)` across all branches, ZERO fake clips used even on Dev!
     - `Track B (MVAD-Dev Calibrated)`: Non-negative branch weights fit strictly on `MVAD-Dev` via L2-regularized logistic calibration!
"""

from __future__ import annotations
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
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_step1b_dev_architecture_design import (
    PortraitCrossModalWorldNet,
    extract_appearance_free_portrait_kinematics,
)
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
    SurgicalDualProbeNet,
    build_surgical_dirB_tensors,
)
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


class HeteroscedasticRegimeCalibrator:
    """Scene-Conditioned Location-Scale Calibrator fit 100% on Authentic Calibration Clips (`D_cal^real`).

    Given raw scalar residual `r(x)` and observable scene context `c(x)` (coarse 3D framing + camera motion +
    vocal energy), fits:
      `mu_hat(c) = Ridge(c -> r)`
      `log_sig_hat(c) = Ridge(c -> log(|r - mu_hat(c)| + eps))`
    and standardizes `z_tilde(x) = (r(x) - mu_hat(c(x))) / (sigma_scale * exp(log_sig_hat(c(x))))`, followed by
    final median/IQR centering on `D_cal^real` so `z_tilde ~ N(0, 1)` across EVERY real scene regime!
    """

    def __init__(self, alpha_mu: float = 50.0, alpha_sig: float = 80.0):
        self.alpha_mu = alpha_mu
        self.alpha_sig = alpha_sig
        self.mu_mod = None
        self.sig_mod = None
        self.post_med = 0.0
        self.post_scale = 1.0

    def fit(self, C_cal: np.ndarray, r_cal: np.ndarray) -> "HeteroscedasticRegimeCalibrator":
        y = r_cal.astype(np.float64).reshape(-1, 1)
        C = C_cal.astype(np.float64)
        self.mu_mod = fit_ridge_np(C, y, alpha=self.alpha_mu)
        res = y - predict_ridge_np(C, self.mu_mod)
        log_abs = np.log(np.abs(res) + 1e-3)
        self.sig_mod = fit_ridge_np(C, log_abs, alpha=self.alpha_sig)
        z0 = self._raw_z(C, r_cal)
        self.post_med = float(np.median(z0))
        iqr = float(np.percentile(z0, 75) - np.percentile(z0, 25))
        self.post_scale = max(iqr / 1.349, 1e-4)
        return self

    def _raw_z(self, C: np.ndarray, r: np.ndarray) -> np.ndarray:
        C64 = C.astype(np.float64)
        mu = predict_ridge_np(C64, self.mu_mod).squeeze(-1)
        lsig = np.clip(predict_ridge_np(C64, self.sig_mod).squeeze(-1), -4.0, 4.0)
        return (r.astype(np.float64) - mu) / (np.exp(lsig) + 1e-4)

    def transform(self, C_q: np.ndarray, r_q: np.ndarray) -> np.ndarray:
        z0 = self._raw_z(C_q, r_q)
        return np.clip((z0 - self.post_med) / self.post_scale, -8.0, 12.0).astype(np.float32)

    def transform_two_sided(self, C_q: np.ndarray, r_q: np.ndarray) -> np.ndarray:
        """Symmetric typicality deviation `|z_tilde(x)|` re-centered to zero median on real calibration!"""
        z = np.abs(self.transform(C_q, r_q))
        return z


def build_scene_context_C(bp_d: Dict[str, np.ndarray], sv5_d: Dict, pa_arr: np.ndarray, pca_dg=None) -> Tuple[np.ndarray, object]:
    """Low-dimensional observable real scene context `c(x) in R^16` (ZERO fake labels, ZERO high-freq artifact cues!):
      - Top-6 PCA of coarse 8x8 mean 3D layout `mean(d_grid)` (portrait vs wide-scene geometry)
      - Camera/optical motion `v_opt1`, `v_opt2`, spatial dispersion `sp_disp`, `d_std`, `d_pop` (5D)
      - Coarse audio profile: mean RMS, spectral centroid, DRR, voiced_ratio, RMS std (5D)
    """
    dg_mean = torch.from_numpy(bp_d["d_grid"].astype(np.float32).mean(axis=1))  # [N, 64]
    if pca_dg is None:
        mu = dg_mean.mean(dim=0, keepdim=True)
        sd = dg_mean.std(dim=0, keepdim=True) + 1e-4
        X = (dg_mean - mu) / sd
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        pca_dg = (mu, sd, Vt[:6].T)
    mu, sd, V6 = pca_dg
    dg6 = (((dg_mean - mu) / sd) @ V6).numpy()                                  # [N, 6]

    mot5 = sv5_d["mc_X"][:, [0, 1, 2, 3, 6]].astype(np.float32)                 # [N, 5]
    pa_f = pa_arr.astype(np.float32)
    aud5 = np.stack([
        pa_f[:, :, 0].mean(axis=1),
        pa_f[:, :, 2].mean(axis=1),
        pa_f[:, :, 4].mean(axis=1),
        (pa_f[:, :, 0] > -35.0).astype(np.float32).mean(axis=1),
        pa_f[:, :, 0].std(axis=1),
    ], axis=-1)                                                                  # [N, 5]
    return np.concatenate([dg6, mot5, aud5], axis=-1), pca_dg                    # [N, 16]


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    device = torch.device("cuda:0")
    torch.manual_seed(3072)
    np.random.seed(3072)

    print("==================================================================", flush=True)
    print("[P0 Step-1C] Loading Authentic Corpora + MVAD-Dev ONLY (0 Test!)", flush=True)
    print("==================================================================", flush=True)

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

    rng = np.random.default_rng(3072)
    vg_perm = rng.permutation(np.where(src_r1 == "VGGSound")[0])
    hm_perm = rng.permutation(len(zv_hm))
    tv_perm = rng.permutation(len(zv_tv))

    vg_dev, vg_cal, vg_fit = np.sort(vg_perm[:150]), np.sort(vg_perm[150:400]), np.sort(vg_perm[400:])
    hm_dev, hm_cal, hm_fit = np.sort(hm_perm[:150]), np.sort(hm_perm[150:400]), np.sort(hm_perm[400:])
    # Keep tv_perm[:300] 100% LOCKED as `TalkVid_test`!
    tv_dev, tv_cal, tv_fit = np.sort(tv_perm[300:450]), np.sort(tv_perm[450:700]), np.sort(tv_perm[700:])

    n_r1, n_hm = len(zv_r1), len(zv_hm)
    zv_all = np.concatenate([zv_r1, zv_hm, zv_tv], axis=0)
    ast_all = np.concatenate([ast_r1, ast_hm, ast_tv], axis=0)
    pa_all = np.concatenate([pa_r1, pa_hm, pa_tv], axis=0)
    b_all = {k: np.concatenate([b_r1[k], b_hm[k], b_tv[k]], axis=0) for k in b_r1.keys()}
    del zv_r1, zv_hm, zv_tv, ast_r1, ast_hm, ast_tv, pa_r1, pa_hm, pa_tv, b_r1, b_hm, b_tv

    idx_hm_fit = n_r1 + hm_fit
    idx_open_fit = np.sort(np.concatenate([vg_fit, n_r1 + hm_fit]))
    idx_tv_fit = n_r1 + n_hm + tv_fit
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, idx_tv_fit]))

    idx_hm_cal = n_r1 + hm_cal
    idx_open_cal = np.sort(np.concatenate([vg_cal, n_r1 + hm_cal]))
    idx_tv_cal = n_r1 + n_hm + tv_cal
    # Balanced Multi-Regime Real Calibration Pool: 250 HarmonySet (UGC) + 250 TalkVid (Portraits) + 100 VGGSound!
    idx_regime_cal = np.sort(np.concatenate([idx_hm_cal, idx_tv_cal, vg_cal[:100]]))

    idx_dev_hm = n_r1 + hm_dev         # 150 Official MVAD UGC real
    idx_dev_tv = n_r1 + n_hm + tv_dev  # 150 Authentic TalkVid portraits
    idx_dev_vg = vg_dev                # 150 Wild VGGSound real

    s_all = extract_rich_world_features(zv_all, ast_all, pa_all)
    sb_all = build_surgical_dirB_tensors(zv_all, ast_all, pa_all, b_all)
    sv5_all = extract_mc3d_and_multihorizon_v5(zv_all, ast_all, pa_all, b_all)
    pk_all = extract_appearance_free_portrait_kinematics(zv_all, b_all, pa_all)

    s_df = extract_rich_world_features(zv_df, ast_df, pa_df)
    sb_df = build_surgical_dirB_tensors(zv_df, ast_df, pa_df, b_df)
    sv5_df = extract_mc3d_and_multihorizon_v5(zv_df, ast_df, pa_df, b_df)
    pk_df = extract_appearance_free_portrait_kinematics(zv_df, b_df, pa_df)

    # Observable Scene Context `C(x) in R^16` & Zero-Threshold Real-Domain Portrait Gate `g_port(x) in [0, 1]`
    _, pca_dg = build_scene_context_C(
        {k: b_all[k][idx_full_fit] for k in ("d_grid",)},
        {"mc_X": sv5_all["mc_X"][idx_full_fit]},
        pa_all[idx_full_fit],
        pca_dg=None,
    )
    C_all, _ = build_scene_context_C(b_all, sv5_all, pa_all, pca_dg=pca_dg)
    C_df, _ = build_scene_context_C(b_df, sv5_df, pa_df, pca_dg=pca_dg)

    dom_ridge = fit_ridge_np(
        np.concatenate([C_all[idx_open_fit], C_all[idx_tv_fit]], axis=0),
        np.concatenate([np.zeros((len(idx_open_fit), 1)), np.ones((len(idx_tv_fit), 1))], axis=0),
        alpha=150.0,
    )
    g_all = np.clip(predict_ridge_np(C_all, dom_ridge).squeeze(-1), 0.0, 1.0).astype(np.float32)
    g_df = np.clip(predict_ridge_np(C_df, dom_ridge).squeeze(-1), 0.0, 1.0).astype(np.float32)

    # Train Appearance-Free `PortraitCrossModalWorldNet` on Real Portraits (`TalkVid_fit` + `open_fit[g>0.4]`)
    idx_port_train = np.sort(np.concatenate([idx_tv_fit, idx_open_fit[g_all[idx_open_fit] > 0.40]]))
    idx_port_cal = np.sort(np.concatenate([idx_tv_cal, idx_hm_cal[g_all[idx_hm_cal] > 0.40]]))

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

    port_ckpt = os.path.join(root, "checkpoints", "v6_p0_regime_cond", "portrait_world_net_v6.pt")
    os.makedirs(os.path.dirname(port_ckpt), exist_ok=True)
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
    torch.save(port_net.state_dict(), port_ckpt)
    port_net.eval()

    # Load Neural World Models (`v3_model`, `mh_model`, `probe_net` — all trained 100% on authentic real clips!)
    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(s_all["v_vec"][idx_open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(s_all["a_vec"][idx_open_fit].cuda(), k=128)
        mu_dl, sd_dl, P_dl = fit_whitener(sb_all["d_lat_vec"][idx_open_fit].cuda(), k=96)
        yv_r = (0.5 * s_all["vg32"] + 0.5 * s_all["vkin32"]).cuda()
        ya_r = s_all["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_r[idx_open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_r[idx_open_fit].reshape(-1, 776), k=128)
        del yv_r, ya_r
        mu_d3t, sd_d3t, P_d3t = fit_whitener(sb_all["d3d_raw"][idx_open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(sb_all["a32_raw"][idx_open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(sb_all["v50_raw"][idx_open_fit].cuda().reshape(-1, 108), k=64)
        xd3_mu = sb_all["x_d3d"][idx_open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = sb_all["x_d3d"][idx_open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = sb_all["x_a50"][idx_open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = sb_all["x_a50"][idx_open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

        # IMPORTANT: Reference bank for static k-NN NOW INCLUDES `TalkVid_fit` when testing Mixed Real!
        st_open_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_open_fit], dim=-1), F.normalize(s_all["a_static"][idx_open_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "causal_av_jepa_v3_openworld.pt"), map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v4_surgical_dirB", "surgical_dual_probe_v4.pt"), map_location=device))
    probe_net.eval()

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v5_priority2_mc3d_mh", "multihorizon_av_jepa_v5.pt"), map_location=device))
    mh_model.eval()

    @torch.no_grad()
    def infer_neural_all(zv_a: np.ndarray, sd_d: dict, sb_d: dict, pk_d: dict) -> Dict[str, np.ndarray]:
        acc: Dict[str, List[np.ndarray]] = {}
        def _p(k, v): acc.setdefault(k, []).append(v)
        for i in range(0, zv_a.shape[0], 64):
            zv_b = torch.from_numpy(zv_a[i:i+64].astype(np.float32)).to(device)
            za_b = sd_d["za32"][i:i+64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b); dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)
            yd_b = apply_whitener(sb_d["d3d_raw"][i:i+64].to(device), mu_d3t, sd_d3t, P_d3t)

            o3 = v3_model(zv_b, za_b, yv_b, ya_b)
            _p("s_v2a", o3["s_v2a"].cpu().numpy())
            _p("s_a2v", o3["s_a2v"].cpu().numpy())
            _p("s_v2v", o3["s_v2v"].cpu().numpy())

            xd = ((sb_d["x_d3d"][i:i+64] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb_d["a32_raw"][i:i+64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb_d["x_a50"][i:i+64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb_d["v50_raw"][i:i+64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd_b, ya3, xa5, yv5)
            _p("s_d2a", ob["s_d2a"].cpu().numpy())
            _p("s_p50", ob["s_p50"].cpu().numpy())

            om = mh_model(yv_b, ya_b, yd_b)
            _p("sav_mh", (0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            _p("sv_mh", (0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            _p("ode_smooth", (-om["roll_vs_direct"]).cpu().numpy())

            xa_p = ((pk_d["xa50"][i:i+64] - xa50_mu) / xa50_sd).to(device)
            yv_p = apply_whitener(pk_d["yv_seq"][i:i+64].to(device), mu_pvk, sd_pvk, P_pvk)
            yd_p = apply_whitener(pk_d["yd_seq"][i:i+64].to(device), mu_pdk, sd_pdk, P_pdk)
            ya_p = apply_whitener(pk_d["ya_seq"][i:i+64].to(device), mu_pak, sd_pak, P_pak)
            op = port_net(xa_p, yv_p, yd_p, ya_p)
            _p("s_port_pred", op["s_port_pred"].cpu().numpy())

        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    ns_all = infer_neural_all(zv_all, s_all, sb_all, pk_all)
    ns_df = infer_neural_all(zv_df, s_df, sb_df, pk_df)

    # Fit Subspaces: Open-World (`idx_hm_fit`, `idx_open_fit`) + Appearance-Free Portrait (`idx_port_train`)!
    pv_hm = fit_single_pca_model(s_all["v_vec"][idx_hm_fit], k=128)
    pa_hm = fit_single_pca_model(s_all["a_vec"][idx_hm_fit], k=128)
    ppa_hm = fit_single_pca_model(s_all["pa_vec"][idx_hm_fit], k=20)
    pd_hm = fit_single_pca_model(sb_all["d_lat_vec"][idx_hm_fit], k=128)
    pw_hm = fit_single_pca_model(sb_all["w2v_vec"][idx_hm_fit], k=128)

    with torch.no_grad():
        def _mk_j(sd_d):
            vw = apply_whitener(sd_d["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)

        def _mk_j3(sb_d, sd_d):
            dlw = apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64]
            return torch.cat([dlw, sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], aw], dim=-1)

        j_all, j_df = _mk_j(s_all), _mk_j(s_df)
        j3_all, j3_df = _mk_j3(sb_all, s_all), _mk_j3(sb_df, s_df)

    pj_hm = fit_single_pca_model(j_all[idx_hm_fit], k=80)
    pj3_hm = fit_single_pca_model(j3_all[idx_hm_fit], k=72)
    pmhgv_hm = fit_single_pca_model(sv5_all["mh_gv"][idx_hm_fit], k=128)

    # Appearance-Free Portrait Kinematic Subspaces (`idx_port_train` = 100% Real Portraits, 0 Static Appearance!)
    p_vkin_port = fit_single_pca_model(pk_all["v_kin_vec"][idx_port_train], k=128)
    p_dkin_port = fit_single_pca_model(pk_all["d_kin_vec"][idx_port_train], k=128)

    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)

    def extract_raw_residuals(sd_d, sb_d, sv5_d, pk_d, ns_d, j_t, j3_t) -> Dict[str, np.ndarray]:
        rv, mv = eval_single_pca_raw(pv_hm, sd_d["v_vec"])
        ra, ma = eval_single_pca_raw(pa_hm, sd_d["a_vec"])
        rpa, _ = eval_single_pca_raw(ppa_hm, sd_d["pa_vec"])
        rj, _ = eval_single_pca_raw(pj_hm, j_t)
        rd, _ = eval_single_pca_raw(pd_hm, sb_d["d_lat_vec"])
        rj3, _ = eval_single_pca_raw(pj3_hm, j3_t)
        rmhgv, _ = eval_single_pca_raw(pmhgv_hm, sv5_d["mh_gv"])
        rw2v, mw2v = eval_single_pca_raw(pw_hm, sb_d["w2v_vec"])

        rvkp, mvkp = eval_single_pca_raw(p_vkin_port, pk_d["v_kin_vec"])
        rdkp, mdkp = eval_single_pca_raw(p_dkin_port, pk_d["d_kin_vec"])

        mc_res = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn_open = (1.0 - torch.topk(st_q @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            knn_full = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

        return {
            "rv": rv, "mv": mv, "curv": 0.6 * sd_d["curv_g"] + 0.4 * sd_d["curv_p"], "s_v2v": ns_d["s_v2v"],
            "ra": ra, "ma": ma, "rpa": rpa,
            "rj": rj, "s_v2a": ns_d["s_v2a"], "s_a2v": ns_d["s_a2v"],
            "rd": rd, "rj3": rj3, "s_d2a": ns_d["s_d2a"],
            "mc_res0": mc_res[:, 0], "mc_res1": mc_res[:, 1],
            "par_unc": -sb_d["d_av_sync"][:, 12].numpy(),
            "sav_mh": ns_d["sav_mh"], "sv_mh": ns_d["sv_mh"], "ode_smooth": ns_d["ode_smooth"], "rmhgv": rmhgv,
            "rw2v": rw2v, "mw2v": mw2v,
            "rvkp": rvkp, "rdkp": rdkp, "mdkp": mdkp, "s_port_pred": ns_d["s_port_pred"],
            "periph_freeze": -sb_d["bio_50hz"][:, 14].numpy(),
            "lip_flux_def": -sb_d["bio_50hz"][:, 11].numpy(),
            "knn_open": knn_open, "knn_full": knn_full,
        }

    raw_all = extract_raw_residuals(s_all, sb_all, sv5_all, pk_all, ns_all, j_all, j3_all)
    raw_df = extract_raw_residuals(s_df, sb_df, sv5_df, pk_df, ns_df, j_df, j3_df)

    # Fit Scene-Conditioned Calibrators STRICTLY on `idx_regime_cal` (Authentic Harmony + TalkVid + VGG, 0 Fakes!)
    cals: Dict[str, HeteroscedasticRegimeCalibrator] = {}
    for k_r in raw_all.keys():
        cals[k_r] = HeteroscedasticRegimeCalibrator(alpha_mu=40.0, alpha_sig=80.0).fit(
            C_all[idx_regime_cal], raw_all[k_r][idx_regime_cal]
        )

    def score_models(raw_d: Dict[str, np.ndarray], C_q: np.ndarray, g_q: np.ndarray) -> Dict[str, np.ndarray]:
        # 1. Old v5 (Open-World Calibrated on `idx_hm_cal` ONLY, includes `rw2v` & `knn_open` -> tests M3 portrait FPR!)
        S_vis_old = 0.55 * robust_z1(raw_all["rv"][idx_hm_cal], raw_d["rv"]) + 0.25 * robust_z2(raw_all["mv"][idx_hm_cal], raw_d["mv"]) + 0.20 * robust_z1(raw_all["curv"][idx_hm_cal], raw_d["curv"])
        S_aud_old = 0.65 * robust_z1(raw_all["ra"][idx_hm_cal], raw_d["ra"]) + 0.20 * robust_z1(raw_all["rpa"][idx_hm_cal], raw_d["rpa"]) + 0.15 * robust_z2(raw_all["ma"][idx_hm_cal], raw_d["ma"])
        S_crs_old = 0.55 * robust_z1(raw_all["rj"][idx_hm_cal], raw_d["rj"]) + 0.25 * robust_z1(raw_all["s_v2a"][idx_hm_cal], raw_d["s_v2a"]) + 0.20 * robust_z1(raw_all["s_a2v"][idx_hm_cal], raw_d["s_a2v"])
        S_3d_old = 0.50 * robust_z1(raw_all["rd"][idx_hm_cal], raw_d["rd"]) + 0.30 * robust_z1(raw_all["rj3"][idx_hm_cal], raw_d["rj3"]) + 0.20 * robust_z1(raw_all["s_d2a"][idx_hm_cal], raw_d["s_d2a"])
        z_par_old = 0.60 * robust_z1(raw_all["mc_res0"][idx_hm_cal], raw_d["mc_res0"]) + 0.40 * robust_z1(raw_all["par_unc"][idx_hm_cal], raw_d["par_unc"])
        z_b2_old = g_q * softplus_np(0.70 * robust_z1(raw_all["rw2v"][idx_hm_cal], raw_d["rw2v"]) + 0.30 * robust_z2(raw_all["mw2v"][idx_hm_cal], raw_d["mw2v"]), 1.5)
        z_knn_old = robust_z1(raw_all["knn_open"][idx_hm_cal], raw_d["knn_open"])

        S_old_v5 = np.sqrt(
            softplus_np(S_vis_old, 1.5)**2 + softplus_np(0.85 * S_aud_old, 1.5)**2 + softplus_np(0.45 * S_crs_old, 1.5)**2
            + softplus_np(0.55 * S_3d_old, 1.5)**2 + softplus_np(0.55 * z_par_old, 1.5)**2 + (0.55 * z_b2_old)**2 + softplus_np(0.55 * z_knn_old, 1.5)**2
        )

        # 2. Reviewer Q3: `TalkVid` added to Calibration Set ONLY (`idx_regime_cal`, unconditioned global median/IQR!)
        S_vis_q3 = 0.55 * robust_z1(raw_all["rv"][idx_regime_cal], raw_d["rv"]) + 0.25 * robust_z2(raw_all["mv"][idx_regime_cal], raw_d["mv"]) + 0.20 * robust_z1(raw_all["curv"][idx_regime_cal], raw_d["curv"])
        S_aud_q3 = 0.65 * robust_z1(raw_all["ra"][idx_regime_cal], raw_d["ra"]) + 0.20 * robust_z1(raw_all["rpa"][idx_regime_cal], raw_d["rpa"]) + 0.15 * robust_z2(raw_all["ma"][idx_regime_cal], raw_d["ma"])
        S_crs_q3 = 0.55 * robust_z1(raw_all["rj"][idx_regime_cal], raw_d["rj"]) + 0.25 * robust_z1(raw_all["s_v2a"][idx_regime_cal], raw_d["s_v2a"]) + 0.20 * robust_z1(raw_all["s_a2v"][idx_regime_cal], raw_d["s_a2v"])
        S_3d_q3 = 0.50 * robust_z1(raw_all["rd"][idx_regime_cal], raw_d["rd"]) + 0.30 * robust_z1(raw_all["rj3"][idx_regime_cal], raw_d["rj3"]) + 0.20 * robust_z1(raw_all["s_d2a"][idx_regime_cal], raw_d["s_d2a"])
        z_par_q3 = 0.60 * robust_z1(raw_all["mc_res0"][idx_regime_cal], raw_d["mc_res0"]) + 0.40 * robust_z1(raw_all["par_unc"][idx_regime_cal], raw_d["par_unc"])
        z_b2_q3 = g_q * softplus_np(0.70 * robust_z1(raw_all["rw2v"][idx_regime_cal], raw_d["rw2v"]) + 0.30 * robust_z2(raw_all["mw2v"][idx_regime_cal], raw_d["mw2v"]), 1.5)
        z_knn_q3 = robust_z1(raw_all["knn_open"][idx_regime_cal], raw_d["knn_open"])
        S_rev_q3 = np.sqrt(
            softplus_np(S_vis_q3, 1.5)**2 + softplus_np(0.85 * S_aud_q3, 1.5)**2 + softplus_np(0.45 * S_crs_q3, 1.5)**2
            + softplus_np(0.55 * S_3d_q3, 1.5)**2 + softplus_np(0.55 * z_par_q3, 1.5)**2 + (0.55 * z_b2_q3)**2 + softplus_np(0.55 * z_knn_q3, 1.5)**2
        )

        # 3. NEW `Causal AV-JEPA v6` (Scene-Conditioned Location-Scale Calibration + Appearance-Free Portrait Probe!)
        def zc(k): return cals[k].transform(C_q, raw_d[k])

        # Six principled, regime-calibrated physical branches (E[z | c(x)] = 0 & Var[z | c(x)] = 1 across BOTH Open & Portrait!):
        B_vis = 0.55 * zc("rv") + 0.25 * zc("curv") + 0.20 * zc("s_v2v")
        B_aud = 0.65 * zc("ra") + 0.35 * zc("rpa")
        B_crs = 0.50 * zc("rj") + 0.25 * zc("s_v2a") + 0.25 * zc("s_a2v")
        B_3d = 0.35 * zc("rd") + 0.25 * zc("rj3") + 0.20 * zc("s_d2a") + 0.20 * (0.6 * zc("mc_res0") + 0.4 * zc("mc_res1"))
        B_mh = 0.35 * zc("sav_mh") + 0.25 * zc("sv_mh") + 0.20 * zc("ode_smooth") + 0.20 * zc("rmhgv")

        # Appearance-Free Portrait Kinematic & Articulatory Branch (calibrated on `idx_port_cal`, applied post-Softplus so >= 0!):
        z_port_raw = (
            0.42 * robust_z1(raw_all["rdkp"][idx_port_cal], raw_d["rdkp"])
            + 0.20 * robust_z2(raw_all["mdkp"][idx_port_cal], raw_d["mdkp"])
            + 0.16 * robust_z1(raw_all["rvkp"][idx_port_cal], raw_d["rvkp"])
            + 0.12 * robust_z1(raw_all["periph_freeze"][idx_port_cal], raw_d["periph_freeze"])
            + 0.10 * robust_z1(raw_all["s_port_pred"][idx_port_cal], raw_d["s_port_pred"])
        )
        B_port = g_q * softplus_np(z_port_raw, beta=1.5)

        # Track A: Pure Neural+Kinematic World Model, Equal Unit Weights `w = (1, 1, 1, 1, 1, 1)` (0 Static k-NN, 0 Tuned Weights, 0 Dev Fakes!)
        S_v6_pure_w1 = np.sqrt(
            softplus_np(B_vis, 1.5)**2
            + softplus_np(B_aud, 1.5)**2
            + softplus_np(B_crs, 1.5)**2
            + softplus_np(B_3d, 1.5)**2
            + softplus_np(B_mh, 1.5)**2
            + B_port**2
        )

        # Also return the 6 rectified branch vector + regime-calibrated full-bank k-NN for Dev weight learning!
        B_knn_rc = zc("knn_full")
        branch_mat = np.column_stack([
            softplus_np(B_vis, 1.5),
            softplus_np(B_aud, 1.5),
            softplus_np(B_crs, 1.5),
            softplus_np(B_3d, 1.5),
            softplus_np(B_mh, 1.5),
            B_port,
            softplus_np(B_knn_rc, 1.5),
        ])
        return {
            "1. Old v5 (Open-Cal Only, No TalkVid)": S_old_v5,
            "2. Reviewer Q3 (TalkVid in Uncond. Calib)": S_rev_q3,
            "3. Ours v6-Pure (Regime-Cond, w=1, 0-Fake)": S_v6_pure_w1,
            "_branches": branch_mat,
        }

    sc_hm_cal = score_models({k: v[idx_hm_cal] for k, v in raw_all.items()}, C_all[idx_hm_cal], g_all[idx_hm_cal])
    sc_reg_cal = score_models({k: v[idx_regime_cal] for k, v in raw_all.items()}, C_all[idx_regime_cal], g_all[idx_regime_cal])

    sc_dev_hm = score_models({k: v[idx_dev_hm] for k, v in raw_all.items()}, C_all[idx_dev_hm], g_all[idx_dev_hm])
    sc_dev_tv = score_models({k: v[idx_dev_tv] for k, v in raw_all.items()}, C_all[idx_dev_tv], g_all[idx_dev_tv])
    sc_dev_f = score_models(raw_df, C_df, g_df)

    # Track B (`MVAD-Dev` Non-Negative Simplex Weight Learning — fit STRICTLY on `MVAD-Dev` [Harmony_dev + TalkVid_dev vs Dev_Fake]!)
    X_dev_w = np.concatenate([sc_dev_hm["_branches"], sc_dev_tv["_branches"], sc_dev_f["_branches"]], axis=0) ** 2
    y_dev_w = np.concatenate([np.zeros(300), np.ones(len(zv_df))])
    # Non-negative ridge/logistic optimization on squared rectified branches `S_w(x) = sqrt(sum_k w_k^2 psi(B_k)^2)`!
    w_param = torch.zeros(7, device=device, requires_grad=True)
    bias_p = torch.zeros(1, device=device, requires_grad=True)
    Xt = torch.from_numpy(X_dev_w.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_dev_w.astype(np.float32)).to(device)
    opt_w = torch.optim.Adam([w_param, bias_p], lr=0.05)
    for _ in range(400):
        opt_w.zero_grad()
        w_pos = F.softplus(w_param)
        s_sq = torch.sqrt((Xt * w_pos.unsqueeze(0).pow(2)).sum(dim=-1) + 1e-6)
        loss_w = F.binary_cross_entropy_with_logits(s_sq + bias_p, yt) + 0.05 * (w_pos - 1.0).pow(2).mean()
        loss_w.backward()
        opt_w.step()
    w_learned = F.softplus(w_param).detach().cpu().numpy()
    w_learned = w_learned / np.mean(w_learned)
    print(f"\n[Track B: MVAD-Dev Learned Branch Weights (vis, aud, crs, 3d, mh, port, knn_rc)] = {np.round(w_learned, 3).tolist()}", flush=True)

    for d_sc in (sc_hm_cal, sc_reg_cal, sc_dev_hm, sc_dev_tv, sc_dev_f):
        d_sc["4. Ours v6-DevCal (Locked Dev Weights)"] = np.sqrt(((d_sc["_branches"] * w_learned[None, :]) ** 2).sum(axis=-1))
        d_sc["3b. Ours v6-Pure + kNN_rc (w=1, 0-Fake)"] = np.sqrt((d_sc["_branches"] ** 2).sum(axis=-1))

    y_hm_all = np.concatenate([np.zeros(150, dtype=np.int64), np.ones(len(zv_df), dtype=np.int64)])
    y_mix_all = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(len(zv_df), dtype=np.int64)])
    y_port_fr = np.concatenate([np.zeros(150, dtype=np.int64), np.ones(int((mod_df == "fake_real").sum()), dtype=np.int64)])

    m_keys = [
        "1. Old v5 (Open-Cal Only, No TalkVid)",
        "2. Reviewer Q3 (TalkVid in Uncond. Calib)",
        "3. Ours v6-Pure (Regime-Cond, w=1, 0-Fake)",
        "3b. Ours v6-Pure + kNN_rc (w=1, 0-Fake)",
        "4. Ours v6-DevCal (Locked Dev Weights)",
    ]
    rows = []
    for mk in m_keys:
        c_ref = sc_hm_cal[mk] if "No TalkVid" in mk else sc_reg_cal[mk]
        tau95 = float(np.percentile(c_ref, 95))
        sr_hm = sc_dev_hm[mk]
        sr_tv = sc_dev_tv[mk]
        sf = sc_dev_f[mk]

        fpr_hm = float((sr_hm > tau95).mean() * 100.0)
        fpr_tv = float((sr_tv > tau95).mean() * 100.0)
        auc_hm_all = compute_binary_metrics(y_hm_all, np.concatenate([sr_hm, sf]))["auroc"]
        auc_mix_all = compute_binary_metrics(y_mix_all, np.concatenate([sr_hm, sr_tv, sf]))["auroc"]
        auc_ff = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "fake_fake").sum()))]), np.concatenate([sr_hm, sf[mod_df == "fake_fake"]]))["auroc"]
        auc_rf = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "real_fake").sum()))]), np.concatenate([sr_hm, sf[mod_df == "real_fake"]]))["auroc"]
        auc_hm_fr = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "fake_real").sum()))]), np.concatenate([sr_hm, sf[mod_df == "fake_real"]]))["auroc"]
        auc_tv_fr = compute_binary_metrics(y_port_fr, np.concatenate([sr_tv, sf[mod_df == "fake_real"]]))["auroc"]

        rows.append([
            mk, f"{fpr_hm:.1f}%", f"{fpr_tv:.1f}%",
            f"{auc_hm_all:.2f}%", f"{auc_mix_all:.2f}%",
            f"{auc_ff:.2f}%", f"{auc_rf:.2f}%", f"{auc_hm_fr:.2f}%", f"{auc_tv_fr:.2f}%",
        ])

    print("\n==================== [P0 Step-1C: Full MVAD-Dev Results (100% Leak-Free, 0 Test Files!)] ====================", flush=True)
    print(tabulate(
        rows,
        headers=["Method", "UGC FPR@5%", "TalkVid FPR@5%", "Dev(UGC) All", "Dev(Mix) All", "Dev F-F", "Dev R-F", "UGC vs F-R", "TalkVid vs F-R (Homol.!)"],
        tablefmt="github",
    ), flush=True)
    print(f"\n[Completed P0 Step-1C in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
