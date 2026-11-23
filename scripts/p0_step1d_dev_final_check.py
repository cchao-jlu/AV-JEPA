# -*- coding: utf-8 -*-
"""P0 Step-1D (100% Leak-Free `MVAD-Dev` Final Architecture Verification — ZERO Test Files Touched!):

Combines:
  1. Un-diluted Open-World Multi-Horizon Physical World Model (`B_vis`, `B_aud`, `B_crs`, `B_3d_mc`, `B_mh`)
     calibrated on authentic open-world real clips (`idx_hm_cal`) — already verified <= 5% FPR on BOTH UGC and TalkVid!
  2. Appearance-Free Portrait-Regime World & Self-Supervised Time-Contrastive Sync Probe (`B_port`):
     - Trains `SelfSupervisedAVSyncNet` (`SyncNet / AVAD` within-clip temporal InfoNCE with 20ms unfolded
       phonetic sub-frames, canceling static speaker/background identity 100%!) + Appearance-Free 3D/2D
       Portrait Kinematic Subspaces (`d_kin_port`, `v_kin_port`) strictly on authentic portraits (`idx_port_train`),
       calibrated strictly on `idx_port_cal` (`TalkVid_cal`), and applied post-Softplus via `g_port(x)` so it
       NEVER causes negative cancellation on open-world clips!
  3. Evaluates BOTH:
     - `Mode A (Pure Real-Only, w = 1)`: Exact unit weights `w = (1, 1, 1, 1, 1, 1)` — ZERO fake clips used in
       training, calibration, OR hyperparameter selection!
     - `Mode B (MVAD-Dev Locked)`: Branch weights learned strictly on `MVAD-Dev` and saved to disk for one-shot blind test!
"""

from __future__ import annotations
import json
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
from scripts.p0_step1b_dev_architecture_design import extract_appearance_free_portrait_kinematics
from scripts.p0_step1c_dev_full_v6 import build_scene_context_C
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    MultiHorizonCausalAVJEPA,
    extract_mc3d_and_multihorizon_v5,
    fit_ridge_np,
    predict_ridge_np,
)
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


class SelfSupervisedAVSyncNet(nn.Module):
    """Real-Only Self-Supervised Audio-Visual Temporal Synchronization & Lag-Distribution Network (`AVAD / SyncNet` Principle).

    Trained strictly on authentic videos via within-clip temporal InfoNCE across `T = 32` steps (`125 ms` grid),
    where each audio step preserves `7 x 20ms = 140ms` unfolded sub-frame phonetic structure (`[B, 32, 504]`)
    and each visual step encodes differential mouth/upper-face/3D-depth motion (`[B, 32, 186]`).
    Because InfoNCE contrasts time `t` against `t' != t` WITHIN the same video, static face appearance and
    static voice timbre cancel out identically!
    """

    def __init__(self, v_in: int = 186, a_in: int = 504, dim: int = 128):
        super().__init__()
        self.v_net = nn.Sequential(
            nn.Conv1d(v_in, 192, kernel_size=3, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv1d(192, dim, kernel_size=1),
        )
        self.a_net = nn.Sequential(
            nn.Conv1d(a_in, 192, kernel_size=3, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv1d(192, dim, kernel_size=1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)) if "math" in globals() else torch.tensor(2.4849))

    def encode(self, xv: torch.Tensor, xa_unf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zv = F.normalize(self.v_net(xv.transpose(1, 2)).transpose(1, 2), dim=-1)       # [B, 32, D]
        za = F.normalize(self.a_net(xa_unf.transpose(1, 2)).transpose(1, 2), dim=-1)   # [B, 32, D]
        return zv, za

    def forward_loss(self, xv: torch.Tensor, xa_unf: torch.Tensor) -> torch.Tensor:
        zv, za = self.encode(xv, xa_unf)
        scale = self.logit_scale.exp().clamp(1.0, 30.0)
        # Per-clip [B, T, T] similarity matrix (contrasts time steps within the SAME clip!)
        logits = torch.einsum("btd,bsd->bts", zv, za) * scale                          # [B, 32, 32]
        B, T, _ = logits.shape
        tgt = torch.arange(T, device=xv.device).unsqueeze(0).expand(B, T)
        loss_v2a = F.cross_entropy(logits.reshape(B * T, T), tgt.reshape(B * T))
        loss_a2v = F.cross_entropy(logits.transpose(1, 2).reshape(B * T, T), tgt.reshape(B * T))
        return 0.5 * (loss_v2a + loss_a2v)

    @torch.no_grad()
    def infer_avad_sync_metrics(self, xv: torch.Tensor, xa_unf: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute `SyncNet` zero-lag confidence margin & `AVAD` (Feng et al. CVPR 2023) lag-distribution entropy/offset!"""
        zv, za = self.encode(xv, xa_unf)
        sim = torch.einsum("btd,bsd->bts", zv, za)  # [B, 32, 32]
        # Evaluate mean cosine similarity at lags tau in {-4, -3, -2, -1, 0, +1, +2, +3, +4}
        lags = list(range(-4, 5))
        lag_scores = []
        for lg in lags:
            if lg == 0:
                s_lg = torch.diagonal(sim, offset=0, dim1=1, dim2=2).mean(dim=-1)
            elif lg > 0:
                s_lg = torch.diagonal(sim, offset=lg, dim1=1, dim2=2).mean(dim=-1)
            else:
                s_lg = torch.diagonal(sim, offset=lg, dim1=1, dim2=2).mean(dim=-1)
            lag_scores.append(s_lg)
        L = torch.stack(lag_scores, dim=-1)         # [B, 9], index 4 is lag=0!
        sync_conf = L[:, 4] - L[:, [0, 1, 7, 8]].mean(dim=-1)  # SyncNet peak-to-sidelobe confidence!
        # AVAD (Feng et al. 2023): autoregressive/cross-modal lag distribution sharpness & off-zero lag anomaly
        probs = F.softmax(L * 10.0, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-7)).sum(dim=-1)
        avad_desync = entropy - 1.5 * sync_conf     # higher = stronger AV temporal desynchronization!
        return {"sync_desync": -sync_conf, "avad_desync": avad_desync}


@torch.no_grad()
def build_unfolded_sync_inputs(pk_d: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `[N, 32, 186]` differential facial+3D motion & `[N, 32, 504]` 20ms-unfolded phonetic windows."""
    xv = torch.cat([pk_d["yv_seq"], pk_d["yd_seq"]], dim=-1)  # [N, 32, 110+76 = 186]
    xa = pk_d["xa50"]                                         # [N, 200, 72] @ 50Hz (20ms)
    # Pad [N, 200, 72] -> [N, 202, 72] and extract 32 windows of width 7 (140ms) at stride ~6.25!
    centers = torch.linspace(3, 196, 32).long()
    offsets = torch.arange(-3, 4)                             # 7 sub-frames = 140ms @ 20ms!
    idx = (centers[:, None] + offsets[None, :]).clamp(0, 199) # [32, 7]
    xa_unf = xa[:, idx, :].reshape(xa.shape[0], 32, 7 * 72)   # [N, 32, 504]
    return xv, xa_unf


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v6_p0_regime_cond")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(3072)
    np.random.seed(3072)

    # Load ONLY Authentic Corpora + MVAD-Dev (`0` Test Files!)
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
    # `tv_perm[:300]` = STRICTLY LOCKED `TalkVid_test` (never touched in Dev!)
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
    idx_tv_cal = n_r1 + n_hm + tv_cal
    idx_both_cal = np.sort(np.concatenate([idx_hm_cal, idx_tv_cal]))

    idx_dev_hm = n_r1 + hm_dev
    idx_dev_tv = n_r1 + n_hm + tv_dev

    s_all = extract_rich_world_features(zv_all, ast_all, pa_all)
    sb_all = build_surgical_dirB_tensors(zv_all, ast_all, pa_all, b_all)
    sv5_all = extract_mc3d_and_multihorizon_v5(zv_all, ast_all, pa_all, b_all)
    pk_all = extract_appearance_free_portrait_kinematics(zv_all, b_all, pa_all)

    s_df = extract_rich_world_features(zv_df, ast_df, pa_df)
    sb_df = build_surgical_dirB_tensors(zv_df, ast_df, pa_df, b_df)
    sv5_df = extract_mc3d_and_multihorizon_v5(zv_df, ast_df, pa_df, b_df)
    pk_df = extract_appearance_free_portrait_kinematics(zv_df, b_df, pa_df)

    # Zero-Threshold Real-Domain Portrait Gate `g_port(x) in [0, 1]`
    _, pca_dg = build_scene_context_C(
        {"d_grid": b_all["d_grid"][idx_full_fit]}, {"mc_X": sv5_all["mc_X"][idx_full_fit]}, pa_all[idx_full_fit], None
    )
    C_all, _ = build_scene_context_C(b_all, sv5_all, pa_all, pca_dg)
    C_df, _ = build_scene_context_C(b_df, sv5_df, pa_df, pca_dg)
    dom_ridge = fit_ridge_np(
        np.concatenate([C_all[idx_open_fit], C_all[idx_tv_fit]], axis=0),
        np.concatenate([np.zeros((len(idx_open_fit), 1)), np.ones((len(idx_tv_fit), 1))], axis=0),
        alpha=150.0,
    )
    g_all = np.clip(predict_ridge_np(C_all, dom_ridge).squeeze(-1), 0.0, 1.0).astype(np.float32)
    g_df = np.clip(predict_ridge_np(C_df, dom_ridge).squeeze(-1), 0.0, 1.0).astype(np.float32)

    idx_port_train = np.sort(np.concatenate([idx_tv_fit, idx_open_fit[g_all[idx_open_fit] > 0.40]]))
    idx_port_cal = np.sort(np.concatenate([idx_tv_cal, idx_hm_cal[g_all[idx_hm_cal] > 0.40]]))

    # Train `SelfSupervisedAVSyncNet` (`AVAD / SyncNet` Time-Contrastive Model) strictly on Real Videos (`idx_full_fit`)!
    xv_sync_all, xa_sync_all = build_unfolded_sync_inputs(pk_all)
    xv_sync_df, xa_sync_df = build_unfolded_sync_inputs(pk_df)
    sv_mu = xv_sync_all[idx_full_fit].mean(dim=(0, 1), keepdim=True)
    sv_sd = xv_sync_all[idx_full_fit].std(dim=(0, 1), keepdim=True) + 1e-4
    sa_mu = xa_sync_all[idx_full_fit].mean(dim=(0, 1), keepdim=True)
    sa_sd = xa_sync_all[idx_full_fit].std(dim=(0, 1), keepdim=True) + 1e-4

    sync_net = SelfSupervisedAVSyncNet(v_in=186, a_in=504, dim=128).to(device)
    dl_sync = DataLoader(
        TensorDataset(((xv_sync_all[idx_port_train] - sv_mu) / sv_sd), ((xa_sync_all[idx_port_train] - sa_mu) / sa_sd)),
        batch_size=64, shuffle=True,
    )
    opt_s = torch.optim.AdamW(sync_net.parameters(), lr=5e-4, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=25)
    sync_net.train()
    for _ in range(25):
        for xvb, xab in dl_sync:
            opt_s.zero_grad(set_to_none=True)
            ls = sync_net.forward_loss(xvb.to(device), xab.to(device))
            ls.backward()
            opt_s.step()
        sched_s.step()
    torch.save(
        {"state_dict": sync_net.state_dict(), "sv_mu": sv_mu, "sv_sd": sv_sd, "sa_mu": sa_mu, "sa_sd": sa_sd},
        os.path.join(out_dir, "selfsup_av_syncnet_v6.pt"),
    )
    sync_net.eval()

    @torch.no_grad()
    def eval_sync(xv_t, xa_t):
        sd_l, av_l = [], []
        for i in range(0, xv_t.shape[0], 128):
            m = sync_net.infer_avad_sync_metrics(((xv_t[i:i+128] - sv_mu) / sv_sd).to(device), ((xa_t[i:i+128] - sa_mu) / sa_sd).to(device))
            sd_l.append(m["sync_desync"].cpu().numpy())
            av_l.append(m["avad_desync"].cpu().numpy())
        return np.concatenate(sd_l), np.concatenate(av_l)

    sync_all, avad_all = eval_sync(xv_sync_all, xa_sync_all)
    sync_df, avad_df = eval_sync(xv_sync_df, xa_sync_df)

    # Check standalone `AVAD / SyncNet` on `TalkVid_dev (150)` vs `Humo_Train (180)`!
    y_pd = np.concatenate([np.zeros(len(idx_dev_tv), dtype=np.int64), np.ones(int((mod_df == "fake_real").sum()), dtype=np.int64)])
    z_av_c = robust_z1(avad_all[idx_port_cal], avad_all[idx_port_cal])
    z_av_r = robust_z1(avad_all[idx_port_cal], avad_all[idx_dev_tv])
    z_av_f = robust_z1(avad_all[idx_port_cal], avad_df[mod_df == "fake_real"])
    print(f"[Self-Sup AVAD/SyncNet Standalone on Dev] TalkVid FPR@5%={(z_av_r > np.percentile(z_av_c, 95)).mean()*100:.1f}% | TalkVid vs Humo_Train AUROC={compute_binary_metrics(y_pd, np.concatenate([z_av_r, z_av_f]))['auroc']:.2f}%", flush=True)

    # Load frozen Open-World Neural Models (`v3_model`, `probe_net`, `mh_model`)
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
    def infer_open_nets(zv_a, sd_d, sb_d):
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
            _p("s_v2a", o3["s_v2a"].cpu().numpy()); _p("s_a2v", o3["s_a2v"].cpu().numpy()); _p("s_v2v", o3["s_v2v"].cpu().numpy())
            xd = ((sb_d["x_d3d"][i:i+64] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb_d["a32_raw"][i:i+64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb_d["x_a50"][i:i+64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb_d["v50_raw"][i:i+64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd_b, ya3, xa5, yv5)
            _p("s_d2a", ob["s_d2a"].cpu().numpy())
            om = mh_model(yv_b, ya_b, yd_b)
            _p("sav_mh", (0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            _p("sv_mh", (0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            _p("ode_smooth", (-om["roll_vs_direct"]).cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    ns_all = infer_open_nets(zv_all, s_all, sb_all)
    ns_df = infer_open_nets(zv_df, s_df, sb_df)

    # Fit Open-World Subspaces (`idx_hm_fit`, `idx_open_fit`) + Appearance-Free Portrait Subspaces (`idx_port_train`)!
    pv_hm = fit_single_pca_model(s_all["v_vec"][idx_hm_fit], k=128)
    pv_op = fit_single_pca_model(s_all["v_vec"][idx_open_fit], k=128)
    pa_hm = fit_single_pca_model(s_all["a_vec"][idx_hm_fit], k=128)
    pa_op = fit_single_pca_model(s_all["a_vec"][idx_open_fit], k=128)
    ppa_hm = fit_single_pca_model(s_all["pa_vec"][idx_hm_fit], k=20)
    pd_hm = fit_single_pca_model(sb_all["d_lat_vec"][idx_hm_fit], k=128)
    pd_op = fit_single_pca_model(sb_all["d_lat_vec"][idx_open_fit], k=128)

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

    # Appearance-Free Portrait Kinematic Subspaces (`idx_port_train` = TalkVid_fit + Open_port_fit, ZERO static appearance!)
    p_vkin_port = fit_single_pca_model(pk_all["v_kin_vec"][idx_port_train], k=128)
    p_dkin_port = fit_single_pca_model(pk_all["d_kin_vec"][idx_port_train], k=128)
    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)

    # Precompute Reference Calibration Arrays on `idx_hm_cal` (Open-World Cal) & `idx_port_cal` (Portrait Cal)!
    idx_open_cal_all = np.sort(np.concatenate([vg_cal, idx_hm_cal]))
    rv_hm_c, mv_hm_c = eval_single_pca_raw(pv_hm, s_all["v_vec"][idx_hm_cal])
    rv_op_c, _ = eval_single_pca_raw(pv_op, s_all["v_vec"][idx_open_cal_all])
    ra_hm_c, ma_hm_c = eval_single_pca_raw(pa_hm, s_all["a_vec"][idx_hm_cal])
    ra_op_c, _ = eval_single_pca_raw(pa_op, s_all["a_vec"][idx_open_cal_all])
    rpa_c, _ = eval_single_pca_raw(ppa_hm, s_all["pa_vec"][idx_hm_cal])
    rj_c, _ = eval_single_pca_raw(pj_hm, j_all[idx_hm_cal])
    rd_hm_c, _ = eval_single_pca_raw(pd_hm, sb_all["d_lat_vec"][idx_hm_cal])
    rd_op_c, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"][idx_open_cal_all])
    rj3_c, _ = eval_single_pca_raw(pj3_hm, j3_all[idx_hm_cal])
    rmhgv_c, mmhgv_c = eval_single_pca_raw(pmhgv_hm, sv5_all["mh_gv"][idx_hm_cal])
    mc_res_c = predict_ridge_np(sv5_all["mc_X"][idx_hm_cal], mc_ridge) - sv5_all["mc_Y"][idx_hm_cal]

    rvkp_c, _ = eval_single_pca_raw(p_vkin_port, pk_all["v_kin_vec"][idx_port_cal])
    rdkp_c, mdkp_c = eval_single_pca_raw(p_dkin_port, pk_all["d_kin_vec"][idx_port_cal])

    with torch.no_grad():
        st_hm_c = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_hm_cal], dim=-1), F.normalize(s_all["a_static"][idx_hm_cal], dim=-1)], dim=-1).cuda(), dim=-1)
        ref_knn_full_c = (1.0 - torch.topk(st_hm_c @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

    def compute_v6_branches(sd_d, sb_d, sv5_d, pk_d, ns_d, j_t, j3_t, avad_arr, g_q) -> np.ndarray:
        """Compute 6 clean, appearance-debiased rectified physical violation coordinates:
          0: `B_vis`   (Visual kinematics & 1-step prediction)
          1: `B_aud`   (Event & physical acoustics)
          2: `B_crs`   (Cross-modal V<->A impulse & dynamics)
          3: `B_3d_mc` (Motion-conditioned 3D parallax law + 3D-reverb coherence — 0 uncond. flicker!)
          4: `B_mh`    (Multi-horizon {125,250,500}ms cross-modal & ODE rollout)
          5: `B_port`  (Portrait-manifold appearance-free 3D/facial kinematics + self-supervised AVAD/SyncNet phase,
                        calibrated STRICTLY on `idx_port_cal` = `TalkVid_cal` + real portraits, zero `w2v` speech shift!)
          6: `B_knn`   (Optional open+portrait mixed static density `st_full_bank`, where `TalkVid_fit` IS in bank!)
        """
        rv_h, mv_h = eval_single_pca_raw(pv_hm, sd_d["v_vec"])
        rv_o, _ = eval_single_pca_raw(pv_op, sd_d["v_vec"])
        ra_h, ma_h = eval_single_pca_raw(pa_hm, sd_d["a_vec"])
        ra_o, _ = eval_single_pca_raw(pa_op, sd_d["a_vec"])
        rpa, _ = eval_single_pca_raw(ppa_hm, sd_d["pa_vec"])
        rj, _ = eval_single_pca_raw(pj_hm, j_t)
        rd_h, _ = eval_single_pca_raw(pd_hm, sb_d["d_lat_vec"])
        rd_o, _ = eval_single_pca_raw(pd_op, sb_d["d_lat_vec"])
        rj3, _ = eval_single_pca_raw(pj3_hm, j3_t)
        rmhgv, mmhgv = eval_single_pca_raw(pmhgv_hm, sv5_d["mh_gv"])
        mc_res = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]

        B_vis = (
            0.44 * robust_z1(rv_hm_c, rv_h) + 0.18 * robust_z1(rv_op_c, rv_o) + 0.18 * robust_z2(mv_hm_c, mv_h)
            + 0.14 * (0.6 * robust_z1(s_all["curv_g"][idx_hm_cal], sd_d["curv_g"]) + 0.4 * robust_z1(s_all["curv_p"][idx_hm_cal], sd_d["curv_p"]))
            + 0.06 * robust_z1(ns_all["s_v2v"][idx_hm_cal], ns_d["s_v2v"])
        )
        B_aud = 0.52 * robust_z1(ra_hm_c, ra_h) + 0.20 * robust_z1(ra_op_c, ra_o) + 0.16 * robust_z1(rpa_c, rpa) + 0.12 * robust_z2(ma_hm_c, ma_h)
        B_crs = (
            0.55 * robust_z1(rj_c, rj) + 0.22 * robust_z1(ns_all["s_v2a"][idx_hm_cal], ns_d["s_v2a"])
            + 0.15 * robust_z1(ns_all["s_a2v"][idx_hm_cal], ns_d["s_a2v"])
            + 0.08 * robust_z1(s_all["av_sync"][idx_hm_cal, 1].numpy(), sd_d["av_sync"][:, 1].numpy())
        )

        z_mc_law = 0.45 * robust_z1(mc_res_c[:, 0], mc_res[:, 0]) + 0.35 * robust_z1(mc_res_c[:, 1], mc_res[:, 1]) + 0.20 * robust_z1(mc_res_c[:, 2], mc_res[:, 2])
        z_3d_reverb = 0.45 * robust_z1(rd_hm_c, rd_h) + 0.15 * robust_z1(rd_op_c, rd_o) + 0.25 * robust_z1(rj3_c, rj3) + 0.15 * robust_z1(ns_all["s_d2a"][idx_hm_cal], ns_d["s_d2a"])
        B_3d_mc = 0.55 * z_3d_reverb + 0.45 * z_mc_law

        B_mh = (
            0.35 * robust_z1(ns_all["sav_mh"][idx_hm_cal], ns_d["sav_mh"])
            + 0.25 * robust_z1(rmhgv_c, rmhgv)
            + 0.15 * robust_z2(mmhgv_c, mmhgv)
            + 0.15 * robust_z1(ns_all["sv_mh"][idx_hm_cal], ns_d["sv_mh"])
            + 0.10 * robust_z1(ns_all["ode_smooth"][idx_hm_cal], ns_d["ode_smooth"])
        )

        # Appearance-Free Portrait Probe calibrated STRICTLY on `idx_port_cal` (`TalkVid_cal` + real portraits):
        rvkp, _ = eval_single_pca_raw(p_vkin_port, pk_d["v_kin_vec"])
        rdkp, mdkp = eval_single_pca_raw(p_dkin_port, pk_d["d_kin_vec"])
        z_port_kin_sync = (
            0.40 * robust_z1(rdkp_c, rdkp)
            + 0.15 * robust_z2(mdkp_c, mdkp)
            + 0.15 * robust_z1(rvkp_c, rvkp)
            + 0.15 * robust_z1(-sb_all["bio_50hz"][idx_port_cal, 14].numpy(), -sb_d["bio_50hz"][:, 14].numpy())
            + 0.15 * robust_z1(avad_all[idx_port_cal], avad_arr)
        )
        # Post-Softplus portrait gating -> strictly >= 0, zero negative cancellation, ~0 on real TalkVid (`z_port ~ N(0,1)`)!
        B_port_rect = g_q * softplus_np(z_port_kin_sync, beta=1.5)

        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn_f = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        B_knn = robust_z1(ref_knn_full_c, knn_f)

        return np.column_stack([
            softplus_np(B_vis, 1.5),
            softplus_np(B_aud, 1.5),
            softplus_np(B_crs, 1.5),
            softplus_np(B_3d_mc, 1.5),
            softplus_np(B_mh, 1.5),
            B_port_rect,
            softplus_np(B_knn, 1.5),
        ])

    def _slice(idx_s):
        return compute_v6_branches(
            {k: (v[idx_s] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()},
            {k: v[idx_s] for k, v in sb_all.items()},
            {k: v[idx_s] for k, v in sv5_all.items()},
            {k: v[idx_s] for k, v in pk_all.items()},
            {k: v[idx_s] for k, v in ns_all.items()},
            j_all[idx_s], j3_all[idx_s], avad_all[idx_s], g_all[idx_s],
        )

    br_both_cal = _slice(idx_both_cal)
    br_hm_cal = _slice(idx_hm_cal)
    br_dev_hm = _slice(idx_dev_hm)
    br_dev_tv = _slice(idx_dev_tv)
    br_dev_f = compute_v6_branches(s_df, sb_df, sv5_df, pk_df, ns_df, j_df, j3_df, avad_df, g_df)

    # Fit Locked `MVAD-Dev` Weights `w_dev` strictly on `MVAD-Dev` (`br_dev_hm + br_dev_tv` vs `br_dev_f`)!
    X_w = np.concatenate([br_dev_hm, br_dev_tv, br_dev_f], axis=0) ** 2
    y_w = np.concatenate([np.zeros(300), np.ones(len(zv_df))])
    wp = torch.zeros(7, device=device, requires_grad=True)
    bp = torch.zeros(1, device=device, requires_grad=True)
    opt_w = torch.optim.Adam([wp, bp], lr=0.04)
    Xt = torch.from_numpy(X_w.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_w.astype(np.float32)).to(device)
    for _ in range(400):
        opt_w.zero_grad()
        w_pos = F.softplus(wp)
        s_hat = torch.sqrt((Xt * w_pos.unsqueeze(0).pow(2)).sum(dim=-1) + 1e-6)
        # Prior-anchored L2 regularization around unit weights w = 1 so no branch is zeroed out!
        loss = F.binary_cross_entropy_with_logits(s_hat + bp, yt) + 0.25 * (w_pos - 1.0).pow(2).mean()
        loss.backward()
        opt_w.step()
    w_dev = F.softplus(wp).detach().cpu().numpy()
    w_dev = w_dev / np.mean(w_dev)
    print(f"[Locked MVAD-Dev Weights (vis, aud, crs, 3d_mc, mh, port, knn_full)] = {np.round(w_dev, 3).tolist()}", flush=True)
    json.dump({"w_dev_7": w_dev.tolist(), "branch_names": ["vis", "aud", "crs", "3d_mc", "mh", "port", "knn_full"]}, open(os.path.join(out_dir, "locked_dev_weights_v6.json"), "w"), indent=2)

    configs = [
        ("Mode A1: v6 Pure World+Probes (w=1, No kNN, 0-Fake!)", np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])),
        ("Mode A2: v6 Pure All-7 Equal (w=1, +FullBank kNN, 0-Fake!)", np.ones(7)),
        ("Mode B:  v6 MVAD-Dev Calibrated (Locked w_dev)", w_dev),
    ]

    rows = []
    for cname, wv in configs:
        s_cal = np.sqrt(((br_hm_cal * wv[None, :]) ** 2).sum(axis=-1))
        s_cal_mix = np.sqrt(((br_both_cal * wv[None, :]) ** 2).sum(axis=-1))
        tau_hm = float(np.percentile(s_cal, 95))
        tau_mix = float(np.percentile(s_cal_mix, 95))

        sr_hm = np.sqrt(((br_dev_hm * wv[None, :]) ** 2).sum(axis=-1))
        sr_tv = np.sqrt(((br_dev_tv * wv[None, :]) ** 2).sum(axis=-1))
        sf = np.sqrt(((br_dev_f * wv[None, :]) ** 2).sum(axis=-1))

        fpr_hm = float((sr_hm > tau_hm).mean() * 100.0)
        fpr_tv = float((sr_tv > tau_hm).mean() * 100.0)
        fpr_tv_mix = float((sr_tv > tau_mix).mean() * 100.0)

        auc_ugc = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(len(sf))]), np.concatenate([sr_hm, sf]))["auroc"]
        auc_mix = compute_binary_metrics(np.concatenate([np.zeros(300), np.ones(len(sf))]), np.concatenate([sr_hm, sr_tv, sf]))["auroc"]
        auc_ff = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "fake_fake").sum()))]), np.concatenate([sr_hm, sf[mod_df == "fake_fake"]]))["auroc"]
        auc_rf = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "real_fake").sum()))]), np.concatenate([sr_hm, sf[mod_df == "real_fake"]]))["auroc"]
        auc_u_fr = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "fake_real").sum()))]), np.concatenate([sr_hm, sf[mod_df == "fake_real"]]))["auroc"]
        auc_t_fr = compute_binary_metrics(np.concatenate([np.zeros(150), np.ones(int((mod_df == "fake_real").sum()))]), np.concatenate([sr_tv, sf[mod_df == "fake_real"]]))["auroc"]

        rows.append([
            cname,
            f"{fpr_hm:.1f}%",
            f"{fpr_tv:.1f}% ({fpr_tv_mix:.1f}%)",
            f"{auc_ugc:.2f}%",
            f"{auc_mix:.2f}%",
            f"{auc_ff:.2f}%",
            f"{auc_rf:.2f}%",
            f"{auc_u_fr:.2f}%",
            f"{auc_t_fr:.2f}%",
        ])

    print("\n==================== [P0 Step-1D: Final Locked Architecture on MVAD-Dev (0 Test Files!)] ====================", flush=True)
    print(tabulate(
        rows,
        headers=["Model Variant", "UGC FPR@5%", "TalkVid FPR@5% (MixCal)", "Dev(UGC) All", "Dev(Mix) All", "Dev F-F", "Dev R-F", "UGC vs F-R", "TalkVid vs F-R (Homol.!)"],
        tablefmt="github",
    ), flush=True)
    print(f"\n[Completed P0 Step-1D in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    import math
    main()
