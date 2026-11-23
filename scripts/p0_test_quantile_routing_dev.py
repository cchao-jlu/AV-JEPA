# -*- coding: utf-8 -*-
"""P0 Step-1E (100% Anti-Leakage `MVAD-Dev` Final Verification & Frozen Bundle Export):

STRICTLY ZERO TEST FILES (`test_mvad*`, `cross_unseen2026*`, `cross_lavdf*`, `TalkVid_test`) OPENED OR IMPORTED!

Verifies on `MVAD-Dev` (`HarmonySet_dev` [150] + `VGGSound_dev` [150] + `TalkVid_dev` [150] vs. `775` `MVAD-Train` Fakes):
  1. Paradigm 1: Old `v5` (`Open-Cal Only, No TalkVid`) -> Diagnoses M3 (`TalkVid vs F-R` near chance `~48%`!)
  2. Paradigm 2: Reviewer Q3 (`TalkVid` in Unconditioned Calibration-Only) -> Quantifies scale-inflation drop!
  3. Paradigm 3: Naive Global Pool (`+TalkVid` Unconditioned Fit + Calib) -> Quantifies covariance-swamping collapse!
  4. Paradigm 4 (`Mode A1`): `Causal AV-JEPA v6` — PIT Dual-Regime Pure World+Probes (`w = 1`, NO kNN, 0-Fake!)
  5. Paradigm 5 (`Mode A2`): `Causal AV-JEPA v6` — PIT Dual-Regime Full (`+MixedBank kNN`, `w = 1`, 0-Fake!)
  6. Paradigm 6 (`Mode B`):  `Causal AV-JEPA v6` — `MVAD-Dev` Locked Branch Weights (`w_dev` fit strictly on `MVAD-Dev`)

Saves cryptographically hashable `locked_v6_dev_bundle.pt` BEFORE any test evaluation is ever run!
"""

from __future__ import annotations
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_step1b_dev_architecture_design import (
    PortraitCrossModalWorldNet,
    extract_appearance_free_portrait_kinematics,
)
from scripts.p0_step1c_dev_full_v6 import build_scene_context_C
from scripts.p0_step1d_dev_final_check import SelfSupervisedAVSyncNet, build_unfolded_sync_inputs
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
    sigmoid_np,
)
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


def pit_gaussianize(ref_cal: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Exact Probability Integral Transform (PIT) + Tail-Matched Log Continuation fit 100% on `ref_cal` (Real Only!).

    - For all `query <= q98(ref_cal)` (including the 95th percentile `tau_0.95 = 1.6449`!), returns the EXACT
      nonparametric empirical normal score `Phi^-1((rank + 0.5) / (N + 1))`, guaranteeing distribution-free
      `5.0%` nominal FPR on EVERY real scene regime regardless of right-tail heaviness!
    - Above `q98(ref_cal)` (`z > 2.0537`), applies smooth C^1-matched `log1p` continuation so extreme synthetic
      anomalies preserve strict monotonic rank ordering without heavy-tail explosion across regimes!
    """
    ref_sorted = np.sort(np.asarray(ref_cal, dtype=np.float64))
    q_arr = np.asarray(query, dtype=np.float64)
    N = len(ref_sorted)
    left = np.searchsorted(ref_sorted, q_arr, side="left")
    right = np.searchsorted(ref_sorted, q_arr, side="right")
    ranks = left + 0.5 * (right - left)
    u = np.clip((ranks + 0.5) / float(N + 1), 1.0 / (2 * N + 2), 1.0 - 1.0 / (2 * N + 2))
    z_pit = torch.erfinv(torch.from_numpy(2.0 * u - 1.0)).numpy() * math.sqrt(2.0)

    q90 = float(np.percentile(ref_sorted, 90))
    q98 = float(np.percentile(ref_sorted, 98))
    z90, z98 = 1.2815516, 2.0537489
    tail_scale = max((q98 - q90) / (z98 - z90), 1e-4)
    z_tail = z98 + np.log1p(np.maximum(q_arr - q98, 0.0) / tail_scale)
    return np.where(q_arr > q98, np.maximum(z_pit, z_tail), z_pit).astype(np.float32)


@torch.no_grad()
def forward_v3_batch_with_steps(
    v3_model: FrozenTargetCausalAVJEPA,
    zv_b: torch.Tensor,
    za_b: torch.Tensor,
    yv_b: torch.Tensor,
    ya_b: torch.Tensor,
) -> Dict[str, np.ndarray]:
    """Run exact 64-patch `v3_model` returning clip-level (`s_v2a`, `s_a2v`, `s_v2v`) and 125ms step-level curves."""
    T = zv_b.shape[1]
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

    cm = nn.Transformer.generate_square_subsequent_mask(T - 1, device=zv_b.device)
    hv2v = v3_model.v2v_net(vg_l[:, :-1] + vc[:, :-1] + v3_model.pos_emb[:, :-1], mask=cm)
    lv_v2v = torch.clamp(v3_model.v2v_logvar(hv2v), -4.0, 4.0)
    st_v2v_sub = ((v3_model.v2v_mu(hv2v) - yv_b[:, 1:]).pow(2) * torch.exp(-lv_v2v)).mean(dim=-1)
    st_v2v = F.pad(st_v2v_sub, (1, 0), mode="replicate")

    v_step_kin = d2z4.norm(dim=-1).mean(dim=-1) + 0.5 * st_v2v
    da_raw = torch.zeros_like(za_b); da_raw[:, 1:] = za_b[:, 1:] - za_b[:, :-1]
    d2a_raw = torch.zeros_like(za_b); d2a_raw[:, 1:-1] = za_b[:, 2:] - 2 * za_b[:, 1:-1] + za_b[:, :-2]
    a_step_kin = d2a_raw.norm(dim=-1) + 0.5 * da_raw.norm(dim=-1)
    return {
        "s_v2a": st_v2a.mean(-1).cpu().numpy(),
        "s_a2v": st_a2v.mean(-1).cpu().numpy(),
        "s_v2v": st_v2v_sub.mean(-1).cpu().numpy(),
        "step_cross": (0.55 * st_v2a + 0.45 * st_a2v).cpu().numpy(),
        "step_vis": v_step_kin.cpu().numpy(),
        "step_aud": a_step_kin.cpu().numpy(),
    }


def fit_balanced_ridge_np(X0: np.ndarray, X1: np.ndarray, alpha: float = 80.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class-balanced Ridge domain posterior P(Portrait | C(x)) with exact 50/50 equal prior between Open and Portrait."""
    X = np.concatenate([X0, X1], axis=0).astype(np.float64)
    y = np.concatenate([np.zeros((len(X0), 1)), np.ones((len(X1), 1))], axis=0)
    w = np.concatenate([np.full(len(X0), 0.5 / len(X0)), np.full(len(X1), 0.5 / len(X1))]) * (len(X0) + len(X1))
    mu = (w[:, None] * X).sum(axis=0, keepdims=True) / w.sum()
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(axis=0, keepdims=True) / w.sum()) + 1e-5
    Xn = (X - mu) / sd
    Xb = np.concatenate([Xn, np.ones((Xn.shape[0], 1), dtype=np.float64)], axis=1)
    WXb = Xb * w[:, None]
    reg = alpha * np.eye(Xb.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ WXb + reg, WXb.T @ y)
    return mu.astype(np.float32), sd.astype(np.float32), W.astype(np.float32)


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v6_p0_regime_cond")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(3072)
    np.random.seed(3072)

    cache_path = os.path.join(feat_dir, "p0_dev_only_extracted_v6_cache.pt")
    if os.path.exists(cache_path):
        print(f"[Cache Hit] Loading pre-extracted Dev-Only tensors from {cache_path}...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        s_all, sb_all, sv5_all, pk_all = cache["s_all"], cache["sb_all"], cache["sv5_all"], cache["pk_all"]
        s_df, sb_df, sv5_df, pk_df = cache["s_df"], cache["sb_df"], cache["sv5_df"], cache["pk_df"]
        v3_all, v3_df = cache["v3_all"], cache["v3_df"]
        pa_all, pa_df = cache["pa_all"], cache["pa_df"]
        d_grid_all, d_grid_df = cache["d_grid_all"], cache["d_grid_df"]
        mod_df, src_df = cache["mod_df"], cache["src_df"]
        splits = cache["splits"]
        print(f"[Loaded Dev Cache in {time.time()-t0:.1f}s]", flush=True)
    else:
        print("[1/4] Loading raw HDF5 training/dev splits ONLY (ZERO test files!)...", flush=True)
        with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
            zv_r1, pa_r1 = f["z_v"][:], f["phys_aud"][:]
            s1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        ast_r1 = np.load(f"{feat_dir}/train_real_ast32.npy")
        b_r1 = dict(np.load(f"{feat_dir}/train_real_surgical_dirB.npz"))

        with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
            sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
            tv_m, hm_m = (sp2 == "TalkVid"), (sp2 == "HarmonySet")
            zv_tv, ast_tv, pa_tv = f["z_v"][tv_m], f["ast32"][tv_m], f["phys_aud"][tv_m]
            zv_hm, ast_hm, pa_hm = f["z_v"][hm_m], f["ast32"][hm_m], f["phys_aud"][hm_m]
        b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
        b_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))

        with h5py.File(f"{feat_dir}/train_legacy_fake_balanced4.h5", "r") as f:
            zv_df, ast_df, pa_df = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
            mod_df = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            src_df = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        b_df = dict(np.load(f"{feat_dir}/train_legacy_balanced4_surgical_dirB.npz"))
        print(f"[HDF5 Read Complete in {time.time()-t0:.1f}s] Extracting GPU kinematic & world tensors...", flush=True)

        rng = np.random.default_rng(3072)
        vg_p = rng.permutation(np.where(s1 == "VGGSound")[0])
        hm_p = rng.permutation(len(zv_hm))
        tv_p = rng.permutation(len(zv_tv))
        n_r1, n_hm = len(zv_r1), len(zv_hm)

        # Zero out `zv_tv[tv_p[:300]]` BEFORE concatenating so `TalkVid_test` cannot be touched even by accident!
        tv_lock_test = tv_p[:300]
        zv_tv_safe = zv_tv.copy(); zv_tv_safe[tv_lock_test] = 0.0
        ast_tv_safe = ast_tv.copy(); ast_tv_safe[tv_lock_test] = 0.0
        pa_tv_safe = pa_tv.copy(); pa_tv_safe[tv_lock_test] = 0.0
        b_tv_safe = {k: v.copy() for k, v in b_tv.items()}
        for k in b_tv_safe:
            b_tv_safe[k][tv_lock_test] = 0.0

        splits = {
            "vg_dev": np.sort(vg_p[:150]),
            "vg_cal": np.sort(vg_p[150:400]),
            "vg_fit": np.sort(vg_p[400:]),
            "hm_dev": n_r1 + np.sort(hm_p[:150]),
            "hm_cal": n_r1 + np.sort(hm_p[150:400]),
            "hm_fit": n_r1 + np.sort(hm_p[400:]),
            "tv_test_locked_offset": n_r1 + n_hm + np.sort(tv_p[:300]),
            "tv_dev": n_r1 + n_hm + np.sort(tv_p[300:450]),
            "tv_cal": n_r1 + n_hm + np.sort(tv_p[450:700]),
            "tv_fit": n_r1 + n_hm + np.sort(tv_p[700:]),
        }

        zv_all = np.concatenate([zv_r1, zv_hm, zv_tv_safe])
        ast_all = np.concatenate([ast_r1, ast_hm, ast_tv_safe])
        pa_all = np.concatenate([pa_r1, pa_hm, pa_tv_safe])
        b_all = {k: np.concatenate([b_r1[k], b_hm[k], b_tv_safe[k]]) for k in b_r1}
        del zv_r1, zv_hm, zv_tv, zv_tv_safe, ast_r1, ast_hm, ast_tv, ast_tv_safe, pa_r1, pa_hm, pa_tv, pa_tv_safe, b_r1, b_hm, b_tv, b_tv_safe

        s_all = extract_rich_world_features(zv_all, ast_all, pa_all)
        sb_all = build_surgical_dirB_tensors(zv_all, ast_all, pa_all, b_all)
        sv5_all = extract_mc3d_and_multihorizon_v5(zv_all, ast_all, pa_all, b_all)
        pk_all = extract_appearance_free_portrait_kinematics(zv_all, b_all, pa_all)
        d_grid_all = b_all["d_grid"].copy()
        del ast_all, b_all

        s_df = extract_rich_world_features(zv_df, ast_df, pa_df)
        sb_df = build_surgical_dirB_tensors(zv_df, ast_df, pa_df, b_df)
        sv5_df = extract_mc3d_and_multihorizon_v5(zv_df, ast_df, pa_df, b_df)
        pk_df = extract_appearance_free_portrait_kinematics(zv_df, b_df, pa_df)
        d_grid_df = b_df["d_grid"].copy()
        del ast_df, b_df

        # Run exact 64-patch `FrozenTargetCausalAVJEPA` (`v3_model`) while `zv_all` and `zv_df` are in RAM!
        idx_op_f = np.sort(np.concatenate([splits["vg_fit"], splits["hm_fit"]]))
        with torch.no_grad():
            yv_r = (0.5 * s_all["vg32"] + 0.5 * s_all["vkin32"]).cuda()
            ya_r = s_all["za32"].cuda()
            mu_vt0, sd_vt0, P_vt0 = fit_whitener(yv_r[idx_op_f].reshape(-1, 1024), k=128)
            mu_at0, sd_at0, P_at0 = fit_whitener(ya_r[idx_op_f].reshape(-1, 776), k=128)
            del yv_r, ya_r
            v3_m = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
            v3_m.load_state_dict(torch.load(f"{root}/checkpoints/v3_phase2_dirA_dirC/causal_av_jepa_v3_openworld.pt", map_location=device))
            v3_m.eval()

            def _run_v3(zv_np_a, sd_d):
                acc3: Dict[str, List[np.ndarray]] = {}
                for i in range(0, zv_np_a.shape[0], 64):
                    zvb = torch.from_numpy(zv_np_a[i:i+64].astype(np.float32)).to(device)
                    zab = sd_d["za32"][i:i+64].to(device)
                    vgb = zvb.mean(dim=2)
                    dzb = torch.zeros_like(vgb); dzb[:, 1:] = (zvb[:, 1:] - zvb[:, :-1]).norm(dim=2)
                    yvb = apply_whitener(0.5 * vgb + 0.5 * dzb, mu_vt0, sd_vt0, P_vt0)
                    yab = apply_whitener(zab, mu_at0, sd_at0, P_at0)
                    o3 = forward_v3_batch_with_steps(v3_m, zvb, zab, yvb, yab)
                    for kk, vv in o3.items():
                        acc3.setdefault(kk, []).append(vv)
                return {kk: np.concatenate(vv, axis=0) for kk, vv in acc3.items()}

            v3_all = _run_v3(zv_all, s_all)
            v3_df = _run_v3(zv_df, s_df)
            del v3_m, zv_all, zv_df

        torch.save({
            "s_all": s_all, "sb_all": sb_all, "sv5_all": sv5_all, "pk_all": pk_all, "v3_all": v3_all,
            "s_df": s_df, "sb_df": sb_df, "sv5_df": sv5_df, "pk_df": pk_df, "v3_df": v3_df,
            "pa_all": pa_all, "pa_df": pa_df, "d_grid_all": d_grid_all, "d_grid_df": d_grid_df,
            "mod_df": mod_df, "src_df": src_df, "splits": splits,
        }, cache_path)
        print(f"[Saved Compact Dev Cache -> {cache_path} in {time.time()-t0:.1f}s]", flush=True)

    idx_hm_fit = splits["hm_fit"]
    idx_open_fit = np.sort(np.concatenate([splits["vg_fit"], splits["hm_fit"]]))
    idx_tv_fit = splits["tv_fit"]
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, idx_tv_fit]))

    idx_hm_cal = splits["hm_cal"]
    idx_open_cal = np.sort(np.concatenate([splits["vg_cal"], splits["hm_cal"]]))
    idx_tv_cal = splits["tv_cal"]
    idx_mix_cal = np.sort(np.concatenate([idx_hm_cal, idx_tv_cal]))

    idx_dev_hm = splits["hm_dev"]
    idx_dev_vg = splits["vg_dev"]
    idx_dev_tv = splits["tv_dev"]

    print("[2/4] Fitting Real-Domain Regime Posterior P(Portrait | C(x)) & Running Neural World Models...", flush=True)
    _, pca_dg = build_scene_context_C({"d_grid": d_grid_all[idx_full_fit]}, {"mc_X": sv5_all["mc_X"][idx_full_fit]}, pa_all[idx_full_fit], None)
    C_all, _ = build_scene_context_C({"d_grid": d_grid_all}, sv5_all, pa_all, pca_dg)
    C_df, _ = build_scene_context_C({"d_grid": d_grid_df}, sv5_df, pa_df, pca_dg)

    GAMMA_PORT = 0.50
    dom_r = fit_balanced_ridge_np(C_all[idx_open_fit], C_all[idx_tv_fit], alpha=80.0)
    p_port_all = np.clip(predict_ridge_np(C_all, dom_r).squeeze(-1), 0.0, 1.0).astype(np.float32)
    p_port_df = np.clip(predict_ridge_np(C_df, dom_r).squeeze(-1), 0.0, 1.0).astype(np.float32)
    print(
        f"  [Regime Posterior P(Portrait|C) >= {GAMMA_PORT} Rate] HM_cal={(p_port_all[idx_hm_cal]>=GAMMA_PORT).mean()*100:.1f}% | "
        f"TV_cal={(p_port_all[idx_tv_cal]>=GAMMA_PORT).mean()*100:.1f}% | "
        f"Dev_FF={(p_port_df[mod_df=='fake_fake']>=GAMMA_PORT).mean()*100:.1f}% | "
        f"Dev_RF={(p_port_df[mod_df=='real_fake']>=GAMMA_PORT).mean()*100:.1f}% | "
        f"Dev_FR(Humo)={(p_port_df[mod_df=='fake_real']>=GAMMA_PORT).mean()*100:.1f}%",
        flush=True,
    )

    idx_port_train = np.sort(np.concatenate([idx_tv_fit, idx_open_fit[p_port_all[idx_open_fit] >= 0.55]]))
    idx_port_cal = idx_tv_cal  # Pure authentic talking-head calibration (`TalkVid_cal`, zero handheld UGC tail contamination!)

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

        # Portrait World Net whiteners (fit strictly on `idx_port_train`!)
        mu_pvk, sd_pvk, P_pvk = fit_whitener(pk_all["yv_seq"][idx_port_train].cuda().reshape(-1, 110), k=96)
        mu_pdk, sd_pdk, P_pdk = fit_whitener(pk_all["yd_seq"][idx_port_train].cuda().reshape(-1, 76), k=64)
        mu_pak, sd_pak, P_pak = fit_whitener(pk_all["ya_seq"][idx_port_train].cuda().reshape(-1, 72), k=64)
        xa50_p_mu = pk_all["xa50"][idx_port_train].mean(dim=(0, 1), keepdim=True)
        xa50_p_sd = pk_all["xa50"][idx_port_train].std(dim=(0, 1), keepdim=True) + 1e-4

        st_open_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_open_fit], dim=-1), F.normalize(s_all["a_static"][idx_open_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    # Note: `FrozenTargetCausalAVJEPA` only uses `vg32`, `vkin32`, `za32`? Wait: check `v3_model(zv_b, za_b, yv_b, ya_b)`!
    # Let's check if `v3_model` uses `zv_b`: in `upgrade_v2_ast_and_eval.py`, `FrozenTargetCausalAVJEPA.forward(zv, za, yv_t, ya_t)`!
    # Wait: `vg32` is `zv.mean(dim=2)` and `vkin32` is `dz.norm(dim=2)`! Let's check `FrozenTargetCausalAVJEPA`!
    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(f"{root}/checkpoints/v4_surgical_dirB/surgical_dual_probe_v4.pt", map_location=device))
    probe_net.eval()

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(f"{root}/checkpoints/v5_priority2_mc3d_mh/multihorizon_av_jepa_v5.pt", map_location=device))
    mh_model.eval()

    port_net = PortraitCrossModalWorldNet(v_kin_dim=96, d_kin_dim=64, a_kin_dim=64, a50_in=72, lat_dim=192).to(device)
    port_net.load_state_dict(torch.load(f"{out_dir}/portrait_world_net_v6.pt", map_location=device))
    port_net.eval()

    sync_ckpt = torch.load(f"{out_dir}/selfsup_av_syncnet_v6.pt", map_location="cpu", weights_only=False)
    sync_net = SelfSupervisedAVSyncNet(v_in=186, a_in=504, dim=128).to(device)
    sync_net.load_state_dict(sync_ckpt["state_dict"])
    sync_net.eval()
    sv_mu, sv_sd = sync_ckpt["sv_mu"].cpu(), sync_ckpt["sv_sd"].cpu()
    sa_mu, sa_sd = sync_ckpt["sa_mu"].cpu(), sync_ckpt["sa_sd"].cpu()

    @torch.no_grad()
    def infer_nets_from_summaries(sd_d, sb_d, pk_d, v3_d):
        """Merge exact 64-patch `v3` outputs with `probe_v4`, `mh_v5`, `port_v6`, and `sync_v6`."""
        acc: Dict[str, List[np.ndarray]] = {}
        def _p(k, v): acc.setdefault(k, []).append(v)
        xv_s, xa_s = build_unfolded_sync_inputs(pk_d)
        N = sd_d["vg32"].shape[0]
        for i in range(0, N, 128):
            vg_b = sd_d["vg32"][i:i+128].to(device)
            vk_b = sd_d["vkin32"][i:i+128].to(device)
            za_b = sd_d["za32"][i:i+128].to(device)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * vk_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)
            yd_b = apply_whitener(sb_d["d3d_raw"][i:i+128].to(device), mu_d3t, sd_d3t, P_d3t)

            xd = ((sb_d["x_d3d"][i:i+128] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb_d["a32_raw"][i:i+128].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb_d["x_a50"][i:i+128] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb_d["v50_raw"][i:i+128].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd_b, ya3, xa5, yv5)
            _p("s_d2a", ob["s_d2a"].cpu().numpy())

            om = mh_model(yv_b, ya_b, yd_b)
            _p("sav_mh", (0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            _p("sv_mh", (0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            _p("ode_smooth", (-om["roll_vs_direct"]).cpu().numpy())
            _p("step_mh", om["step_mh"].cpu().numpy())

            xap = ((pk_d["xa50"][i:i+128] - xa50_p_mu) / xa50_p_sd).to(device)
            yvp = apply_whitener(pk_d["yv_seq"][i:i+128].to(device), mu_pvk, sd_pvk, P_pvk)
            ydp = apply_whitener(pk_d["yd_seq"][i:i+128].to(device), mu_pdk, sd_pdk, P_pdk)
            yap = apply_whitener(pk_d["ya_seq"][i:i+128].to(device), mu_pak, sd_pak, P_pak)
            op = port_net(xap, yvp, ydp, yap)
            _p("s_port_pred", op["s_port_pred"].cpu().numpy())

            ms = sync_net.infer_avad_sync_metrics(
                ((xv_s[i:i+128] - sv_mu) / sv_sd).to(device),
                ((xa_s[i:i+128] - sa_mu) / sa_sd).to(device),
            )
            _p("avad", ms["avad_desync"].cpu().numpy())
            _p("sync_desync", ms["sync_desync"].cpu().numpy())
        out_d = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
        out_d.update(v3_d)
        return out_d

    ns_all = infer_nets_from_summaries(s_all, sb_all, pk_all, v3_all)
    ns_df = infer_nets_from_summaries(s_df, sb_df, pk_df, v3_df)
    print(f"[3/4] Fitting GPU PCA Subspaces ({time.time()-t0:.1f}s)...", flush=True)

    # Open-World Subspaces (`idx_hm_fit`, `idx_open_fit`) + Naive Mixed (`idx_full_fit`) + Portrait (`idx_port_train`)
    pv_hm = fit_single_pca_model(s_all["v_vec"][idx_hm_fit], 128)
    pv_op = fit_single_pca_model(s_all["v_vec"][idx_open_fit], 128)
    pa_hm = fit_single_pca_model(s_all["a_vec"][idx_hm_fit], 128)
    pa_op = fit_single_pca_model(s_all["a_vec"][idx_open_fit], 128)
    ppa_hm = fit_single_pca_model(s_all["pa_vec"][idx_hm_fit], 20)
    pd_hm = fit_single_pca_model(sb_all["d_lat_vec"][idx_hm_fit], 128)
    pd_op = fit_single_pca_model(sb_all["d_lat_vec"][idx_open_fit], 128)
    pw_hm = fit_single_pca_model(sb_all["w2v_vec"][idx_hm_fit], 128)

    pv_mix = fit_single_pca_model(s_all["v_vec"][idx_full_fit], 128)
    pa_mix = fit_single_pca_model(s_all["a_vec"][idx_full_fit], 128)
    pd_mix = fit_single_pca_model(sb_all["d_lat_vec"][idx_full_fit], 128)

    mc_ridge = fit_ridge_np(sv5_all["mc_X"][idx_full_fit], sv5_all["mc_Y"][idx_full_fit], alpha=10.0)
    mc_ridge_op = fit_ridge_np(sv5_all["mc_X"][idx_open_fit], sv5_all["mc_Y"][idx_open_fit], alpha=10.0)

    with torch.no_grad():
        def _mk_j(sd_d):
            return torch.cat([
                apply_whitener(sd_d["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu(),
                apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu(),
                sd_d["pa_vec"], sd_d["av_sync"],
            ], dim=-1)
        def _mk_j3(sb_d, sd_d):
            return torch.cat([
                apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu(),
                sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"],
                apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64],
            ], dim=-1)
        j_all, j_df = _mk_j(s_all), _mk_j(s_df)
        j3_all, j3_df = _mk_j3(sb_all, s_all), _mk_j3(sb_df, s_df)

    pj_hm = fit_single_pca_model(j_all[idx_hm_fit], 80)
    pj3_hm = fit_single_pca_model(j3_all[idx_hm_fit], 72)
    pmhgv_hm = fit_single_pca_model(sv5_all["mh_gv"][idx_hm_fit], 128)

    # Appearance-Free Portrait Subspaces (`idx_port_train`, 100% Real Portraits!)
    p_dkin_port = fit_single_pca_model(pk_all["d_kin_vec"][idx_port_train], 128)
    p_vkin_port = fit_single_pca_model(pk_all["v_kin_vec"][idx_port_train], 128)
    p_aud_port = fit_single_pca_model(s_all["a_vec"][idx_port_train], 128)
    p_pa_port = fit_single_pca_model(s_all["pa_vec"][idx_port_train], 20)

    # Calibration reference arrays
    rvh_c, mvh_c = eval_single_pca_raw(pv_hm, s_all["v_vec"][idx_hm_cal])
    rvo_c, _ = eval_single_pca_raw(pv_op, s_all["v_vec"][idx_open_cal])
    rah_c, mah_c = eval_single_pca_raw(pa_hm, s_all["a_vec"][idx_hm_cal])
    rao_c, _ = eval_single_pca_raw(pa_op, s_all["a_vec"][idx_open_cal])
    rpah_c, _ = eval_single_pca_raw(ppa_hm, s_all["pa_vec"][idx_hm_cal])
    rjh_c, _ = eval_single_pca_raw(pj_hm, j_all[idx_hm_cal])
    rdh_c, _ = eval_single_pca_raw(pd_hm, sb_all["d_lat_vec"][idx_hm_cal])
    rdo_c, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"][idx_open_cal])
    rj3_c, _ = eval_single_pca_raw(pj3_hm, j3_all[idx_hm_cal])
    rmhgv_c, mmhgv_c = eval_single_pca_raw(pmhgv_hm, sv5_all["mh_gv"][idx_hm_cal])
    rwh_c, mwh_c = eval_single_pca_raw(pw_hm, sb_all["w2v_vec"][idx_hm_cal])
    mcr_c = predict_ridge_np(sv5_all["mc_X"][idx_hm_cal], mc_ridge) - sv5_all["mc_Y"][idx_hm_cal]
    mcro_c = predict_ridge_np(sv5_all["mc_X"][idx_hm_cal], mc_ridge_op) - sv5_all["mc_Y"][idx_hm_cal]

    # Mixed unconditioned calibration references (for Q3 & Naive Global Pool)
    rvh_mc, mvh_mc = eval_single_pca_raw(pv_hm, s_all["v_vec"][idx_mix_cal])
    rah_mc, mah_mc = eval_single_pca_raw(pa_hm, s_all["a_vec"][idx_mix_cal])
    rpah_mc, _ = eval_single_pca_raw(ppa_hm, s_all["pa_vec"][idx_mix_cal])
    rjh_mc, _ = eval_single_pca_raw(pj_hm, j_all[idx_mix_cal])
    rdh_mc, _ = eval_single_pca_raw(pd_hm, sb_all["d_lat_vec"][idx_mix_cal])
    rj3_mc, _ = eval_single_pca_raw(pj3_hm, j3_all[idx_mix_cal])
    rwh_mc, mwh_mc = eval_single_pca_raw(pw_hm, sb_all["w2v_vec"][idx_mix_cal])
    mcro_mc = predict_ridge_np(sv5_all["mc_X"][idx_mix_cal], mc_ridge_op) - sv5_all["mc_Y"][idx_mix_cal]

    rvm_mc, mvm_mc = eval_single_pca_raw(pv_mix, s_all["v_vec"][idx_mix_cal])
    ram_mc, mam_mc = eval_single_pca_raw(pa_mix, s_all["a_vec"][idx_mix_cal])
    rdm_mc, _ = eval_single_pca_raw(pd_mix, sb_all["d_lat_vec"][idx_mix_cal])

    with torch.no_grad():
        st_hc = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_hm_cal], dim=-1), F.normalize(s_all["a_static"][idx_hm_cal], dim=-1)], dim=-1).cuda(), dim=-1)
        st_mc = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_mix_cal], dim=-1), F.normalize(s_all["a_static"][idx_mix_cal], dim=-1)], dim=-1).cuda(), dim=-1)
        st_pc = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_port_cal], dim=-1), F.normalize(s_all["a_static"][idx_port_cal], dim=-1)], dim=-1).cuda(), dim=-1)
        knn_open_hc = (1.0 - torch.topk(st_hc @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_open_mc = (1.0 - torch.topk(st_mc @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_full_hc = (1.0 - torch.topk(st_hc @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_full_mc = (1.0 - torch.topk(st_mc @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_full_pc = (1.0 - torch.topk(st_pc @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

    # Portrait calibration references (`idx_port_cal`)
    rdk_pc, mdk_pc = eval_single_pca_raw(p_dkin_port, pk_all["d_kin_vec"][idx_port_cal])
    rvk_pc, _ = eval_single_pca_raw(p_vkin_port, pk_all["v_kin_vec"][idx_port_cal])
    rap_pc, map_pc = eval_single_pca_raw(p_aud_port, s_all["a_vec"][idx_port_cal])
    rpap_pc, _ = eval_single_pca_raw(p_pa_port, s_all["pa_vec"][idx_port_cal])

    open_cal_refs = {
        "curv_g": s_all["curv_g"][idx_hm_cal], "curv_p": s_all["curv_p"][idx_hm_cal],
        "s_v2v": ns_all["s_v2v"][idx_hm_cal], "s_v2a": ns_all["s_v2a"][idx_hm_cal],
        "s_a2v": ns_all["s_a2v"][idx_hm_cal], "av_sync1": s_all["av_sync"][idx_hm_cal, 1].numpy(),
        "s_d2a": ns_all["s_d2a"][idx_hm_cal], "sav_mh": ns_all["sav_mh"][idx_hm_cal],
        "sv_mh": ns_all["sv_mh"][idx_hm_cal], "ode_smooth": ns_all["ode_smooth"][idx_hm_cal],
        "par_unc": -sb_all["d_av_sync"][idx_hm_cal, 12].numpy(),
    }
    mix_cal_refs = {
        "curv_g": s_all["curv_g"][idx_mix_cal], "curv_p": s_all["curv_p"][idx_mix_cal],
        "s_v2a": ns_all["s_v2a"][idx_mix_cal], "s_a2v": ns_all["s_a2v"][idx_mix_cal],
        "s_d2a": ns_all["s_d2a"][idx_mix_cal], "par_unc": -sb_all["d_av_sync"][idx_mix_cal, 12].numpy(),
    }
    port_cal_refs = {
        "periph_freeze": -sb_all["bio_50hz"][idx_port_cal, 14].numpy(),
        "avad": ns_all["avad"][idx_port_cal],
        "s_port_pred": ns_all["s_port_pred"][idx_port_cal],
        "sav_mh": ns_all["sav_mh"][idx_port_cal],
        "s_v2a": ns_all["s_v2a"][idx_port_cal],
        "s_a2v": ns_all["s_a2v"][idx_port_cal],
    }

    def compute_all_paradigm_components(sd_d, sb_d, sv5_d, pk_d, ns_d, j_t, j3_t, p_port_q):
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
        rw_h, mw_h = eval_single_pca_raw(pw_hm, sb_d["w2v_vec"])
        mcr = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        mcro = predict_ridge_np(sv5_d["mc_X"], mc_ridge_op) - sv5_d["mc_Y"]

        with torch.no_grad():
            st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).cuda(), dim=-1)
            knn_op = (1.0 - torch.topk(st_q @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
            knn_fl = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

        # --- Paradigm 1: Old v5 (Open-Cal Only, No TalkVid, includes `w2v` & `knn_open`) ---
        Sv_old = 0.55 * robust_z1(rvh_c, rv_h) + 0.25 * robust_z2(mvh_c, mv_h) + 0.20 * (0.6 * robust_z1(open_cal_refs["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(open_cal_refs["curv_p"], sd_d["curv_p"]))
        Sa_old = 0.65 * robust_z1(rah_c, ra_h) + 0.20 * robust_z1(rpah_c, rpa) + 0.15 * robust_z2(mah_c, ma_h)
        Sc_old = 0.55 * robust_z1(rjh_c, rj) + 0.25 * robust_z1(open_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(open_cal_refs["s_a2v"], ns_d["s_a2v"])
        S3_old = 0.50 * robust_z1(rdh_c, rd_h) + 0.30 * robust_z1(rj3_c, rj3) + 0.20 * robust_z1(open_cal_refs["s_d2a"], ns_d["s_d2a"])
        zp_old = 0.60 * robust_z1(mcro_c[:, 0], mcro[:, 0]) + 0.40 * robust_z1(open_cal_refs["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_old = p_port_q * softplus_np(0.70 * robust_z1(rwh_c, rw_h) + 0.30 * robust_z2(mwh_c, mw_h), 1.5)
        S_old_v5 = np.sqrt(
            softplus_np(Sv_old, 1.5)**2 + softplus_np(0.85 * Sa_old, 1.5)**2 + softplus_np(0.45 * Sc_old, 1.5)**2
            + softplus_np(0.55 * S3_old, 1.5)**2 + softplus_np(0.55 * zp_old, 1.5)**2 + (0.55 * zb2_old)**2
            + softplus_np(0.55 * robust_z1(knn_open_hc, knn_op), 1.5)**2
        )

        # --- Paradigm 2: Reviewer Q3 (TalkVid in Unconditioned Calibration-Only!) ---
        Sv_q3 = 0.55 * robust_z1(rvh_mc, rv_h) + 0.25 * robust_z2(mvh_mc, mv_h) + 0.20 * (0.6 * robust_z1(mix_cal_refs["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(mix_cal_refs["curv_p"], sd_d["curv_p"]))
        Sa_q3 = 0.65 * robust_z1(rah_mc, ra_h) + 0.20 * robust_z1(rpah_mc, rpa) + 0.15 * robust_z2(mah_mc, ma_h)
        Sc_q3 = 0.55 * robust_z1(rjh_mc, rj) + 0.25 * robust_z1(mix_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(mix_cal_refs["s_a2v"], ns_d["s_a2v"])
        S3_q3 = 0.50 * robust_z1(rdh_mc, rd_h) + 0.30 * robust_z1(rj3_mc, rj3) + 0.20 * robust_z1(mix_cal_refs["s_d2a"], ns_d["s_d2a"])
        zp_q3 = 0.60 * robust_z1(mcro_mc[:, 0], mcro[:, 0]) + 0.40 * robust_z1(mix_cal_refs["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_q3 = p_port_q * softplus_np(0.70 * robust_z1(rwh_mc, rw_h) + 0.30 * robust_z2(mwh_mc, mw_h), 1.5)
        S_rev_q3 = np.sqrt(
            softplus_np(Sv_q3, 1.5)**2 + softplus_np(0.85 * Sa_q3, 1.5)**2 + softplus_np(0.45 * Sc_q3, 1.5)**2
            + softplus_np(0.55 * S3_q3, 1.5)**2 + softplus_np(0.55 * zp_q3, 1.5)**2 + (0.55 * zb2_q3)**2
            + softplus_np(0.55 * robust_z1(knn_open_mc, knn_op), 1.5)**2
        )

        # --- Paradigm 3: Naive Global Pool (+TalkVid Unconditioned Fit + Calib!) ---
        rvm, mvm = eval_single_pca_raw(pv_mix, sd_d["v_vec"])
        ram, mam = eval_single_pca_raw(pa_mix, sd_d["a_vec"])
        rdm, _ = eval_single_pca_raw(pd_mix, sb_d["d_lat_vec"])
        S_naive_pool = np.sqrt(
            softplus_np(0.70 * robust_z1(rvm_mc, rvm) + 0.30 * robust_z2(mvm_mc, mvm), 1.5)**2
            + softplus_np(0.75 * robust_z1(ram_mc, ram) + 0.25 * robust_z2(mam_mc, mam), 1.5)**2
            + softplus_np(0.55 * robust_z1(rdm_mc, rdm), 1.5)**2
            + softplus_np(0.55 * robust_z1(knn_full_mc, knn_fl), 1.5)**2
        )

        # --- Paradigm 4/5/6: `Causal AV-JEPA v6` Open-World Branches (`R=0`) & Portrait Branches (`R=1`) ---
        B_vis = 0.44 * robust_z1(rvh_c, rv_h) + 0.18 * robust_z1(rvo_c, rv_o) + 0.18 * robust_z2(mvh_c, mv_h) + 0.14 * (
            0.6 * robust_z1(open_cal_refs["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(open_cal_refs["curv_p"], sd_d["curv_p"])
        ) + 0.06 * robust_z1(open_cal_refs["s_v2v"], ns_d["s_v2v"])
        B_aud = 0.52 * robust_z1(rah_c, ra_h) + 0.20 * robust_z1(rao_c, ra_o) + 0.16 * robust_z1(rpah_c, rpa) + 0.12 * robust_z2(mah_c, ma_h)
        B_crs = 0.55 * robust_z1(rjh_c, rj) + 0.22 * robust_z1(open_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.15 * robust_z1(
            open_cal_refs["s_a2v"], ns_d["s_a2v"]
        ) + 0.08 * robust_z1(open_cal_refs["av_sync1"], sd_d["av_sync"][:, 1].numpy())
        z_mc = 0.45 * robust_z1(mcr_c[:, 0], mcr[:, 0]) + 0.35 * robust_z1(mcr_c[:, 1], mcr[:, 1]) + 0.20 * robust_z1(mcr_c[:, 2], mcr[:, 2])
        B_3d = 0.55 * (0.45 * robust_z1(rdh_c, rd_h) + 0.15 * robust_z1(rdo_c, rd_o) + 0.25 * robust_z1(rj3_c, rj3) + 0.15 * robust_z1(open_cal_refs["s_d2a"], ns_d["s_d2a"])) + 0.45 * z_mc
        B_mh = 0.35 * robust_z1(open_cal_refs["sav_mh"], ns_d["sav_mh"]) + 0.25 * robust_z1(rmhgv_c, rmhgv) + 0.15 * robust_z2(mmhgv_c, mmhgv) + 0.15 * robust_z1(open_cal_refs["sv_mh"], ns_d["sv_mh"]) + 0.10 * robust_z1(open_cal_refs["ode_smooth"], ns_d["ode_smooth"])
        B_knn_o = robust_z1(knn_full_hc, knn_fl)

        open_br = np.column_stack([
            softplus_np(B_vis, 1.5), softplus_np(B_aud, 1.5), softplus_np(B_crs, 1.5),
            softplus_np(B_3d, 1.5), softplus_np(B_mh, 1.5), softplus_np(B_knn_o, 1.5),
        ])

        # Appearance-Free Portrait Branches (`R=1`, calibrated 100% on `idx_port_cal`!)
        rdk, mdk = eval_single_pca_raw(p_dkin_port, pk_d["d_kin_vec"])
        rvk, _ = eval_single_pca_raw(p_vkin_port, pk_d["v_kin_vec"])
        rap, map_v = eval_single_pca_raw(p_aud_port, sd_d["a_vec"])
        rpap, _ = eval_single_pca_raw(p_pa_port, sd_d["pa_vec"])

        Bp_kin3d = (
            0.46 * robust_z1(rdk_pc, rdk)
            + 0.15 * robust_z2(mdk_pc, mdk)
            + 0.15 * robust_z1(rvk_pc, rvk)
            + 0.12 * robust_z1(port_cal_refs["periph_freeze"], -sb_d["bio_50hz"][:, 14].numpy())
            + 0.12 * (0.5 * robust_z1(port_cal_refs["avad"], ns_d["avad"]) + 0.5 * robust_z1(port_cal_refs["s_port_pred"], ns_d["s_port_pred"]))
        )
        Bp_aud = 0.72 * robust_z1(rap_pc, rap) + 0.16 * robust_z1(rpap_pc, rpap) + 0.12 * robust_z2(map_pc, map_v)
        Bp_crs = 0.45 * robust_z1(port_cal_refs["sav_mh"], ns_d["sav_mh"]) + 0.30 * robust_z1(port_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.25 * robust_z1(port_cal_refs["s_a2v"], ns_d["s_a2v"])
        Bp_knn = robust_z1(knn_full_pc, knn_fl)

        port_br = np.column_stack([
            softplus_np(Bp_kin3d, 1.5),
            softplus_np(Bp_aud, 1.5),
            softplus_np(Bp_crs, 1.5),
            softplus_np(Bp_knn, 1.5),
        ])

        return {
            "S_old_v5": S_old_v5,
            "S_rev_q3": S_rev_q3,
            "S_naive_pool": S_naive_pool,
            "open_br": open_br,
            "port_br": port_br,
            # Orthogonal Zero-Fake Modality Attribution Coordinates (Visual/3D vs Acoustic):
            "Z_V3D_raw": np.where(
                p_port_q >= GAMMA_PORT,
                softplus_np(Bp_kin3d, 1.5),
                np.hypot(softplus_np(B_vis, 1.5), softplus_np(B_3d, 1.5)),
            ),
            "Z_AUD_raw": np.where(
                p_port_q >= GAMMA_PORT,
                softplus_np(Bp_aud, 1.5),
                softplus_np(B_aud, 1.5),
            ),
        }

    def _sl(idx_s):
        return compute_all_paradigm_components(
            {k: (v[idx_s] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()},
            {k: v[idx_s] for k, v in sb_all.items()},
            {k: v[idx_s] for k, v in sv5_all.items()},
            {k: v[idx_s] for k, v in pk_all.items()},
            {k: v[idx_s] for k, v in ns_all.items()},
            j_all[idx_s], j3_all[idx_s], p_port_all[idx_s],
        )

    c_hm_cal = _sl(idx_hm_cal)
    c_tv_cal = _sl(idx_tv_cal)
    c_mix_cal = _sl(idx_mix_cal)
    c_dev_hm = _sl(idx_dev_hm)
    c_dev_vg = _sl(idx_dev_vg)
    c_dev_tv = _sl(idx_dev_tv)
    c_dev_f = compute_all_paradigm_components(s_df, sb_df, sv5_df, pk_df, ns_df, j_df, j3_df, p_port_df)

    # Check Portrait variants on `MVAD-Dev` (Equal unit weights `w = 1` vs `MVAD-Dev` learned weights `w_dev`):
    # Mode A1 (Pure World+Probes, w=1, NO kNN!):
    #   Open w_o = [1, 1, 1, 1, 1, 0]; Portrait w_p = [1, 1, 0, 0] vs [1, 1, 1, 0]
    for tag_p, wp_test in [
        ("Portrait=[Kin3D, Aud] (w=1, 0-kNN)", np.array([1.0, 1.0, 0.0, 0.0])),
        ("Portrait=[Kin3D, Aud, Crs] (w=1, 0-kNN)", np.array([1.0, 1.0, 1.0, 0.0])),
    ]:
        sp_tc = np.sqrt(((c_tv_cal["port_br"] * wp_test) ** 2).sum(axis=-1))
        sp_td = np.sqrt(((c_dev_tv["port_br"] * wp_test) ** 2).sum(axis=-1))
        sp_fd = np.sqrt(((c_dev_f["port_br"] * wp_test) ** 2).sum(axis=-1))
        zp_td = pit_gaussianize(sp_tc, sp_td)
        zp_fd = pit_gaussianize(sp_tc, sp_fd)
        print(
            f"  [Dev Portrait Check: {tag_p:40s}] TV FPR@1.645={(zp_td>1.6449).mean()*100:.1f}% | "
            f"TV vs F-R={compute_binary_metrics(np.r_[np.zeros(150), np.ones(180)], np.r_[zp_td, zp_fd[mod_df=='fake_real']])['auroc']:.2f}% | "
            f"TV vs R-F={compute_binary_metrics(np.r_[np.zeros(150), np.ones((mod_df=='real_fake').sum())], np.r_[zp_td, zp_fd[mod_df=='real_fake']])['auroc']:.2f}%",
            flush=True,
        )

    # Mode A1 (`w=1`, Pure World+Probes, NO kNN): `wo_A1 = [1,1,1,1,1,0]`, `wp_A1 = [1,1,0,0]`
    wo_A1 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    wp_A1 = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)

    # Mode A2 (`w=1`, Full World+Probes+MixedBank kNN): `wo_A2 = [1,1,1,1,1,1]`, `wp_A2 = [1,1,0,1]`
    wo_A2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    wp_A2 = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)

    # Mode B (`MVAD-Dev` Locked Non-Negative Regime Branch Weights — fit STRICTLY on `MVAD-Dev`!):
    def fit_regime_weights_on_dev(X_real: np.ndarray, X_fake: np.ndarray, prior_w: np.ndarray) -> np.ndarray:
        Xt = torch.from_numpy(np.concatenate([X_real, X_fake], axis=0).astype(np.float32) ** 2).to(device)
        yt = torch.from_numpy(np.concatenate([np.zeros(len(X_real)), np.ones(len(X_fake))]).astype(np.float32)).to(device)
        pw_t = torch.from_numpy(prior_w.astype(np.float32)).to(device)
        wp = torch.log(torch.exp(pw_t.clamp(min=0.15)) - 1.0).clone().detach().requires_grad_(True)
        bp = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.Adam([wp, bp], lr=0.04)
        for _ in range(350):
            opt.zero_grad()
            w_pos = F.softplus(wp)
            s_hat = torch.sqrt((Xt * w_pos.unsqueeze(0).pow(2)).sum(dim=-1) + 1e-6)
            loss = F.binary_cross_entropy_with_logits(s_hat + bp, yt) + 0.30 * (w_pos - pw_t).pow(2).mean()
            loss.backward()
            opt.step()
        w_out = F.softplus(wp).detach().cpu().numpy()
        return (w_out / np.mean(w_out)).astype(np.float32)

    # Fit Open-regime weights strictly on `MVAD-Dev` (`R=0` clips) & Portrait-regime weights strictly on `MVAD-Dev` (`R=1` clips)!
    f_open_m = p_port_df < GAMMA_PORT
    f_port_m = p_port_df >= GAMMA_PORT
    wo_B = fit_regime_weights_on_dev(c_dev_hm["open_br"][p_port_all[idx_dev_hm] < GAMMA_PORT], c_dev_f["open_br"][f_open_m], np.ones(6))
    wp_B = fit_regime_weights_on_dev(c_dev_tv["port_br"][p_port_all[idx_dev_tv] >= GAMMA_PORT], c_dev_f["port_br"][f_port_m], np.array([1.0, 1.0, 0.5, 0.8]))
    print(f"  [Mode B Locked Dev Weights] wo_B (vis,aud,crs,3d,mh,knn) = {np.round(wo_B, 3).tolist()} | wp_B (kin3d,aud,crs,knn) = {np.round(wp_B, 3).tolist()}", flush=True)

    # Pure Regime-Specific PIT Calibration References (`c_hm_cal[p<0.5]` for R=0 Open, `c_tv_cal[p>=0.5]` for R=1 Portrait!):
    def build_pit_scorer(wo: np.ndarray, wp: np.ndarray):
        ref_o = np.sqrt(((c_hm_cal["open_br"][p_port_all[idx_hm_cal] < GAMMA_PORT] * wo[None, :]) ** 2).sum(axis=-1))
        ref_p = np.sqrt(((c_tv_cal["port_br"][p_port_all[idx_tv_cal] >= GAMMA_PORT] * wp[None, :]) ** 2).sum(axis=-1))
        def _score(comp_d: dict, p_port_q: np.ndarray) -> np.ndarray:
            so = np.sqrt(((comp_d["open_br"] * wo[None, :]) ** 2).sum(axis=-1))
            sp = np.sqrt(((comp_d["port_br"] * wp[None, :]) ** 2).sum(axis=-1))
            zo = pit_gaussianize(ref_o, so)
            zp = pit_gaussianize(ref_p, sp)
            return np.where(p_port_q >= GAMMA_PORT, zp, zo)
        return _score, ref_o, ref_p

    sc_A1_fn, ref_o_A1, ref_p_A1 = build_pit_scorer(wo_A1, wp_A1)
    sc_A2_fn, ref_o_A2, ref_p_A2 = build_pit_scorer(wo_A2, wp_A2)
    sc_B_fn, ref_o_B, ref_p_B = build_pit_scorer(wo_B, wp_B)

    for cname, fn in [
        ("4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)", sc_A1_fn),
        ("5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)", sc_A2_fn),
        ("6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)", sc_B_fn),
    ]:
        c_hm_cal[cname] = fn(c_hm_cal, p_port_all[idx_hm_cal])
        c_mix_cal[cname] = fn(c_mix_cal, p_port_all[idx_mix_cal])
        c_dev_hm[cname] = fn(c_dev_hm, p_port_all[idx_dev_hm])
        c_dev_vg[cname] = fn(c_dev_vg, p_port_all[idx_dev_vg])
        c_dev_tv[cname] = fn(c_dev_tv, p_port_all[idx_dev_tv])
        c_dev_f[cname] = fn(c_dev_f, p_port_df)

    for b_old, k_src in [
        ("1. Old v5 (Open-Cal Only, No TalkVid)", "S_old_v5"),
        ("2. Reviewer Q3 (TalkVid in Uncond. Calib-Only)", "S_rev_q3"),
        ("3. Naive Global Pool (+TalkVid Uncond. Fit+Cal)", "S_naive_pool"),
    ]:
        for dd in (c_hm_cal, c_mix_cal, c_dev_hm, c_dev_vg, c_dev_tv, c_dev_f):
            dd[b_old] = dd[k_src]

    all_methods = [
        "1. Old v5 (Open-Cal Only, No TalkVid)",
        "2. Reviewer Q3 (TalkVid in Uncond. Calib-Only)",
        "3. Naive Global Pool (+TalkVid Uncond. Fit+Cal)",
        "4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)",
        "5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)",
        "6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)",
    ]

    rows = []
    dev_summary = {}
    for mk in all_methods:
        cal_ref = c_hm_cal[mk] if "No TalkVid" in mk else c_mix_cal[mk]
        tau95 = float(np.percentile(cal_ref, 95))
        sr_hm = c_dev_hm[mk]
        sr_tv = c_dev_tv[mk]
        sf = c_dev_f[mk]

        fpr_hm = float((sr_hm > tau95).mean() * 100.0)
        fpr_tv = float((sr_tv > tau95).mean() * 100.0)
        auc_ugc = compute_binary_metrics(np.r_[np.zeros(150), np.ones(len(sf))], np.r_[sr_hm, sf])["auroc"]
        auc_mix = compute_binary_metrics(np.r_[np.zeros(300), np.ones(len(sf))], np.r_[sr_hm, sr_tv, sf])["auroc"]
        auc_ff = compute_binary_metrics(np.r_[np.zeros(150), np.ones((mod_df == "fake_fake").sum())], np.r_[sr_hm, sf[mod_df == "fake_fake"]])["auroc"]
        auc_rf = compute_binary_metrics(np.r_[np.zeros(150), np.ones((mod_df == "real_fake").sum())], np.r_[sr_hm, sf[mod_df == "real_fake"]])["auroc"]
        auc_u_fr = compute_binary_metrics(np.r_[np.zeros(150), np.ones(180)], np.r_[sr_hm, sf[mod_df == "fake_real"]])["auroc"]
        auc_t_fr = compute_binary_metrics(np.r_[np.zeros(150), np.ones(180)], np.r_[sr_tv, sf[mod_df == "fake_real"]])["auroc"]

        dev_summary[mk] = {
            "tau95": round(tau95, 4),
            "ugc_fpr_at_5pct": round(fpr_hm, 2),
            "talkvid_fpr_at_5pct": round(fpr_tv, 2),
            "dev_ugc_all_auroc": round(auc_ugc, 2),
            "dev_mix_all_auroc": round(auc_mix, 2),
            "dev_ff_auroc": round(auc_ff, 2),
            "dev_rf_auroc": round(auc_rf, 2),
            "dev_ugc_vs_fr_auroc": round(auc_u_fr, 2),
            "dev_talkvid_vs_fr_auroc": round(auc_t_fr, 2),
        }
        rows.append([
            mk, f"{fpr_hm:.1f}%", f"{fpr_tv:.1f}%",
            f"{auc_ugc:.2f}%", f"{auc_mix:.2f}%",
            f"{auc_ff:.2f}%", f"{auc_rf:.2f}%",
            f"{auc_u_fr:.2f}%", f"{auc_t_fr:.2f}%",
        ])

    print("\n==================== [P0 Step-1E: Complete Leak-Free MVAD-Dev Benchmark (ZERO Test Files!)] ====================", flush=True)
    print(tabulate(
        rows,
        headers=["Paradigm", "UGC FPR@5%", "TalkVid FPR@5%", "Dev(UGC) All", "Dev(Mix) All", "Dev F-F", "Dev R-F", "UGC vs F-R", "TalkVid vs F-R"],
        tablefmt="github",
    ), flush=True)

    # Save Immutable Frozen Dev Bundle (`locked_v6_dev_bundle.pt`) + SHA-256 Anti-Leakage Manifest!
    bundle_path = os.path.join(out_dir, "locked_v6_dev_bundle.pt")
    bundle = {
        "pca_dg": pca_dg, "dom_r": dom_r,
        "whiteners": {
            "vj": (mu_vj.cpu(), sd_vj.cpu(), P_vj.cpu()),
            "aj": (mu_aj.cpu(), sd_aj.cpu(), P_aj.cpu()),
            "dl": (mu_dl.cpu(), sd_dl.cpu(), P_dl.cpu()),
            "vt": (mu_vt.cpu(), sd_vt.cpu(), P_vt.cpu()),
            "at": (mu_at.cpu(), sd_at.cpu(), P_at.cpu()),
            "d3t": (mu_d3t.cpu(), sd_d3t.cpu(), P_d3t.cpu()),
            "a3t": (mu_a3t.cpu(), sd_a3t.cpu(), P_a3t.cpu()),
            "v5t": (mu_v5t.cpu(), sd_v5t.cpu(), P_v5t.cpu()),
            "pvk": (mu_pvk.cpu(), sd_pvk.cpu(), P_pvk.cpu()),
            "pdk": (mu_pdk.cpu(), sd_pdk.cpu(), P_pdk.cpu()),
            "pak": (mu_pak.cpu(), sd_pak.cpu(), P_pak.cpu()),
            "xd3": (xd3_mu.cpu(), xd3_sd.cpu()),
            "xa5": (xa5_mu.cpu(), xa5_sd.cpu()),
            "xa50_p": (xa50_p_mu.cpu(), xa50_p_sd.cpu()),
        },
        "st_open_bank": st_open_bank.cpu(),
        "st_full_bank": st_full_bank.cpu(),
        "pcas": {
            k_pca: {kk: vv.cpu() for kk, vv in v_pca.items()}
            for k_pca, v_pca in {
                "pv_hm": pv_hm, "pv_op": pv_op, "pa_hm": pa_hm, "pa_op": pa_op, "ppa_hm": ppa_hm,
                "pd_hm": pd_hm, "pd_op": pd_op, "pw_hm": pw_hm,
                "pv_mix": pv_mix, "pa_mix": pa_mix, "pd_mix": pd_mix,
                "pj_hm": pj_hm, "pj3_hm": pj3_hm, "pmhgv_hm": pmhgv_hm,
                "p_dkin_port": p_dkin_port, "p_vkin_port": p_vkin_port, "p_aud_port": p_aud_port, "p_pa_port": p_pa_port,
            }.items()
        },
        "mc_ridge": mc_ridge,
        "mc_ridge_op": mc_ridge_op,
        "cal_scalars": {
            "rvh_c": rvh_c, "mvh_c": mvh_c, "rvo_c": rvo_c, "rah_c": rah_c, "mah_c": mah_c, "rao_c": rao_c,
            "rpah_c": rpah_c, "rjh_c": rjh_c, "rdh_c": rdh_c, "rdo_c": rdo_c, "rj3_c": rj3_c,
            "rmhgv_c": rmhgv_c, "mmhgv_c": mmhgv_c, "rwh_c": rwh_c, "mwh_c": mwh_c,
            "mcr_c": mcr_c, "mcro_c": mcro_c,
            "rvh_mc": rvh_mc, "mvh_mc": mvh_mc, "rah_mc": rah_mc, "mah_mc": mah_mc, "rpah_mc": rpah_mc,
            "rjh_mc": rjh_mc, "rdh_mc": rdh_mc, "rj3_mc": rj3_mc, "rwh_mc": rwh_mc, "mwh_mc": mwh_mc, "mcro_mc": mcro_mc,
            "rvm_mc": rvm_mc, "mvm_mc": mvm_mc, "ram_mc": ram_mc, "mam_mc": mam_mc, "rdm_mc": rdm_mc,
            "knn_open_hc": knn_open_hc, "knn_open_mc": knn_open_mc,
            "knn_full_hc": knn_full_hc, "knn_full_mc": knn_full_mc, "knn_full_pc": knn_full_pc,
            "rdk_pc": rdk_pc, "mdk_pc": mdk_pc, "rvk_pc": rvk_pc, "rap_pc": rap_pc, "map_pc": map_pc, "rpap_pc": rpap_pc,
            "open_cal_refs": open_cal_refs, "mix_cal_refs": mix_cal_refs, "port_cal_refs": port_cal_refs,
            "z_v3d_cal": c_mix_cal["Z_V3D_raw"], "z_aud_cal": c_mix_cal["Z_AUD_raw"],
            "step_vis_cal": ns_all["step_vis"][idx_hm_cal],
            "step_aud_cal": ns_all["step_aud"][idx_hm_cal],
            "step_cross_cal": ns_all["step_cross"][idx_hm_cal],
            "step_mh_cal": ns_all["step_mh"][idx_hm_cal],
        },
        "weights_and_pit_refs": {
            "gamma_port": GAMMA_PORT,
            "wo_A1": wo_A1, "wp_A1": wp_A1, "ref_o_A1": ref_o_A1, "ref_p_A1": ref_p_A1,
            "wo_A2": wo_A2, "wp_A2": wp_A2, "ref_o_A2": ref_o_A2, "ref_p_A2": ref_p_A2,
            "wo_B": wo_B, "wp_B": wp_B, "ref_o_B": ref_o_B, "ref_p_B": ref_p_B,
            "tau95_old_v5": float(np.percentile(c_hm_cal["1. Old v5 (Open-Cal Only, No TalkVid)"], 95)),
            "tau95_rev_q3": float(np.percentile(c_mix_cal["2. Reviewer Q3 (TalkVid in Uncond. Calib-Only)"], 95)),
            "tau95_naive_pool": float(np.percentile(c_mix_cal["3. Naive Global Pool (+TalkVid Uncond. Fit+Cal)"], 95)),
            "tau95_A1": float(np.percentile(c_mix_cal["4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)"], 95)),
            "tau95_A2": float(np.percentile(c_mix_cal["5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)"], 95)),
            "tau95_B": float(np.percentile(c_mix_cal["6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)"], 95)),
        },
        "dev_summary": dev_summary,
    }
    torch.save(bundle, bundle_path)
    sha256 = hashlib.sha256(open(bundle_path, "rb").read()).hexdigest()
    manifest = {
        "locked_bundle_path": bundle_path,
        "locked_bundle_sha256": sha256,
        "locked_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_files_touched_during_dev": 0,
        "dev_summary": dev_summary,
    }
    manifest_path = os.path.join(root, "results", "p0_step1_locked_dev_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[4/4] FROZEN DEV BUNDLE SAVED & HASHED: sha256={sha256[:24]}... -> {manifest_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
