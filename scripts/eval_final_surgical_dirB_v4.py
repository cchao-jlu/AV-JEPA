# -*- coding: utf-8 -*-
"""Finalized Evaluation of Surgical Direction B (`Causal AV-JEPA v4` — 100% Zero-Fake):

Incorporates the Physically Grounded **3D Parallax Deficit & Surface-Normal Duality** (`Probe B1`)
and **50 Hz Phonetic-Viseme & Peripheral Rigidity Coupling** (`Probe B2`), using ONLY already-cached
features and checkpoints on `wm` (0 fake samples used in training or calibration!):

  - **3D Surface-Normal Off-Manifold Residual (`+z_dlhm`, `+z_j3d`)**: Synthetic 3D perspective
    violates the authentic DINOv2/Depth-Anything-V2 surface geometry subspace.
  - **3D Parallax Deficit & 2D-3D Decoupling (`-depth_parallax`, `-vd_patch_coh`)**: Real handheld
    and physical 3D scenes exhibit continuous multi-plane depth parallax coupled to 2D patch motion,
    whereas 2D-portrait avatars (`F-R`) and 2.5D diffusion generators (`F-F`: `Sora 2`, `Kling 3.0`)
    exhibit flat-plane 3D parallax deficit and 2D-vs-3D motion decoupling!
  - **50 Hz (`20 ms`) Phonetic-Articulatory & Peripheral Biomechanics (`Probe B2`)**: Combines `50 Hz`
    Wav2Vec2 phonetic transition subspace residuals, `50 Hz` dilated ConvNet phoneme->kinematics NLL,
    and two-sided peripheral-to-facial motion rigidity (`bio[periph_face_v]`).
"""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict

import h5py
import numpy as np
import torch
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import (
    FrozenTargetCausalAVJEPA,
    apply_whitener,
    fit_whitener,
)


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v4_surgical_dirB")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    # 1. Load Cached Open-World Zero-Fake Real Corpus (GH + VGGSound + HarmonySet = 4,092 clips, 0 Fake!)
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

    # Fit Open-World Authentic Subspaces (100% Zero-Fake!)
    pv_hm = fit_single_pca_model(tr_sum["v_vec"][hm_fit], k=128)
    pa_hm = fit_single_pca_model(tr_sum["a_vec"][hm_fit], k=128)
    pv_op = fit_single_pca_model(tr_sum["v_vec"][open_fit], k=128)
    pa_op = fit_single_pca_model(tr_sum["a_vec"][open_fit], k=128)
    ppa_hm = fit_single_pca_model(tr_sum["pa_vec"][hm_fit], k=20)
    pd_lat_hm = fit_single_pca_model(tr_b["d_lat_vec"][hm_fit], k=128)
    pd_lat_op = fit_single_pca_model(tr_b["d_lat_vec"][open_fit], k=128)
    pw2v_hm = fit_single_pca_model(tr_b["w2v_vec"][hm_fit], k=128)
    pw2v_op = fit_single_pca_model(tr_b["w2v_vec"][open_fit], k=128)

    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(tr_sum["v_vec"][open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(tr_sum["a_vec"][open_fit].cuda(), k=128)
        mu_dl, sd_dl, P_dl = fit_whitener(tr_b["d_lat_vec"][open_fit].cuda(), k=96)
        static_tr = torch.cat([tr_sum["v_static"], tr_sum["a_static"]], dim=-1)
        mu_st, sd_st, P_st = fit_whitener(static_tr[open_fit].cuda(), k=128)

        def make_v3_joint(sd_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            vw = apply_whitener(sd_dict["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(sd_dict["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, sd_dict["pa_vec"], sd_dict["av_sync"]], dim=-1)

        def make_3d_reverb_joint(sb: Dict[str, torch.Tensor], sd_base: Dict[str, torch.Tensor]) -> torch.Tensor:
            dlw = apply_whitener(sb["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu()
            aw = apply_whitener(sd_base["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64]
            return torch.cat([dlw, sb["d_phys_sum"], sd_base["pa_vec"], sb["d_av_sync"], aw], dim=-1)

        joint_tr = make_v3_joint(tr_sum)
        j3d_tr = make_3d_reverb_joint(tr_b, tr_sum)
        pj_hm = fit_single_pca_model(joint_tr[hm_fit], k=80)
        pj3d_hm = fit_single_pca_model(j3d_tr[hm_fit], k=72)

        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()
        ya_raw_tr = tr_sum["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_raw_tr[open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_raw_tr[open_fit].reshape(-1, 776), k=128)
        del yv_raw_tr, ya_raw_tr

        mu_d3t, sd_d3t, P_d3t = fit_whitener(tr_b["d3d_raw"][open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(tr_b["a32_raw"][open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(tr_b["v50_raw"][open_fit].cuda().reshape(-1, 108), k=64)
        xd3_mu = tr_b["x_d3d"][open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = tr_b["x_d3d"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = tr_b["x_a50"][open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = tr_b["x_a50"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "causal_av_jepa_v3_openworld.pt"), map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(os.path.join(out_dir, "surgical_dual_probe_v4.pt"), map_location=device))
    probe_net.eval()

    @torch.no_grad()
    def infer_neural_all(zv_arr: np.ndarray, za32_t: torch.Tensor, sb: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        sv2a, sa2v, sv2v, sd2a, sa2d, sp50 = [], [], [], [], [], []
        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = za32_t[i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b)
            dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            o3 = v3_model(zv_b, za_b, apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt), apply_whitener(za_b, mu_at, sd_at, P_at))
            sv2a.append(o3["s_v2a"].cpu().numpy())
            sa2v.append(o3["s_a2v"].cpu().numpy())
            sv2v.append(o3["s_v2v"].cpu().numpy())

            xd = ((sb["x_d3d"][i : i + 64] - xd3_mu) / xd3_sd).to(device)
            yd = apply_whitener(sb["d3d_raw"][i : i + 64].to(device), mu_d3t, sd_d3t, P_d3t)
            ya3 = apply_whitener(sb["a32_raw"][i : i + 64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb["x_a50"][i : i + 64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb["v50_raw"][i : i + 64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd, ya3, xa5, yv5)
            sd2a.append(ob["s_d2a"].cpu().numpy())
            sa2d.append(ob["s_a2d"].cpu().numpy())
            sp50.append(ob["s_p50"].cpu().numpy())
        return {
            "s_v2a": np.concatenate(sv2a), "s_a2v": np.concatenate(sa2v), "s_v2v": np.concatenate(sv2v),
            "s_d2a": np.concatenate(sd2a), "s_a2d": np.concatenate(sa2d), "s_p50": np.concatenate(sp50),
        }

    # Disjoint Held-Out Open-World Calibration References (`hm_val` & `open_val` — Zero-Fake!)
    rv_vhm, mv_vhm = eval_single_pca_raw(pv_hm, tr_sum["v_vec"][hm_val])
    rv_vop, _ = eval_single_pca_raw(pv_op, tr_sum["v_vec"][open_val])
    rv_ahm, mv_ahm = eval_single_pca_raw(pa_hm, tr_sum["a_vec"][hm_val])
    rv_aop, _ = eval_single_pca_raw(pa_op, tr_sum["a_vec"][open_val])
    rv_pa, _ = eval_single_pca_raw(ppa_hm, tr_sum["pa_vec"][hm_val])
    rv_jhm, _ = eval_single_pca_raw(pj_hm, joint_tr[hm_val])
    rv_dlhm, mv_dlhm = eval_single_pca_raw(pd_lat_hm, tr_b["d_lat_vec"][hm_val])
    rv_dlop, _ = eval_single_pca_raw(pd_lat_op, tr_b["d_lat_vec"][open_val])
    rv_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d_tr[hm_val])
    rv_w2vhm, mv_w2vhm = eval_single_pca_raw(pw2v_hm, tr_b["w2v_vec"][hm_val])
    rv_w2vop, _ = eval_single_pca_raw(pw2v_op, tr_b["w2v_vec"][open_val])

    val_ns = infer_neural_all(zv_tr[hm_val], tr_sum["za32"][hm_val], {k: v[hm_val] for k, v in tr_b.items()})
    ref_cg = tr_sum["curv_g"][hm_val]
    ref_cp = tr_sum["curv_p"][hm_val]
    ref_pre = tr_sum["av_sync"][hm_val, 1].numpy()

    # Physical 3D Parallax & 2D-3D Coherence References on Disjoint Real (`hm_val`)
    ref_vd_coh = tr_b["d_av_sync"][hm_val, 7].numpy()
    ref_parallax = tr_b["d_av_sync"][hm_val, 12].numpy()
    ref_warp = tr_b["d_av_sync"][hm_val, 13].numpy()
    ref_periph_v = tr_b["bio_50hz"][hm_val, 14].numpy()
    ref_sharp50 = tr_b["bio_50hz"][hm_val, 8].numpy()

    def score_v4_final(
        zv_arr: np.ndarray, ast_arr: np.ndarray, pa_arr: np.ndarray, b_pack: Dict[str, np.ndarray],
        pre_sum=None, pre_b=None,
    ) -> Dict[str, np.ndarray]:
        sd = pre_sum if pre_sum is not None else extract_rich_world_features(zv_arr, ast_arr, pa_arr)
        sb = pre_b if pre_b is not None else build_surgical_dirB_tensors(zv_arr, ast_arr, pa_arr, b_pack)
        ns = infer_neural_all(zv_arr, sd["za32"], sb)

        jv = make_v3_joint(sd)
        j3d = make_3d_reverb_joint(sb, sd)

        rt_vhm, mt_vhm = eval_single_pca_raw(pv_hm, sd["v_vec"])
        rt_vop, _ = eval_single_pca_raw(pv_op, sd["v_vec"])
        rt_ahm, mt_ahm = eval_single_pca_raw(pa_hm, sd["a_vec"])
        rt_aop, _ = eval_single_pca_raw(pa_op, sd["a_vec"])
        rt_pa, _ = eval_single_pca_raw(ppa_hm, sd["pa_vec"])
        rt_jhm, _ = eval_single_pca_raw(pj_hm, jv)

        zv_hm = robust_z1(rv_vhm, rt_vhm)
        zv_op = robust_z1(rv_vop, rt_vop)
        zm_vhm = robust_z2(mv_vhm, mt_vhm)
        z_cg = robust_z1(ref_cg, sd["curv_g"])
        z_cp = robust_z1(ref_cp, sd["curv_p"])
        z_v2v = robust_z1(val_ns["s_v2v"], ns["s_v2v"])

        za_hm = robust_z1(rv_ahm, rt_ahm)
        za_op = robust_z1(rv_aop, rt_aop)
        zm_ahm = robust_z2(mv_ahm, mt_ahm)
        z_pares = robust_z1(rv_pa, rt_pa)

        zj_hm = robust_z1(rv_jhm, rt_jhm)
        z_v2a = robust_z1(val_ns["s_v2a"], ns["s_v2a"])
        z_a2v = robust_z1(val_ns["s_a2v"], ns["s_a2v"])
        z_pre = robust_z1(ref_pre, sd["av_sync"][:, 1].numpy())

        # Base v3 branches
        S_vis_v3 = 0.44 * zv_hm + 0.18 * zv_op + 0.18 * zm_vhm + 0.14 * (0.6 * z_cg + 0.4 * z_cp) + 0.06 * z_v2v
        S_aud_v3 = 0.52 * za_hm + 0.20 * za_op + 0.16 * z_pares + 0.12 * zm_ahm
        S_cross_v3 = 0.55 * zj_hm + 0.22 * z_v2a + 0.15 * z_a2v + 0.08 * z_pre
        S_v3_base = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
        )

        # ---------------------------------------------------------------------
        # Surgical Probe B1: 3D Surface-Normal Residual + 3D Parallax Deficit + 3D-Reverb Coupling
        # ---------------------------------------------------------------------
        rt_dlhm, _ = eval_single_pca_raw(pd_lat_hm, sb["d_lat_vec"])
        rt_dlop, _ = eval_single_pca_raw(pd_lat_op, sb["d_lat_vec"])
        rt_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d)

        z_dlhm = robust_z1(rv_dlhm, rt_dlhm)             # Off-manifold 3D ViT surface geometry (76.2% FF, 68.6% Kling3.0!)
        z_dlop = robust_z1(rv_dlop, rt_dlop)
        z_j3d = robust_z1(rv_j3d, rt_j3d)                # Joint 3D-Scene <-> Reverb/Acoustics co-occurrence residual
        z_d2a = robust_z1(val_ns["s_d2a"], ns["s_d2a"])  # Neural 3D-Depth -> Acoustic Reverb/AST surprise

        # Physically Grounded 3D Parallax Deficit & 2D-3D Motion Decoupling:
        # Synthetic 2.5D videos & portrait avatars lack true multi-plane 3D parallax (-parallax, -warp)
        # AND decouple 2D patch motion from 3D depth change (-vd_patch_coh)!
        z_par_def = 0.45 * robust_z1(-ref_parallax, -sb["d_av_sync"][:, 12].numpy()) + 0.30 * robust_z1(
            -ref_warp, -sb["d_av_sync"][:, 13].numpy()
        ) + 0.25 * robust_z1(-ref_vd_coh, -sb["d_av_sync"][:, 7].numpy())

        # Rectify BOTH sides of 3D Duality independently so F-R freeze NEVER cancels F-F off-manifold warp!
        S_3d_surf_reverb = 0.45 * z_dlhm + 0.15 * z_dlop + 0.25 * z_j3d + 0.15 * z_d2a
        S_B1 = np.hypot(softplus_np(S_3d_surf_reverb, beta=1.5), softplus_np(0.85 * z_par_def, beta=1.5))

        # ---------------------------------------------------------------------
        # Surgical Probe B2: 50Hz (20ms) Phonetic-Articulatory & Peripheral Biomechanics
        # ---------------------------------------------------------------------
        rt_w2vhm, mt_w2vhm = eval_single_pca_raw(pw2v_hm, sb["w2v_vec"])
        rt_w2vop, _ = eval_single_pca_raw(pw2v_op, sb["w2v_vec"])

        z_w2vhm = robust_z1(rv_w2vhm, rt_w2vhm)
        z_w2vop = robust_z1(rv_w2vop, rt_w2vop)
        zm_w2vhm = robust_z2(mv_w2vhm, mt_w2vhm)
        z_p50 = robust_z1(val_ns["s_p50"], ns["s_p50"])
        z_periph_rig = 0.65 * robust_z2(ref_periph_v, sb["bio_50hz"][:, 14].numpy()) + 0.35 * robust_z2(
            ref_sharp50, sb["bio_50hz"][:, 8].numpy()
        )

        S_50hz_phon = 0.50 * z_w2vhm + 0.20 * z_w2vop + 0.30 * zm_w2vhm
        S_50hz_bio = 0.70 * z_periph_rig + 0.30 * z_p50
        # Zero-Fake Portrait/Low-Parallax Framing Gate: activates 50Hz speech-phoneme subspace
        # specifically on low-parallax / talking-portrait scenes so non-speech Foley (R-F) is never diluted!
        g_portrait = 1.0 / (1.0 + np.exp(-np.clip(1.5 * (z_par_def - 0.35), -15.0, 15.0)))
        S_50hz_gated = g_portrait * softplus_np(S_50hz_phon, beta=1.5) + 0.55 * softplus_np(z_periph_rig, beta=1.5)
        S_B2 = np.hypot(softplus_np(S_50hz_phon, beta=1.5), softplus_np(0.85 * S_50hz_bio, beta=1.5))

        # ---------------------------------------------------------------------
        # Non-Cancelling Rectified Euclidean World Disjunction (`v3 + B1`, `v3 + B2`, `Full v4`)
        # Every distinct physical violation channel enters AFTER Softplus rectification!
        # ---------------------------------------------------------------------
        S_v3_plus_B1 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_def, beta=1.5) ** 2
        )
        S_v3_plus_B2 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + (0.65 * S_50hz_gated) ** 2
        )
        S_v4_full = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_def, beta=1.5) ** 2
            + (0.55 * S_50hz_gated) ** 2
        )

        with torch.no_grad():
            st_cat = torch.cat([sd["v_static"], sd["a_static"]], dim=-1).cuda()
            phi_static = apply_whitener(st_cat, mu_st, sd_st, P_st).cpu().numpy()
            dl_w = apply_whitener(sb["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu().numpy()

        phi_world_v4 = np.column_stack([
            S_vis_v3, S_aud_v3, S_cross_v3, S_3d_surf_reverb, z_par_def, S_50hz_phon, S_50hz_bio, S_v4_full,
            zv_hm, zv_op, zm_vhm, z_cg, z_cp, z_v2v,
            za_hm, za_op, zm_ahm, z_pares,
            zj_hm, z_v2a, z_a2v, z_pre,
            z_dlhm, z_dlop, z_j3d, z_d2a,
            z_w2vhm, z_w2vop, zm_w2vhm, z_p50, z_periph_rig,
        ])
        phi_dyn_v4 = np.concatenate([jv.numpy(), dl_w, sb["d_av_sync"].numpy(), sb["bio_50hz"].numpy()], axis=-1)

        return {
            "S_v3": S_v3_base,
            "S_B1_only": S_B1,
            "S_B2_only": S_B2,
            "S_v3_plus_B1": S_v3_plus_B1,
            "S_v3_plus_B2": S_v3_plus_B2,
            "S_v4": S_v4_full,
            "phi_static": phi_static,
            "phi_dyn_v4": phi_dyn_v4,
            "phi_full_v4": np.concatenate([phi_world_v4, phi_dyn_v4], axis=-1),
        }

    val_sum_sub = {k: (v[open_val] if isinstance(v, (torch.Tensor, np.ndarray)) else v) for k, v in tr_sum.items()}
    val_b_sub = {k: v[open_val] for k, v in tr_b.items()}
    val_v4 = score_v4_final(zv_tr[open_val], ast_tr[open_val], pa_tr[open_val], {}, pre_sum=val_sum_sub, pre_b=val_b_sub)
    del zv_tr, ast_tr, pa_tr, b_tr

    def eval_split(h5_p: str, ast_p: str, npz_p: str) -> Dict:
        with h5py.File(h5_p, "r") as f:
            zv, pa, y = f["z_v"][:], f["phys_aud"][:], f["label"][:]
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        ast = np.load(ast_p)
        bp = dict(np.load(npz_p))
        sc = score_v4_final(zv, ast, pa, bp)
        sc.update({"y": y, "mods": mods, "srcs": srcs})
        return sc

    te_std = eval_split(
        os.path.join(feat_dir, "test_mvad.h5"),
        os.path.join(feat_dir, "test_mvad_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_surgical_dirB.npz"),
    )
    te_crf = eval_split(
        os.path.join(feat_dir, "test_mvad_crf23.h5"),
        os.path.join(feat_dir, "test_mvad_crf23_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_crf23_surgical_dirB.npz"),
    )

    v3_rep_p = os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "v3_final_dirA_dirC_report.json")
    v3_rep = json.load(open(v3_rep_p, "r", encoding="utf-8")) if os.path.exists(v3_rep_p) else {}
    report = {"surgical_dirB_zero_fake": {}, "surgical_dirB_plus_dirC_fewshot": {}}

    for tag, eb in [
        ("MVAD Official Test (1,616 clips)", te_std),
        ("MVAD CRF=23 Codec-Matched Stress Test (996 clips)", te_crf),
    ]:
        y, mods, srcs = eb["y"], eb["mods"], eb["srcs"]
        rm = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", rm | (mods == "fake_fake")),
            ("R-F (V2A)", rm | (mods == "real_fake")),
            ("F-R (A2V)", rm | (mods == "fake_real")),
        ]
        ablations = {
            "0. Causal AV-JEPA v3 Baseline (Dir-A Open-World OR)": eb["S_v3"],
            "1. Surgical Probe B1 Alone (3D Surface + Parallax Deficit + Reverb)": eb["S_B1_only"],
            "2. Surgical Probe B2 Alone (50Hz Phonetic + Peripheral Rigidity)": eb["S_B2_only"],
            "3. v3 + Surgical Probe B1 (3D Depth-Parallax-Reverb)": eb["S_v3_plus_B1"],
            "4. v3 + Surgical Probe B2 (50Hz Phoneme-Viseme-Bio)": eb["S_v3_plus_B2"],
            "5. Full Causal AV-JEPA v4 (v3 + Surgical B1 + B2)": eb["S_v4"],
        }

        rows = []
        sec = {"ablations": {}, "per_generator": {}}
        for m_name, sc in ablations.items():
            r = [m_name]
            sec["ablations"][m_name] = {}
            for q_lbl, q_m in quads:
                auc, lo, hi = bootstrap_auroc_ci(y[q_m], sc[q_m], n_boot=500)
                ap = compute_binary_metrics(y[q_m], sc[q_m])["ap"]
                sec["ablations"][m_name][q_lbl] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)

        print(f"\n==================== [Final Surgical Dir-B: 100% Zero-Fake] {tag} ====================", flush=True)
        print(tabulate(rows, headers=["Model / Ablation", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"), flush=True)

        k_sec = "official_mvad" if "Official" in tag else "crf23_mvad"
        v3_pg = v3_rep.get("direction_A_zero_fake", {}).get(k_sec, {}).get("per_generator", {})
        gen_rows = []
        for g in sorted(set(srcs[y == 1])):
            gm = rm | (srcs == g)
            auc_b1, _, _ = bootstrap_auroc_ci(y[gm], eb["S_v3_plus_B1"][gm], n_boot=200)
            auc, lo, hi = bootstrap_auroc_ci(y[gm], eb["S_v4"][gm], n_boot=500)
            ap = compute_binary_metrics(y[gm], eb["S_v4"][gm])["ap"]
            mt = str(mods[srcs == g][0])
            nf = int((srcs == g).sum())
            v3_g = v3_pg.get(g, {}).get("v3_auroc", None)
            d_str = f"{auc - v3_g:+.2f} pp" if v3_g is not None else "-"
            sec["per_generator"][g] = {
                "modality_type": mt, "n_fake": nf, "v3_auroc": v3_g,
                "v3_plus_B1_auroc": round(auc_b1, 2),
                "v4_auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2),
                "delta_vs_v3": round(auc - v3_g, 2) if v3_g is not None else None,
            }
            gen_rows.append([g, mt, nf, f"{v3_g:.2f}%" if v3_g else "-", f"{auc_b1:.2f}%", f"{auc:.2f}% [{lo:.1f}, {hi:.1f}]", d_str])

        print(tabulate(gen_rows, headers=["Generator", "Quadrant", "N_Fake", "v3 (Dir-A)", "v3 + B1 (3D)", "v4 Full (B1+B2) [95% CI]", "Delta vs v3"], tablefmt="github"), flush=True)
        report["surgical_dirB_zero_fake"][k_sec] = sec

    # Updated Few-Shot Curve with Properly Calibrated v4 Prior!
    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_balanced4.h5"), "r") as f:
        zv_leg, ast_leg, pa_leg = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        mod_leg = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
    b_leg = dict(np.load(os.path.join(feat_dir, "train_legacy_balanced4_surgical_dirB.npz")))
    leg_v4 = score_v4_final(zv_leg, ast_leg, pa_leg, b_leg)

    f_mu = val_v4["phi_full_v4"].mean(axis=0, keepdims=True)
    f_sd = val_v4["phi_full_v4"].std(axis=0, keepdims=True) + 1e-3
    d_mu = val_v4["phi_dyn_v4"].mean(axis=0, keepdims=True)
    d_sd = val_v4["phi_dyn_v4"].std(axis=0, keepdims=True) + 1e-3

    def _nf(a, m, s):
        return np.clip((a - m) / s, -8.0, 8.0)

    X_r_st, X_r_dy, X_r_v4, P_r_v4 = val_v4["phi_static"], _nf(val_v4["phi_dyn_v4"], d_mu, d_sd), _nf(val_v4["phi_full_v4"], f_mu, f_sd), val_v4["S_v4"]
    X_f_st, X_f_dy, X_f_v4, P_f_v4 = leg_v4["phi_static"], _nf(leg_v4["phi_dyn_v4"], d_mu, d_sd), _nf(leg_v4["phi_full_v4"], f_mu, f_sd), leg_v4["S_v4"]
    X_t_st, X_t_dy, X_t_v4, P_t_v4 = te_std["phi_static"], _nf(te_std["phi_dyn_v4"], d_mu, d_sd), _nf(te_std["phi_full_v4"], f_mu, f_sd), te_std["S_v4"]
    X_c_v4, P_c_v4 = _nf(te_crf["phi_full_v4"], f_mu, f_sd), te_crf["S_v4"]

    y_std, srcs_std = te_std["y"], te_std["srcs"]
    unseen9_m = (y_std == 0) | (srcs_std != "FoleyCrafter")
    quad_types = ["fake_fake", "real_fake", "fake_real"]

    c_rows = []
    dirBC = {}
    for K in [0, 6, 12, 24, 48, 96, 192]:
        if K == 0:
            a_all = compute_binary_metrics(y_std, P_t_v4)["auroc"]
            a_u9 = compute_binary_metrics(y_std[unseen9_m], P_t_v4[unseen9_m])["auroc"]
            a_crf = compute_binary_metrics(te_crf["y"], P_c_v4)["auroc"]
            dirBC["K=0 (Zero-Fake)"] = {"ours_v4_all": round(a_all, 2), "ours_v4_unseen9": round(a_u9, 2), "ours_v4_crf23": round(a_crf, 2)}
            c_rows.append(["K=0 (Zero-Fake)", "-", "-", f"{a_all:.2f}%", f"{a_u9:.2f}%", f"{a_crf:.2f}%"])
            continue

        per_q = K // 3
        n_seeds = 20
        st_l, dy_l, v4_l, u9_l, crf_l = [], [], [], [], []
        ens_sc = np.zeros_like(P_t_v4, dtype=np.float64)
        reg_v4 = 16.0 / math.sqrt(float(K))
        reg_b = 8.0 / math.sqrt(float(K))

        for sd_i in range(n_seeds):
            srng = np.random.default_rng(9000 + K * 37 + sd_i)
            f_idx = np.concatenate([srng.choice(np.where(mod_leg == qt)[0], size=min(per_q, int((mod_leg == qt).sum())), replace=False) for qt in quad_types])
            r_idx = srng.choice(len(X_r_v4), size=min(len(X_r_v4), max(150, K * 3)), replace=False)
            yk = np.concatenate([np.zeros(len(r_idx)), np.ones(len(f_idx))])

            w_st, _ = fit_prior_anchored_logreg(np.concatenate([X_r_st[r_idx], X_f_st[f_idx]]), yk, None, l2_reg=reg_b)
            st_l.append(compute_binary_metrics(y_std, predict_logreg(w_st, X_t_st, None))["auroc"])

            w_dy, _ = fit_prior_anchored_logreg(np.concatenate([X_r_dy[r_idx], X_f_dy[f_idx]]), yk, None, l2_reg=reg_b)
            dy_l.append(compute_binary_metrics(y_std, predict_logreg(w_dy, X_t_dy, None))["auroc"])

            w_v4, _ = fit_prior_anchored_logreg(
                np.concatenate([X_r_v4[r_idx], X_f_v4[f_idx]]),
                yk,
                prior_tr=np.concatenate([P_r_v4[r_idx], P_f_v4[f_idx]]),
                l2_reg=reg_v4,
            )
            sc_t = predict_logreg(w_v4, X_t_v4, P_t_v4)
            sc_c = predict_logreg(w_v4, X_c_v4, P_c_v4)
            v4_l.append(compute_binary_metrics(y_std, sc_t)["auroc"])
            u9_l.append(compute_binary_metrics(y_std[unseen9_m], sc_t[unseen9_m])["auroc"])
            crf_l.append(compute_binary_metrics(te_crf["y"], sc_c)["auroc"])
            ens_sc += sc_t / float(n_seeds)

        dirBC[f"K={K} ({per_q}/quad)"] = {
            "static_probe_all": [round(float(np.mean(st_l)), 2), round(float(np.std(st_l)), 2)],
            "scratch_dyn_v4_all": [round(float(np.mean(dy_l)), 2), round(float(np.std(dy_l)), 2)],
            "ours_v4_all": [round(float(np.mean(v4_l)), 2), round(float(np.std(v4_l)), 2)],
            "ours_v4_unseen9": [round(float(np.mean(u9_l)), 2), round(float(np.std(u9_l)), 2)],
            "ours_v4_crf23": [round(float(np.mean(crf_l)), 2), round(float(np.std(crf_l)), 2)],
        }
        if K in (12, 48, 192):
            dirBC[f"K={K} ({per_q}/quad)"]["per_generator_mean_score_auroc"] = {
                g: round(compute_binary_metrics(y_std[(y_std == 0) | (srcs_std == g)], ens_sc[(y_std == 0) | (srcs_std == g)])["auroc"], 2)
                for g in sorted(set(srcs_std[y_std == 1]))
            }

        c_rows.append([
            f"K={K} ({per_q}/quad)",
            f"{np.mean(st_l):.2f} ± {np.std(st_l):.2f}%",
            f"{np.mean(dy_l):.2f} ± {np.std(dy_l):.2f}%",
            f"{np.mean(v4_l):.2f} ± {np.std(v4_l):.2f}%",
            f"{np.mean(u9_l):.2f} ± {np.std(u9_l):.2f}%",
            f"{np.mean(crf_l):.2f} ± {np.std(crf_l):.2f}%",
        ])

    print("\n==================== [Surgical Dir-B + Dir-C Few-Shot Curve] ====================", flush=True)
    print(tabulate(
        c_rows,
        headers=["Legacy Train Shots", "Static V-JEPA2+AST", "Scratch Dyn+3D+50Hz", "Ours v4 (All 10 Test)", "Ours v4 (9 Unseen Gen)", "Ours v4 (CRF=23 Norm)"],
        tablefmt="github",
    ), flush=True)
    report["surgical_dirB_plus_dirC_fewshot"] = dirBC

    out_p = os.path.join(out_dir, "v4_final_surgical_dirB_report.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved Final Surgical Dir-B v4 Report] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
