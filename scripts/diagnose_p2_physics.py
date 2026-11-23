# -*- coding: utf-8 -*-
"""Fast Zero-Fake Physical Diagnostic for Priority-2 (`MC-3D` + `Patch-Level Multi-Horizon {125,250,500}ms`)."""

from __future__ import annotations
import os
from pathlib import Path
import sys
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, fit_single_pca_model, robust_z1, robust_z2
from scripts.run_surgical_dirB_v4 import FACE_PATCH_IDX, PERIPH_PATCH_IDX


@torch.no_grad()
def compute_patch_multihorizon_and_mc3d(zv_np: np.ndarray, ast_np: np.ndarray, pa_np: np.ndarray, b_pack: dict, bs: int = 128):
    """Compute true patch-level Lagrangian transport & {125, 250, 500}ms rollout invariants + bg-conditioned 3D parallax."""
    face_idx = torch.tensor(FACE_PATCH_IDX, device="cuda", dtype=torch.long)
    periph_idx = torch.tensor(PERIPH_PATCH_IDX, device="cuda", dtype=torch.long)

    # Precompute 8x8 spatial distance matrix [64, 64] for local neighborhood transport masks!
    coords = torch.stack(torch.meshgrid(torch.arange(8, device="cuda"), torch.arange(8, device="cuda"), indexing="ij"), dim=-1).view(64, 2).float()
    dist_mat = torch.cdist(coords, coords, p=2.0)  # [64, 64]
    nb_h1 = (dist_mat <= 1.5)   # 3x3 neighborhood for 125ms
    nb_h2 = (dist_mat <= 2.9)   # 5x5 neighborhood for 250ms
    nb_h4 = (dist_mat <= 4.5)   # 9x9 neighborhood for 500ms

    feats_l, mh_patch_vec_l = [], []
    N = zv_np.shape[0]
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()             # [B, 32, 64, 1024]
        ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()           # [B, 32, 768]
        dg = torch.from_numpy(b_pack["d_grid"][i : i + bs].astype(np.float32)).cuda()  # [B, 32, 64]
        dp = torch.from_numpy(b_pack["d_phys"][i : i + bs].astype(np.float32)).cuda()  # [B, 32, 12]
        B = zv.shape[0]

        zv_n = F.normalize(zv, dim=-1)  # [B, 32, 64, 1024]

        # 1. Lagrangian Patch Transport Morphing Residual across h in {1, 2, 4} ({125, 250, 500}ms)!
        # For each target patch p at t+h, find its best matching source patch q at time t within physical speed radius!
        # In authentic 3D rigid/articulated motion, surfaces translate/rotate smoothly so max_q cos(z_{t+h,p}, z_{t,q}) stays high;
        # In Sora 2 / Kling 3.0, textures/objects morph or hallucinate across 250ms/500ms!
        def _transport_morph(h: int, nb_mask: torch.Tensor):
            sim = torch.einsum("btpd,btqd->btpq", zv_n[:, h:], zv_n[:, :-h])  # [B, 32-h, 64, 64]
            sim_local = sim.masked_fill(~nb_mask.view(1, 1, 64, 64), -1.0)
            best_sim, best_q = sim_local.max(dim=-1)                          # [B, 32-h, 64]
            morph_err = 1.0 - best_sim                                        # [B, 32-h, 64]
            # Implied 2D optical flow vector [B, 32-h, 64, 2]
            flow = coords[best_q] - coords.view(1, 1, 64, 2)
            return morph_err, flow

        m1, fl1 = _transport_morph(1, nb_h1)  # 125ms
        m2, fl2 = _transport_morph(2, nb_h2)  # 250ms
        m4, fl4 = _transport_morph(4, nb_h4)  # 500ms

        # Flow additivity / trajectory self-consistency: over 250ms, flow(t->t+2) should match flow(t->t+1) + flow(t+1->t+2)!
        fl_incons_2 = (fl2 - (fl1[:, :-1] + fl1[:, 1:])).norm(dim=-1).mean(dim=(1, 2))
        fl_incons_4 = (fl4 - (fl2[:, :-2] + fl2[:, 2:])).norm(dim=-1).mean(dim=(1, 2))

        # Morphing growth across {125, 250, 500}ms (both mean and top-16 active patches!)
        m1_mean, m2_mean, m4_mean = m1.mean(dim=(1, 2)), m2.mean(dim=(1, 2)), m4.mean(dim=(1, 2))
        m1_top = torch.topk(m1, k=16, dim=-1).values.mean(dim=(1, 2))
        m2_top = torch.topk(m2, k=16, dim=-1).values.mean(dim=(1, 2))
        m4_top = torch.topk(m4, k=16, dim=-1).values.mean(dim=(1, 2))

        morph_ratio_4_1 = torch.log((m4_top + 1e-4) / (m1_top + 1e-4))
        morph_ratio_2_1 = torch.log((m2_top + 1e-4) / (m1_top + 1e-4))

        # 2. Patch-Level Multi-Horizon Temporal Curvature (125ms vs 250ms vs 500ms cosine turn angle!)
        v1 = zv[:, 1:] - zv[:, :-1]
        v2 = zv[:, 2:] - zv[:, :-2]
        v4 = zv[:, 4:] - zv[:, :-4]
        ang_h1 = torch.acos(F.cosine_similarity(v1[:, :-1], v1[:, 1:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=(1, 2))
        ang_h2 = torch.acos(F.cosine_similarity(v2[:, :-2], v2[:, 2:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=(1, 2))
        ang_h4 = torch.acos(F.cosine_similarity(v4[:, :-4], v4[:, 4:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=(1, 2))
        ang_diff_4_1 = ang_h4 - ang_h1
        ang_diff_2_1 = ang_h2 - ang_h1

        # Top-8 Moving Patch Multi-Horizon Feature Summary [B, 3072] (preserves local motion, unlike global vg!)
        p_mot = v1.norm(dim=-1).mean(dim=1)  # [B, 64]
        top8_idx = torch.topk(p_mot, k=8, dim=-1).indices  # [B, 8]
        idx_exp = top8_idx.view(B, 1, 8, 1).expand(B, 32, 8, 1024)
        zv_focal = torch.gather(zv, dim=2, index=idx_exp).mean(dim=2)  # [B, 32, 1024]
        mh_focal_vec = torch.cat([
            (zv_focal[:, 1:] - zv_focal[:, :-1]).std(dim=1),
            (zv_focal[:, 2:] - zv_focal[:, :-2]).std(dim=1),
            (zv_focal[:, 4:] - zv_focal[:, :-4]).std(dim=1),
        ], dim=-1)  # [B, 3072]

        # 3. True Background-Conditioned & Active-Patch 3D Parallax Quantities
        patch_v = v1.norm(dim=-1)                            # [B, 31, 64]
        patch_d = (dg[:, 1:] - dg[:, :-1]).abs()             # [B, 31, 64]
        bg_v = patch_v[:, :, periph_idx].mean(dim=(1, 2))
        fg_v = patch_v[:, :, face_idx].mean(dim=(1, 2))
        bg_d = patch_d[:, :, periph_idx].mean(dim=(1, 2))
        fg_d = patch_d[:, :, face_idx].mean(dim=(1, 2))

        # Active top-8 patches 3D-to-2D motion coupling!
        top8_v = torch.gather(patch_v, dim=2, index=top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        top8_d = torch.gather(patch_d, dim=2, index=top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        active_d_over_v = torch.log((top8_d + 1e-4) / (top8_v + 1e-3))
        fg_d_over_v = torch.log((fg_d + 1e-4) / (fg_v + 1e-3))

        d_flicker = dp[:, :, 10].mean(dim=1)
        d_warp = dp[:, :, 11].mean(dim=1)
        d_span = (dp[:, :, 4] - dp[:, :, 0]).mean(dim=1)
        d_pop = dp[:, :, 9].mean(dim=1)

        f_vec = torch.stack([
            m1_mean, m2_mean, m4_mean,
            m1_top, m2_top, m4_top,
            morph_ratio_2_1, morph_ratio_4_1,
            fl_incons_2, fl_incons_4,
            ang_h1, ang_h2, ang_h4, ang_diff_2_1, ang_diff_4_1,
            torch.log(bg_v + 1e-3), torch.log(fg_v + 1e-3), torch.log(top8_v + 1e-3),
            torch.log(d_flicker + 1e-4), torch.log(d_warp + 1e-4),
            active_d_over_v, fg_d_over_v, d_span, d_pop,
        ], dim=-1)  # [B, 24]

        feats_l.append(f_vec.cpu().numpy())
        mh_patch_vec_l.append(mh_focal_vec.cpu())

    return np.concatenate(feats_l, axis=0), torch.cat(mh_patch_vec_l, dim=0)


def main():
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        hm_m = (src_p2 == "HarmonySet")
        zv_hm, ast_hm, pa_hm = f["z_v"][hm_m], f["ast32"][hm_m], f["phys_aud"][hm_m]
    b_hm = dict(np.load(os.path.join(feat_dir, "harmony_real_surgical_dirB.npz")))

    rng = np.random.default_rng(3072)
    perm = rng.permutation(len(zv_hm))
    hm_val, hm_fit = np.sort(perm[:300]), np.sort(perm[300:])

    f_hm, v_hm = compute_patch_multihorizon_and_mc3d(zv_hm, ast_hm, pa_hm, b_hm)
    p_mhp = fit_single_pca_model(v_hm[hm_fit], k=128)
    rv_mhp, mv_mhp = eval_single_pca_raw(p_mhp, v_hm[hm_val])

    with h5py.File(os.path.join(feat_dir, "test_mvad.h5"), "r") as f:
        zv_te, pa_te, y_te = f["z_v"][:], f["phys_aud"][:], f["label"][:].astype(np.int64)
        srcs_te = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        mods_te = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
    ast_te = np.load(os.path.join(feat_dir, "test_mvad_ast32.npy"))
    b_te = dict(np.load(os.path.join(feat_dir, "test_mvad_surgical_dirB.npz")))
    f_te, v_te = compute_patch_multihorizon_and_mc3d(zv_te, ast_te, pa_te, b_te)
    rt_mhp, mt_mhp = eval_single_pca_raw(p_mhp, v_te)

    names = [
        "0:morph_125", "1:morph_250", "2:morph_500",
        "3:mtop_125", "4:mtop_250", "5:mtop_500",
        "6:morph_r21", "7:morph_r41",
        "8:flow_inc250", "9:flow_inc500",
        "10:ang_125", "11:ang_250", "12:ang_500", "13:ang_d21", "14:ang_d41",
        "15:log_bg_v", "16:log_fg_v", "17:log_top8_v",
        "18:log_dflick", "19:log_dwarp",
        "20:act_d_over_v", "21:fg_d_over_v", "22:d_span", "23:d_pop",
    ]
    rm = (y_te == 0)
    sora_m = rm | (srcs_te == "Sora2")
    kling_m = rm | (srcs_te == "Kling3.0")
    ff_m = rm | (mods_te == "fake_fake")
    fr_m = rm | (mods_te == "fake_real")

    print("=== Zero-Fake Single-Feature AUROCs on Sora2, Kling3.0, F-F, F-R, Overall ===")
    for idx, nm in enumerate(names):
        z1 = robust_z1(f_hm[hm_val, idx], f_te[:, idx])
        zn = robust_z1(-f_hm[hm_val, idx], -f_te[:, idx])
        z2 = robust_z2(f_hm[hm_val, idx], f_te[:, idx])
        for s_lbl, z in [("+z1", z1), ("-z1", zn), ("typ", z2)]:
            a_sora = compute_binary_metrics(y_te[sora_m], z[sora_m])["auroc"]
            a_kl = compute_binary_metrics(y_te[kling_m], z[kling_m])["auroc"]
            a_ff = compute_binary_metrics(y_te[ff_m], z[ff_m])["auroc"]
            a_fr = compute_binary_metrics(y_te[fr_m], z[fr_m])["auroc"]
            a_all = compute_binary_metrics(y_te, z)["auroc"]
            if max(a_sora, a_kl, a_ff) >= 62.0 or a_all >= 62.0:
                print(f"  {nm:16s} ({s_lbl}): All={a_all:5.2f}% | Sora2={a_sora:5.2f}% | Kling3={a_kl:5.2f}% | FF={a_ff:5.2f}% | FR={a_fr:5.2f}%")

    for lbl, r_ref, r_t in [("focal_mh_pca_res", rv_mhp, rt_mhp), ("focal_mh_pca_typ", mv_mhp, mt_mhp)]:
        z = robust_z1(r_ref, r_t) if "res" in lbl else robust_z2(r_ref, r_t)
        print(f"  {lbl:22s}: All={compute_binary_metrics(y_te, z)['auroc']:5.2f}% | Sora2={compute_binary_metrics(y_te[sora_m], z[sora_m])['auroc']:5.2f}% | Kling3={compute_binary_metrics(y_te[kling_m], z[kling_m])['auroc']:5.2f}% | FF={compute_binary_metrics(y_te[ff_m], z[ff_m])['auroc']:5.2f}% | FR={compute_binary_metrics(y_te[fr_m], z[fr_m])['auroc']:5.2f}%")

    # Also test Background-Conditioned 3D Parallax on HumoSet_Real vs HunyuanAvatar!
    u_h5 = os.path.join(feat_dir, "cross_unseen2026_base.h5")
    u_npz = os.path.join(feat_dir, "cross_unseen2026_dirB.npz")
    from scripts.phase4_baselines_and_cross_bench import fetch_remote_zip_subset, safe_video_duration
    unseen_specs = [
        ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
        ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
        ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 110),
        ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
        ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
        ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 80),
    ]
    u_items = []
    for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs):
        for p in fetch_remote_zip_subset(zp, os.path.join(root, "data", "cross_unseen2026", sn), max_files=cnt, seed=8100 + idx_u):
            if safe_video_duration(p) >= 1.5:
                u_items.append({"label": lb, "source": sn})
    with h5py.File(u_h5, "r") as f:
        f_u, _ = compute_patch_multihorizon_and_mc3d(f["z_v"][:], f["ast32"][:], f["phys_aud"][:], dict(np.load(u_npz)))
    y_u = np.array([x["label"] for x in u_items])
    s_u = np.array([x["source"] for x in u_items])
    print("\n=== Mean Feature Values on MVAD_Real_UGC vs HumoSet_Real vs HunyuanAvatar vs KlingAvatar vs Sora2 ===")
    for k_i in [15, 16, 18, 20, 21]:
        print(
            f"  {names[k_i]:16s} | UGC_Real={f_te[rm, k_i].mean():+.3f} | Humo_Real={f_u[s_u=='HumoSet_Real', k_i].mean():+.3f} | "
            f"HunyuanAv={f_u[s_u=='HunyuanAvatar', k_i].mean():+.3f} | KlingAv={f_te[srcs_te=='KlingAvatar', k_i].mean():+.3f} | Sora2={f_te[srcs_te=='Sora2', k_i].mean():+.3f}"
        )


if __name__ == "__main__":
    main()
