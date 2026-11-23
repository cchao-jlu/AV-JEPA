# -*- coding: utf-8 -*-
"""10-second cached diagnostic on wm: common-mode-removed 2D/3D MC-parallax & Multi-Horizon components."""
from __future__ import annotations
import glob
import os
from pathlib import Path
import sys
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, extract_rich_world_features, fit_single_pca_model, robust_z1, robust_z2
from scripts.run_priority2_mc3d_multihorizon_v5 import HORIZONS, MultiHorizonCausalAVJEPA, fit_ridge_np, predict_ridge_np
from scripts.run_surgical_dirB_v4 import FACE_PATCH_IDX, PERIPH_PATCH_IDX, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


@torch.no_grad()
def extract_cm_free_mc3d_and_mh(zv_np: np.ndarray, ast_np: np.ndarray, pa_np: np.ndarray, b_pack: dict, bs: int = 256):
    face_idx = torch.tensor(FACE_PATCH_IDX, device="cuda", dtype=torch.long)
    periph_idx = torch.tensor(PERIPH_PATCH_IDX, device="cuda", dtype=torch.long)
    N = zv_np.shape[0]
    mc_l, mhv_l, mhj_l, mhscal_l = [], [], [], []
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()             # [B, 32, 64, 1024]
        ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()           # [B, 32, 768]
        pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()             # [B, 200, 8]
        dg = torch.from_numpy(b_pack["d_grid"][i : i + bs].astype(np.float32)).cuda()  # [B, 32, 64]
        dp = torch.from_numpy(b_pack["d_phys"][i : i + bs].astype(np.float32)).cuda()  # [B, 32, 12]
        v50 = torch.from_numpy(b_pack["v50_kin"][i : i + bs].astype(np.float32)).cuda() if "v50_kin" in b_pack else None
        B = zv.shape[0]
        pa32 = F.adaptive_avg_pool1d(pa.transpose(1, 2), 32).transpose(1, 2)

        # Common-mode-subtracted spatiotemporal velocity (removes ViT global temporal positional drift!)
        dv1_raw = zv[:, 1:] - zv[:, :-1]                                      # [B, 31, 64, 1024]
        dv1_cm = dv1_raw - dv1_raw.mean(dim=2, keepdim=True)                  # [B, 31, 64, 1024]
        dv2_raw = zv[:, 2:] - zv[:, :-2]
        dv2_cm = dv2_raw - dv2_raw.mean(dim=2, keepdim=True)
        dv4_raw = zv[:, 4:] - zv[:, :-4]
        dv4_cm = dv4_raw - dv4_raw.mean(dim=2, keepdim=True)

        pv1 = dv1_cm.norm(dim=-1)                                             # [B, 31, 64] true differential patch motion!
        pv4 = dv4_cm.norm(dim=-1)                                             # [B, 28, 64]
        pd1 = (dg[:, 1:] - dg[:, :-1]).abs()                                  # [B, 31, 64]
        pd4 = (dg[:, 4:] - dg[:, :-4]).abs()                                  # [B, 28, 64]

        bg_v = pv1[:, :, periph_idx].mean(dim=(1, 2))
        fg_v = pv1[:, :, face_idx].mean(dim=(1, 2))
        top8_idx = torch.topk(pv1.mean(dim=1), k=8, dim=-1).indices           # [B, 8]
        top8_v = torch.gather(pv1, 2, top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        top8_d1 = torch.gather(pd1, 2, top8_idx.view(B, 1, 8).expand(B, 31, 8)).mean(dim=(1, 2))
        top8_d4 = torch.gather(pd4, 2, top8_idx.view(B, 1, 8).expand(B, 28, 8)).mean(dim=(1, 2))
        bg_d1 = pd1[:, :, periph_idx].mean(dim=(1, 2))
        fg_d1 = pd1[:, :, face_idx].mean(dim=(1, 2))

        d_span = (dp[:, :, 4] - dp[:, :, 0]).mean(dim=1)
        d_grad = dp[:, :, 6].mean(dim=1)
        d_pop = dp[:, :, 9].mean(dim=1)
        d_flicker = dp[:, :, 10].mean(dim=1)
        d_warp = dp[:, :, 11].mean(dim=1)

        # Focal + Global Multi-Horizon Vector [B, 3072] across {125, 250, 500} ms!
        zv_foc = torch.gather(zv, 2, top8_idx.view(B, 1, 8, 1).expand(B, 32, 8, 1024)).mean(dim=2)
        vg = zv.mean(dim=2)
        v_mix = 0.55 * vg + 0.45 * zv_foc
        mh_v = torch.cat([
            (v_mix[:, 1:] - v_mix[:, :-1]).std(dim=1),
            (v_mix[:, 2:] - v_mix[:, :-2]).std(dim=1),
            (v_mix[:, 4:] - v_mix[:, :-4]).std(dim=1),
        ], dim=-1)  # [B, 3072]

        # Multi-Horizon Scaling & 500ms-vs-125ms Ballistic Ratios
        r41_cm = torch.log((pv4.mean(dim=(1, 2)) + 1e-4) / (pv1.mean(dim=(1, 2)) + 1e-4))
        r21_cm = torch.log((dv2_cm.norm(dim=-1).mean(dim=(1, 2)) + 1e-4) / (pv1.mean(dim=(1, 2)) + 1e-4))
        r41_g = torch.log((dv4_raw.norm(dim=-1).mean(dim=(1, 2)) + 1e-4) / (dv1_raw.norm(dim=-1).mean(dim=(1, 2)) + 1e-4))
        r41_d = torch.log((pd4.mean(dim=(1, 2)) + 1e-4) / (pd1.mean(dim=(1, 2)) + 1e-4))
        r41_a = torch.log(((ast[:, 4:] - ast[:, :-4]).norm(dim=-1).mean(dim=1) + 1e-4) / ((ast[:, 1:] - ast[:, :-1]).norm(dim=-1).mean(dim=1) + 1e-4))

        mc_vec = torch.stack([
            torch.log(bg_v + 1e-3),       # 0: true differential background 2D motion
            torch.log(fg_v + 1e-3),       # 1: true differential foreground 2D motion
            torch.log(top8_v + 1e-3),     # 2: true differential focal top8 2D motion
            torch.log(fg_v / (bg_v + 1e-3) + 1e-3),  # 3: fg/bg 2D motion contrast!
            d_span, d_grad, d_pop,        # 4, 5, 6: static 3D scene geometry
            torch.log(d_flicker + 1e-4),  # 7: log_d_flicker
            torch.log(d_warp + 1e-4),     # 8: log_d_warp
            torch.log(top8_d1 + 1e-4),    # 9: focal 3D velocity (125ms)
            torch.log(top8_d4 + 1e-4),    # 10: focal 3D velocity (500ms)
            torch.log(fg_d1 / (bg_d1 + 1e-4) + 1e-3), # 11: fg/bg 3D velocity ratio!
        ], dim=-1)

        mh_s = torch.stack([r21_cm, r41_cm, r41_g, r41_d, r41_a], dim=-1)
        mc_l.append(mc_vec.cpu().numpy())
        mhv_l.append(mh_v.cpu())
        mhscal_l.append(mh_s.cpu().numpy())
        mhj_l.append(torch.cat([
            (ast[:, 1:] - ast[:, :-1]).std(dim=1),
            (ast[:, 2:] - ast[:, :-2]).std(dim=1),
            (ast[:, 4:] - ast[:, :-4]).std(dim=1),
            (pa32[:, 2:] - pa32[:, :-2]).std(dim=1),
            (pa32[:, 4:] - pa32[:, :-4]).std(dim=1),
        ], dim=-1).cpu())

    return {
        "mc": np.concatenate(mc_l, axis=0),
        "mhv": torch.cat(mhv_l, dim=0),
        "mha": torch.cat(mhj_l, dim=0),
        "mhs": np.concatenate(mhscal_l, axis=0),
    }


def main():
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    device = torch.device("cuda:0")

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

    rng = np.random.default_rng(3072)
    vg_perm = rng.permutation(np.where(srcs_tr == "VGGSound")[0])
    hm_perm = rng.permutation(np.where(srcs_tr == "HarmonySet")[0])
    hm_val, hm_fit = np.sort(hm_perm[:300]), np.sort(hm_perm[300:])
    vg_val, vg_fit = np.sort(vg_perm[:300]), np.sort(vg_perm[300:])
    open_fit = np.sort(np.concatenate([hm_fit, vg_fit]))
    open_val = np.sort(np.concatenate([hm_val, vg_val]))

    d_tr = extract_cm_free_mc3d_and_mh(zv_tr, ast_tr, pa_tr, b_tr)
    # Check Ridge R^2 on REAL `hm_val`!
    rid = fit_ridge_np(d_tr["mc"][open_fit, :7], d_tr["mc"][open_fit, 7:11], alpha=15.0)
    yhat_val = predict_ridge_np(d_tr["mc"][hm_val, :7], rid)
    ytrue_val = d_tr["mc"][hm_val, 7:11]
    r2 = 1.0 - ((ytrue_val - yhat_val) ** 2).sum(axis=0) / (((ytrue_val - ytrue_val.mean(axis=0)) ** 2).sum(axis=0) + 1e-6)
    print(f"[Zero-Fake Real Physics Law R^2 on hm_val] flicker={r2[0]:.3f}, warp={r2[1]:.3f}, top8_d1={r2[2]:.3f}, top8_d4={r2[3]:.3f}")

    # Load MVAD official + CRF23 + Unseen2026 (using exact counts so 0 zip network!)
    with h5py.File(os.path.join(feat_dir, "test_mvad.h5"), "r") as f:
        zv_te, pa_te, y_te = f["z_v"][:], f["phys_aud"][:], f["label"][:].astype(np.int64)
        srcs_te = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        mods_te = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
    ast_te = np.load(os.path.join(feat_dir, "test_mvad_ast32.npy"))
    b_te = dict(np.load(os.path.join(feat_dir, "test_mvad_surgical_dirB.npz")) )
    d_te = extract_cm_free_mc3d_and_mh(zv_te, ast_te, pa_te, b_te)

    # Check individual MH neural model outputs on MVAD & CRF=23!
    tr_sum = extract_rich_world_features(zv_tr, ast_tr, pa_tr)
    tr_b = build_surgical_dirB_tensors(zv_tr, ast_tr, pa_tr, b_tr)
    mu_vt, sd_vt, P_vt = fit_whitener((0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"])[open_fit].cuda().reshape(-1, 1024), k=128)
    mu_at, sd_at, P_at = fit_whitener(tr_sum["za32"][open_fit].cuda().reshape(-1, 776), k=128)
    mu_d3t, sd_d3t, P_d3t = fit_whitener(tr_b["d3d_raw"][open_fit].cuda().reshape(-1, 140), k=64)

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v5_priority2_mc3d_mh", "multihorizon_av_jepa_v5.pt"), map_location=device))
    mh_model.eval()

    @torch.no_grad()
    def eval_mh_net(zv_a, sd_d, sb_d):
        outs = {}
        for i in range(0, zv_a.shape[0], 128):
            zv_b = torch.from_numpy(zv_a[i:i+128].astype(np.float32)).to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b); dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(sd_d["za32"][i:i+128].to(device), mu_at, sd_at, P_at)
            yd_b = apply_whitener(sb_d["d3d_raw"][i:i+128].to(device), mu_d3t, sd_d3t, P_d3t)
            om = mh_model(yv_b, ya_b, yd_b)
            for k, v in om.items():
                if k not in ("loss", "step_mh"):
                    outs.setdefault(k, []).append(v.cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in outs.items()}

    te_sum = extract_rich_world_features(zv_te, ast_te, pa_te)
    te_b = build_surgical_dirB_tensors(zv_te, ast_te, pa_te, b_te)
    om_val = eval_mh_net(zv_tr[hm_val], {k: (v[hm_val] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in tr_sum.items()}, {k: v[hm_val] for k, v in tr_b.items()})
    om_te = eval_mh_net(zv_te, te_sum, te_b)

    rm = (y_te == 0)
    sora_m = rm | (srcs_te == "Sora2")
    kling_m = rm | (srcs_te == "Kling3.0")
    ff_m = rm | (mods_te == "fake_fake")
    rf_m = rm | (mods_te == "real_fake")
    fr_m = rm | (mods_te == "fake_real")

    print("\n=== Trained MultiHorizonCausalAVJEPA Individual Signals (Zero-Fake Calibrated on hm_val) ===")
    for k in sorted(om_val.keys()):
        for tag, z in [("+z1", robust_z1(om_val[k], om_te[k])), ("-z1", robust_z1(-om_val[k], -om_te[k])), ("typ", robust_z2(om_val[k], om_te[k]))]:
            a_all = compute_binary_metrics(y_te, z)["auroc"]
            a_s = compute_binary_metrics(y_te[sora_m], z[sora_m])["auroc"]
            a_k = compute_binary_metrics(y_te[kling_m], z[kling_m])["auroc"]
            a_ff = compute_binary_metrics(y_te[ff_m], z[ff_m])["auroc"]
            a_rf = compute_binary_metrics(y_te[rf_m], z[rf_m])["auroc"]
            a_fr = compute_binary_metrics(y_te[fr_m], z[fr_m])["auroc"]
            if max(a_all, a_s, a_k, a_ff, a_fr) >= 62.0:
                print(f"  {k:15s} ({tag}): All={a_all:5.2f}% | Sora2={a_s:5.2f}% | Kling3={a_k:5.2f}% | FF={a_ff:5.2f}% | RF={a_rf:5.2f}% | FR={a_fr:5.2f}%")

    # Also check focal+global MH PCA and MC-3D Ridge residuals!
    pmhv_hm = fit_single_pca_model(d_tr["mhv"][hm_fit], k=128)
    pmhv_op = fit_single_pca_model(d_tr["mhv"][open_fit], k=128)
    pmha_hm = fit_single_pca_model(d_tr["mha"][hm_fit], k=128)
    rv_v, mv_v = eval_single_pca_raw(pmhv_hm, d_tr["mhv"][hm_val])
    rv_vop, _ = eval_single_pca_raw(pmhv_op, d_tr["mhv"][open_val])
    rv_a, mv_a = eval_single_pca_raw(pmha_hm, d_tr["mha"][hm_val])

    rt_v, mt_v = eval_single_pca_raw(pmhv_hm, d_te["mhv"])
    rt_vop, _ = eval_single_pca_raw(pmhv_op, d_te["mhv"])
    rt_a, mt_a = eval_single_pca_raw(pmha_hm, d_te["mha"])

    for nm, z in [
        ("mhv_pca_hm_res", robust_z1(rv_v, rt_v)),
        ("mhv_pca_op_res", robust_z1(rv_vop, rt_vop)),
        ("mhv_pca_hm_typ", robust_z2(mv_v, mt_v)),
        ("mha_pca_hm_res", robust_z1(rv_a, rt_a)),
    ]:
        print(f"  {nm:20s}: All={compute_binary_metrics(y_te, z)['auroc']:5.2f}% | Sora2={compute_binary_metrics(y_te[sora_m], z[sora_m])['auroc']:5.2f}% | Kling3={compute_binary_metrics(y_te[kling_m], z[kling_m])['auroc']:5.2f}% | FF={compute_binary_metrics(y_te[ff_m], z[ff_m])['auroc']:5.2f}% | RF={compute_binary_metrics(y_te[rf_m], z[rf_m])['auroc']:5.2f}% | FR={compute_binary_metrics(y_te[fr_m], z[fr_m])['auroc']:5.2f}%")

    yhat_te = predict_ridge_np(d_te["mc"][:, :7], rid)
    res_val = yhat_val - ytrue_val
    res_te = yhat_te - d_te["mc"][:, 7:11]
    for j, tnm in enumerate(["mc_flick_def", "mc_warp_def", "mc_top8d1_def", "mc_top8d4_def"]):
        z = robust_z1(res_val[:, j], res_te[:, j])
        print(f"  {tnm:20s}: All={compute_binary_metrics(y_te, z)['auroc']:5.2f}% | Sora2={compute_binary_metrics(y_te[sora_m], z[sora_m])['auroc']:5.2f}% | Kling3={compute_binary_metrics(y_te[kling_m], z[kling_m])['auroc']:5.2f}% | FF={compute_binary_metrics(y_te[ff_m], z[ff_m])['auroc']:5.2f}% | FR={compute_binary_metrics(y_te[fr_m], z[fr_m])['auroc']:5.2f}%")


if __name__ == "__main__":
    main()
