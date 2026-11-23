# -*- coding: utf-8 -*-
"""Verify v2 Insights on Cached H5 (Batched on GPU):
1. Frozen-Target World Prediction (no target projector co-adaptation!)
2. Two-Sided Typicality Deviation |S - median_real| / IQR_real (catches CFG over-smoothing!)
3. Soft-OR (LogSumExp) Multimodal Disjunction across (Visual Physics, Audio Typicality, Cross-Modal Causality).
"""

from pathlib import Path
import sys
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import compute_binary_metrics, bootstrap_auroc_ci


def fit_typicality_z(tr_vals: np.ndarray, te_vals: np.ndarray, two_sided: bool = True) -> np.ndarray:
    med = np.median(tr_vals)
    q75, q25 = np.percentile(tr_vals, [75.0, 25.0])
    scale = max((q75 - q25) / 1.349, np.std(tr_vals), 1e-5)
    if two_sided:
        dev = np.abs(te_vals - med) / scale
        tr_dev = np.abs(tr_vals - med) / scale
        d_med = np.median(tr_dev)
        d_sc = max((np.percentile(tr_dev, 75) - np.percentile(tr_dev, 25)) / 1.349, 1e-5)
        return (dev - d_med) / d_sc
    else:
        return (te_vals - med) / scale


def fit_shrinkage_mahalanobis(X_tr: torch.Tensor, X_te: torch.Tensor, reg: float = 0.08):
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True) + 1e-4
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    D = Z_tr.shape[1]
    cov = (Z_tr.T @ Z_tr) / float(Z_tr.shape[0] - 1) + reg * torch.eye(D, device=X_tr.device)
    prec = torch.linalg.inv(cov)
    m_tr = ((Z_tr @ prec) * Z_tr).sum(dim=-1).cpu().numpy()
    m_te = ((Z_te @ prec) * Z_te).sum(dim=-1).cpu().numpy()
    return m_tr, m_te


@torch.no_grad()
def compute_raw_physics_batched(h5_path: str, idxs: np.ndarray = None, bs: int = 256):
    curv_g_l, curv_p_l = [], []
    zv_mean_l, dz_std_l, d2z_std_l = [], [], []
    za_mean_l, dza_std_l, d2za_std_l = [], [], []
    pa_feat_l = []
    zg_32_l, dzg_32_l, za_32_l, dza_32_l = [], [], [], []

    with h5py.File(h5_path, "r") as f:
        N = f["z_v"].shape[0]
        use_idxs = np.arange(N) if idxs is None else np.sort(idxs)
        for s in range(0, len(use_idxs), bs):
            b_idx = use_idxs[s : s + bs]
            zv = torch.from_numpy(f["z_v"][b_idx].astype(np.float32)).cuda()
            za = torch.from_numpy(f["z_a"][b_idx].astype(np.float32)).cuda()
            pa = torch.from_numpy(f["phys_aud"][b_idx].astype(np.float32)).cuda()

            zg = zv.mean(dim=2)  # [B, 32, 1024]
            v1 = zg[:, 1:-1] - zg[:, :-2]
            v2 = zg[:, 2:] - zg[:, 1:-1]
            curv_g = torch.acos(F.cosine_similarity(v1, v2, dim=-1).clamp(-0.9999, 0.9999)).mean(dim=-1)

            vp1 = zv[:, 1:-1] - zv[:, :-2]
            vp2 = zv[:, 2:] - zv[:, 1:-1]
            curv_p = torch.acos(F.cosine_similarity(vp1, vp2, dim=-1).clamp(-0.9999, 0.9999)).mean(dim=(1, 2))

            dz_std = (zv[:, 1:] - zv[:, :-1]).std(dim=(1, 2))
            d2z_std = (vp2 - vp1).std(dim=(1, 2))

            dza_std = (za[:, 1:] - za[:, :-1]).std(dim=1)
            d2za_std = (za[:, 2:] - 2 * za[:, 1:-1] + za[:, :-2]).std(dim=1)
            pa_feat = torch.cat([
                pa.mean(dim=1),
                pa.std(dim=1),
                (pa[:, 1:] - pa[:, :-1]).std(dim=1),
            ], dim=-1)

            za_32 = F.adaptive_avg_pool1d(za.transpose(1, 2), 32).transpose(1, 2)
            dzg = torch.zeros_like(zg); dzg[:, 1:] = zg[:, 1:] - zg[:, :-1]
            dza32 = torch.zeros_like(za_32); dza32[:, 1:] = za_32[:, 1:] - za_32[:, :-1]

            curv_g_l.append(curv_g.cpu().numpy())
            curv_p_l.append(curv_p.cpu().numpy())
            zv_mean_l.append(zg.mean(dim=1))
            dz_std_l.append(dz_std)
            d2z_std_l.append(d2z_std)
            za_mean_l.append(za.mean(dim=1))
            dza_std_l.append(dza_std)
            d2za_std_l.append(d2za_std)
            pa_feat_l.append(pa_feat)
            zg_32_l.append(zg)
            dzg_32_l.append(dzg)
            za_32_l.append(za_32)
            dza_32_l.append(dza32)

    return {
        "curv_g": np.concatenate(curv_g_l),
        "curv_p": np.concatenate(curv_p_l),
        "zv_mean": torch.cat(zv_mean_l),
        "dz_std": torch.cat(dz_std_l),
        "d2z_std": torch.cat(d2z_std_l),
        "za_mean": torch.cat(za_mean_l),
        "dza_std": torch.cat(dza_std_l),
        "d2za_std": torch.cat(d2za_std_l),
        "pa_feat": torch.cat(pa_feat_l),
        "zg_32": torch.cat(zg_32_l),
        "dzg_32": torch.cat(dzg_32_l),
        "za_32": torch.cat(za_32_l),
        "dza_32": torch.cat(dza_32_l),
    }


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    with h5py.File(f"{root}/features/train_real.h5", "r") as f:
        srcs_tr = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    vgg_idx = np.where(srcs_tr == "VGGSound")[0]

    with h5py.File(f"{root}/features/test_mvad.h5", "r") as f:
        y = f["label"][:]
        mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
        srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])

    tr_all = compute_raw_physics_batched(f"{root}/features/train_real.h5")
    tr_d = compute_raw_physics_batched(f"{root}/features/train_real.h5", idxs=vgg_idx)
    te_d = compute_raw_physics_batched(f"{root}/features/test_mvad.h5")

    with torch.no_grad():
        # 1. Closed-form Frozen-Target Cross-Modal World Operator W_{v->a} & Intra-Visual W_{v_t -> v_{t+1}}
        Xv_tr = torch.cat([tr_all["zg_32"], tr_all["dzg_32"]], dim=-1).reshape(-1, 2048)
        Ya_tr = torch.cat([tr_all["za_32"], tr_all["dza_32"]], dim=-1).reshape(-1, 1536)
        Xv_mu, Ya_mu = Xv_tr.mean(0, keepdim=True), Ya_tr.mean(0, keepdim=True)
        Xv_c, Ya_c = Xv_tr - Xv_mu, Ya_tr - Ya_mu
        W_v2a = torch.linalg.solve(Xv_c.T @ Xv_c + 500.0 * torch.eye(2048, device="cuda:0"), Xv_c.T @ Ya_c)

        def frozen_v2a_err(d):
            X = torch.cat([d["zg_32"], d["dzg_32"]], dim=-1) - Xv_mu
            Y = torch.cat([d["za_32"], d["dza_32"]], dim=-1) - Ya_mu
            return (X @ W_v2a - Y).pow(2).mean(dim=(1, 2)).cpu().numpy()

        v2a_tr = frozen_v2a_err(tr_d)
        v2a_te = frozen_v2a_err(te_d)

        # Intra-visual next-step world operator z_{t+1} = W_{vv} z_t in frozen 1024d space!
        Vt = tr_all["zg_32"][:, :-1].reshape(-1, 1024)
        Vnext = tr_all["zg_32"][:, 1:].reshape(-1, 1024)
        V_mu = Vt.mean(0, keepdim=True)
        Vt_c, Vn_c = Vt - V_mu, Vnext - V_mu
        W_vv = torch.linalg.solve(Vt_c.T @ Vt_c + 200.0 * torch.eye(1024, device="cuda:0"), Vt_c.T @ Vn_c)

        def frozen_vv_err(d):
            X = d["zg_32"][:, :-1] - V_mu
            Y = d["zg_32"][:, 1:] - V_mu
            # Normalized surprise: prediction error divided by step velocity norm!
            err = (X @ W_vv - Y).norm(dim=-1)
            vel = (d["zg_32"][:, 1:] - d["zg_32"][:, :-1]).norm(dim=-1) + 1e-4
            return (err / vel).mean(dim=-1).cpu().numpy()

        vv_tr = frozen_vv_err(tr_d)
        vv_te = frozen_vv_err(te_d)

        m_vstat_tr, m_vstat_te = fit_shrinkage_mahalanobis(tr_d["zv_mean"], te_d["zv_mean"], reg=0.1)
        m_vkin_tr, m_vkin_te = fit_shrinkage_mahalanobis(
            torch.cat([tr_d["dz_std"], tr_d["d2z_std"]], dim=-1),
            torch.cat([te_d["dz_std"], te_d["d2z_std"]], dim=-1),
            reg=0.1,
        )
        m_akin_tr, m_akin_te = fit_shrinkage_mahalanobis(
            torch.cat([tr_d["dza_std"], tr_d["d2za_std"]], dim=-1),
            torch.cat([te_d["dza_std"], te_d["d2za_std"]], dim=-1),
            reg=0.1,
        )
        m_pa_tr, m_pa_te = fit_shrinkage_mahalanobis(tr_d["pa_feat"], te_d["pa_feat"], reg=0.05)

    ff_m = (y == 0) | (mods == "fake_fake")
    rf_m = (y == 0) | (mods == "real_fake")
    fr_m = (y == 0) | (mods == "fake_real")

    print("=== ONE-SIDED vs TWO-SIDED TYPICALITY SURPRISE (ZERO-FAKE CALIBRATED!) ===")
    candidates = [
        ("Vis Curvature Global (1-sided)", fit_typicality_z(tr_d["curv_g"], te_d["curv_g"], False)),
        ("Vis Curvature Patch (1-sided)", fit_typicality_z(tr_d["curv_p"], te_d["curv_p"], False)),
        ("Frozen V->V Vel-Norm Err (1-sided)", fit_typicality_z(vv_tr, vv_te, False)),
        ("Vis Kinematics Maha (1-sided)", fit_typicality_z(m_vkin_tr, m_vkin_te, False)),
        ("Vis Static Maha (1-sided)", fit_typicality_z(m_vstat_tr, m_vstat_te, False)),
        ("Aud 50Hz Delta Maha (1-sided)", fit_typicality_z(m_akin_tr, m_akin_te, False)),
        ("Aud 50Hz Delta Maha (2-sided!)", fit_typicality_z(m_akin_tr, m_akin_te, True)),
        ("Phys Acoustics 24d Maha (1-sided)", fit_typicality_z(m_pa_tr, m_pa_te, False)),
        ("Phys Acoustics 24d Maha (2-sided)", fit_typicality_z(m_pa_tr, m_pa_te, True)),
        ("Frozen V->A Ridge Err (1-sided)", fit_typicality_z(v2a_tr, v2a_te, False)),
        ("Frozen V->A Ridge Err (2-sided!)", fit_typicality_z(v2a_tr, v2a_te, True)),
    ]
    for name, s in candidates:
        a_all = compute_binary_metrics(y, s)["auroc"]
        a_ff = compute_binary_metrics(y[ff_m], s[ff_m])["auroc"]
        a_rf = compute_binary_metrics(y[rf_m], s[rf_m])["auroc"]
        a_fr = compute_binary_metrics(y[fr_m], s[fr_m])["auroc"]
        print(f"  {name:36s} | All={a_all:5.2f}% | F-F={a_ff:5.2f}% | R-F={a_rf:5.2f}% | F-R={a_fr:5.2f}%")

    # Compose Visual World Score, Audio Typicality Score, Cross-Modal Score
    s_vis = (
        0.35 * fit_typicality_z(vv_tr, vv_te, False)
        + 0.35 * fit_typicality_z(tr_d["curv_p"], te_d["curv_p"], False)
        + 0.30 * fit_typicality_z(m_vkin_tr, m_vkin_te, False)
    )
    s_aud = (
        0.55 * fit_typicality_z(m_akin_tr, m_akin_te, True)
        + 0.45 * fit_typicality_z(m_pa_tr, m_pa_te, False)
    )
    s_cross = fit_typicality_z(v2a_tr, v2a_te, True)

    for tau in [0.5, 1.0, 2.0]:
        soft_or = tau * np.log(
            np.exp(np.clip(s_vis / tau, -10, 20))
            + np.exp(np.clip(s_aud / tau, -10, 20))
            + np.exp(np.clip(0.8 * s_cross / tau, -10, 20))
        )
        print(f"\n=== SOFT-OR FUSION (tau={tau}) ===")
        for qname, msk in [("Overall", np.ones_like(y, dtype=bool)), ("F-F", ff_m), ("R-F", rf_m), ("F-R", fr_m)]:
            auc, lo, hi = bootstrap_auroc_ci(y[msk], soft_or[msk], n_boot=400)
            print(f"  {qname:10s}: AUROC = {auc:.2f}% [{lo:.1f}, {hi:.1f}]")


if __name__ == "__main__":
    main()
