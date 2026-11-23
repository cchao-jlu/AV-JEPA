# -*- coding: utf-8 -*-
"""Diagnostic Analysis of Component Signals & Frozen World-Model Invariants."""

import json
from pathlib import Path
import sys
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.models import CausalAVJEPA
from scripts.eval_zero_shot import compute_binary_metrics, run_inference


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    rep = json.load(open(f"{root}/checkpoints/mvp_oneclass_seed3072/mvad_eval_report.json"))
    print("=== FULL MVAD REPORT SUMMARY ===", rep["n_real"], "real,", rep["n_fake"], "fake")
    for g, d in rep["per_generator"].items():
        mt = d["modality_type"]
        nf = d["n_fake"]
        r_auc = d["raw_l2_auroc"]
        c_auc = d["causal_av_jepa_auroc"]
        print(f"  {g:14s} ({mt:9s}, n={nf:3d}): RawL2={r_auc:5.2f}% -> v1={c_auc:5.2f}%")

    device = torch.device("cuda:0")
    ckpt = torch.load(f"{root}/checkpoints/mvp_oneclass_seed3072/best_oneclass.pt", map_location=device, weights_only=False)
    m = CausalAVJEPA(latent_dim=256, num_layers=4).to(device)
    m.load_state_dict(ckpt["model_state"])
    raw = run_inference(m, [f"{root}/features/test_mvad.h5"], 64, device)
    y = raw["label"]
    mods = raw["modality_type"]
    ff_m = (y == 0) | (mods == "fake_fake")
    rf_m = (y == 0) | (mods == "real_fake")
    fr_m = (y == 0) | (mods == "fake_real")

    print("\n=== v1 INDIVIDUAL COMPONENT AUROC BY QUADRANT ===")
    for k in ["s_raw_l2", "s_v2a", "s_a2v", "s_v2v", "s_curv", "s_imp", "s_drr", "s_acausal", "s_desync"]:
        all_auc = compute_binary_metrics(y, raw[k])["auroc"]
        ff_a = compute_binary_metrics(y[ff_m], raw[k][ff_m])["auroc"]
        rf_a = compute_binary_metrics(y[rf_m], raw[k][rf_m])["auroc"]
        fr_a = compute_binary_metrics(y[fr_m], raw[k][fr_m])["auroc"]
        print(f"  {k:12s} | All={all_auc:5.2f}% | F-F={ff_a:5.2f}% | R-F={rf_a:5.2f}% | F-R={fr_a:5.2f}%")

    # Inspect frozen V-JEPA 2 & Wav2Vec2 & PhysAud distribution differences (Train Real vs Test Real vs Test Fake!)
    with h5py.File(f"{root}/features/train_real.h5", "r") as f_tr:
        zv_tr = torch.from_numpy(f_tr["z_v"][:].astype(np.float32))
        za_tr = torch.from_numpy(f_tr["z_a"][:].astype(np.float32))
        pa_tr = torch.from_numpy(f_tr["phys_aud"][:].astype(np.float32))

    with h5py.File(f"{root}/features/test_mvad.h5", "r") as f_te:
        zv_te = torch.from_numpy(f_te["z_v"][:].astype(np.float32))
        za_te = torch.from_numpy(f_te["z_a"][:].astype(np.float32))
        pa_te = torch.from_numpy(f_te["phys_aud"][:].astype(np.float32))

    with torch.no_grad():
        # Fit Gaussian / PCA Mahalanobis density on FROZEN Real Training Latents (One-Class World Prior!)
        # 1. Global V-JEPA 2 + Temporal Delta V-JEPA 2 + Global Audio + Delta Audio + PhysAud stats
        def extract_frozen_world_vec(zv: torch.Tensor, za: torch.Tensor, pa: torch.Tensor) -> torch.Tensor:
            # zv: [N, 32, 64, 1024], za: [N, 200, 768], pa: [N, 200, 8]
            zv_g = zv.mean(dim=(1, 2))                       # [N, 1024]
            dzv = zv[:, 1:] - zv[:, :-1]                     # [N, 31, 64, 1024]
            d2zv = dzv[:, 1:] - dzv[:, :-1]                  # [N, 30, 64, 1024]
            dzv_std = dzv.std(dim=(1, 2))                    # [N, 1024] temporal motion spectrum!
            d2zv_std = d2zv.std(dim=(1, 2))                  # [N, 1024] acceleration spectrum!
            za_g = za.mean(dim=1)                            # [N, 768]
            dza_std = (za[:, 1:] - za[:, :-1]).std(dim=1)    # [N, 768] audio 50Hz dynamics spectrum!
            pa_mean = pa.mean(dim=1)                         # [N, 8]
            pa_std = pa.std(dim=1)                           # [N, 8]
            return torch.cat([zv_g, dzv_std, d2zv_std, za_g, dza_std, pa_mean, pa_std], dim=-1)

        feat_tr = extract_frozen_world_vec(zv_tr, za_tr, pa_tr).cuda()
        feat_te = extract_frozen_world_vec(zv_te, za_te, pa_te).cuda()

        # Test individual block Mahalanobis distances fitted ONLY on Train Real (VGGSound + GreatestHits)!
        blocks = [
            ("Frozen V-JEPA2 Static (1024d)", slice(0, 1024)),
            ("Frozen V-JEPA2 Velocity Std (1024d)", slice(1024, 2048)),
            ("Frozen V-JEPA2 Accel/Jerk Std (1024d)", slice(2048, 3072)),
            ("Frozen Audio Static (768d)", slice(3072, 3840)),
            ("Frozen Audio 50Hz Delta Std (768d)", slice(3840, 4608)),
            ("Physical Acoustics Stats (16d)", slice(4608, 4624)),
            ("ALL Frozen World+Kinematics+Audio (4624d)", slice(0, 4624)),
        ]
        print("\n=== ZERO-FAKE MAHALANOBIS / RIDGE-PCA OUT-OF-DISTRIBUTION ON FROZEN FEATURES ===")
        # Note: use VGGSound-only real subset too vs all real!
        with h5py.File(f"{root}/features/train_real.h5", "r") as f_tr:
            tr_srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f_tr["source"][:]])
        vgg_mask = torch.from_numpy(tr_srcs == "VGGSound").cuda()

        for tag_set, tr_sub in [("GreatestHits+VGGSound", feat_tr), ("VGGSound-Only", feat_tr[vgg_mask])]:
            print(f"\n--- Fitted strictly on Real [{tag_set}] (n={tr_sub.shape[0]}) ---")
            for bname, sl in blocks:
                X_tr = tr_sub[:, sl]
                mu = X_tr.mean(dim=0, keepdim=True)
                sd = X_tr.std(dim=0, keepdim=True) + 1e-4
                X_tr_n = (X_tr - mu) / sd
                X_te_n = (feat_te[:, sl] - mu) / sd
                # Regularized covariance inverse (Shrinkage Mahalanobis / PCA residual):
                D = X_tr_n.shape[1]
                cov = (X_tr_n.T @ X_tr_n) / float(X_tr_n.shape[0] - 1) + 0.05 * torch.eye(D, device="cuda:0")
                prec = torch.linalg.inv(cov)
                maha = ((X_te_n @ prec) * X_te_n).sum(dim=-1).cpu().numpy()
                all_a = compute_binary_metrics(y, maha)["auroc"]
                ff_a = compute_binary_metrics(y[ff_m], maha[ff_m])["auroc"]
                rf_a = compute_binary_metrics(y[rf_m], maha[rf_m])["auroc"]
                fr_a = compute_binary_metrics(y[fr_m], maha[fr_m])["auroc"]
                print(f"  {bname:42s} | All={all_a:5.2f}% | F-F={ff_a:5.2f}% | R-F={rf_a:5.2f}% | F-R={fr_a:5.2f}%")


if __name__ == "__main__":
    main()
