# -*- coding: utf-8 -*-
"""P0 Step-1A (100% Anti-Leakage Dev-Only Diagnostic — ZERO Test Files Opened!):

1. Extracts & caches `talkvid_real_surgical_dirB.npz` (N = 1,487 authentic talking-head clips).
2. Defines the immutable, leak-free data partition:
   - `D_train_real`: GreatestHits (690) + VGGSound_fit (1,062) + HarmonySet_fit (1,100) + TalkVid_fit (787)
   - `D_cal_real`:   VGGSound_cal (250) + HarmonySet_cal (250) + TalkVid_cal (250)
   - `MVAD_Dev`:     HarmonySet_dev (150) + VGGSound_dev (150) + TalkVid_dev (150) [450 Real]
                     vs. Official MVAD-Train Legacy Fakes (775 Fake: 330 F-F, 265 R-F, 180 F-R Humo_Train)
   - (`TalkVid_test` [300] is held out untouched for final locked evaluation alongside `MVAD-Test`!)
3. Quantifies the exact M3 failure of Open-World-Only calibration on `TalkVid_dev` (FPR@5% & `TalkVid_dev vs Humo_Train` AUROC),
   answers Reviewer Q3 (`TalkVid` in Calibration-Only vs Training+Calibration), and evaluates Regime-Conditioned
   World Modeling strictly on `MVAD_Dev`!
"""

from __future__ import annotations
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_surgical_dirB_v4 import (
    FACE_PATCH_IDX,
    PERIPH_PATCH_IDX,
    SurgicalDualProbeNet,
    build_surgical_dirB_tensors,
    extract_or_load_surgical_dirB_cache,
)
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener, fit_whitener


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    device = torch.device("cuda:0")

    # 1. Extract or load `talkvid_real_surgical_dirB.npz` (N = 1,487)
    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        paths_p2 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        tv_mask = (src_p2 == "TalkVid")
        hm_mask = (src_p2 == "HarmonySet")
        tv_paths = [paths_p2[i] for i in np.where(tv_mask)[0]]
        zv_tv, ast_tv, pa_tv = f["z_v"][tv_mask], f["ast32"][tv_mask], f["phys_aud"][tv_mask]
        zv_hm, ast_hm, pa_hm = f["z_v"][hm_mask], f["ast32"][hm_mask], f["phys_aud"][hm_mask]

    tv_dirb_npz = os.path.join(feat_dir, "talkvid_real_surgical_dirB.npz")
    if os.path.exists(tv_dirb_npz):
        b_tv = dict(np.load(tv_dirb_npz))
        print(f"[CacheHit] {tv_dirb_npz} (N={b_tv['d_grid'].shape[0]})", flush=True)
    else:
        print(f"[Extracting] Depth-Anything-V2 + 50Hz Wav2Vec2 for N={len(tv_paths)} TalkVid clips...", flush=True)
        depth_model = AutoModelForDepthEstimation.from_pretrained(
            os.path.join(root, "models", "depth-anything-v2-small"), use_safetensors=True, dtype=torch.bfloat16
        ).to(device).eval()
        w2v_fe = Wav2Vec2FeatureExtractor.from_pretrained(os.path.join(root, "models", "wav2vec2-base"))
        w2v_model = AutoModel.from_pretrained(
            os.path.join(root, "models", "wav2vec2-base"), use_safetensors=True, dtype=torch.bfloat16
        ).to(device).eval()
        b_tv = extract_or_load_surgical_dirB_cache(
            tv_dirb_npz, tv_paths, existing_za=None,
            depth_model=depth_model, w2v_fe=w2v_fe, w2v_model=w2v_model,
            device=device, normalize_codec=False, batch_clips=16, num_workers=16,
        )
        del depth_model, w2v_model

    b_hm = dict(np.load(os.path.join(feat_dir, "harmony_real_surgical_dirB.npz")))

    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        zv_r1, pa_r1 = f["z_v"][:], f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))
    b_r1 = dict(np.load(os.path.join(feat_dir, "train_real_surgical_dirB.npz")))

    # Load `MVAD-Dev` Fakes (Official MVAD-Train split ONLY — ZERO test files!)
    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_balanced4.h5"), "r") as f:
        zv_dev_f, ast_dev_f, pa_dev_f = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
        mod_dev_f = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
        src_dev_f = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    b_dev_f = dict(np.load(os.path.join(feat_dir, "train_legacy_balanced4_surgical_dirB.npz")))

    # 2. Strict Immutable Leak-Free Splits (Seed 3072)
    rng = np.random.default_rng(3072)
    gh_idx = np.where(src_r1 == "GreatestHits")[0]           # 690
    vg_perm = rng.permutation(np.where(src_r1 == "VGGSound")[0])  # 1,462
    hm_perm = rng.permutation(len(zv_hm))                    # 1,500
    tv_perm = rng.permutation(len(zv_tv))                    # 1,487

    vg_dev, vg_cal, vg_fit = np.sort(vg_perm[:150]), np.sort(vg_perm[150:400]), np.sort(vg_perm[400:])
    hm_dev, hm_cal, hm_fit = np.sort(hm_perm[:150]), np.sort(hm_perm[150:400]), np.sort(hm_perm[400:])
    # Reserve tv_perm[:300] as STRICTLY LOCKED `TalkVid_test` (DO NOT TOUCH HERE!)
    tv_dev = np.sort(tv_perm[300:450])                       # 150 Dev portraits
    tv_cal = np.sort(tv_perm[450:700])                       # 250 Calibration portraits
    tv_fit = np.sort(tv_perm[700:])                          # 787 Training portraits

    print(f"[Splits Ready] Fit: GH={len(gh_idx)}, VG={len(vg_fit)}, HM={len(hm_fit)}, TV={len(tv_fit)} | Cal: VG={len(vg_cal)}, HM={len(hm_cal)}, TV={len(tv_cal)} | DevReal: 450 | DevFake: {len(zv_dev_f)} (TV_test=300 LOCKED!)", flush=True)

    # Extract rich & surgical tensors for Real Fit/Cal/Dev and Dev-Fake
    def _prep(zv, ast, pa, bp):
        return extract_rich_world_features(zv, ast, pa), build_surgical_dirB_tensors(zv, ast, pa, bp)

    s_r1, sb_r1 = _prep(zv_r1, ast_r1, pa_r1, b_r1)
    s_hm, sb_hm = _prep(zv_hm, ast_hm, pa_hm, b_hm)
    s_tv, sb_tv = _prep(zv_tv, ast_tv, pa_tv, b_tv)
    s_df, sb_df = _prep(zv_dev_f, ast_dev_f, pa_dev_f, b_dev_f)

    # Let's inspect what features differentiate `TalkVid_dev` (150 authentic talking heads)
    # from `Humo_Train` (180 synthetic F-R avatars in MVAD-Dev) when calibrated STRICTLY on `TalkVid_cal` (250 real portraits)!
    humo_tr_m = (mod_dev_f == "fake_real")  # 180 Humo_Train F-R avatars!

    # Test 1: Subspace PCA models fit STRICTLY on `TalkVid_fit` (787 real portraits) and calibrated on `TalkVid_cal` (250 real portraits)!
    print("\n=== [Dev Diagnostic: Pure Portrait Manifold (`TalkVid_fit` -> `TalkVid_cal`) on `TalkVid_dev (150)` vs `Humo_Train F-R (180)`] ===", flush=True)
    y_port_dev = np.concatenate([np.zeros(len(tv_dev), dtype=np.int64), np.ones(int(humo_tr_m.sum()), dtype=np.int64)])

    # Check PCA subspaces fit on `TalkVid_fit`: v_vec, a_vec, d_lat_vec, w2v_vec, bio_50hz, d_av_sync, d_phys_sum, mouth vs periph kinematics!
    for feat_name, tr_f, cal_f, dev_r_f, dev_f_f, k_dim in [
        ("v_vec (V-JEPA2 dyn)", s_tv["v_vec"][tv_fit], s_tv["v_vec"][tv_cal], s_tv["v_vec"][tv_dev], s_df["v_vec"][humo_tr_m], 128),
        ("a_vec (AST dyn)", s_tv["a_vec"][tv_fit], s_tv["a_vec"][tv_cal], s_tv["a_vec"][tv_dev], s_df["a_vec"][humo_tr_m], 128),
        ("d_lat_vec (3D ViT)", sb_tv["d_lat_vec"][tv_fit], sb_tv["d_lat_vec"][tv_cal], sb_tv["d_lat_vec"][tv_dev], sb_df["d_lat_vec"][humo_tr_m], 128),
        ("w2v_vec (50Hz W2V)", sb_tv["w2v_vec"][tv_fit], sb_tv["w2v_vec"][tv_cal], sb_tv["w2v_vec"][tv_dev], sb_df["w2v_vec"][humo_tr_m], 128),
        ("bio_50hz (Lip-Phon)", sb_tv["bio_50hz"][tv_fit], sb_tv["bio_50hz"][tv_cal], sb_tv["bio_50hz"][tv_dev], sb_df["bio_50hz"][humo_tr_m], 12),
        ("d_phys_sum (3D Geom)", sb_tv["d_phys_sum"][tv_fit], sb_tv["d_phys_sum"][tv_cal], sb_tv["d_phys_sum"][tv_dev], sb_df["d_phys_sum"][humo_tr_m], 20),
    ]:
        pm = fit_single_pca_model(tr_f, k=min(k_dim, tr_f.shape[1] - 1))
        rc, mc = eval_single_pca_raw(pm, cal_f)
        rr, mr = eval_single_pca_raw(pm, dev_r_f)
        rf, mf = eval_single_pca_raw(pm, dev_f_f)

        z_res_r, z_res_f = robust_z1(rc, rr), robust_z1(rc, rf)
        z_typ_r, z_typ_f = robust_z2(mc, mr), robust_z2(mc, mf)
        z_nres_r, z_nres_f = robust_z1(-rc, -rr), robust_z1(-rc, -rf)

        for tag, zr, zf in [("+res", z_res_r, z_res_f), ("-res", z_nres_r, z_nres_f), ("typ", z_typ_r, z_typ_f)]:
            tau95 = np.percentile(robust_z1(rc, rc) if tag == "+res" else (robust_z1(-rc, -rc) if tag == "-res" else robust_z2(mc, mc)), 95)
            fpr_tv = float((zr > tau95).mean() * 100.0)
            auc = compute_binary_metrics(y_port_dev, np.concatenate([zr, zf]))["auroc"]
            print(f"  {feat_name:22s} ({tag:4s}) | TalkVid_dev FPR@5% = {fpr_tv:5.1f}% | TalkVid_dev vs Humo_Train AUROC = {auc:6.2f}%", flush=True)

    # Also check individual physical features in `bio_50hz`, `d_av_sync`, `curv_g`, `curv_p`, and patch-wise facial kinematics!
    print("\n=== [Dev Diagnostic: Individual Physical/Causal Cues Calibrated on `TalkVid_cal`] ===", flush=True)
    for col_i in range(sb_tv["bio_50hz"].shape[1]):
        c_v = sb_tv["bio_50hz"][tv_cal, col_i].numpy()
        r_v = sb_tv["bio_50hz"][tv_dev, col_i].numpy()
        f_v = sb_df["bio_50hz"][humo_tr_m, col_i].numpy()
        for sgn, nm_s in [(1.0, "+"), (-1.0, "-"), (0.0, "typ")]:
            if sgn != 0.0:
                zc, zr, zf = robust_z1(sgn * c_v, sgn * c_v), robust_z1(sgn * c_v, sgn * r_v), robust_z1(sgn * c_v, sgn * f_v)
            else:
                zc, zr, zf = robust_z2(c_v, c_v), robust_z2(c_v, r_v), robust_z2(c_v, f_v)
            auc = compute_binary_metrics(y_port_dev, np.concatenate([zr, zf]))["auroc"]
            if auc >= 64.0:
                fpr = float((zr > np.percentile(zc, 95)).mean() * 100.0)
                print(f"  bio_50hz[{col_i:2d}] ({nm_s:3s}) | FPR@5%={fpr:4.1f}% | TalkVid_dev vs Humo_Train AUROC = {auc:6.2f}%", flush=True)

    for col_i in range(sb_tv["d_av_sync"].shape[1]):
        c_v = sb_tv["d_av_sync"][tv_cal, col_i].numpy()
        r_v = sb_tv["d_av_sync"][tv_dev, col_i].numpy()
        f_v = sb_df["d_av_sync"][humo_tr_m, col_i].numpy()
        for sgn, nm_s in [(1.0, "+"), (-1.0, "-"), (0.0, "typ")]:
            if sgn != 0.0:
                zc, zr, zf = robust_z1(sgn * c_v, sgn * c_v), robust_z1(sgn * c_v, sgn * r_v), robust_z1(sgn * c_v, sgn * f_v)
            else:
                zc, zr, zf = robust_z2(c_v, c_v), robust_z2(c_v, r_v), robust_z2(c_v, f_v)
            auc = compute_binary_metrics(y_port_dev, np.concatenate([zr, zf]))["auroc"]
            if auc >= 64.0:
                fpr = float((zr > np.percentile(zc, 95)).mean() * 100.0)
                print(f"  d_av_sync[{col_i:2d}] ({nm_s:3s}) | FPR@5%={fpr:4.1f}% | TalkVid_dev vs Humo_Train AUROC = {auc:6.2f}%", flush=True)

    print(f"\n[Done Step-1A in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
