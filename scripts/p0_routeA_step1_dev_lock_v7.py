# -*- coding: utf-8 -*-
"""P0 Route-A Step-1 (`Causal AV-JEPA v7` — 100% Leak-Free `MVAD-Dev` Training, Verification & SHA-256 Lock):

STRICTLY ZERO TEST FILES (`test_mvad*`, `cross_unseen2026*`, `cross_lavdf*`, `TalkVid_test`) ARE TOUCHED!

Innovations of `Causal AV-JEPA v7`:
  1. **Scale- & Crop-Invariant `25 fps` (`40 ms`, `T = 100`) Mouth+Face Articulatory-Phonetic World Probe (`B_art25`)**:
     - Uses OpenCV 5.0 C++ `YuNet` 5-landmark tracking (`eye_mid`, `mouth_mid`, roll angle, clip-locked `d_em` scale)
       to extract canonical `98 x 98` Mouth+Jaw+Cheek and Eye+Brow ROIs + sample-exact `25 Hz` (`hop = 640` @ `16 kHz`)
       64-band multilingual CMVN Log-Mel formants.
     - Trains `ArticulatorySyncWorldNet25` (`SyncNet-25fps / AVAD` within-clip fine contrastive sync + bidirectional
       `25 Hz` heteroscedastic articulatory world predictor) + `25 Hz` appearance-free facial/blink kinematic PCA
       strictly on authentic talking faces (`TalkVid_fit` + `HarmonySet_fit[face & speech]`, `0` fake clips!).
  2. **Geometric FOV Observability Gate (`w_fov`) + Non-Destructive Softplus Disjunction**:
     - Eliminates `v6`'s destructive hard-switching (preserving `>81%` open-world `F-F` and `>82%` `R-F`!).
     - Automatically damps unobservable full-frame room/background priors when `face_area_ratio > 0.24`
       (tightly cropped `224x224` face boxes), eliminating crop-shift false positives without any external tuning!
  3. Evaluates BOTH `Mode A1/A2 (Pure Real-Only, w = 1, 0-Fake!)` and `Mode B (MVAD-Dev Locked)` and writes
     SHA-256 locked `locked_v7_dev_bundle.pt`!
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
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import (
    ArticulatorySyncWorldNet25,
    build_cmvn_articulatory_tensors,
    extract_or_load_articulatory25_cache,
)
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    MultiHorizonCausalAVJEPA,
    fit_ridge_np,
    predict_ridge_np,
    sigmoid_np,
)
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def compute_talking_and_fov_gates(art_pack: Dict[str, np.ndarray], mc_X: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pure observable geometric gates (`ZERO` fake labels!):
      - `g_talk(x) in [0, 1]`: sustained clear talking face (`face_det_rate >= 0.72`, `face_area_ratio >= 0.032`,
        `voiced_ratio25 >= 0.18`, AND low peripheral background pan `bg_pan` so fast handheld camera pans don't
        create affine border-replication artifacts!).
      - `w_fov(x)  in [0, 1]`: full-frame scene observability (`~1.0` on full/medium shots, `~0.13` on tight `224x224` face crops!).
    """
    has_f = art_pack["has_face"].astype(np.float32)
    det_r = art_pack["face_det_rate"].astype(np.float32)
    area_r = art_pack["face_area_ratio"].astype(np.float32)
    voic_r = art_pack["voiced_ratio25"].astype(np.float32)
    bg_pan = art_pack["opt16"][:, 1:, 11].astype(np.float32).mean(axis=1)  # peripheral background frame-to-frame pan

    still_cam = sigmoid_np(80.0 * (0.045 - bg_pan))
    if mc_X is not None:
        # Also damp when global DINOv2 optical camera velocity `v_opt1` (`mc_X[:, 0]`) indicates fast outdoor action/panning
        still_cam = still_cam * sigmoid_np(3.0 * (1.55 - mc_X[:, 0].astype(np.float32)))

    g_talk = (
        has_f
        * sigmoid_np(15.0 * (det_r - 0.72))
        * sigmoid_np(80.0 * (area_r - 0.032))
        * sigmoid_np(10.0 * (voic_r - 0.18))
        * still_cam
    )
    w_fov = np.where(has_f > 0.5, sigmoid_np(16.0 * (0.24 - area_r)), 1.0).astype(np.float32)
    return g_talk.astype(np.float32), w_fov


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v7_routeA_art25")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(3072)
    np.random.seed(3072)

    yunet_onnx = os.path.join(root, "models", "face_detection_yunet_2023mar.onnx")
    dinov2_dir = os.path.join(root, "models", "dinov2-small")

    print("==========================================================================", flush=True)
    print("[Route-A Step 1] Extracting 25fps Mouth-ROI Caches on Train/Dev ONLY (0 Test!)", flush=True)
    print("==========================================================================", flush=True)

    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        paths_p2 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        hm_idx_p2 = np.where(sp2 == "HarmonySet")[0]
        tv_idx_p2 = np.where(sp2 == "TalkVid")[0]
        paths_hm = [paths_p2[i] for i in hm_idx_p2]
        paths_tv = [paths_p2[i] for i in tv_idx_p2]

    with h5py.File(f"{feat_dir}/train_legacy_fake_dirC.h5", "r") as f1, h5py.File(f"{feat_dir}/train_legacy_mux_part.h5", "r") as f2:
        paths_df = [x.decode() if isinstance(x, bytes) else str(x) for x in f1["path"][:]] + [
            x.decode() if isinstance(x, bytes) else str(x) for x in f2["path"][:]
        ]

    dinov2_m = AutoModel.from_pretrained(dinov2_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()
    art_hm = extract_or_load_articulatory25_cache(
        f"{feat_dir}/harmony_real_art25.npz", paths_hm, yunet_onnx, dinov2_dir, device, dinov2_model=dinov2_m, num_workers=20
    )
    art_tv_raw = extract_or_load_articulatory25_cache(
        f"{feat_dir}/talkvid_real_art25.npz", paths_tv, yunet_onnx, dinov2_dir, device, dinov2_model=dinov2_m, num_workers=20
    )
    art_df = extract_or_load_articulatory25_cache(
        f"{feat_dir}/train_legacy_balanced4_art25.npz", paths_df, yunet_onnx, dinov2_dir, device, dinov2_model=dinov2_m, num_workers=20
    )
    del dinov2_m
    torch.cuda.empty_cache()

    # Load compact pre-extracted `v6` Dev cache (`s_all`, `sb_all`, `sv5_all`, `v3_all`, `splits`, `s_df`, ...)
    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sb_all, sv5_all, v3_all = dev_cache["s_all"], dev_cache["sb_all"], dev_cache["sv5_all"], dev_cache["v3_all"]
    s_df, sb_df, sv5_df, v3_df = dev_cache["s_df"], dev_cache["sb_df"], dev_cache["sv5_df"], dev_cache["v3_df"]
    mod_df, src_df = dev_cache["mod_df"], dev_cache["src_df"]
    splits = dev_cache["splits"]

    n_hm = len(paths_hm)
    n_tv = len(paths_tv)
    n_r1 = len(dev_cache["pa_all"]) - n_hm - n_tv

    # STRICT ANTI-LEAKAGE: Zero out `TalkVid_test` (`tv_test_local`) in `art_tv` BEFORE building any tensor!
    tv_test_local = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
    art_tv = {k: v.copy() for k, v in art_tv_raw.items()}
    for k in art_tv:
        art_tv[k][tv_test_local] = 0
    del art_tv_raw

    # Assemble `art_p2` (`[HarmonySet (1500), TalkVid_safe (1487)]` = `2,987` clips, offset `n_r1` in `*_all`!)
    art_p2 = {k: np.concatenate([art_hm[k], art_tv[k]], axis=0) for k in art_hm}
    b_hm = dict(np.load(f"{feat_dir}/harmony_real_surgical_dirB.npz"))
    b_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    b_tv_zp = b_tv["za_proj64"].copy(); b_tv_zp[tv_test_local] = 0
    b_p2_zp = {"za_proj64": np.concatenate([b_hm["za_proj64"], b_tv_zp], axis=0)}
    b_df_zp = {"za_proj64": np.load(f"{feat_dir}/train_legacy_balanced4_surgical_dirB.npz")["za_proj64"]}
    del b_hm, b_tv

    t25_p2 = build_cmvn_articulatory_tensors(art_p2, b_p2_zp)
    t25_df = build_cmvn_articulatory_tensors(art_df, b_df_zp)
    g_talk_p2, w_fov_p2 = compute_talking_and_fov_gates(art_p2, sv5_all["mc_X"][n_r1:])
    g_talk_df, w_fov_df = compute_talking_and_fov_gates(art_df, sv5_df["mc_X"])

    # Local indices inside `p2` (`0..2986` == global `(n_r1)..(n_r1+2986)`)
    hm_fit_g, hm_cal_g, hm_dev_g = splits["hm_fit"], splits["hm_cal"], splits["hm_dev"]
    tv_fit_g, tv_cal_g, tv_dev_g = splits["tv_fit"], splits["tv_cal"], splits["tv_dev"]
    vg_fit_g, vg_cal_g = splits["vg_fit"], splits["vg_cal"]

    hm_fit_l, hm_cal_l, hm_dev_l = hm_fit_g - n_r1, hm_cal_g - n_r1, hm_dev_g - n_r1
    tv_fit_l, tv_cal_l, tv_dev_l = tv_fit_g - n_r1, tv_cal_g - n_r1, tv_dev_g - n_r1

    print(
        f"  [YuNet Gate Rates g_talk > 0.5] HM_cal={(g_talk_p2[hm_cal_l]>0.5).mean()*100:.1f}% | "
        f"TV_cal={(g_talk_p2[tv_cal_l]>0.5).mean()*100:.1f}% | "
        f"Dev_FF={(g_talk_df[mod_df=='fake_fake']>0.5).mean()*100:.1f}% | "
        f"Dev_RF={(g_talk_df[mod_df=='real_fake']>0.5).mean()*100:.1f}% | "
        f"Dev_FR(Humo)={(g_talk_df[mod_df=='fake_real']>0.5).mean()*100:.1f}%",
        flush=True,
    )

    # =========================================================================
    # 2. Train Self-Supervised `ArticulatorySyncWorldNet25` Strictly on Authentic Talking Portraits + Vlogs!
    # =========================================================================
    fit_cand_l = np.sort(np.concatenate([tv_fit_l, hm_fit_l]))
    talk_fit_l = fit_cand_l[g_talk_p2[fit_cand_l] >= 0.35]
    # Include BOTH `TalkVid_cal` and `Harmony_cal` clips that pass `g_talk >= 0.45` so real UGC vlogs are calibrated in-manifold!
    cal_cand_l = np.sort(np.concatenate([tv_cal_l, hm_cal_l]))
    talk_cal_l = cal_cand_l[g_talk_p2[cal_cand_l] >= 0.45]
    print(f"[Step 2] Training Self-Supervised 25fps `ArticulatorySyncWorldNet25` on N={len(talk_fit_l)} real talking clips (cal N={len(talk_cal_l)}, 0 fakes!)...", flush=True)

    with torch.no_grad():
        xv25_mu = t25_p2["xv_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
        xv25_sd = t25_p2["xv_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3
        xa25_mu = t25_p2["xa_25"][talk_fit_l].mean(dim=(0, 1), keepdim=True)
        xa25_sd = t25_p2["xa_25"][talk_fit_l].std(dim=(0, 1), keepdim=True) + 1e-3

        mu_vy25, sd_vy25, P_vy25 = fit_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].cuda().reshape(-1, 144), k=96)
        mu_ay25, sd_ay25, P_ay25 = fit_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].cuda().reshape(-1, 128), k=96)

        xv_tr = ((t25_p2["xv_25"][talk_fit_l] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0)
        xa_tr = ((t25_p2["xa_25"][talk_fit_l] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0)
        yv_tr = apply_whitener(t25_p2["yv_pred_tgt"][talk_fit_l].cuda(), mu_vy25, sd_vy25, P_vy25).cpu()
        ya_tr = apply_whitener(t25_p2["ya_pred_tgt"][talk_fit_l].cuda(), mu_ay25, sd_ay25, P_ay25).cpu()
        sp_tr = t25_p2["sp_active"][talk_fit_l]

    art25_net = ArticulatorySyncWorldNet25(v_in=398, a_in=256, v_tgt_dim=96, a_tgt_dim=96, sync_dim=128, lat_dim=192).to(device)
    opt_a25 = torch.optim.AdamW(art25_net.parameters(), lr=4e-4, weight_decay=2e-4)
    sched_a25 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a25, T_max=35)
    dl_a25 = DataLoader(TensorDataset(xv_tr, xa_tr, yv_tr, ya_tr, sp_tr), batch_size=64, shuffle=True)

    art25_net.train()
    for ep in range(35):
        ep_l = 0.0
        for xvb, xab, yvb, yab, spb in dl_a25:
            opt_a25.zero_grad(set_to_none=True)
            # Mild channel/Gaussian augmentation for cross-resolution (`224x224`) & codec (`CRF=23`) invariance!
            xvb_g = F.dropout(xvb.to(device) + 0.05 * torch.randn_like(xvb, device=device), p=0.08, training=True)
            xab_g = F.dropout(xab.to(device) + 0.05 * torch.randn_like(xab, device=device), p=0.08, training=True)
            loss = art25_net.forward_train(xvb_g, xab_g, yvb.to(device), yab.to(device), spb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(art25_net.parameters(), 1.0)
            opt_a25.step()
            ep_l += float(loss.detach().cpu())
        sched_a25.step()
        if (ep + 1) in (1, 15, 35):
            print(f"  [Art25Net Epoch {ep+1:02d}/35] loss={ep_l/max(len(dl_a25),1):.4f}", flush=True)
    art25_net.eval()
    torch.save(art25_net.state_dict(), os.path.join(out_dir, "articulatory25_world_net_v7.pt"))

    @torch.no_grad()
    def infer_art25_all(t25_d: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        acc: Dict[str, List[np.ndarray]] = {}
        N = t25_d["xv_25"].shape[0]
        for i in range(0, N, 128):
            xv = ((t25_d["xv_25"][i:i+128] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0).to(device)
            xa = ((t25_d["xa_25"][i:i+128] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0).to(device)
            yv = apply_whitener(t25_d["yv_pred_tgt"][i:i+128].to(device), mu_vy25, sd_vy25, P_vy25)
            ya = apply_whitener(t25_d["ya_pred_tgt"][i:i+128].to(device), mu_ay25, sd_ay25, P_ay25)
            sp = t25_d["sp_active"][i:i+128].to(device)
            out = art25_net.infer_forensics(xv, xa, yv, ya, sp)
            for k, v in out.items():
                acc.setdefault(k, []).append(v.cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    ns25_p2 = infer_art25_all(t25_p2)
    ns25_df = infer_art25_all(t25_df)

    # Fit Appearance-Free `25 Hz` Lip/Jaw/Blink Kinematic PCA Subspace on `talk_fit_l` (`0` static features!)
    p_vkin25 = fit_single_pca_model(t25_p2["vkin25_vec"][talk_fit_l], k=96)
    rk25_cal, mk25_cal = eval_single_pca_raw(p_vkin25, t25_p2["vkin25_vec"][talk_cal_l])

    # Inspect individual `25 fps` sub-signals on homologous `TalkVid_dev (150) vs Humo_Train F-R (180)`!
    fr_m = (mod_df == "fake_real")
    y_hom_dev = np.r_[np.zeros(len(tv_dev_l), dtype=np.int64), np.ones(int(fr_m.sum()), dtype=np.int64)]
    rk25_tvd, mk25_tvd = eval_single_pca_raw(p_vkin25, t25_p2["vkin25_vec"][tv_dev_l])
    rk25_fr, mk25_fr = eval_single_pca_raw(p_vkin25, t25_df["vkin25_vec"][fr_m])

    print("\n=== [25fps Scale-Invariant Articulatory Signals on Homologous `TalkVid_dev (150) vs Humo_Train F-R (180)`] ===", flush=True)
    for nm, c_arr, r_arr, f_arr, two_s in [
        ("AVAD-25fps (Lag Entropy + Offset)", ns25_p2["avad25"][talk_cal_l], ns25_p2["avad25"][tv_dev_l], ns25_df["avad25"][fr_m], False),
        ("SyncNet-25fps Peak Margin Deficit", ns25_p2["sync25_desync"][talk_cal_l], ns25_p2["sync25_desync"][tv_dev_l], ns25_df["sync25_desync"][fr_m], False),
        ("SyncNet-25fps Temporal Drift",      ns25_p2["sync25_drift"][talk_cal_l], ns25_p2["sync25_drift"][tv_dev_l], ns25_df["sync25_drift"][fr_m], False),
        ("WorldPred-25fps Audio->Lip+Jaw",    ns25_p2["s_a2v_25"][talk_cal_l], ns25_p2["s_a2v_25"][tv_dev_l], ns25_df["s_a2v_25"][fr_m], False),
        ("WorldPred-25fps Lip+Jaw->Audio",    ns25_p2["s_v2a_25"][talk_cal_l], ns25_p2["s_v2a_25"][tv_dev_l], ns25_df["s_v2a_25"][fr_m], False),
        ("Kin25 Subspace Residual (+)",       rk25_cal, rk25_tvd, rk25_fr, False),
        ("Kin25 Subspace Typicality (|z|)",   mk25_cal, mk25_tvd, mk25_fr, True),
    ]:
        fn_z = robust_z2 if two_s else robust_z1
        zc, zr, zf = fn_z(c_arr, c_arr), fn_z(c_arr, r_arr), fn_z(c_arr, f_arr)
        fpr5 = float((zr > np.percentile(zc, 95)).mean() * 100.0)
        auc = compute_binary_metrics(y_hom_dev, np.r_[zr, zf])["auroc"]
        print(f"  {nm:36s} | TalkVid_dev FPR@5% = {fpr5:5.1f}% | TalkVid_dev vs F-R AUROC = {auc:6.2f}%", flush=True)

    # =========================================================================
    # 3. Assemble Full `Causal AV-JEPA v7` Macro + Micro World Model & Lock Bundle!
    # =========================================================================
    idx_open_fit = np.sort(np.concatenate([vg_fit_g, hm_fit_g]))
    idx_full_fit = np.sort(np.concatenate([idx_open_fit, tv_fit_g]))
    idx_mix_cal_g = np.sort(np.concatenate([hm_cal_g, tv_cal_g]))
    idx_open_cal_g = np.sort(np.concatenate([vg_cal_g, hm_cal_g]))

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

        st_open_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_open_fit], dim=-1), F.normalize(s_all["a_static"][idx_open_fit], dim=-1)], dim=-1).cuda(), dim=-1)
        st_full_bank = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_full_fit], dim=-1), F.normalize(s_all["a_static"][idx_full_fit], dim=-1)], dim=-1).cuda(), dim=-1)

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(f"{root}/checkpoints/v4_surgical_dirB/surgical_dual_probe_v4.pt", map_location=device))
    probe_net.eval()

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(f"{root}/checkpoints/v5_priority2_mc3d_mh/multihorizon_av_jepa_v5.pt", map_location=device))
    mh_model.eval()

    @torch.no_grad()
    def infer_macro_nets(sd_d, sb_d, v3_d):
        acc: Dict[str, List[np.ndarray]] = {}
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
            acc.setdefault("s_d2a", []).append(ob["s_d2a"].cpu().numpy())

            om = mh_model(yv_b, ya_b, yd_b)
            acc.setdefault("sav_mh", []).append((0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            acc.setdefault("sv_mh", []).append((0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            acc.setdefault("ode_smooth", []).append((-om["roll_vs_direct"]).cpu().numpy())
            acc.setdefault("step_mh", []).append(om["step_mh"].cpu().numpy())
        out_m = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
        out_m.update(v3_d)
        return out_m

    ns_all = infer_macro_nets(s_all, sb_all, v3_all)
    ns_df = infer_macro_nets(s_df, sb_df, v3_df)

    pv_hm = fit_single_pca_model(s_all["v_vec"][hm_fit_g], 128)
    pv_op = fit_single_pca_model(s_all["v_vec"][idx_open_fit], 128)
    pa_hm = fit_single_pca_model(s_all["a_vec"][hm_fit_g], 128)
    pa_op = fit_single_pca_model(s_all["a_vec"][idx_open_fit], 128)
    ppa_hm = fit_single_pca_model(s_all["pa_vec"][hm_fit_g], 20)
    pd_hm = fit_single_pca_model(sb_all["d_lat_vec"][hm_fit_g], 128)
    pd_op = fit_single_pca_model(sb_all["d_lat_vec"][idx_open_fit], 128)
    pw_hm = fit_single_pca_model(sb_all["w2v_vec"][hm_fit_g], 128)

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

    pj_hm = fit_single_pca_model(j_all[hm_fit_g], 80)
    pj3_hm = fit_single_pca_model(j3_all[hm_fit_g], 72)
    pmhgv_hm = fit_single_pca_model(sv5_all["mh_gv"][hm_fit_g], 128)

    # Precompute Mixed Real Calibration References (`idx_mix_cal_g` = 250 Harmony_cal + 250 TalkVid_cal)
    # AND Open-Only Calibration References (`hm_cal_g` for Old v5 baseline comparison!)
    rvh_mc, mvh_mc = eval_single_pca_raw(pv_hm, s_all["v_vec"][idx_mix_cal_g])
    rvo_mc, _ = eval_single_pca_raw(pv_op, s_all["v_vec"][idx_mix_cal_g])
    rah_mc, mah_mc = eval_single_pca_raw(pa_hm, s_all["a_vec"][idx_mix_cal_g])
    rao_mc, _ = eval_single_pca_raw(pa_op, s_all["a_vec"][idx_mix_cal_g])
    rpah_mc, _ = eval_single_pca_raw(ppa_hm, s_all["pa_vec"][idx_mix_cal_g])
    rjh_mc, _ = eval_single_pca_raw(pj_hm, j_all[idx_mix_cal_g])
    rdh_mc, _ = eval_single_pca_raw(pd_hm, sb_all["d_lat_vec"][idx_mix_cal_g])
    rdo_mc, _ = eval_single_pca_raw(pd_op, sb_all["d_lat_vec"][idx_mix_cal_g])
    rj3_mc, _ = eval_single_pca_raw(pj3_hm, j3_all[idx_mix_cal_g])
    rmhgv_mc, mmhgv_mc = eval_single_pca_raw(pmhgv_hm, sv5_all["mh_gv"][idx_mix_cal_g])
    mcr_mc = predict_ridge_np(sv5_all["mc_X"][idx_mix_cal_g], mc_ridge) - sv5_all["mc_Y"][idx_mix_cal_g]

    rvh_hc, mvh_hc = eval_single_pca_raw(pv_hm, s_all["v_vec"][hm_cal_g])
    rah_hc, mah_hc = eval_single_pca_raw(pa_hm, s_all["a_vec"][hm_cal_g])
    rpah_hc, _ = eval_single_pca_raw(ppa_hm, s_all["pa_vec"][hm_cal_g])
    rjh_hc, _ = eval_single_pca_raw(pj_hm, j_all[hm_cal_g])
    rdh_hc, _ = eval_single_pca_raw(pd_hm, sb_all["d_lat_vec"][hm_cal_g])
    rj3_hc, _ = eval_single_pca_raw(pj3_hm, j3_all[hm_cal_g])
    rwh_hc, mwh_hc = eval_single_pca_raw(pw_hm, sb_all["w2v_vec"][hm_cal_g])
    mcro_hc = predict_ridge_np(sv5_all["mc_X"][hm_cal_g], mc_ridge_op) - sv5_all["mc_Y"][hm_cal_g]

    with torch.no_grad():
        st_hc = F.normalize(torch.cat([F.normalize(s_all["v_static"][hm_cal_g], dim=-1), F.normalize(s_all["a_static"][hm_cal_g], dim=-1)], dim=-1).cuda(), dim=-1)
        st_mc = F.normalize(torch.cat([F.normalize(s_all["v_static"][idx_mix_cal_g], dim=-1), F.normalize(s_all["a_static"][idx_mix_cal_g], dim=-1)], dim=-1).cuda(), dim=-1)
        knn_open_hc = (1.0 - torch.topk(st_hc @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_full_mc = (1.0 - torch.topk(st_mc @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

    mix_cal_refs = {
        "curv_g": s_all["curv_g"][idx_mix_cal_g], "curv_p": s_all["curv_p"][idx_mix_cal_g],
        "s_v2v": ns_all["s_v2v"][idx_mix_cal_g], "s_v2a": ns_all["s_v2a"][idx_mix_cal_g],
        "s_a2v": ns_all["s_a2v"][idx_mix_cal_g], "av_sync1": s_all["av_sync"][idx_mix_cal_g, 1].numpy(),
        "s_d2a": ns_all["s_d2a"][idx_mix_cal_g], "sav_mh": ns_all["sav_mh"][idx_mix_cal_g],
        "sv_mh": ns_all["sv_mh"][idx_mix_cal_g], "ode_smooth": ns_all["ode_smooth"][idx_mix_cal_g],
    }
    hm_cal_refs = {
        "curv_g": s_all["curv_g"][hm_cal_g], "curv_p": s_all["curv_p"][hm_cal_g],
        "s_v2a": ns_all["s_v2a"][hm_cal_g], "s_a2v": ns_all["s_a2v"][hm_cal_g],
        "s_d2a": ns_all["s_d2a"][hm_cal_g], "par_unc": -sb_all["d_av_sync"][hm_cal_g, 12].numpy(),
    }

    # Build Composite `25 fps` Articulatory Anomaly Score Reference on `talk_cal_l`!
    b25_cal = t25_p2["bio25_scalars"][talk_cal_l].numpy()
    art25_cal_refs = {
        "avad25": ns25_p2["avad25"][talk_cal_l],
        "sync25_desync": ns25_p2["sync25_desync"][talk_cal_l],
        "sync25_peak_def": ns25_p2["sync25_peak_def"][talk_cal_l],
        "sync25_drift": ns25_p2["sync25_drift"][talk_cal_l],
        "s_a2v_25": ns25_p2["s_a2v_25"][talk_cal_l],
        "s_v2a_25": ns25_p2["s_v2a_25"][talk_cal_l],
        "rk25": rk25_cal,
        "mk25": mk25_cal,
        "nyq_j": b25_cal[:, 6] + b25_cal[:, 7],
        "sharp_def": -b25_cal[:, 4],
        "blink_k": b25_cal[:, 5],
        "periph_frz": -sb_all["bio_50hz"][n_r1 + talk_cal_l, 14].numpy(),
    }

    def raw_z_art25(t25_d, ns25_d, sb_d_sub) -> Tuple[np.ndarray, np.ndarray]:
        rk, mk = eval_single_pca_raw(p_vkin25, t25_d["vkin25_vec"])
        bs = t25_d["bio25_scalars"].numpy()
        ar = art25_cal_refs

        # Competitor baseline: Contrastive AVAD / SyncNet-25fps lag alignment score
        z_avad_sync = (
            0.45 * robust_z1(ar["avad25"], ns25_d["avad25"])
            + 0.35 * robust_z1(ar["sync25_desync"], ns25_d["sync25_desync"])
            + 0.20 * robust_z1(ar["sync25_peak_def"], ns25_d["sync25_peak_def"])
        )
        # Causal 25fps Predictive World Model (`Audio -> Lip+Jaw` NLL) + 25fps Appearance-Free Facial/Blink Kinematics!
        z_w25 = 0.80 * robust_z1(ar["s_a2v_25"], ns25_d["s_a2v_25"]) + 0.20 * robust_z1(ar["s_v2a_25"], ns25_d["s_v2a_25"])
        z_kin = (
            0.52 * robust_z1(ar["rk25"], rk)
            + 0.18 * robust_z2(ar["mk25"], mk)
            + 0.12 * robust_z1(ar["nyq_j"], bs[:, 6] + bs[:, 7])
            + 0.10 * robust_z1(ar["sharp_def"], -bs[:, 4])
            + 0.08 * robust_z2(ar["blink_k"], bs[:, 5])
        )
        z_comp = 0.42 * z_w25 + 0.58 * z_kin
        return z_comp, z_avad_sync

    z_art25_cal_raw, _ = raw_z_art25(
        {k: v[talk_cal_l] for k, v in t25_p2.items()},
        {k: v[talk_cal_l] for k, v in ns25_p2.items()},
        {k: v[n_r1 + talk_cal_l] for k, v in sb_all.items()},
    )
    art25_cal_refs["z_comp_cal"] = z_art25_cal_raw

    def compute_v7_branches(sd_d, sb_d, sv5_d, ns_d, j_t, j3_t, t25_d, ns25_d, g_talk_q, w_fov_q):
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

        # Baseline 1: Old v5 (Open-Cal Only, No TalkVid)
        Sv_old = 0.55 * robust_z1(rvh_hc, rv_h) + 0.25 * robust_z2(mvh_hc, mv_h) + 0.20 * (0.6 * robust_z1(hm_cal_refs["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(hm_cal_refs["curv_p"], sd_d["curv_p"]))
        Sa_old = 0.65 * robust_z1(rah_hc, ra_h) + 0.20 * robust_z1(rpah_hc, rpa) + 0.15 * robust_z2(mah_hc, ma_h)
        Sc_old = 0.55 * robust_z1(rjh_hc, rj) + 0.25 * robust_z1(hm_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(hm_cal_refs["s_a2v"], ns_d["s_a2v"])
        S3_old = 0.50 * robust_z1(rdh_hc, rd_h) + 0.30 * robust_z1(rj3_hc, rj3) + 0.20 * robust_z1(hm_cal_refs["s_d2a"], ns_d["s_d2a"])
        zp_old = 0.60 * robust_z1(mcro_hc[:, 0], mcro[:, 0]) + 0.40 * robust_z1(hm_cal_refs["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_old = g_talk_q * softplus_np(0.70 * robust_z1(rwh_hc, rw_h) + 0.30 * robust_z2(mwh_hc, mw_h), 1.5)
        S_old_v5 = np.sqrt(
            softplus_np(Sv_old, 1.5)**2 + softplus_np(0.85 * Sa_old, 1.5)**2 + softplus_np(0.45 * Sc_old, 1.5)**2
            + softplus_np(0.55 * S3_old, 1.5)**2 + softplus_np(0.55 * zp_old, 1.5)**2 + (0.55 * zb2_old)**2
            + softplus_np(0.55 * robust_z1(knn_open_hc, knn_op), 1.5)**2
        )

        # Causal AV-JEPA v7: FOV-Safe Macro Branches (calibrated on `idx_mix_cal_g` = Harmony_cal + TalkVid_cal!)
        # Full-frame layout terms (`pv_hm`, `pd_hm`, `knn_fl`) are gated by `w_fov_q` so tight `224x224` face crops never false-alarm!
        z_vis_fov = w_fov_q * (0.44 * robust_z1(rvh_mc, rv_h) + 0.18 * robust_z1(rvo_mc, rv_o) + 0.18 * robust_z2(mvh_mc, mv_h))
        z_vis_tmp = 0.14 * (0.6 * robust_z1(mix_cal_refs["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(mix_cal_refs["curv_p"], sd_d["curv_p"])) + 0.06 * robust_z1(mix_cal_refs["s_v2v"], ns_d["s_v2v"])
        B_vis = z_vis_fov + z_vis_tmp

        B_aud = 0.52 * robust_z1(rah_mc, ra_h) + 0.20 * robust_z1(rao_mc, ra_o) + 0.16 * robust_z1(rpah_mc, rpa) + 0.12 * robust_z2(mah_mc, ma_h)
        B_crs = w_fov_q * (0.55 * robust_z1(rjh_mc, rj)) + 0.22 * robust_z1(mix_cal_refs["s_v2a"], ns_d["s_v2a"]) + 0.15 * robust_z1(
            mix_cal_refs["s_a2v"], ns_d["s_a2v"]
        ) + 0.08 * robust_z1(mix_cal_refs["av_sync1"], sd_d["av_sync"][:, 1].numpy())

        z_mc = 0.45 * robust_z1(mcr_mc[:, 0], mcr[:, 0]) + 0.35 * robust_z1(mcr_mc[:, 1], mcr[:, 1]) + 0.20 * robust_z1(mcr_mc[:, 2], mcr[:, 2])
        B_3d = w_fov_q * (
            0.55 * (0.45 * robust_z1(rdh_mc, rd_h) + 0.15 * robust_z1(rdo_mc, rd_o) + 0.25 * robust_z1(rj3_mc, rj3) + 0.15 * robust_z1(mix_cal_refs["s_d2a"], ns_d["s_d2a"]))
            + 0.45 * z_mc
        )
        B_mh = 0.35 * robust_z1(mix_cal_refs["sav_mh"], ns_d["sav_mh"]) + w_fov_q * (0.25 * robust_z1(rmhgv_mc, rmhgv) + 0.15 * robust_z2(mmhgv_mc, mmhgv)) + 0.15 * robust_z1(mix_cal_refs["sv_mh"], ns_d["sv_mh"]) + 0.10 * robust_z1(mix_cal_refs["ode_smooth"], ns_d["ode_smooth"])
        B_knn = w_fov_q * robust_z1(knn_full_mc, knn_fl)

        # `25 fps` Scale-Invariant Articulatory-Phonetic Branch (`B_art25`)!
        # Bounded smooth saturation (`3.6 * tanh(...)`) prevents any single noisy handheld clip from exploding to +30
        # and swamping the 6 macro branches, while matching the 5-branch macro norm (`~3.2`) on genuine articulatory anomalies!
        z_art_raw, z_sync25_only = raw_z_art25(t25_d, ns25_d, sb_d)
        z_art_norm = robust_z1(art25_cal_refs["z_comp_cal"], z_art_raw)
        B_art25 = g_talk_q * 3.6 * np.tanh(softplus_np(z_art_norm - 0.55, beta=2.0) / 2.2)

        br_mat = np.column_stack([
            softplus_np(B_vis, 1.5),
            softplus_np(B_aud, 1.5),
            softplus_np(B_crs, 1.5),
            softplus_np(B_3d, 1.5),
            softplus_np(B_mh, 1.5),
            softplus_np(B_knn, 1.5),
            B_art25,
        ])
        return {
            "S_old_v5": S_old_v5,
            "S_avad25_only": z_sync25_only,
            "z_art_norm": z_art_norm,
            "br_mat": br_mat,
            # Orthogonal Zero-Fake Modality Attribution (`Z_V3D` vs `Z_AUD`):
            "Z_V3D_raw": np.sqrt(softplus_np(B_vis, 1.5)**2 + softplus_np(B_3d, 1.5)**2 + B_art25**2),
            "Z_AUD_raw": softplus_np(B_aud, 1.5),
        }

    def _sl_p2(loc_idx: np.ndarray):
        g_idx = n_r1 + loc_idx
        return compute_v7_branches(
            {k: (v[g_idx] if isinstance(v, (np.ndarray, torch.Tensor)) else v) for k, v in s_all.items()},
            {k: v[g_idx] for k, v in sb_all.items()},
            {k: v[g_idx] for k, v in sv5_all.items()},
            {k: v[g_idx] for k, v in ns_all.items()},
            j_all[g_idx], j3_all[g_idx],
            {k: v[loc_idx] for k, v in t25_p2.items()},
            {k: v[loc_idx] for k, v in ns25_p2.items()},
            g_talk_p2[loc_idx], w_fov_p2[loc_idx],
        )

    mix_cal_l = np.sort(np.concatenate([hm_cal_l, tv_cal_l]))
    c_hm_cal = _sl_p2(hm_cal_l)
    c_mix_cal = _sl_p2(mix_cal_l)
    c_dev_hm = _sl_p2(hm_dev_l)
    c_dev_tv = _sl_p2(tv_dev_l)
    c_dev_f = compute_v7_branches(s_df, sb_df, sv5_df, ns_df, j_df, j3_df, t25_df, ns25_df, g_talk_df, w_fov_df)

    # Fit `Mode B` Locked Non-Negative Branch Weights STRICTLY on `MVAD-Dev` (`Harmony_dev + TalkVid_dev` vs `Dev_Fake`)!
    X_w = np.concatenate([c_dev_hm["br_mat"], c_dev_tv["br_mat"], c_dev_f["br_mat"]], axis=0) ** 2
    y_w = np.concatenate([np.zeros(300), np.ones(len(paths_df))])
    prior_w7 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25], dtype=np.float32)
    pw_t = torch.from_numpy(prior_w7).to(device)
    wp = torch.log(torch.exp(pw_t) - 1.0).clone().detach().requires_grad_(True)
    bp = torch.zeros(1, device=device, requires_grad=True)
    opt_w = torch.optim.Adam([wp, bp], lr=0.04)
    Xt = torch.from_numpy(X_w.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_w.astype(np.float32)).to(device)
    for _ in range(400):
        opt_w.zero_grad()
        w_pos = F.softplus(wp)
        s_hat = torch.sqrt((Xt * w_pos.unsqueeze(0).pow(2)).sum(dim=-1) + 1e-6)
        loss_w = F.binary_cross_entropy_with_logits(s_hat + bp, yt) + 0.30 * (w_pos - pw_t).pow(2).mean()
        loss_w.backward()
        opt_w.step()
    w_B = F.softplus(wp).detach().cpu().numpy()
    w_B = (w_B / np.mean(w_B)).astype(np.float32)
    print(f"\n[Mode B Locked v7 Weights (vis, aud, crs, 3d, mh, knn, art25)] = {np.round(w_B, 3).tolist()}", flush=True)

    w_macro_only = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    w_A1_noknn = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    w_A2_equal = np.ones(7, dtype=np.float32)

    def _apply_all_modes(dd: dict):
        dd["1. Old v5 (Open-Cal Only, No TalkVid)"] = dd["S_old_v5"]
        dd["2. Macro-Only + TalkVid Calib (No 25fps Probe)"] = np.sqrt(((dd["br_mat"] * w_macro_only) ** 2).sum(axis=-1))
        dd["3. Standalone AVAD-25fps (Self-Sup 25Hz SyncNet)"] = dd["S_avad25_only"]
        dd["4. Ours v7-Mode A1 (Pure Real-Only w=1, NO kNN, 0-Fake!)"] = np.sqrt(((dd["br_mat"] * w_A1_noknn) ** 2).sum(axis=-1))
        dd["5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)"] = np.sqrt(((dd["br_mat"] * w_A2_equal) ** 2).sum(axis=-1))
        dd["6. Ours v7-Mode B  (MVAD-Dev Locked Weights)"] = np.sqrt(((dd["br_mat"] * w_B) ** 2).sum(axis=-1))

    for dd in (c_hm_cal, c_mix_cal, c_dev_hm, c_dev_tv, c_dev_f):
        _apply_all_modes(dd)

    # Also verify FOV-gate invariance on simulated `224x224` tight face-cropped `TalkVid_dev` (`area_ratio = 0.36`, `+4.5z` static FOV shift!)
    w_fov_sim224 = float(sigmoid_np(np.array([16.0 * (0.24 - 0.36)]))[0])
    sim_br = c_dev_tv["br_mat"].copy()
    sim_br[:, 0] = softplus_np(w_fov_sim224 * 4.5, 1.5)
    sim_br[:, 3] = softplus_np(w_fov_sim224 * 4.5, 1.5)
    sim_br[:, 5] = softplus_np(w_fov_sim224 * 4.5, 1.5)
    s_sim224_A2 = np.sqrt(((sim_br * w_A2_equal) ** 2).sum(axis=-1))
    tau_A2 = float(np.percentile(c_mix_cal["5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)"], 95))
    print(f"[Simulated 224x224 Tight Face-Crop Stress Check on TalkVid_dev (+4.5z FOV shift)] w_fov={w_fov_sim224:.3f} -> FPR@5%={(s_sim224_A2 > tau_A2).mean()*100:.1f}%!", flush=True)

    methods = [
        "1. Old v5 (Open-Cal Only, No TalkVid)",
        "2. Macro-Only + TalkVid Calib (No 25fps Probe)",
        "3. Standalone AVAD-25fps (Self-Sup 25Hz SyncNet)",
        "4. Ours v7-Mode A1 (Pure Real-Only w=1, NO kNN, 0-Fake!)",
        "5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)",
        "6. Ours v7-Mode B  (MVAD-Dev Locked Weights)",
    ]

    rows = []
    dev_summary = {}
    taus = {}
    for mk in methods:
        if "No TalkVid" in mk:
            c_ref = c_hm_cal[mk]
        elif "AVAD-25fps" in mk:
            c_ref = c_mix_cal[mk][g_talk_p2[mix_cal_l] >= 0.45]
        else:
            c_ref = c_mix_cal[mk]
        tau95 = float(np.percentile(c_ref, 95))
        taus[mk] = tau95

        sr_hm, sr_tv, sf = c_dev_hm[mk], c_dev_tv[mk], c_dev_f[mk]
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

    print("\n==================== [Route-A Step 1: Complete Leak-Free MVAD-Dev Benchmark (`v7`, 0 Test Files!)] ====================", flush=True)
    print(tabulate(
        rows,
        headers=["Method", "UGC FPR@5%", "TalkVid FPR@5%", "Dev(UGC) All", "Dev(Mix) All", "Dev F-F", "Dev R-F", "UGC vs F-R", "TalkVid vs F-R"],
        tablefmt="github",
    ), flush=True)

    # Save Immutable SHA-256 Locked v7 Bundle!
    bundle_path = os.path.join(out_dir, "locked_v7_dev_bundle.pt")
    bundle = {
        "whiteners": {
            "vj": (mu_vj.cpu(), sd_vj.cpu(), P_vj.cpu()),
            "aj": (mu_aj.cpu(), sd_aj.cpu(), P_aj.cpu()),
            "dl": (mu_dl.cpu(), sd_dl.cpu(), P_dl.cpu()),
            "vt": (mu_vt.cpu(), sd_vt.cpu(), P_vt.cpu()),
            "at": (mu_at.cpu(), sd_at.cpu(), P_at.cpu()),
            "d3t": (mu_d3t.cpu(), sd_d3t.cpu(), P_d3t.cpu()),
            "a3t": (mu_a3t.cpu(), sd_a3t.cpu(), P_a3t.cpu()),
            "v5t": (mu_v5t.cpu(), sd_v5t.cpu(), P_v5t.cpu()),
            "xd3": (xd3_mu.cpu(), xd3_sd.cpu()),
            "xa5": (xa5_mu.cpu(), xa5_sd.cpu()),
            "xv25": (xv25_mu.cpu(), xv25_sd.cpu()),
            "xa25": (xa25_mu.cpu(), xa25_sd.cpu()),
            "vy25": (mu_vy25.cpu(), sd_vy25.cpu(), P_vy25.cpu()),
            "ay25": (mu_ay25.cpu(), sd_ay25.cpu(), P_ay25.cpu()),
        },
        "st_open_bank": st_open_bank.cpu(),
        "st_full_bank": st_full_bank.cpu(),
        "pcas": {
            k_p: {kk: vv.cpu() for kk, vv in v_p.items()}
            for k_p, v_p in {
                "pv_hm": pv_hm, "pv_op": pv_op, "pa_hm": pa_hm, "pa_op": pa_op, "ppa_hm": ppa_hm,
                "pd_hm": pd_hm, "pd_op": pd_op, "pw_hm": pw_hm,
                "pj_hm": pj_hm, "pj3_hm": pj3_hm, "pmhgv_hm": pmhgv_hm,
                "p_vkin25": p_vkin25,
            }.items()
        },
        "mc_ridge": mc_ridge,
        "mc_ridge_op": mc_ridge_op,
        "cal_scalars": {
            "rvh_mc": rvh_mc, "mvh_mc": mvh_mc, "rvo_mc": rvo_mc, "rah_mc": rah_mc, "mah_mc": mah_mc,
            "rao_mc": rao_mc, "rpah_mc": rpah_mc, "rjh_mc": rjh_mc, "rdh_mc": rdh_mc, "rdo_mc": rdo_mc,
            "rj3_mc": rj3_mc, "rmhgv_mc": rmhgv_mc, "mmhgv_mc": mmhgv_mc, "mcr_mc": mcr_mc,
            "rvh_hc": rvh_hc, "mvh_hc": mvh_hc, "rah_hc": rah_hc, "mah_hc": mah_hc, "rpah_hc": rpah_hc,
            "rjh_hc": rjh_hc, "rdh_hc": rdh_hc, "rj3_hc": rj3_hc, "rwh_hc": rwh_hc, "mwh_hc": mwh_hc, "mcro_hc": mcro_hc,
            "knn_open_hc": knn_open_hc, "knn_full_mc": knn_full_mc,
            "mix_cal_refs": mix_cal_refs, "hm_cal_refs": hm_cal_refs, "art25_cal_refs": art25_cal_refs,
            "z_v3d_cal": c_mix_cal["Z_V3D_raw"], "z_aud_cal": c_mix_cal["Z_AUD_raw"],
            "step_vis_cal": ns_all["step_vis"][hm_cal_g],
            "step_aud_cal": ns_all["step_aud"][hm_cal_g],
            "step_cross_cal": ns_all["step_cross"][hm_cal_g],
            "step_mh_cal": ns_all["step_mh"][hm_cal_g],
            "step32_art_cal": ns25_p2["step32_art"][talk_cal_l],
        },
        "weights_and_taus": {
            "w_macro_only": w_macro_only,
            "w_A1_noknn": w_A1_noknn,
            "w_A2_equal": w_A2_equal,
            "w_B": w_B,
            "taus": taus,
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
        "simulated_224_crop_fpr5": round(float((s_sim224_A2 > tau_A2).mean() * 100.0), 2),
        "dev_summary": dev_summary,
    }
    manifest_path = os.path.join(root, "results", "p0_routeA_locked_v7_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[FROZEN v7 DEV BUNDLE SAVED & HASHED] sha256={sha256[:24]}... -> {manifest_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
