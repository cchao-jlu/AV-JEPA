# -*- coding: utf-8 -*-
"""P0 Route-A Step-2: Single-Pass Locked Blind Evaluation of `Causal AV-JEPA v7` (`25 fps` Mouth-ROI + FOV-Safe World Model).

Cryptographically verifies SHA-256 of `locked_v7_dev_bundle.pt` against `p0_routeA_locked_v7_manifest.json`
BEFORE opening any test file. Performs ZERO `.fit()`, ZERO hyperparameter selection, and ZERO weight updates!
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
import torch.nn.functional as F
from tabulate import tabulate
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import (
    ArticulatorySyncWorldNet25,
    build_cmvn_articulatory_tensors,
    extract_or_load_articulatory25_cache,
)
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.p0_step2_locked_blind_eval import full_metrics_with_ci
from scripts.p0_test_quantile_routing_dev import forward_v3_batch_with_steps
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    robust_z1,
    robust_z2,
)
from scripts.run_priority2_mc3d_multihorizon_v5 import (
    MultiHorizonCausalAVJEPA,
    extract_mc3d_and_multihorizon_v5,
    fast_bootstrap_auroc_ci,
    predict_ridge_np,
)
from scripts.run_surgical_dirB_v4 import SurgicalDualProbeNet, build_surgical_dirB_tensors
from scripts.upgrade_v2_ast_and_eval import FrozenTargetCausalAVJEPA, apply_whitener


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    ckpt_dir = os.path.join(root, "checkpoints", "v7_routeA_art25")
    device = torch.device("cuda:0")

    manifest_path = os.path.join(root, "results", "p0_routeA_locked_v7_manifest.json")
    bundle_path = os.path.join(ckpt_dir, "locked_v7_dev_bundle.pt")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    actual_sha256 = hashlib.sha256(open(bundle_path, "rb").read()).hexdigest()
    assert actual_sha256 == manifest["locked_bundle_sha256"], "FATAL: Locked v7 Dev Bundle SHA-256 mismatch!"
    print("==========================================================================", flush=True)
    print(f"[ANTI-LEAKAGE VERIFIED v7] Locked Bundle SHA-256 = {actual_sha256[:24]}...", flush=True)
    print(f"  Locked at {manifest['locked_timestamp_utc']} with {manifest['test_files_touched_during_dev']} test files touched!", flush=True)
    print("==========================================================================", flush=True)

    B = torch.load(bundle_path, map_location="cpu", weights_only=False)
    W = B["whiteners"]
    PC = {k_p: {kk: vv.to(device) for kk, vv in v_p.items()} for k_p, v_p in B["pcas"].items()}
    CS = B["cal_scalars"]
    WT = B["weights_and_taus"]
    mc_ridge, mc_ridge_op = B["mc_ridge"], B["mc_ridge_op"]

    st_open_bank = B["st_open_bank"].to(device)
    st_full_bank = B["st_full_bank"].to(device)
    mu_vj, sd_vj, P_vj = [t.to(device) for t in W["vj"]]
    mu_aj, sd_aj, P_aj = [t.to(device) for t in W["aj"]]
    mu_dl, sd_dl, P_dl = [t.to(device) for t in W["dl"]]
    mu_vt, sd_vt, P_vt = [t.to(device) for t in W["vt"]]
    mu_at, sd_at, P_at = [t.to(device) for t in W["at"]]
    mu_d3t, sd_d3t, P_d3t = [t.to(device) for t in W["d3t"]]
    mu_a3t, sd_a3t, P_a3t = [t.to(device) for t in W["a3t"]]
    mu_v5t, sd_v5t, P_v5t = [t.to(device) for t in W["v5t"]]
    mu_vy25, sd_vy25, P_vy25 = [t.to(device) for t in W["vy25"]]
    mu_ay25, sd_ay25, P_ay25 = [t.to(device) for t in W["ay25"]]
    xd3_mu, xd3_sd = W["xd3"]
    xa5_mu, xa5_sd = W["xa5"]
    xv25_mu, xv25_sd = W["xv25"]
    xa25_mu, xa25_sd = W["xa25"]

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(f"{root}/checkpoints/v3_phase2_dirA_dirC/causal_av_jepa_v3_openworld.pt", map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(f"{root}/checkpoints/v4_surgical_dirB/surgical_dual_probe_v4.pt", map_location=device))
    probe_net.eval()

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(f"{root}/checkpoints/v5_priority2_mc3d_mh/multihorizon_av_jepa_v5.pt", map_location=device))
    mh_model.eval()

    art25_net = ArticulatorySyncWorldNet25(v_in=398, a_in=256, v_tgt_dim=96, a_tgt_dim=96, sync_dim=128, lat_dim=192).to(device)
    art25_net.load_state_dict(torch.load(f"{ckpt_dir}/articulatory25_world_net_v7.pt", map_location=device))
    art25_net.eval()

    yunet_onnx = os.path.join(root, "models", "face_detection_yunet_2023mar.onnx")
    dinov2_dir = os.path.join(root, "models", "dinov2-small")
    dinov2_m = AutoModel.from_pretrained(dinov2_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()

    # Pre-extract 25fps Mouth-ROI caches for all 4 locked test sets cleanly while `dinov2_m` is in VRAM!
    print("[Step 1/5] Extracting/Loading 25fps Mouth-ROI Caches for Locked Test Benchmarks...", flush=True)
    with h5py.File(f"{feat_dir}/test_mvad.h5", "r") as f:
        paths_std = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    art_std = extract_or_load_articulatory25_cache(
        f"{feat_dir}/test_mvad_art25.npz", paths_std, yunet_onnx, dinov2_dir, device,
        normalize_codec=False, dinov2_model=dinov2_m, num_workers=20,
    )

    with h5py.File(f"{feat_dir}/test_mvad_crf23.h5", "r") as f:
        paths_crf = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    art_crf = extract_or_load_articulatory25_cache(
        f"{feat_dir}/test_mvad_crf23_art25.npz", paths_crf, yunet_onnx, dinov2_dir, device,
        normalize_codec=True, dinov2_model=dinov2_m, num_workers=20,
    )

    from scripts.phase4_baselines_and_cross_bench import (
        build_sliding_windows_manifest,
        fetch_remote_zip_subset,
        safe_video_duration,
        unpack_lavdf_subset,
    )
    unseen_specs = [
        ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
        ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
        ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 70),
        ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
        ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
        ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 22),
    ]
    unseen_items = []
    for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs):
        ps = fetch_remote_zip_subset(zp, os.path.join(root, "data", "cross_unseen2026", sn), max_files=cnt, seed=8100 + idx_u)
        for p in ps:
            if safe_video_duration(p) >= 1.5:
                unseen_items.append({"path": p, "label": lb, "modality_type": mt, "source": sn})
    art_u = extract_or_load_articulatory25_cache(
        f"{feat_dir}/cross_unseen2026_art25.npz", [it["path"] for it in unseen_items], yunet_onnx, dinov2_dir, device,
        normalize_codec=False, dinov2_model=dinov2_m, num_workers=20,
    )

    lav_items = unpack_lavdf_subset(os.path.join(root, "data", "lavdf_raw"), os.path.join(root, "data", "lavdf_videos"), per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    parent_ids_np = np.array(parent_ids, dtype=np.int64)
    art_l = extract_or_load_articulatory25_cache(
        f"{feat_dir}/cross_lavdf_win_art25.npz",
        [it["path"] for it in win_items],
        yunet_onnx, dinov2_dir, device,
        win_starts=[float(it["win_start"]) for it in win_items],
        normalize_codec=False, dinov2_model=dinov2_m, num_workers=20,
    )
    del dinov2_m
    torch.cuda.empty_cache()

    @torch.no_grad()
    def score_v7_locked(zv_np: np.ndarray, ast_np: np.ndarray, pa_np: np.ndarray, b_pack: Dict[str, np.ndarray], art_pack: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        sd_d = extract_rich_world_features(zv_np, ast_np, pa_np)
        sb_d = build_surgical_dirB_tensors(zv_np, ast_np, pa_np, b_pack)
        sv5_d = extract_mc3d_and_multihorizon_v5(zv_np, ast_np, pa_np, b_pack)
        t25_d = build_cmvn_articulatory_tensors(art_pack, b_pack)
        g_talk_q, w_fov_q = compute_talking_and_fov_gates(art_pack, sv5_d["mc_X"])

        acc: Dict[str, List[np.ndarray]] = {}
        def _p(k, v): acc.setdefault(k, []).append(v)
        N = zv_np.shape[0]
        for i in range(0, N, 64):
            zvb = torch.from_numpy(zv_np[i:i+64].astype(np.float32)).to(device)
            zab = sd_d["za32"][i:i+64].to(device)
            vgb = zvb.mean(dim=2)
            dzb = torch.zeros_like(vgb); dzb[:, 1:] = (zvb[:, 1:] - zvb[:, :-1]).norm(dim=2)
            yvb = apply_whitener(0.5 * vgb + 0.5 * dzb, mu_vt, sd_vt, P_vt)
            yab = apply_whitener(zab, mu_at, sd_at, P_at)
            ydb = apply_whitener(sb_d["d3d_raw"][i:i+64].to(device), mu_d3t, sd_d3t, P_d3t)

            o3 = forward_v3_batch_with_steps(v3_model, zvb, zab, yvb, yab)
            for kk, vv in o3.items():
                _p(kk, vv)

            xd = ((sb_d["x_d3d"][i:i+64] - xd3_mu) / xd3_sd).to(device)
            ya3 = apply_whitener(sb_d["a32_raw"][i:i+64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb_d["x_a50"][i:i+64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb_d["v50_raw"][i:i+64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, ydb, ya3, xa5, yv5)
            _p("s_d2a", ob["s_d2a"].cpu().numpy())

            om = mh_model(yvb, yab, ydb)
            _p("sav_mh", (0.20 * om["sav_h1"] + 0.35 * om["sav_h2"] + 0.45 * om["sav_h4"]).cpu().numpy())
            _p("sv_mh", (0.35 * om["sv_h1"] + 0.65 * om["sv_h2"]).cpu().numpy())
            _p("ode_smooth", (-om["roll_vs_direct"]).cpu().numpy())
            _p("step_mh", om["step_mh"].cpu().numpy())

            xv25 = ((t25_d["xv_25"][i:i+64] - xv25_mu) / xv25_sd).clamp(-8.0, 8.0).to(device)
            xa25 = ((t25_d["xa_25"][i:i+64] - xa25_mu) / xa25_sd).clamp(-8.0, 8.0).to(device)
            yv25 = apply_whitener(t25_d["yv_pred_tgt"][i:i+64].to(device), mu_vy25, sd_vy25, P_vy25)
            ya25 = apply_whitener(t25_d["ya_pred_tgt"][i:i+64].to(device), mu_ay25, sd_ay25, P_ay25)
            sp25 = t25_d["sp_active"][i:i+64].to(device)
            oa25 = art25_net.infer_forensics(xv25, xa25, yv25, ya25, sp25)
            for kk, vv in oa25.items():
                _p(kk, vv.cpu().numpy())
        ns_d = {k: np.concatenate(v, axis=0) for k, v in acc.items()}

        j_t = torch.cat([
            apply_whitener(sd_d["v_vec"].to(device), mu_vj, sd_vj, P_vj).cpu(),
            apply_whitener(sd_d["a_vec"].to(device), mu_aj, sd_aj, P_aj).cpu(),
            sd_d["pa_vec"], sd_d["av_sync"],
        ], dim=-1)
        j3_t = torch.cat([
            apply_whitener(sb_d["d_lat_vec"].to(device), mu_dl, sd_dl, P_dl).cpu(),
            sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"],
            apply_whitener(sd_d["a_vec"].to(device), mu_aj, sd_aj, P_aj).cpu()[:, :64],
        ], dim=-1)

        rv_h, mv_h = eval_single_pca_raw(PC["pv_hm"], sd_d["v_vec"])
        rv_o, _ = eval_single_pca_raw(PC["pv_op"], sd_d["v_vec"])
        ra_h, ma_h = eval_single_pca_raw(PC["pa_hm"], sd_d["a_vec"])
        ra_o, _ = eval_single_pca_raw(PC["pa_op"], sd_d["a_vec"])
        rpa, _ = eval_single_pca_raw(PC["ppa_hm"], sd_d["pa_vec"])
        rj, _ = eval_single_pca_raw(PC["pj_hm"], j_t)
        rd_h, _ = eval_single_pca_raw(PC["pd_hm"], sb_d["d_lat_vec"])
        rd_o, _ = eval_single_pca_raw(PC["pd_op"], sb_d["d_lat_vec"])
        rj3, _ = eval_single_pca_raw(PC["pj3_hm"], j3_t)
        rmhgv, mmhgv = eval_single_pca_raw(PC["pmhgv_hm"], sv5_d["mh_gv"])
        rw_h, mw_h = eval_single_pca_raw(PC["pw_hm"], sb_d["w2v_vec"])
        mcr = predict_ridge_np(sv5_d["mc_X"], mc_ridge) - sv5_d["mc_Y"]
        mcro = predict_ridge_np(sv5_d["mc_X"], mc_ridge_op) - sv5_d["mc_Y"]

        st_q = F.normalize(torch.cat([F.normalize(sd_d["v_static"], dim=-1), F.normalize(sd_d["a_static"], dim=-1)], dim=-1).to(device), dim=-1)
        knn_op = (1.0 - torch.topk(st_q @ st_open_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()
        knn_fl = (1.0 - torch.topk(st_q @ st_full_bank.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

        hcr, mcr_d, ar = CS["hm_cal_refs"], CS["mix_cal_refs"], CS["art25_cal_refs"]

        # 1. Old v5
        Sv_old = 0.55 * robust_z1(CS["rvh_hc"], rv_h) + 0.25 * robust_z2(CS["mvh_hc"], mv_h) + 0.20 * (0.6 * robust_z1(hcr["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(hcr["curv_p"], sd_d["curv_p"]))
        Sa_old = 0.65 * robust_z1(CS["rah_hc"], ra_h) + 0.20 * robust_z1(CS["rpah_hc"], rpa) + 0.15 * robust_z2(CS["mah_hc"], ma_h)
        Sc_old = 0.55 * robust_z1(CS["rjh_hc"], rj) + 0.25 * robust_z1(hcr["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(hcr["s_a2v"], ns_d["s_a2v"])
        S3_old = 0.50 * robust_z1(CS["rdh_hc"], rd_h) + 0.30 * robust_z1(CS["rj3_hc"], rj3) + 0.20 * robust_z1(hcr["s_d2a"], ns_d["s_d2a"])
        zp_old = 0.60 * robust_z1(CS["mcro_hc"][:, 0], mcro[:, 0]) + 0.40 * robust_z1(hcr["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_old = g_talk_q * softplus_np(0.70 * robust_z1(CS["rwh_hc"], rw_h) + 0.30 * robust_z2(CS["mwh_hc"], mw_h), 1.5)
        S_old_v5 = np.sqrt(
            softplus_np(Sv_old, 1.5)**2 + softplus_np(0.85 * Sa_old, 1.5)**2 + softplus_np(0.45 * Sc_old, 1.5)**2
            + softplus_np(0.55 * S3_old, 1.5)**2 + softplus_np(0.55 * zp_old, 1.5)**2 + (0.55 * zb2_old)**2
            + softplus_np(0.55 * robust_z1(CS["knn_open_hc"], knn_op), 1.5)**2
        )

        # FOV-Safe Macro Branches
        z_vis_fov = w_fov_q * (0.44 * robust_z1(CS["rvh_mc"], rv_h) + 0.18 * robust_z1(CS["rvo_mc"], rv_o) + 0.18 * robust_z2(CS["mvh_mc"], mv_h))
        z_vis_tmp = 0.14 * (0.6 * robust_z1(mcr_d["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(mcr_d["curv_p"], sd_d["curv_p"])) + 0.06 * robust_z1(mcr_d["s_v2v"], ns_d["s_v2v"])
        B_vis = z_vis_fov + z_vis_tmp
        B_aud = 0.52 * robust_z1(CS["rah_mc"], ra_h) + 0.20 * robust_z1(CS["rao_mc"], ra_o) + 0.16 * robust_z1(CS["rpah_mc"], rpa) + 0.12 * robust_z2(CS["mah_mc"], ma_h)
        B_crs = w_fov_q * (0.55 * robust_z1(CS["rjh_mc"], rj)) + 0.22 * robust_z1(mcr_d["s_v2a"], ns_d["s_v2a"]) + 0.15 * robust_z1(mcr_d["s_a2v"], ns_d["s_a2v"]) + 0.08 * robust_z1(mcr_d["av_sync1"], sd_d["av_sync"][:, 1].numpy())
        z_mc = 0.45 * robust_z1(CS["mcr_mc"][:, 0], mcr[:, 0]) + 0.35 * robust_z1(CS["mcr_mc"][:, 1], mcr[:, 1]) + 0.20 * robust_z1(CS["mcr_mc"][:, 2], mcr[:, 2])
        B_3d = w_fov_q * (
            0.55 * (0.45 * robust_z1(CS["rdh_mc"], rd_h) + 0.15 * robust_z1(CS["rdo_mc"], rd_o) + 0.25 * robust_z1(CS["rj3_mc"], rj3) + 0.15 * robust_z1(mcr_d["s_d2a"], ns_d["s_d2a"]))
            + 0.45 * z_mc
        )
        B_mh = 0.35 * robust_z1(mcr_d["sav_mh"], ns_d["sav_mh"]) + w_fov_q * (0.25 * robust_z1(CS["rmhgv_mc"], rmhgv) + 0.15 * robust_z2(CS["mmhgv_mc"], mmhgv)) + 0.15 * robust_z1(mcr_d["sv_mh"], ns_d["sv_mh"]) + 0.10 * robust_z1(mcr_d["ode_smooth"], ns_d["ode_smooth"])
        B_knn = w_fov_q * robust_z1(CS["knn_full_mc"], knn_fl)

        # `25 fps` Articulatory-Phonetic Branch (exact match to `p0_routeA_step1_dev_lock_v7.py`!)
        rk, mk = eval_single_pca_raw(PC["p_vkin25"], t25_d["vkin25_vec"])
        bs = t25_d["bio25_scalars"].numpy()
        z_sync25 = (
            0.45 * robust_z1(ar["avad25"], ns_d["avad25"])
            + 0.35 * robust_z1(ar["sync25_desync"], ns_d["sync25_desync"])
            + 0.20 * robust_z1(ar["sync25_peak_def"], ns_d["sync25_peak_def"])
        )
        z_w25 = 0.80 * robust_z1(ar["s_a2v_25"], ns_d["s_a2v_25"]) + 0.20 * robust_z1(ar["s_v2a_25"], ns_d["s_v2a_25"])
        z_kin25 = (
            0.52 * robust_z1(ar["rk25"], rk)
            + 0.18 * robust_z2(ar["mk25"], mk)
            + 0.12 * robust_z1(ar["nyq_j"], bs[:, 6] + bs[:, 7])
            + 0.10 * robust_z1(ar["sharp_def"], -bs[:, 4])
            + 0.08 * robust_z2(ar["blink_k"], bs[:, 5])
        )
        z_art_raw = 0.42 * z_w25 + 0.58 * z_kin25
        z_art_norm = robust_z1(ar["z_comp_cal"], z_art_raw)
        B_art25 = g_talk_q * 3.6 * np.tanh(softplus_np(z_art_norm - 0.55, beta=2.0) / 2.2)

        br = np.column_stack([
            softplus_np(B_vis, 1.5), softplus_np(B_aud, 1.5), softplus_np(B_crs, 1.5),
            softplus_np(B_3d, 1.5), softplus_np(B_mh, 1.5), softplus_np(B_knn, 1.5), B_art25,
        ])

        return {
            "1. Old v5 (Open-Cal Only, No TalkVid)": S_old_v5,
            "2. Macro-Only + TalkVid Calib (No 25fps Probe)": np.sqrt(((br * WT["w_macro_only"]) ** 2).sum(axis=-1)),
            "3. Standalone AVAD-25fps (Self-Sup 25Hz SyncNet)": z_sync25,
            "4. Ours v7-Mode A1 (Pure Real-Only w=1, NO kNN, 0-Fake!)": np.sqrt(((br * WT["w_A1_noknn"]) ** 2).sum(axis=-1)),
            "5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)": np.sqrt(((br * WT["w_A2_equal"]) ** 2).sum(axis=-1)),
            "6. Ours v7-Mode B  (MVAD-Dev Locked Weights)": np.sqrt(((br * WT["w_B"]) ** 2).sum(axis=-1)),
            "z_art_norm": z_art_norm,
            "g_talk": g_talk_q,
            "w_fov": w_fov_q,
            "Z_V3D_raw": np.sqrt(softplus_np(B_vis, 1.5)**2 + softplus_np(B_3d, 1.5)**2 + B_art25**2),
            "Z_AUD_raw": softplus_np(B_aud, 1.5),
            "step_vis": ns_d["step_vis"], "step_aud": ns_d["step_aud"],
            "step_cross": ns_d["step_cross"], "step_mh": ns_d["step_mh"], "step32_art": ns_d["step32_art"],
        }

    # 1. Held-out `TalkVid_test (300)`
    print("[Step 2/5] Scoring Held-Out `TalkVid_test` (300 pure real portraits)...", flush=True)
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        tv_m = (sp2 == "TalkVid")
        zv_tv_all, ast_tv_all, pa_tv_all = f["z_v"][tv_m], f["ast32"][tv_m], f["phys_aud"][tv_m]
    b_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    dev_c = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    tv_test_idx = dev_c["splits"]["tv_test_locked_offset"] - (len(dev_c["pa_all"]) - len(zv_tv_all))
    del dev_c
    sc_tv_test = score_v7_locked(
        zv_tv_all[tv_test_idx], ast_tv_all[tv_test_idx], pa_tv_all[tv_test_idx],
        {k: v[tv_test_idx] for k, v in b_tv_all.items()},
        {k: v[tv_test_idx] for k, v in art_tv_all.items()},
    )
    del zv_tv_all, ast_tv_all, pa_tv_all, b_tv_all, art_tv_all

    # 2. `Official MVAD-Test (1,616)` & `CRF=23 (996)`
    print("[Step 3/5] Scoring Locked `MVAD-Test (1,616)` & `MVAD-Test CRF=23 (996)`...", flush=True)
    def _load_mvad_v7(h5_p, ast_p, npz_p, art_d):
        with h5py.File(h5_p, "r") as f:
            zv, pa = f["z_v"][:], f["phys_aud"][:]
            y = f["label"][:].astype(np.int64)
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        return y, mods, srcs, score_v7_locked(zv, np.load(ast_p), pa, dict(np.load(npz_p)), art_d)

    y_std, mods_std, srcs_std, sc_std = _load_mvad_v7(
        f"{feat_dir}/test_mvad.h5", f"{feat_dir}/test_mvad_ast32.npy", f"{feat_dir}/test_mvad_surgical_dirB.npz", art_std
    )
    y_crf, mods_crf, srcs_crf, sc_crf = _load_mvad_v7(
        f"{feat_dir}/test_mvad_crf23.h5", f"{feat_dir}/test_mvad_crf23_ast32.npy", f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz", art_crf
    )

    # 3. `MVAD-Unseen-2026`
    print("[Step 4/5] Scoring External `MVAD-Unseen-2026` & `Official LAV-DF`...", flush=True)
    with h5py.File(f"{feat_dir}/cross_unseen2026_base.h5", "r") as f:
        zv_u, ast_u, pa_u = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    sc_u = score_v7_locked(zv_u, ast_u, pa_u, dict(np.load(f"{feat_dir}/cross_unseen2026_dirB.npz")), art_u)
    del zv_u, ast_u, pa_u
    y_u = np.array([it["label"] for it in unseen_items], dtype=np.int64)
    src_u = np.array([it["source"] for it in unseen_items])
    humo_real_m = (src_u == "HumoSet_Real")
    hunyuan_av_m = (src_u == "HunyuanAvatar")

    # 4. `Official LAV-DF`
    with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
        zv_l, ast_l, pa_l = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    sc_l = score_v7_locked(zv_l, ast_l, pa_l, dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz")), art_l)
    del zv_l, ast_l, pa_l
    y_lav = np.array([it["label"] for it in lav_items], dtype=np.int64)
    mods_lav = np.array([it["modality_type"] for it in lav_items])
    lav_real_first_win = np.array([int(np.where(parent_ids_np == vi)[0][0]) for vi in np.where(y_lav == 0)[0]], dtype=np.int64)

    print(
        f"  [Mean w_fov Observability Check] MVAD_UGC={sc_std['w_fov'][y_std==0].mean():.3f} | "
        f"TalkVid_test={sc_tv_test['w_fov'].mean():.3f} | HumoSet_Real={sc_u['w_fov'][humo_real_m].mean():.3f} | "
        f"LAV-DF_Real(224x224)={sc_l['w_fov'][lav_real_first_win].mean():.3f}",
        flush=True,
    )

    methods = [
        "1. Old v5 (Open-Cal Only, No TalkVid)",
        "2. Macro-Only + TalkVid Calib (No 25fps Probe)",
        "3. Standalone AVAD-25fps (Self-Sup 25Hz SyncNet)",
        "4. Ours v7-Mode A1 (Pure Real-Only w=1, NO kNN, 0-Fake!)",
        "5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)",
        "6. Ours v7-Mode B  (MVAD-Dev Locked Weights)",
    ]

    report = {
        "anti_leakage_manifest": {
            "locked_bundle_sha256": actual_sha256,
            "locked_timestamp_utc": manifest["locked_timestamp_utc"],
            "dev_summary": manifest["dev_summary"],
        },
        "table_1_pure_real_portrait_fpr": {},
        "table_2_homologous_portrait_vs_fr_avatars": {},
        "table_3_mvad_official_and_crf23": {},
        "table_4_external_cross_benchmarks": {},
    }

    # --- TABLE 1: Pure Real-Portrait False Positive Rate (`FPR@5%`) ---
    fpr_rows = []
    mvad_real_m = (y_std == 0)
    for mk in methods:
        tau95 = float(WT["taus"][mk])
        s_ugc = sc_std[mk][mvad_real_m]
        s_tv = sc_tv_test[mk]
        s_hm = sc_u[mk][humo_real_m]
        s_lv = sc_l[mk][lav_real_first_win]
        s_p660 = np.concatenate([s_tv, s_hm, s_lv])

        f_u = float((s_ugc > tau95).mean() * 100.0)
        f_t = float((s_tv > tau95).mean() * 100.0)
        f_h = float((s_hm > tau95).mean() * 100.0)
        f_l = float((s_lv > tau95).mean() * 100.0)
        f_all = float((s_p660 > tau95).mean() * 100.0)

        report["table_1_pure_real_portrait_fpr"][mk] = {
            "tau95": round(tau95, 4),
            "mvad_ugc_500_fpr": round(f_u, 2),
            "talkvid_test_300_fpr": round(f_t, 2),
            "humoset_real_200_fpr": round(f_h, 2),
            "lavdf_real_160_fpr": round(f_l, 2),
            "pooled_660_portraits_fpr": round(f_all, 2),
        }
        fpr_rows.append([mk, f"{tau95:.3f}", f"{f_u:.1f}%", f"{f_t:.1f}%", f"{f_h:.1f}%", f"{f_l:.1f}%", f"{f_all:.2f}%"])

    print("\n==================== [v7 TABLE 1: Pure Real-Portrait False Positive Rate at Fixed 5% Nominal Threshold] ====================", flush=True)
    print(tabulate(
        fpr_rows,
        headers=["Method", "tau_0.95", "MVAD UGC (500)", "TalkVid_test (300)", "HumoSet_Real (200)", "LAV-DF_Real (160)", "All 660 Real Portraits"],
        tablefmt="github",
    ), flush=True)

    # --- TABLE 2: Controlled Homologous `Pure Real Portraits vs. F-R Synthetic Avatars` ---
    fr_std_m = (mods_std == "fake_real")
    ka_m = (srcs_std == "KlingAvatar")
    w21_m = (srcs_std == "Wan2.1_A2V")
    lav_fr_first_win = np.array([int(np.where(parent_ids_np == vi)[0][0]) for vi in np.where(mods_lav == "fake_real")[0]], dtype=np.int64)

    hom_rows = []
    for mk in methods + ["z_art_norm"]:
        lbl_mk = "   -> [25fps Articulatory Probe z_art25 Alone]" if mk == "z_art_norm" else mk
        s_tv = sc_tv_test[mk]
        s_hm = sc_u[mk][humo_real_m]
        s_lv = sc_l[mk][lav_real_first_win]
        s_p660 = np.concatenate([s_tv, s_hm, s_lv])

        s_fr240 = sc_std[mk][fr_std_m]
        s_ka120 = sc_std[mk][ka_m]
        s_w21_120 = sc_std[mk][w21_m]
        s_hy22 = sc_u[mk][hunyuan_av_m]
        s_fr262 = np.concatenate([s_fr240, s_hy22])

        m_tv_fr = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(240)], np.r_[s_tv, s_fr240])
        m_tv_ka = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(int(ka_m.sum()))], np.r_[s_tv, s_ka120])
        m_tv_w21 = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(int(w21_m.sum()))], np.r_[s_tv, s_w21_120])
        m_hm_fr = full_metrics_with_ci(np.r_[np.zeros(200), np.ones(240)], np.r_[s_hm, s_fr240])
        m_hm_hy = full_metrics_with_ci(np.r_[np.zeros(200), np.ones(int(hunyuan_av_m.sum()))], np.r_[s_hm, s_hy22])
        m_lv_fr = full_metrics_with_ci(np.r_[np.zeros(160), np.ones(240)], np.r_[s_lv, s_fr240])
        m_all_hom = full_metrics_with_ci(np.r_[np.zeros(660), np.ones(len(s_fr262))], np.r_[s_p660, s_fr262])

        report["table_2_homologous_portrait_vs_fr_avatars"][lbl_mk] = {
            "talkvid300_vs_mvad_fr240": m_tv_fr,
            "talkvid300_vs_klingavatar120": m_tv_ka,
            "talkvid300_vs_wan21_120": m_tv_w21,
            "humoset200_vs_mvad_fr240": m_hm_fr,
            "humoset200_vs_hunyuan22": m_hm_hy,
            "lavdf160_vs_mvad_fr240": m_lv_fr,
            "pooled_660_portraits_vs_262_avatars": m_all_hom,
        }
        hom_rows.append([
            lbl_mk,
            f"{m_tv_fr['auroc']:.2f} [{m_tv_fr['ci95'][0]:.1f},{m_tv_fr['ci95'][1]:.1f}]",
            f"{m_tv_ka['auroc']:.2f}% / {m_tv_w21['auroc']:.2f}%",
            f"{m_hm_fr['auroc']:.2f}%",
            f"{m_hm_hy['auroc']:.2f}%",
            f"{m_lv_fr['auroc']:.2f}%",
            f"{m_all_hom['auroc']:.2f} [{m_all_hom['ci95'][0]:.1f},{m_all_hom['ci95'][1]:.1f}]",
        ])

    print("\n==================== [v7 TABLE 2: Homologous Pure Real Portraits vs. F-R Synthetic Avatars (AUROC %)] ====================", flush=True)
    print(tabulate(
        hom_rows,
        headers=["Method", "TalkVid(300) vs F-R(240)", "KlingAv / Wan2.1_A2V", "HumoReal(200) vs F-R", "HumoReal vs HunyuanAv", "LAV-DF_Real vs F-R", "All-660 Real vs All-262 F-R"],
        tablefmt="github",
    ), flush=True)

    # --- TABLE 3: Locked `Official MVAD-Test (1,616)` & `Codec-Matched CRF=23 (996)` ---
    k_A2 = "5. Ours v7-Mode A2 (Pure Real-Only w=1, +FullBank kNN, 0-Fake!)"
    k_B = "6. Ours v7-Mode B  (MVAD-Dev Locked Weights)"
    for tag, (yb, mb, sb, sc_b) in [("official_mvad_1616", (y_std, mods_std, srcs_std, sc_std)), ("crf23_mvad_996", (y_crf, mods_crf, srcs_crf, sc_crf))]:
        rm = (yb == 0)
        quads = [
            ("Overall", np.ones_like(yb, dtype=bool)),
            ("F-F", rm | (mb == "fake_fake")),
            ("R-F", rm | (mb == "real_fake")),
            ("F-R", rm | (mb == "fake_real")),
        ]
        m_rows = []
        sec = {"methods": {}, "per_generator_mode_A2": {}, "per_generator_mode_B": {}}
        for mk in methods:
            vec = sc_b[mk]
            sec["methods"][mk] = {}
            r = [mk]
            for ql, qm in quads:
                res = full_metrics_with_ci(yb[qm], vec[qm])
                sec["methods"][mk][ql] = res
                r.append(f"{res['auroc']:.2f} [{res['ci95'][0]:.1f},{res['ci95'][1]:.1f}]")
            r.append(f"{sec['methods'][mk]['Overall']['tpr_at_5fpr']:.2f}%")
            m_rows.append(r)
        print(f"\n==================== [v7 TABLE 3 ({tag}): One-Shot Locked Blind Test] ====================", flush=True)
        print(tabulate(m_rows, headers=["Method", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)", "TPR@5%FPR"], tablefmt="github"), flush=True)

        g_rows = []
        for g in sorted(set(sb[~rm])):
            gm = rm | (sb == g)
            ra2 = full_metrics_with_ci(yb[gm], sc_b[k_A2][gm])
            rb = full_metrics_with_ci(yb[gm], sc_b[k_B][gm])
            sec["per_generator_mode_A2"][g] = ra2
            sec["per_generator_mode_B"][g] = rb
            g_rows.append([g, str(mb[sb == g][0]), int((sb == g).sum()), f"{ra2['auroc']:.2f}%", f"{rb['auroc']:.2f} [{rb['ci95'][0]:.1f},{rb['ci95'][1]:.1f}]"])
        print(f"--- Per-Generator Breakdown ({tag}) ---", flush=True)
        print(tabulate(g_rows, headers=["Generator", "Quadrant", "N_Fake", "v7-Mode A2 (w=1)", "v7-Mode B (Dev Locked)"], tablefmt="github"), flush=True)
        report["table_3_mvad_official_and_crf23"][tag] = sec

    # --- TABLE 4: External Cross-Benchmarks (`MVAD-Unseen-2026` & `Official LAV-DF` Video + Localization) ---
    k_A1 = "4. Ours v7-Mode A1 (Pure Real-Only w=1, NO kNN, 0-Fake!)"
    f_u_m = (y_u == 1)
    y_u_open = np.r_[np.zeros(int((y_u == 0).sum()) + int((y_std == 0).sum()), dtype=np.int64), np.ones(int(f_u_m.sum()), dtype=np.int64)]
    unseen_res = {}
    for mk in [k_A1, k_A2, k_B]:
        su = np.r_[sc_u[mk][y_u == 0], sc_std[mk][y_std == 0], sc_u[mk][f_u_m]]
        unseen_res[mk] = full_metrics_with_ci(y_u_open, su)
    print(
        f"\n[External MVAD-Unseen-2026 (1,122 clips)] Mode A1={unseen_res[k_A1]['auroc']:.2f}% | "
        f"Mode A2={unseen_res[k_A2]['auroc']:.2f}% | Mode B={unseen_res[k_B]['auroc']:.2f}%",
        flush=True,
    )

    # LAV-DF video-level & `125ms` localization (including 25fps articulatory step curve!)
    svc = (sc_l["step_vis"] - CS["step_vis_cal"].mean()) / (CS["step_vis_cal"].std() + 1e-4)
    sac = (sc_l["step_aud"] - CS["step_aud_cal"].mean()) / (CS["step_aud_cal"].std() + 1e-4)
    scc = (sc_l["step_cross"] - CS["step_cross_cal"].mean()) / (CS["step_cross_cal"].std() + 1e-4)
    smc = (sc_l["step_mh"] - CS["step_mh_cal"].mean()) / (CS["step_mh_cal"].std() + 1e-4)
    s25c = (sc_l["step32_art"] - CS["step32_art_cal"].mean()) / (CS["step32_art_cal"].std() + 1e-4)
    step_tot = 0.22 * svc + 0.25 * sac + 0.16 * scc + 0.15 * smc + 0.22 * (sc_l["g_talk"][:, None] * s25c)

    cal_step_tot = (
        0.25 * (CS["step_vis_cal"] - CS["step_vis_cal"].mean()) / (CS["step_vis_cal"].std() + 1e-4)
        + 0.30 * (CS["step_aud_cal"] - CS["step_aud_cal"].mean()) / (CS["step_aud_cal"].std() + 1e-4)
        + 0.25 * (CS["step_cross_cal"] - CS["step_cross_cal"].mean()) / (CS["step_cross_cal"].std() + 1e-4)
        + 0.20 * (CS["step_mh_cal"] - CS["step_mh_cal"].mean()) / (CS["step_mh_cal"].std() + 1e-4)
    )
    z_spike = robust_z1(
        np.percentile(cal_step_tot, 94, axis=-1) - np.percentile(cal_step_tot, 25, axis=-1),
        np.percentile(step_tot, 94, axis=-1) - np.percentile(step_tot, 25, axis=-1),
    )

    lav_res = {}
    for mk in [k_A1, k_A2, k_B]:
        s_vid = np.array([float((sc_l[mk] + 0.45 * softplus_np(z_spike, 1.5))[parent_ids_np == vi].max()) for vi in range(len(lav_items))])
        rm_l = (y_lav == 0)
        lav_res[mk] = {
            ql: full_metrics_with_ci(y_lav[qm], s_vid[qm])
            for ql, qm in [
                ("Overall", np.ones_like(y_lav, dtype=bool)),
                ("F-F", rm_l | (mods_lav == "fake_fake")),
                ("R-F", rm_l | (mods_lav == "real_fake")),
                ("F-R", rm_l | (mods_lav == "fake_real")),
            ]
        }

    gt_steps_all, pred_steps_v7 = [], []
    for w_i, wit in enumerate(win_items):
        if wit["label"] == 0 or not wit["fake_periods"]:
            continue
        w0 = float(wit["win_start"])
        m_gt = np.zeros(32, dtype=np.int64)
        for seg in wit["fake_periods"]:
            ts, te_s = float(seg[0]), float(seg[1])
            for ti in range(32):
                t_mid = w0 + (ti + 0.5) * (4.0 / 32.0)
                if (ts - 0.125) <= t_mid <= (te_s + 0.125):
                    m_gt[ti] = 1
        if 2 <= int(m_gt.sum()) <= 28:
            sm_c = np.convolve(np.pad(step_tot[w_i], (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
            gt_steps_all.append(m_gt)
            pred_steps_v7.append((sm_c - sm_c.mean()) / (sm_c.std() + 1e-4))
    f_auc, f_lo, f_hi = bootstrap_auroc_ci(np.concatenate(gt_steps_all), np.concatenate(pred_steps_v7), n_boot=500)

    print(
        f"[External Official LAV-DF (640 videos)] Mode A2 Video={lav_res[k_A2]['Overall']['auroc']:.2f}% "
        f"(F-F={lav_res[k_A2]['F-F']['auroc']:.2f}%, R-F={lav_res[k_A2]['R-F']['auroc']:.2f}%, F-R={lav_res[k_A2]['F-R']['auroc']:.2f}%) | "
        f"Mode B Video={lav_res[k_B]['Overall']['auroc']:.2f}% | 125ms Frame AUROC={f_auc:.2f}% [{f_lo:.1f},{f_hi:.1f}]",
        flush=True,
    )
    report["table_4_external_cross_benchmarks"] = {
        "unseen2026": unseen_res,
        "lavdf_video": lav_res,
        "lavdf_frame_localization": {"auroc": round(f_auc, 2), "ci95": [round(f_lo, 2), round(f_hi, 2)]},
    }

    out_json = os.path.join(root, "results", "p0_routeA_v7_complete_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[COMPLETED ONE-SHOT BLIND v7 EVALUATION in {time.time()-t0:.1f}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
