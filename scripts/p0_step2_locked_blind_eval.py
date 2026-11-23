# -*- coding: utf-8 -*-
"""P0 Step-2: Single-Pass Locked Blind Evaluation (`locked_v6_dev_bundle.pt` Read-Only!).

Cryptographically verifies SHA-256 of `locked_v6_dev_bundle.pt` against `p0_step1_locked_dev_manifest.json`
BEFORE opening any test file. Performs ZERO `.fit()`, ZERO hyperparameter selection, and ZERO weight updates!

Evaluates in ONE single locked pass:
  1. Controlled Pure Real-Portrait False Positive Rate (`FPR@5%` at fixed real-calibration 95th percentile `tau95`
     AND theoretical `Phi^-1(0.95) = 1.6449`) across FOUR authentic real corpora (`1,160` locked real clips):
       - `Held-Out TalkVid_test` (`N = 300`, `tv_perm[:300]` — pure authentic talking-head portraits)
       - `External HumoSet_Real` (`N = 200` — pure authentic tripod-mounted talking-head portraits)
       - `External LAV-DF_Real`  (`N = 160` — pure authentic speech portraits, 4.0s clip)
       - `Official MVAD_Real`    (`N = 500` — authentic open-world UGC videos)
  2. Controlled Homologous `Pure Real Portraits vs. F-R Synthetic Avatars` Benchmark (solves M3 "Portrait Detector" critique):
       - `TalkVid_test (300)` vs. `MVAD-Test F-R (240 = KlingAvatar 120 + Wan 2.1 A2V 120)`
       - `External HumoSet_Real (200)` vs. `MVAD-Test F-R (240)` & vs. `HunyuanAvatar (22)`
       - `External LAV-DF_Real (160)` vs. `MVAD-Test F-R (240)`
       - `All 660 Pure Real Portraits` vs. `All 262 Synthetic F-R Avatars`
  3. Reviewer Rebuttal Q3 Controlled Ablation (`No TalkVid` vs. `TalkVid Calib-Only` vs. `Naive Global Pool` vs. `Ours v6 A1/A2/B`)
  4. Locked One-Shot Evaluation on `Official MVAD-Test (1,616)`, `Codec-Matched CRF=23 (996)`, `MVAD-Unseen-2026 (1,122)`,
     `Official LAV-DF (640 videos)`, and Standalone `Self-Supervised AVAD/SyncNet` Baseline!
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_step1b_dev_architecture_design import (
    PortraitCrossModalWorldNet,
    extract_appearance_free_portrait_kinematics,
)
from scripts.p0_step1c_dev_full_v6 import build_scene_context_C
from scripts.p0_step1d_dev_final_check import SelfSupervisedAVSyncNet, build_unfolded_sync_inputs
from scripts.p0_test_quantile_routing_dev import forward_v3_batch_with_steps, pit_gaussianize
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


def full_metrics_with_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000) -> Dict:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    auc, lo, hi = fast_bootstrap_auroc_ci(y, s, n_boot=n_boot, seed=42)
    bm = compute_binary_metrics(y, s)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tps = np.r_[0, np.cumsum(ys)] / max(float((y == 1).sum()), 1.0)
    fps = np.r_[0, np.arange(1, len(ys) + 1) - np.cumsum(ys)] / max(float((y == 0).sum()), 1.0)
    fnr = 1.0 - tps
    eer_i = int(np.argmin(np.abs(fps - fnr)))
    eer = 50.0 * float(fps[eer_i] + fnr[eer_i])
    i5 = max(0, int(np.searchsorted(fps, 0.05, side="right")) - 1)
    tpr5 = 100.0 * float(tps[i5])
    return {
        "auroc": round(float(auc), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "ap": round(float(bm["ap"]), 2),
        "fpr95": round(float(bm["fpr95"]), 2),
        "eer": round(eer, 2),
        "tpr_at_5fpr": round(tpr5, 2),
    }


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    ckpt_dir = os.path.join(root, "checkpoints", "v6_p0_regime_cond")
    device = torch.device("cuda:0")

    # =========================================================================
    # 1. Cryptographic Anti-Leakage Lock Check (M1 Proof!)
    # =========================================================================
    manifest_path = os.path.join(root, "results", "p0_step1_locked_dev_manifest.json")
    bundle_path = os.path.join(ckpt_dir, "locked_v6_dev_bundle.pt")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    actual_sha256 = hashlib.sha256(open(bundle_path, "rb").read()).hexdigest()
    assert actual_sha256 == manifest["locked_bundle_sha256"], "FATAL: Locked Dev Bundle SHA-256 mismatch!"
    print("==========================================================================", flush=True)
    print(f"[ANTI-LEAKAGE VERIFIED] Locked Dev Bundle SHA-256 = {actual_sha256[:24]}...", flush=True)
    print(f"  Locked at {manifest['locked_timestamp_utc']} with {manifest['test_files_touched_during_dev']} test files touched!", flush=True)
    print("==========================================================================", flush=True)

    B = torch.load(bundle_path, map_location="cpu", weights_only=False)
    pca_dg, dom_r = B["pca_dg"], B["dom_r"]
    W = B["whiteners"]
    PC = {k_pca: {kk: vv.to(device) for kk, vv in v_pca.items()} for k_pca, v_pca in B["pcas"].items()}
    CS = B["cal_scalars"]
    WP = B["weights_and_pit_refs"]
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
    mu_pvk, sd_pvk, P_pvk = [t.to(device) for t in W["pvk"]]
    mu_pdk, sd_pdk, P_pdk = [t.to(device) for t in W["pdk"]]
    mu_pak, sd_pak, P_pak = [t.to(device) for t in W["pak"]]
    xd3_mu, xd3_sd = W["xd3"]
    xa5_mu, xa5_sd = W["xa5"]
    xa50_p_mu, xa50_p_sd = W["xa50_p"]

    # Load all frozen neural world checkpoints in `.eval()` mode
    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(f"{root}/checkpoints/v3_phase2_dirA_dirC/causal_av_jepa_v3_openworld.pt", map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(f"{root}/checkpoints/v4_surgical_dirB/surgical_dual_probe_v4.pt", map_location=device))
    probe_net.eval()

    mh_model = MultiHorizonCausalAVJEPA(v_dim=128, a_dim=128, d3d_dim=64, latent_dim=256).to(device)
    mh_model.load_state_dict(torch.load(f"{root}/checkpoints/v5_priority2_mc3d_mh/multihorizon_av_jepa_v5.pt", map_location=device))
    mh_model.eval()

    port_net = PortraitCrossModalWorldNet(v_kin_dim=96, d_kin_dim=64, a_kin_dim=64, a50_in=72, lat_dim=192).to(device)
    port_net.load_state_dict(torch.load(f"{ckpt_dir}/portrait_world_net_v6.pt", map_location=device))
    port_net.eval()

    sync_ckpt = torch.load(f"{ckpt_dir}/selfsup_av_syncnet_v6.pt", map_location="cpu", weights_only=False)
    sync_net = SelfSupervisedAVSyncNet(v_in=186, a_in=504, dim=128).to(device)
    sync_net.load_state_dict(sync_ckpt["state_dict"])
    sync_net.eval()
    sv_mu, sv_sd = sync_ckpt["sv_mu"].cpu(), sync_ckpt["sv_sd"].cpu()
    sa_mu, sa_sd = sync_ckpt["sa_mu"].cpu(), sync_ckpt["sa_sd"].cpu()

    @torch.no_grad()
    def score_dataset_locked(zv_np: np.ndarray, ast_np: np.ndarray, pa_np: np.ndarray, b_pack: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        sd_d = extract_rich_world_features(zv_np, ast_np, pa_np)
        sb_d = build_surgical_dirB_tensors(zv_np, ast_np, pa_np, b_pack)
        sv5_d = extract_mc3d_and_multihorizon_v5(zv_np, ast_np, pa_np, b_pack)
        pk_d = extract_appearance_free_portrait_kinematics(zv_np, b_pack, pa_np)

        C_q, _ = build_scene_context_C({"d_grid": b_pack["d_grid"]}, sv5_d, pa_np, pca_dg)
        p_port_q = np.clip(predict_ridge_np(C_q, dom_r).squeeze(-1), 0.0, 1.0).astype(np.float32)

        acc: Dict[str, List[np.ndarray]] = {}
        def _p(k, v): acc.setdefault(k, []).append(v)
        xv_s, xa_s = build_unfolded_sync_inputs(pk_d)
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

            xap = ((pk_d["xa50"][i:i+64] - xa50_p_mu) / xa50_p_sd).to(device)
            yvp = apply_whitener(pk_d["yv_seq"][i:i+64].to(device), mu_pvk, sd_pvk, P_pvk)
            ydp = apply_whitener(pk_d["yd_seq"][i:i+64].to(device), mu_pdk, sd_pdk, P_pdk)
            yap = apply_whitener(pk_d["ya_seq"][i:i+64].to(device), mu_pak, sd_pak, P_pak)
            op = port_net(xap, yvp, ydp, yap)
            _p("s_port_pred", op["s_port_pred"].cpu().numpy())

            ms = sync_net.infer_avad_sync_metrics(
                ((xv_s[i:i+64] - sv_mu) / sv_sd).to(device),
                ((xa_s[i:i+64] - sa_mu) / sa_sd).to(device),
            )
            _p("avad", ms["avad_desync"].cpu().numpy())
            _p("sync_desync", ms["sync_desync"].cpu().numpy())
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

        ocr, mcr_d, pcr = CS["open_cal_refs"], CS["mix_cal_refs"], CS["port_cal_refs"]

        # 1. Old v5
        Sv_old = 0.55 * robust_z1(CS["rvh_c"], rv_h) + 0.25 * robust_z2(CS["mvh_c"], mv_h) + 0.20 * (0.6 * robust_z1(ocr["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(ocr["curv_p"], sd_d["curv_p"]))
        Sa_old = 0.65 * robust_z1(CS["rah_c"], ra_h) + 0.20 * robust_z1(CS["rpah_c"], rpa) + 0.15 * robust_z2(CS["mah_c"], ma_h)
        Sc_old = 0.55 * robust_z1(CS["rjh_c"], rj) + 0.25 * robust_z1(ocr["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(ocr["s_a2v"], ns_d["s_a2v"])
        S3_old = 0.50 * robust_z1(CS["rdh_c"], rd_h) + 0.30 * robust_z1(CS["rj3_c"], rj3) + 0.20 * robust_z1(ocr["s_d2a"], ns_d["s_d2a"])
        zp_old = 0.60 * robust_z1(CS["mcro_c"][:, 0], mcro[:, 0]) + 0.40 * robust_z1(ocr["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_old = p_port_q * softplus_np(0.70 * robust_z1(CS["rwh_c"], rw_h) + 0.30 * robust_z2(CS["mwh_c"], mw_h), 1.5)
        S_old_v5 = np.sqrt(
            softplus_np(Sv_old, 1.5)**2 + softplus_np(0.85 * Sa_old, 1.5)**2 + softplus_np(0.45 * Sc_old, 1.5)**2
            + softplus_np(0.55 * S3_old, 1.5)**2 + softplus_np(0.55 * zp_old, 1.5)**2 + (0.55 * zb2_old)**2
            + softplus_np(0.55 * robust_z1(CS["knn_open_hc"], knn_op), 1.5)**2
        )

        # 2. Reviewer Q3 (TalkVid in Unconditioned Calib-Only)
        Sv_q3 = 0.55 * robust_z1(CS["rvh_mc"], rv_h) + 0.25 * robust_z2(CS["mvh_mc"], mv_h) + 0.20 * (0.6 * robust_z1(mcr_d["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(mcr_d["curv_p"], sd_d["curv_p"]))
        Sa_q3 = 0.65 * robust_z1(CS["rah_mc"], ra_h) + 0.20 * robust_z1(CS["rpah_mc"], rpa) + 0.15 * robust_z2(CS["mah_mc"], ma_h)
        Sc_q3 = 0.55 * robust_z1(CS["rjh_mc"], rj) + 0.25 * robust_z1(mcr_d["s_v2a"], ns_d["s_v2a"]) + 0.20 * robust_z1(mcr_d["s_a2v"], ns_d["s_a2v"])
        S3_q3 = 0.50 * robust_z1(CS["rdh_mc"], rd_h) + 0.30 * robust_z1(CS["rj3_mc"], rj3) + 0.20 * robust_z1(mcr_d["s_d2a"], ns_d["s_d2a"])
        zp_q3 = 0.60 * robust_z1(CS["mcro_mc"][:, 0], mcro[:, 0]) + 0.40 * robust_z1(mcr_d["par_unc"], -sb_d["d_av_sync"][:, 12].numpy())
        zb2_q3 = p_port_q * softplus_np(0.70 * robust_z1(CS["rwh_mc"], rw_h) + 0.30 * robust_z2(CS["mwh_mc"], mw_h), 1.5)
        S_rev_q3 = np.sqrt(
            softplus_np(Sv_q3, 1.5)**2 + softplus_np(0.85 * Sa_q3, 1.5)**2 + softplus_np(0.45 * Sc_q3, 1.5)**2
            + softplus_np(0.55 * S3_q3, 1.5)**2 + softplus_np(0.55 * zp_q3, 1.5)**2 + (0.55 * zb2_q3)**2
            + softplus_np(0.55 * robust_z1(CS["knn_open_mc"], knn_op), 1.5)**2
        )

        # 3. Naive Global Pool
        rvm, mvm = eval_single_pca_raw(PC["pv_mix"], sd_d["v_vec"])
        ram, mam = eval_single_pca_raw(PC["pa_mix"], sd_d["a_vec"])
        rdm, _ = eval_single_pca_raw(PC["pd_mix"], sb_d["d_lat_vec"])
        S_naive_pool = np.sqrt(
            softplus_np(0.70 * robust_z1(CS["rvm_mc"], rvm) + 0.30 * robust_z2(CS["mvm_mc"], mvm), 1.5)**2
            + softplus_np(0.75 * robust_z1(CS["ram_mc"], ram) + 0.25 * robust_z2(CS["mam_mc"], mam), 1.5)**2
            + softplus_np(0.55 * robust_z1(CS["rdm_mc"], rdm), 1.5)**2
            + softplus_np(0.55 * robust_z1(CS["knn_full_mc"], knn_fl), 1.5)**2
        )

        # 4/5/6. Causal AV-JEPA v6 PIT Dual-Regime
        B_vis = 0.44 * robust_z1(CS["rvh_c"], rv_h) + 0.18 * robust_z1(CS["rvo_c"], rv_o) + 0.18 * robust_z2(CS["mvh_c"], mv_h) + 0.14 * (
            0.6 * robust_z1(ocr["curv_g"], sd_d["curv_g"]) + 0.4 * robust_z1(ocr["curv_p"], sd_d["curv_p"])
        ) + 0.06 * robust_z1(ocr["s_v2v"], ns_d["s_v2v"])
        B_aud = 0.52 * robust_z1(CS["rah_c"], ra_h) + 0.20 * robust_z1(CS["rao_c"], ra_o) + 0.16 * robust_z1(CS["rpah_c"], rpa) + 0.12 * robust_z2(CS["mah_c"], ma_h)
        B_crs = 0.55 * robust_z1(CS["rjh_c"], rj) + 0.22 * robust_z1(ocr["s_v2a"], ns_d["s_v2a"]) + 0.15 * robust_z1(
            ocr["s_a2v"], ns_d["s_a2v"]
        ) + 0.08 * robust_z1(ocr["av_sync1"], sd_d["av_sync"][:, 1].numpy())
        z_mc = 0.45 * robust_z1(CS["mcr_c"][:, 0], mcr[:, 0]) + 0.35 * robust_z1(CS["mcr_c"][:, 1], mcr[:, 1]) + 0.20 * robust_z1(CS["mcr_c"][:, 2], mcr[:, 2])
        B_3d = 0.55 * (0.45 * robust_z1(CS["rdh_c"], rd_h) + 0.15 * robust_z1(CS["rdo_c"], rd_o) + 0.25 * robust_z1(CS["rj3_c"], rj3) + 0.15 * robust_z1(ocr["s_d2a"], ns_d["s_d2a"])) + 0.45 * z_mc
        B_mh = 0.35 * robust_z1(ocr["sav_mh"], ns_d["sav_mh"]) + 0.25 * robust_z1(CS["rmhgv_c"], rmhgv) + 0.15 * robust_z2(CS["mmhgv_c"], mmhgv) + 0.15 * robust_z1(ocr["sv_mh"], ns_d["sv_mh"]) + 0.10 * robust_z1(ocr["ode_smooth"], ns_d["ode_smooth"])
        B_knn_o = robust_z1(CS["knn_full_hc"], knn_fl)

        open_br = np.column_stack([
            softplus_np(B_vis, 1.5), softplus_np(B_aud, 1.5), softplus_np(B_crs, 1.5),
            softplus_np(B_3d, 1.5), softplus_np(B_mh, 1.5), softplus_np(B_knn_o, 1.5),
        ])

        rdk, mdk = eval_single_pca_raw(PC["p_dkin_port"], pk_d["d_kin_vec"])
        rvk, _ = eval_single_pca_raw(PC["p_vkin_port"], pk_d["v_kin_vec"])
        rap, map_v = eval_single_pca_raw(PC["p_aud_port"], sd_d["a_vec"])
        rpap, _ = eval_single_pca_raw(PC["p_pa_port"], sd_d["pa_vec"])

        Bp_kin3d = (
            0.46 * robust_z1(CS["rdk_pc"], rdk)
            + 0.15 * robust_z2(CS["mdk_pc"], mdk)
            + 0.15 * robust_z1(CS["rvk_pc"], rvk)
            + 0.12 * robust_z1(pcr["periph_freeze"], -sb_d["bio_50hz"][:, 14].numpy())
            + 0.12 * (0.5 * robust_z1(pcr["avad"], ns_d["avad"]) + 0.5 * robust_z1(pcr["s_port_pred"], ns_d["s_port_pred"]))
        )
        Bp_aud = 0.72 * robust_z1(CS["rap_pc"], rap) + 0.16 * robust_z1(CS["rpap_pc"], rpap) + 0.12 * robust_z2(CS["map_pc"], map_v)
        Bp_crs = 0.45 * robust_z1(pcr["sav_mh"], ns_d["sav_mh"]) + 0.30 * robust_z1(pcr["s_v2a"], ns_d["s_v2a"]) + 0.25 * robust_z1(pcr["s_a2v"], ns_d["s_a2v"])
        Bp_knn = robust_z1(CS["knn_full_pc"], knn_fl)

        port_br = np.column_stack([
            softplus_np(Bp_kin3d, 1.5), softplus_np(Bp_aud, 1.5), softplus_np(Bp_crs, 1.5), softplus_np(Bp_knn, 1.5),
        ])

        def _pit_eval(wo, wp, ro, rp):
            so = np.sqrt(((open_br * wo[None, :]) ** 2).sum(axis=-1))
            sp = np.sqrt(((port_br * wp[None, :]) ** 2).sum(axis=-1))
            return np.where(p_port_q >= WP["gamma_port"], pit_gaussianize(rp, sp), pit_gaussianize(ro, so))

        S_v6_A1 = _pit_eval(WP["wo_A1"], WP["wp_A1"], WP["ref_o_A1"], WP["ref_p_A1"])
        S_v6_A2 = _pit_eval(WP["wo_A2"], WP["wp_A2"], WP["ref_o_A2"], WP["ref_p_A2"])
        S_v6_B = _pit_eval(WP["wo_B"], WP["wp_B"], WP["ref_o_B"], WP["ref_p_B"])
        S_avad_alone = robust_z1(pcr["avad"], ns_d["avad"])

        return {
            "1. Old v5 (Open-Cal Only, No TalkVid)": S_old_v5,
            "2. Reviewer Q3 (TalkVid in Uncond. Calib-Only)": S_rev_q3,
            "3. Naive Global Pool (+TalkVid Uncond. Fit+Cal)": S_naive_pool,
            "4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)": S_v6_A1,
            "5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)": S_v6_A2,
            "6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)": S_v6_B,
            "AVAD_SyncNet_SelfSup": S_avad_alone,
            "p_port": p_port_q,
            "step_vis": ns_d["step_vis"], "step_aud": ns_d["step_aud"],
            "step_cross": ns_d["step_cross"], "step_mh": ns_d["step_mh"],
        }

    # =========================================================================
    # 2. Load & Score Held-Out Test Benchmarks ONCE!
    # =========================================================================
    print("[1/4] Scoring Held-Out `TalkVid_test` (300 pure real portraits, tv_perm[:300])...", flush=True)
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        tv_m = (sp2 == "TalkVid")
        zv_tv_all, ast_tv_all, pa_tv_all = f["z_v"][tv_m], f["ast32"][tv_m], f["phys_aud"][tv_m]
    b_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    rng = np.random.default_rng(3072)
    _ = rng.permutation(10)  # Wait: match exact seed sequence from `p0_test_quantile_routing_dev.py`!
    # IMPORTANT: In `p0_test_quantile_routing_dev.py`, `rng = np.random.default_rng(3072)` called:
    #   1. `vg_p = rng.permutation(np.where(s1 == "VGGSound")[0])`
    #   2. `hm_p = rng.permutation(1500)`
    #   3. `tv_p = rng.permutation(len(zv_tv))`
    # Let's load exact `tv_test` indices from `p0_dev_only_extracted_v6_cache.pt` (`splits["tv_test_locked_offset"]`) so it is 100% bit-exact!
    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    tv_test_local_idx = dev_cache["splits"]["tv_test_locked_offset"] - (len(dev_cache["pa_all"]) - len(zv_tv_all))
    del dev_cache
    assert len(tv_test_local_idx) == 300 and tv_test_local_idx.min() >= 0 and tv_test_local_idx.max() < len(zv_tv_all)
    sc_tv_test = score_dataset_locked(
        zv_tv_all[tv_test_local_idx], ast_tv_all[tv_test_local_idx], pa_tv_all[tv_test_local_idx],
        {k: v[tv_test_local_idx] for k, v in b_tv_all.items()},
    )
    del zv_tv_all, ast_tv_all, pa_tv_all, b_tv_all

    print("[2/4] Scoring Locked `MVAD-Test` (1,616 clips) & `MVAD-Test CRF=23` (996 clips)...", flush=True)
    def _load_mvad(h5_p, ast_p, npz_p):
        with h5py.File(h5_p, "r") as f:
            zv, pa = f["z_v"][:], f["phys_aud"][:]
            y = f["label"][:].astype(np.int64)
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        return y, mods, srcs, score_dataset_locked(zv, np.load(ast_p), pa, dict(np.load(npz_p)))

    y_std, mods_std, srcs_std, sc_std = _load_mvad(
        f"{feat_dir}/test_mvad.h5", f"{feat_dir}/test_mvad_ast32.npy", f"{feat_dir}/test_mvad_surgical_dirB.npz"
    )
    y_crf, mods_crf, srcs_crf, sc_crf = _load_mvad(
        f"{feat_dir}/test_mvad_crf23.h5", f"{feat_dir}/test_mvad_crf23_ast32.npy", f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz"
    )

    print("[3/4] Scoring External `MVAD-Unseen-2026` (`HumoSet_Real` 200 + 5 Unseen 2026 Generators)...", flush=True)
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
    with h5py.File(f"{feat_dir}/cross_unseen2026_base.h5", "r") as f:
        zv_u, ast_u, pa_u = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    sc_u = score_dataset_locked(zv_u, ast_u, pa_u, dict(np.load(f"{feat_dir}/cross_unseen2026_dirB.npz")))
    del zv_u, ast_u, pa_u
    y_u = np.array([it["label"] for it in unseen_items], dtype=np.int64)
    src_u = np.array([it["source"] for it in unseen_items])
    humo_real_m = (src_u == "HumoSet_Real")
    hunyuan_av_m = (src_u == "HunyuanAvatar")

    print("[4/4] Scoring External `Official LAV-DF` (`LAV-DF_Real` 160 pure real portraits + 480 localized fakes)...", flush=True)
    lav_items = unpack_lavdf_subset(os.path.join(root, "data", "lavdf_raw"), os.path.join(root, "data", "lavdf_videos"), per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    parent_ids_np = np.array(parent_ids, dtype=np.int64)
    with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
        zv_l, ast_l, pa_l = f["z_v"][:], f["ast32"][:], f["phys_aud"][:]
    sc_l = score_dataset_locked(zv_l, ast_l, pa_l, dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz")))
    del zv_l, ast_l, pa_l

    y_lav = np.array([it["label"] for it in lav_items], dtype=np.int64)
    mods_lav = np.array([it["modality_type"] for it in lav_items])
    # First/center 4.0s clip index for each of the 160 authentic LAV-DF_Real videos (apples-to-apples 4.0s clip FPR!)
    lav_real_vid_ids = np.where(y_lav == 0)[0]
    lav_real_first_win = np.array([int(np.where(parent_ids_np == vi)[0][0]) for vi in lav_real_vid_ids], dtype=np.int64)

    # =========================================================================
    # 3. Compile Complete P0 Tables & Report JSON!
    # =========================================================================
    paradigms = [
        ("1. Old v5 (Open-Cal Only, No TalkVid)", WP["tau95_old_v5"]),
        ("2. Reviewer Q3 (TalkVid in Uncond. Calib-Only)", WP["tau95_rev_q3"]),
        ("3. Naive Global Pool (+TalkVid Uncond. Fit+Cal)", WP["tau95_naive_pool"]),
        ("4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)", WP["tau95_A1"]),
        ("5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)", WP["tau95_A2"]),
        ("6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)", WP["tau95_B"]),
    ]

    report = {
        "anti_leakage_manifest": {
            "locked_bundle_sha256": actual_sha256,
            "locked_timestamp_utc": manifest["locked_timestamp_utc"],
            "dev_summary": manifest["dev_summary"],
        },
        "table_p0_1_pure_real_portrait_fpr": {},
        "table_p0_2_homologous_portrait_vs_fr_avatars": {},
        "table_p0_3_mvad_official_and_crf23": {},
        "table_p0_4_unseen2026_and_lavdf": {},
    }

    # --- TABLE P0-1: Pure Real-Portrait False Positive Rate (`FPR@5%`) Across 4 Disjoint Authentic Corpora (`1,160` Clips) ---
    fpr_rows = []
    mvad_real_m = (y_std == 0)
    for pname, tau95 in paradigms:
        s_ugc = sc_std[pname][mvad_real_m]                  # N = 500
        s_tv = sc_tv_test[pname]                            # N = 300
        s_hm = sc_u[pname][humo_real_m]                     # N = 200
        s_lv = sc_l[pname][lav_real_first_win]              # N = 160
        s_all_port = np.concatenate([s_tv, s_hm, s_lv])     # N = 660 pure authentic portraits!

        fpr_ugc = float((s_ugc > tau95).mean() * 100.0)
        fpr_tv = float((s_tv > tau95).mean() * 100.0)
        fpr_hm = float((s_hm > tau95).mean() * 100.0)
        fpr_lv = float((s_lv > tau95).mean() * 100.0)
        fpr_p660 = float((s_all_port > tau95).mean() * 100.0)

        report["table_p0_1_pure_real_portrait_fpr"][pname] = {
            "tau95": round(float(tau95), 4),
            "mvad_ugc_real_500_fpr": round(fpr_ugc, 2),
            "talkvid_test_300_fpr": round(fpr_tv, 2),
            "humoset_real_200_fpr": round(fpr_hm, 2),
            "lavdf_real_160_fpr": round(fpr_lv, 2),
            "pooled_660_real_portraits_fpr": round(fpr_p660, 2),
            "at_theoretical_1645": (
                {
                    "mvad_ugc_500_fpr": round(float((s_ugc > 1.6448536).mean() * 100.0), 2),
                    "talkvid_300_fpr": round(float((s_tv > 1.6448536).mean() * 100.0), 2),
                    "humoset_200_fpr": round(float((s_hm > 1.6448536).mean() * 100.0), 2),
                    "lavdf_160_fpr": round(float((s_lv > 1.6448536).mean() * 100.0), 2),
                    "pooled_660_fpr": round(float((s_all_port > 1.6448536).mean() * 100.0), 2),
                }
                if "PIT" in pname else None
            ),
            "portrait_mean_std": [round(float(s_all_port.mean()), 3), round(float(s_all_port.std()), 3)],
            "ugc_mean_std": [round(float(s_ugc.mean()), 3), round(float(s_ugc.std()), 3)],
        }
        fpr_rows.append([
            pname, f"{tau95:.3f}",
            f"{fpr_ugc:.1f}%", f"{fpr_tv:.1f}%", f"{fpr_hm:.1f}%", f"{fpr_lv:.1f}%", f"{fpr_p660:.2f}%",
        ])

    print("\n==================== [P0 TABLE 1: Pure Real-Portrait False Positive Rate at Fixed 5% Nominal Threshold] ====================", flush=True)
    print(tabulate(
        fpr_rows,
        headers=["Method (Locked Threshold tau_0.95)", "tau_0.95", "MVAD UGC (500)", "TalkVid_test (300)", "HumoSet_Real (200)", "LAV-DF_Real (160)", "All 660 Real Portraits"],
        tablefmt="github",
    ), flush=True)

    # --- TABLE P0-2: Controlled Homologous `Pure Real Portraits vs. F-R Synthetic Avatars` Benchmark ---
    fr_std_m = (mods_std == "fake_real")
    ka_m = (srcs_std == "KlingAvatar")
    w21_m = (srcs_std == "Wan2.1")
    hom_rows = []
    for pname in [p[0] for p in paradigms] + ["AVAD_SyncNet_SelfSup"]:
        s_tv = sc_tv_test[pname]
        s_hm = sc_u[pname][humo_real_m]
        s_lv = sc_l[pname][lav_real_first_win]
        s_p660 = np.concatenate([s_tv, s_hm, s_lv])

        s_fr240 = sc_std[pname][fr_std_m]
        s_ka120 = sc_std[pname][ka_m]
        s_w21_120 = sc_std[pname][w21_m]
        s_hy22 = sc_u[pname][hunyuan_av_m]
        s_fr262 = np.concatenate([s_fr240, s_hy22])

        m_tv_fr = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(240)], np.r_[s_tv, s_fr240])
        m_tv_ka = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(int(ka_m.sum()))], np.r_[s_tv, s_ka120])
        m_tv_w21 = full_metrics_with_ci(np.r_[np.zeros(300), np.ones(int(w21_m.sum()))], np.r_[s_tv, s_w21_120])
        m_hm_fr = full_metrics_with_ci(np.r_[np.zeros(200), np.ones(240)], np.r_[s_hm, s_fr240])
        m_hm_hy = full_metrics_with_ci(np.r_[np.zeros(200), np.ones(int(hunyuan_av_m.sum()))], np.r_[s_hm, s_hy22])
        m_lv_fr = full_metrics_with_ci(np.r_[np.zeros(160), np.ones(240)], np.r_[s_lv, s_fr240])
        m_all_hom = full_metrics_with_ci(np.r_[np.zeros(660), np.ones(len(s_fr262))], np.r_[s_p660, s_fr262])

        report["table_p0_2_homologous_portrait_vs_fr_avatars"][pname] = {
            "talkvid300_vs_mvad_fr240": m_tv_fr,
            "talkvid300_vs_klingavatar": m_tv_ka,
            "talkvid300_vs_wan21": m_tv_w21,
            "humoset200_vs_mvad_fr240": m_hm_fr,
            "humoset200_vs_hunyuan22": m_hm_hy,
            "lavdf160_vs_mvad_fr240": m_lv_fr,
            "pooled_660_portraits_vs_262_avatars": m_all_hom,
        }
        hom_rows.append([
            pname,
            f"{m_tv_fr['auroc']:.2f} [{m_tv_fr['ci95'][0]:.1f},{m_tv_fr['ci95'][1]:.1f}]",
            f"{m_tv_ka['auroc']:.2f}% / {m_tv_w21['auroc']:.2f}%",
            f"{m_hm_fr['auroc']:.2f}%",
            f"{m_hm_hy['auroc']:.2f}%",
            f"{m_lv_fr['auroc']:.2f}%",
            f"{m_all_hom['auroc']:.2f} [{m_all_hom['ci95'][0]:.1f},{m_all_hom['ci95'][1]:.1f}]",
        ])

    print("\n==================== [P0 TABLE 2: Homologous Pure Real Portraits vs. F-R Synthetic Avatars (AUROC %)] ====================", flush=True)
    print(tabulate(
        hom_rows,
        headers=["Method", "TalkVid(300) vs F-R(240)", "KlingAv / Wan2.1", "HumoReal(200) vs F-R", "HumoReal vs HunyuanAv", "LAV-DF_Real vs F-R", "All-660 Real vs All-262 F-R"],
        tablefmt="github",
    ), flush=True)

    # --- TABLE P0-3: Locked One-Shot `Official MVAD-Test (1,616)` & `Codec-Matched CRF=23 (996)` ---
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
        for pname in [p[0] for p in paradigms] + ["AVAD_SyncNet_SelfSup"]:
            vec = sc_b[pname]
            sec["methods"][pname] = {}
            r = [pname]
            for ql, qm in quads:
                res = full_metrics_with_ci(yb[qm], vec[qm])
                sec["methods"][pname][ql] = res
                r.append(f"{res['auroc']:.2f} [{res['ci95'][0]:.1f},{res['ci95'][1]:.1f}]")
            r.append(f"{sec['methods'][pname]['Overall']['tpr_at_5fpr']:.2f}%")
            m_rows.append(r)
        print(f"\n==================== [P0 TABLE 3 ({tag}): One-Shot Locked Blind Test] ====================", flush=True)
        print(tabulate(m_rows, headers=["Method", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)", "TPR@5%FPR"], tablefmt="github"), flush=True)

        k_A2 = "5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)"
        k_B = "6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)"
        for g in sorted(set(sb[~rm])):
            gm = rm | (sb == g)
            sec["per_generator_mode_A2"][g] = full_metrics_with_ci(yb[gm], sc_b[k_A2][gm])
            sec["per_generator_mode_B"][g] = full_metrics_with_ci(yb[gm], sc_b[k_B][gm])
        report["table_p0_3_mvad_official_and_crf23"][tag] = sec

    # --- TABLE P0-4: External Cross-Benchmarks (`MVAD-Unseen-2026` & `Official LAV-DF` Video + Localization) ---
    k_A1 = "4. Ours v6-Mode A1 (PIT Dual-Regime World+Probes, w=1, NO kNN, 0-Fake!)"
    k_A2 = "5. Ours v6-Mode A2 (PIT Dual-Regime Full +MixedBank kNN, w=1, 0-Fake!)"
    k_B = "6. Ours v6-Mode B  (PIT Dual-Regime MVAD-Dev Locked Weights)"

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

    # LAV-DF video-level & 125ms temporal localization
    svc = (sc_l["step_vis"] - CS["step_vis_cal"].mean()) / (CS["step_vis_cal"].std() + 1e-4)
    sac = (sc_l["step_aud"] - CS["step_aud_cal"].mean()) / (CS["step_aud_cal"].std() + 1e-4)
    scc = (sc_l["step_cross"] - CS["step_cross_cal"].mean()) / (CS["step_cross_cal"].std() + 1e-4)
    smc = (sc_l["step_mh"] - CS["step_mh_cal"].mean()) / (CS["step_mh_cal"].std() + 1e-4)
    step_tot = 0.30 * svc + 0.30 * sac + 0.20 * scc + 0.20 * smc

    cal_step_tot = (
        0.30 * (CS["step_vis_cal"] - CS["step_vis_cal"].mean()) / (CS["step_vis_cal"].std() + 1e-4)
        + 0.30 * (CS["step_aud_cal"] - CS["step_aud_cal"].mean()) / (CS["step_aud_cal"].std() + 1e-4)
        + 0.20 * (CS["step_cross_cal"] - CS["step_cross_cal"].mean()) / (CS["step_cross_cal"].std() + 1e-4)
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
    print(
        f"[External Official LAV-DF Video-Level (640 videos)] Mode A2 Overall={lav_res[k_A2]['Overall']['auroc']:.2f}% "
        f"(F-F={lav_res[k_A2]['F-F']['auroc']:.2f}%, R-F={lav_res[k_A2]['R-F']['auroc']:.2f}%, F-R={lav_res[k_A2]['F-R']['auroc']:.2f}%) | "
        f"Mode B Overall={lav_res[k_B]['Overall']['auroc']:.2f}%",
        flush=True,
    )
    report["table_p0_4_unseen2026_and_lavdf"] = {"unseen2026": unseen_res, "lavdf_video": lav_res}

    out_json = os.path.join(root, "results", "p0_m1_m3_complete_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[COMPLETED ONE-SHOT BLIND P0 EVALUATION in {time.time()-t0:.1f}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
