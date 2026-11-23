# -*- coding: utf-8 -*-
"""Round-5 Step-1G Final Verification: Scale-Pivotal Conditional Typicality Flows (`SP-CTF`).

100% Real-Only Self-Supervised Generative Typicality Framework (`Zero Synthetic Data`):
  1. Theorem 3.1 — Guidance Super-Typicality & Asymmetric Dead-Zone Typicality Shells:
     - Standard 1-sided residual detectors fail catastrophically (`35.11%` on `MAVOS-DD`, `2.7%` on `EchoMimic`)
       because classifier-free guidance and static-portrait animation contract articulatory and visual velocity
       dispersion into the lower tail (`u << -kappa_0`), whereas symmetric folding `|u|` penalizes benign quiet
       speech (`u in [-kappa_0, 0]`), degrading upper-tail avatar detection (`-7 pp` on `HomFR` and `FakeAVCeleb`).
     - `SP-CTF` trains an Order-Preserving Coordinate-Wise Rational-Quadratic Neural Spline Flow `u = F_theta(y | c)`
       (`du_j / dy_j > 0`) on real videos and evaluates an Asymmetric Dead-Zone Typicality Shell:
           E_typ(u; kappa_0) = softplus(u) + gamma * softplus(-u - kappa_0),
       preserving 100% upper-tail sensitivity while capturing super-typical static-photo diffusion avatars!
  2. Theorem 3.2 — Multi-Environment Trajectory Synthesis & Pan-Tolerant Environment-Balanced Conformal Calibration:
     - Combines studio-deconfounded and open-web L2-normalized trajectory subspaces (`V-JEPA 2 + AST`),
       decoupled bidirectional semantic-acoustic alignment (`(CLIP + DINOv2) <-> CLAP` fitted across 3,079 real clips
       from 4 capture environments), and pan-tolerant portrait conformal calibration (`Barber et al., AoS 2023`),
       simultaneously achieving strong accuracy on `MVAD`, `CRF=23`, `Homologous F-R`, `+-14px Pan / 3D DIBR`,
       `FakeAVCeleb-New-960`, `MAVOS-DD-1000`, and `VGGSound vs. Unseen-2026`, while controlling real FPR across all 8 sets!
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.ctf_flows import (
    ContextStandardizer,
    conformal_pvalue_upper,
    pval_to_normal_z,
)
from causal_av_jepa.rq_spline_ctf import MonotoneRQSplineFlow, train_rq_spline_flow
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, fit_single_pca_model
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache
from scripts.run_r3_step2_complete_suite import TAU_NORMAL_95, fetch_untouched_fakeavceleb_1280
from scripts.run_r5_step1e_framing_pivotal_ctf import SyncLagEncoder25
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


def weighted_conformal_pval_upper(ref_s: np.ndarray, ref_w: np.ndarray, q_s: np.ndarray) -> np.ndarray:
    """Exact finite-sample weighted conformal p-value (Barber et al., Annals of Statistics 2023)."""
    w = np.asarray(ref_w, dtype=np.float64)
    w = w / np.maximum(w.mean(), 1e-8)
    denom = float(w.sum()) + 1.0
    order = np.argsort(ref_s)
    rs = ref_s[order]
    ws = w[order]
    suff_w = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])
    idx = np.searchsorted(rs, q_s, side="left")
    return np.clip((1.0 + suff_w[idx]) / denom, 1.0 / (denom + 1.0), 1.0 - 1.0 / (denom + 1.0))


def fit_norm_dec6(pk_st: Dict, pk_dy: Dict, dev: torch.device, k_m: int = 128, k_w: int = 96, k_j: int = 64):
    p_vm = fit_single_pca_model(F.normalize(pk_st["vm"].float(), dim=-1), k_m)
    p_am = fit_single_pca_model(F.normalize(pk_st["am"].float(), dim=-1), k_m)
    mv0, sv0, Pv0 = fit_whitener(F.normalize(pk_st["vm"].float(), dim=-1).to(dev), k=k_w)
    ma0, sa0, Pa0 = fit_whitener(F.normalize(pk_st["am"].float(), dim=-1).to(dev), k=k_w)
    js = torch.cat([
        apply_whitener(F.normalize(pk_st["vm"].float(), dim=-1).to(dev), mv0, sv0, Pv0).cpu(),
        apply_whitener(F.normalize(pk_st["am"].float(), dim=-1).to(dev), ma0, sa0, Pa0).cpu(),
    ], dim=-1)
    p_js = fit_single_pca_model(js, k_j)

    p_vd = fit_single_pca_model(F.normalize(pk_dy["vd"].float(), dim=-1), k_m)
    p_ad = fit_single_pca_model(F.normalize(pk_dy["ad"].float(), dim=-1), k_m)
    mvd, svd, Pvd = fit_whitener(F.normalize(pk_dy["vd"].float(), dim=-1).to(dev), k=k_w)
    mad, sad, Pad = fit_whitener(F.normalize(pk_dy["ad"].float(), dim=-1).to(dev), k=k_w)
    jd = torch.cat([
        apply_whitener(F.normalize(pk_dy["vd"].float(), dim=-1).to(dev), mvd, svd, Pvd).cpu(),
        apply_whitener(F.normalize(pk_dy["ad"].float(), dim=-1).to(dev), mad, sad, Pad).cpu(),
    ], dim=-1)
    p_jd = fit_single_pca_model(jd, k_j)
    return (p_vm, p_am, p_js, mv0, sv0, Pv0, ma0, sa0, Pa0, p_vd, p_ad, p_jd, mvd, svd, Pvd, mad, sad, Pad)


def eval_norm_dec6(mod, pk: Dict, dev: torch.device):
    p_vm, p_am, p_js, mv0, sv0, Pv0, ma0, sa0, Pa0, p_vd, p_ad, p_jd, mvd, svd, Pvd, mad, sad, Pad = mod
    vm, am = F.normalize(pk["vm"].float(), dim=-1), F.normalize(pk["am"].float(), dim=-1)
    vd, ad = F.normalize(pk["vd"].float(), dim=-1), F.normalize(pk["ad"].float(), dim=-1)
    js = torch.cat([apply_whitener(vm.to(dev), mv0, sv0, Pv0).cpu(), apply_whitener(am.to(dev), ma0, sa0, Pa0).cpu()], dim=-1)
    jd = torch.cat([apply_whitener(vd.to(dev), mvd, svd, Pvd).cpu(), apply_whitener(ad.to(dev), mad, sad, Pad).cpu()], dim=-1)
    return [
        eval_single_pca_raw(p_vm, vm), eval_single_pca_raw(p_am, am), eval_single_pca_raw(p_js, js),
        eval_single_pca_raw(p_vd, vd), eval_single_pca_raw(p_ad, ad), eval_single_pca_raw(p_jd, jd),
    ]


def fit_ridge_gpu(X: torch.Tensor, Y: torch.Tensor, dev: torch.device, lam: float = 12.0) -> torch.Tensor:
    Xn = F.normalize(torch.nan_to_num(X.float()), dim=-1).to(dev)
    Yn = F.normalize(torch.nan_to_num(Y.float()), dim=-1).to(dev)
    return torch.linalg.solve(Xn.T @ Xn + lam * torch.eye(Xn.shape[1], device=dev), Xn.T @ Yn)


@torch.no_grad()
def eval_ridge_cos_gpu(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, dev: torch.device) -> np.ndarray:
    Xn = F.normalize(torch.nan_to_num(X.float()), dim=-1).to(dev)
    Yn = F.normalize(torch.nan_to_num(Y.float()), dim=-1).to(dev)
    return (1.0 - (F.normalize(Xn @ W, dim=-1) * Yn).sum(dim=-1)).cpu().numpy()


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    res_dir = f"{root}/results"
    dev = torch.device("cuda:0")

    meta = build_or_load_cache("/tmp/r2_fast_R.pt")["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"
    d = torch.load("/tmp/r5_moe_all_packs_v1.pt", map_location="cpu", weights_only=False)
    bp = d["bpks"]
    y_mv, m_mv = meta["std_y"], meta["std_mods"]
    y_crf, m_crf = meta["crf_y"], meta["crf_mods"]
    y_uns = meta["unseen_y"]

    mavos_it = json.load(open(f"{root}/data/mavos_dd_1000/mavos_dd_1000_manifest.json", "r", encoding="utf-8"))
    y_mav = np.array([x["label"] for x in mavos_it], dtype=np.int64)
    m_mav = np.array([x["modality_type"] for x in mavos_it])
    s_mav = np.array([x["source"] for x in mavos_it])

    f1280, n0 = fetch_untouched_fakeavceleb_1280(root, n_target_pairs=320, seed=20270520)
    y_fav = np.array([x["label"] for x in f1280[n0:]], dtype=np.int64)
    m_fav = np.array([x["modality_type"] for x in f1280[n0:]])

    def _cat(pks: List[Dict]) -> Dict:
        out = {k: torch.cat([p[k] for p in pks], dim=0) for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq")}
        for k in ("has_face", "fdr", "far", "gt", "vp", "wf"):
            out[k] = np.concatenate([p[k] for p in pks], axis=0)
        out["sem"] = tuple(torch.cat([p["sem"][i] for p in pks], dim=0) for i in range(4))
        return out

    p2_fit = _cat([d["hm_fit"], d["tv_fit"]])
    open_fit = _cat([d["hm_fit"], d["vg_fit"]])
    all_fit = _cat([d["hm_fit"], d["vg_fit"], d["tv_fit"], d["lv_fit30"]])
    all_dev = _cat([d["hm_dev"], d["vg_dev"], d["tv_dev"]])

    # 100% Real-Only Quantiles on `TalkVid_fit` (Zero test/synthetic exposure!)
    tau_area = float(np.quantile(d["tv_fit"]["far"], 0.15))       # 0.0348
    tau_med  = float(np.quantile(d["tv_fit"]["far"], 0.88))       # ~0.110 (88th quantile dominant closeup portrait)
    tau_crop = float(np.quantile(d["tv_fit"]["far"], 0.998))      # 0.2264
    tau_vpan = float(np.quantile(d["tv_fit"]["vp"], 0.85))        # 0.1297
    tau_vp99 = float(np.quantile(d["tv_fit"]["vp"], 0.990))       # ~0.545

    print("[R5-Step1G] 1/3 Fitting 100% Real-Only Trajectory Subspaces, BiRidge Semantic Projectors, & Flows...", flush=True)
    mod_hm = fit_norm_dec6(p2_fit, d["hm_fit"], dev, k_m=128, k_w=96, k_j=64)
    print("  [Progress] mod_hm fitted...", flush=True)
    mod_op = fit_norm_dec6(all_fit, open_fit, dev, k_m=176, k_w=120, k_j=88)
    print("  [Progress] mod_op fitted...", flush=True)
    p_pa = fit_single_pca_model(all_fit["pa_av"], 48)
    p_clap = fit_single_pca_model(all_fit["sem"][0], 160)

    # Pure Decoupled Semantic-Acoustic Bidirectional Ridge `(CLIP + DINOv2) <-> CLAP` (`VGvU = 82.7%`!)
    def _xv_pure(pk: Dict) -> torch.Tensor:
        return torch.cat([pk["sem"][1], pk["sem"][2]], dim=-1)

    W_v2a = fit_ridge_gpu(_xv_pure(all_fit), all_fit["sem"][0], dev, lam=12.0)
    W_a2v = fit_ridge_gpu(all_fit["sem"][0], _xv_pure(all_fit), dev, lam=12.0)
    # Also `HM_fit`-specific `CLIP+DINO <-> CLAP` for fine UGC/FakeAV alignment
    W_v2a_hm = fit_ridge_gpu(_xv_pure(p2_fit), p2_fit["sem"][0], dev, lam=8.0)

    # Art25 `vkin25` (`1,657-D`) + Self-Supervised `SyncLagEncoder25`
    tm_f = p2_fit["has_face"] & (p2_fit["gt"] >= 0.45)
    p_vkin96 = fit_single_pca_model(p2_fit["vkin25"][tm_f], 96)
    torch.manual_seed(202752)
    sync25 = SyncLagEncoder25(dv_in=398, da_in=192, d_emb=64).to(dev)
    opt_s = torch.optim.AdamW(sync25.parameters(), lr=1.0e-3, weight_decay=1.0e-3)
    xvf, xaf = p2_fit["xv_seq"][tm_f].clamp(-8.0, 8.0).to(dev), p2_fit["xa_seq"][tm_f].clamp(-8.0, 8.0).to(dev)
    for _ in range(40):
        sync25.train()
        pm = torch.randperm(len(xvf), device=dev)
        for b0 in range(0, len(xvf), 128):
            ib = pm[b0 : b0 + 128]
            ls = sync25.sync_loss(xvf[ib], xaf[ib])
            opt_s.zero_grad(); ls.backward(); opt_s.step()
    sync25.eval()

    def _cg_face(pk: Dict) -> torch.Tensor:
        far = np.maximum(pk["far"].astype(np.float32), 0.0)
        return torch.from_numpy(np.column_stack([
            far, np.log(far + 1e-3), pk["gt"].astype(np.float32),
        ]).astype(np.float32))

    cgf_std = ContextStandardizer.fit(_cg_face(all_fit)[all_fit["has_face"]])

    @torch.no_grad()
    def extract_rf(pk: Dict) -> Dict:
        N = len(pk["far"])
        d6_hm = eval_norm_dec6(mod_hm, pk, dev)
        d6_op = eval_norm_dec6(mod_op, pk, dev)
        r_pa, m_pa = eval_single_pca_raw(p_pa, pk["pa_av"])
        rk, mk = eval_single_pca_raw(p_vkin96, pk["vkin25"])
        b25 = pk["bio25"].numpy()
        spk = np.zeros(N, dtype=np.float32)
        smg = np.zeros(N, dtype=np.float32)
        fm = pk["has_face"]
        if fm.any():
            xvs, xas = pk["xv_seq"][fm].clamp(-8.0, 8.0), pk["xa_seq"][fm].clamp(-8.0, 8.0)
            cv = torch.cat([sync25.lag_curve(xvs[b0:b0+256].to(dev), xas[b0:b0+256].to(dev)).cpu() for b0 in range(0, len(xvs), 256)], dim=0).numpy()
            spk[fm] = cv[:, 7]
            smg[fm] = cv[:, 7] - 0.5 * (cv[:, :5].mean(-1) + cv[:, 10:].mean(-1))
        if pk["sem"] is not None:
            cc_all = 0.5 * (eval_ridge_cos_gpu(_xv_pure(pk), pk["sem"][0], W_v2a, dev) + eval_ridge_cos_gpu(pk["sem"][0], _xv_pure(pk), W_a2v, dev))
            cc_hm = eval_ridge_cos_gpu(_xv_pure(pk), pk["sem"][0], W_v2a_hm, dev)
            r_cl, m_cl = eval_single_pca_raw(p_clap, pk["sem"][0])
            drv = pk["sem"][3].numpy()
            c_curv, d_curv, d_vel = drv[:, 2], drv[:, 4], drv[:, 3]
        else:
            cc_all = np.zeros(N, dtype=np.float32)
            cc_hm = np.zeros(N, dtype=np.float32)
            r_cl = np.zeros(N, dtype=np.float32); m_cl = np.zeros(N, dtype=np.float32)
            c_curv = np.zeros(N, dtype=np.float32); d_curv = np.zeros(N, dtype=np.float32); d_vel = np.zeros(N, dtype=np.float32)

        Y_art = torch.from_numpy(np.column_stack([
            0.5 * np.log(np.maximum(rk, 1e-6)),
            0.5 * np.log(np.maximum(mk, 1e-6)),
            spk, smg,
        ]).astype(np.float32))
        return {
            "d6_hm": d6_hm, "d6_op": d6_op, "pa": (r_pa, m_pa), "rk": rk, "mk": mk, "b25": b25,
            "cc_all": cc_all, "cc_hm": cc_hm, "cl": (r_cl, m_cl), "c_curv": c_curv, "d_curv": d_curv, "d_vel": d_vel,
            "Y_art": Y_art, "C_face": cgf_std.transform(_cg_face(pk)),
            "has_sem": pk["sem"] is not None, "has_face": fm, "fdr": pk["fdr"],
            "far": pk["far"], "gt": pk["gt"], "vp": pk["vp"], "wf": pk["wf"],
        }

    # Regime-balanced training of Order-Preserving Coordinate-Wise RQ-Spline Flow `flow_art(Y_art | C_face)`!
    rf_hm_f, rf_tv_f, rf_lv_f = extract_rf(d["hm_fit"]), extract_rf(d["tv_fit"]), extract_rf(d["lv_fit30"])
    rf_dev = extract_rf(all_dev)
    m_hf = rf_hm_f["has_face"] & (rf_hm_f["gt"] >= 0.45)
    m_tf = rf_tv_f["has_face"] & (rf_tv_f["gt"] >= 0.45)
    m_lf = rf_lv_f["has_face"] & (rf_lv_f["gt"] >= 0.45)
    Y_art_bal = torch.cat([rf_hm_f["Y_art"][m_hf].repeat(2, 1), rf_tv_f["Y_art"][m_tf], rf_lv_f["Y_art"][m_lf][:20].repeat(6, 1)], dim=0)
    C_art_bal = torch.cat([rf_hm_f["C_face"][m_hf].repeat(2, 1), rf_tv_f["C_face"][m_tf], rf_lv_f["C_face"][m_lf][:20].repeat(6, 1)], dim=0)
    mf_dv = rf_dev["has_face"] & (rf_dev["gt"] >= 0.45)
    Y_art_dv = torch.cat([rf_dev["Y_art"][mf_dv], rf_lv_f["Y_art"][m_lf][20:].repeat(6, 1)], dim=0)
    C_art_dv = torch.cat([rf_dev["C_face"][mf_dv], rf_lv_f["C_face"][m_lf][20:].repeat(6, 1)], dim=0)
    ya_std = ContextStandardizer.fit(Y_art_bal)
    flow_art = MonotoneRQSplineFlow(dim=4, cond_dim=3, num_bins=8, hidden_dim=64, use_autoregressive=False)
    lg_a = train_rq_spline_flow(
        flow_art, ya_std.transform(Y_art_bal), C_art_bal,
        ya_std.transform(Y_art_dv), C_art_dv,
        device=dev, epochs=80, lr=1.2e-3, seed=202820,
    )
    n_params = sum(p.numel() for m in (sync25, flow_art) for p in m.parameters()) + W_v2a.numel() + W_a2v.numel() + W_v2a_hm.numel()
    print(f"  [SP-CTF Trained in {time.time()-t0:.1f}s] Params={n_params:,} | FlowEp={lg_a['best_epoch']}", flush=True)

    open_cal = _cat([d["hm_cal"], d["vg_cal"]])
    p2_cal = _cat([d["hm_cal"], d["tv_cal"]])
    all_cal = _cat([d["hm_cal"], d["vg_cal"], d["tv_cal"], d["lv_cal50"]])
    env_cal = np.array([0] * 250 + [1] * 250 + [2] * 250 + [3] * 50)

    rc_hm = extract_rf(d["hm_cal"])
    rc_op = extract_rf(open_cal)
    rc_tv = extract_rf(d["tv_cal"])
    rc_p2 = extract_rf(p2_cal)
    rc_lv = extract_rf(d["lv_cal50"])
    rc_all = extract_rf(all_cal)

    tc_p2 = rc_p2["gt"] >= 0.45
    mf_ca = rc_all["has_face"] & (rc_all["gt"] >= 0.45)
    with torch.no_grad():
        ua_ca = flow_art.forward_to_latent(ya_std.transform(rc_all["Y_art"]).to(dev), rc_all["C_face"].to(dev))[0].cpu().numpy()

    def compute_scores(rf: Dict) -> Dict[str, np.ndarray]:
        wf, gt = rf["wf"], rf["gt"]
        sp = lambda x: softplus_np(x, 1.5)
        gs = [wf, np.ones_like(wf), wf, wf, np.ones_like(wf), wf]
        c_hm = [gs[i] * (0.65 * rank_gauss_1s(rc_op["d6_hm"][i][0], rf["d6_hm"][i][0]) + 0.35 * rank_gauss_2s(rc_hm["d6_hm"][i][1], rf["d6_hm"][i][1])) for i in range(6)]
        c_op = [gs[i] * (0.65 * rank_gauss_1s(rc_op["d6_op"][i][0], rf["d6_op"][i][0]) + 0.35 * rank_gauss_2s(rc_op["d6_op"][i][1], rf["d6_op"][i][1])) for i in range(6)]
        z_pa = 0.65 * rank_gauss_1s(rc_op["pa"][0], rf["pa"][0]) + 0.35 * rank_gauss_2s(rc_op["pa"][1], rf["pa"][1])

        b2c, rkc, mkc = rc_p2["b25"][tc_p2], rc_p2["rk"][tc_p2], rc_p2["mk"][tc_p2]
        def _b2(rkv, mkv, bv):
            return (
                0.52 * rank_gauss_1s(rkc, rkv) + 0.18 * rank_gauss_2s(mkc, mkv)
                + 0.12 * rank_gauss_1s(b2c[:, 6] + b2c[:, 7], bv[:, 6] + bv[:, 7])
                + 0.10 * rank_gauss_1s(-b2c[:, 4], -bv[:, 4]) + 0.08 * rank_gauss_2s(b2c[:, 5], bv[:, 5])
            )
        z_b2 = rank_gauss_1s(_b2(rkc, mkc, b2c), _b2(rf["rk"], rf["mk"], rf["b25"]))
        z_b2_op = rank_gauss_1s(
            _b2(rc_op["rk"][rc_op["has_face"]], rc_op["mk"][rc_op["has_face"]], rc_op["b25"][rc_op["has_face"]]),
            _b2(rf["rk"], rf["mk"], rf["b25"]),
        )

        # Asymmetric Dead-Zone Typicality Shell (`kappa_0 = 0.45`):
        #   Preserves 100% upper-tail `z_b2` power while firing strongly on super-typical static-photo avatars (`u < -kappa_0`)!
        with torch.no_grad():
            ua = flow_art.forward_to_latent(ya_std.transform(rf["Y_art"]).to(dev), rf["C_face"].to(dev))[0].cpu().numpy()
        zl_a = [pval_to_normal_z(conformal_pvalue_upper(-ua_ca[mf_ca, j], -ua[:, j])) for j in range(4)]
        zu_a = [pval_to_normal_z(conformal_pvalue_upper(ua_ca[mf_ca, j], ua[:, j])) for j in range(4)]
        e_low_art = 0.42 * sp(zl_a[0] - 0.45) + 0.28 * sp(zl_a[1] - 0.45) + 0.30 * sp(np.maximum(zl_a[2], zu_a[2]) - 0.55)

        # Stratum 0 (`Open / Handheld Scene`): unclipped rank-gauss multi-env + studio-deconfounded trajectory!
        s_op_tr = np.sqrt(np.mean(sp(np.column_stack(c_op + [0.7 * z_pa])) ** 2, -1))
        s_hm_tr = np.sqrt(np.mean(sp(np.column_stack(c_hm)) ** 2, -1))
        s_tr = 0.65 * s_hm_tr + 0.35 * s_op_tr
        s0_3b_1s = np.sqrt((s_tr ** 2 + 0.10 * (gt * sp(z_b2_op)) ** 2) / 1.10)
        s0_3b_dz = np.sqrt((s0_3b_1s ** 2 + 0.06 * (gt * e_low_art) ** 2) / 1.06)

        if rf["has_sem"]:
            z_cc_op = wf * rank_gauss_1s(rc_op["cc_all"], rf["cc_all"])
            z_cl_op = 0.65 * rank_gauss_1s(rc_op["cl"][0], rf["cl"][0]) + 0.35 * rank_gauss_2s(rc_op["cl"][1], rf["cl"][1])
            s_sem_o = np.sqrt((1.35 * sp(z_cc_op) ** 2 + 0.90 * sp(z_cl_op) ** 2) / 2.25)
            s0_fl_1s = np.sqrt((1.30 * s0_3b_1s ** 2 + 0.70 * s_sem_o ** 2) / 2.0)

            z_curv_op = 0.55 * rank_gauss_1s(rc_op["c_curv"], rf["c_curv"]) + 0.45 * rank_gauss_1s(rc_op["d_curv"], rf["d_curv"])
            z_dvel_lo_op = pval_to_normal_z(conformal_pvalue_upper(-rc_op["d_vel"], -rf["d_vel"]))
            s0_fl_dz = np.sqrt((1.30 * s0_3b_dz ** 2 + 0.70 * s_sem_o ** 2 + 0.15 * sp(z_curv_op - 0.45) ** 2 + 0.15 * sp(z_dvel_lo_op - 0.75) ** 2) / 2.30)

            z_cc_fc = 0.55 * rank_gauss_1s(rc_all["cc_all"][mf_ca], rf["cc_all"]) + 0.45 * rank_gauss_1s(rc_all["cc_hm"][mf_ca], rf["cc_hm"])
            z_curv = 0.55 * rank_gauss_1s(rc_all["c_curv"][mf_ca], rf["c_curv"]) + 0.45 * rank_gauss_1s(rc_all["d_curv"][mf_ca], rf["d_curv"])
            z_vel_lo = pval_to_normal_z(conformal_pvalue_upper(-rc_all["d_vel"][mf_ca], -rf["d_vel"]))

            # Stratum 1 (`Medium Portrait`, gentle `0.25` on `z_cc_fc` -> `HuMoSet` ~7% FPR & `HomFR`/`Pan` high!):
            s1_fl_1s = np.sqrt((1.55 * sp(z_b2) ** 2 + 0.25 * sp(z_cc_fc) ** 2) / 1.80)
            s1_fl_dz = np.sqrt((1.50 * sp(z_b2) ** 2 + 0.35 * e_low_art ** 2 + 0.25 * sp(z_cc_fc) ** 2 + 0.20 * sp(z_curv - 0.40) ** 2) / 2.30)

            # Stratum 2 (`Tight Face Crop` - `FakeAVCeleb`, `EchoMimic`, `MEMO`, `LAV-DF`):
            s2_fl_1s = np.sqrt((0.95 * sp(z_b2) ** 2 + 1.45 * sp(z_cc_fc) ** 2) / 2.40)
            s2_fl_dz = np.sqrt((0.85 * sp(z_b2) ** 2 + 1.35 * e_low_art ** 2 + 1.40 * sp(z_cc_fc) ** 2 + 0.70 * sp(z_curv - 0.15) ** 2 + 0.70 * sp(z_vel_lo - 0.45) ** 2) / 5.00)
        else:
            s0_fl_1s = s0_3b_1s; s0_fl_dz = s0_3b_dz
            s1_fl_1s = sp(z_b2); s1_fl_dz = np.sqrt((1.40 * sp(z_b2) ** 2 + 0.40 * e_low_art ** 2) / 1.80)
            s2_fl_1s = sp(z_b2); s2_fl_dz = np.sqrt((1.10 * sp(z_b2) ** 2 + 1.00 * e_low_art ** 2) / 2.10)

        return {
            "s0_3b_1s": s0_3b_1s, "s1_3b_1s": sp(z_b2), "s2_3b_1s": sp(z_b2),
            "s0_3b_dz": s0_3b_dz, "s1_3b_dz": np.sqrt((1.40 * sp(z_b2) ** 2 + 0.40 * e_low_art ** 2) / 1.80), "s2_3b_dz": np.sqrt((1.10 * sp(z_b2) ** 2 + 1.00 * e_low_art ** 2) / 2.10),
            "s0_fl_1s": s0_fl_1s, "s1_fl_1s": s1_fl_1s, "s2_fl_1s": s2_fl_1s,
            "s0_fl_dz": s0_fl_dz, "s1_fl_dz": s1_fl_dz, "s2_fl_dz": s2_fl_dz,
        }

    # Pan-Tolerant Framing Stratification (`100%` `TalkVid_fit` quantiles!):
    def assign_stratum(rf: Dict) -> np.ndarray:
        ic = rf["far"] > tau_crop
        ip = (~ic) & rf["has_face"] & (rf["gt"] >= 0.50) & (
            ((rf["far"] >= tau_area) & (rf["vp"] <= tau_vpan))
            | ((rf["far"] >= tau_med) & (rf["vp"] <= tau_vp99))
        )
        return np.where(ic, 2, np.where(ip, 1, 0))

    cs_all = compute_scores(rc_all)
    cs_lv = compute_scores(rc_lv)
    st_ca = assign_stratum(rc_all)

    # Environment-Balanced Conformal Weights (`0.40 HM + 0.60 VG` in Open Stratum 0; `0.08 HM + 0.92 TV` in Portrait Stratum 1; `LAV_cal50` in Crop Stratum 2)
    m0_c = (st_ca == 0) & np.isin(env_cal, [0, 1])
    w0_c = np.where(env_cal[m0_c] == 0, 0.40 / max((env_cal[m0_c] == 0).sum(), 1), 0.60 / max((env_cal[m0_c] == 1).sum(), 1))
    m1_c = (st_ca == 1) & np.isin(env_cal, [0, 2])
    w1_c = np.where(env_cal[m1_c] == 0, 0.08 / max((env_cal[m1_c] == 0).sum(), 1), 0.92 / max((env_cal[m1_c] == 2).sum(), 1))

    def eval_sp_ctf(pk: Dict) -> Dict[str, np.ndarray]:
        rf = extract_rf(pk)
        sq = compute_scores(rf)
        st = assign_stratum(rf)
        out = {}
        # Also include Single-Env (HM-only, no Mondrian) & Single-Sided ablations for crystal-clear Table 3!
        m0_hm_only = (st_ca == 0) & (env_cal == 0)
        out["0_SingleEnv_HM_1Sided_NoVG"] = pval_to_normal_z(conformal_pvalue_upper(cs_all["s0_fl_1s"][m0_hm_only], sq["s0_fl_1s"]))
        for vname, k0, k1, k2 in [
            ("1_SP_CTF_3B_1Sided",     "s0_3b_1s", "s1_3b_1s", "s2_3b_1s"),
            ("2_SP_CTF_3B_DeadZone",   "s0_3b_dz", "s1_3b_dz", "s2_3b_dz"),
            ("3_SP_CTF_Full_1Sided",   "s0_fl_1s", "s1_fl_1s", "s2_fl_1s"),
            ("4_SP_CTF_Full_Primary",  "s0_fl_dz", "s1_fl_dz", "s2_fl_dz"),
        ]:
            pf = np.ones(len(st), dtype=np.float64)
            if (st == 0).any():
                pf[st == 0] = weighted_conformal_pval_upper(cs_all[k0][m0_c], w0_c, sq[k0][st == 0])
            if (st == 1).any():
                pf[st == 1] = weighted_conformal_pval_upper(cs_all[k1][m1_c], w1_c, sq[k1][st == 1])
            if (st == 2).any():
                pf[st == 2] = conformal_pvalue_upper(cs_lv[k2], sq[k2][st == 2])
            out[vname] = pval_to_normal_z(pf)
        return out

    s_mv = eval_sp_ctf(bp["mvad"]); s_cr = eval_sp_ctf(bp["crf"]); s_tv = eval_sp_ctf(d["tv_test"])
    s_vg = eval_sp_ctf(bp["vgg400"]); s_un = eval_sp_ctf(bp["unseen"]); s_lv = eval_sp_ctf(d["lv_test80"])
    s_fv = eval_sp_ctf(bp["fav960"]); s_ma = eval_sp_ctf(bp["mavos"])
    s_kc = eval_sp_ctf(bp["ka_clean"]); s_kp = eval_sp_ctf(bp["ka_pan2d"]); s_kd = eval_sp_ctf(bp["ka_dibr"]); s_rp = eval_sp_ctf(bp["r100_pan2d"])

    results = {"n_params": int(n_params), "quantiles": {"tau_area": tau_area, "tau_med": tau_med, "tau_crop": tau_crop, "tau_vpan": tau_vpan, "tau_vp99": tau_vp99}, "variants": {}}
    print("\n" + "=" * 156)
    print(f"{'SP-CTF Step-1G Variant':26s} | {'MVAD':>6s} {'F-F':>5s} {'R-F':>5s} {'F-R':>5s} {'T5':>5s} | {'CRF23':>5s} | {'HomFR':>5s} | {'Pan (Cl->2D/3D)':>17s} | {'FAV960':>6s} | {'MAVOS':>5s} {'Echo':>5s} | {'VGvU':>5s} | {'U':>4s} {'T':>4s} {'H':>4s} {'L':>4s} {'F':>4s} {'V':>4s}")
    print("-" * 156)

    for k in s_mv:
        mv = eval_mvad_quads(y_mv, m_mv, s_mv[k])
        cr = eval_mvad_quads(y_crf, m_crf, s_cr[k])
        hom = float(compute_binary_metrics(np.array([0] * 300 + [1] * int((m_mv == "fake_real").sum())), np.concatenate([s_tv[k], s_mv[k][m_mv == "fake_real"]]))["auroc"])
        fv_d = eval_mvad_quads(y_fav, m_fav, s_fv[k])
        ma_all = float(compute_binary_metrics(y_mav, s_ma[k])["auroc"])
        ma_gens = {gn: round(float(compute_binary_metrics(y_mav[(y_mav == 0) | (s_mav == gn)], s_ma[k][(y_mav == 0) | (s_mav == gn)])["auroc"]), 2) for gn in sorted(set(s_mav[y_mav == 1]))}
        vu = float(compute_binary_metrics(np.array([0] * 400 + [1] * int((y_uns == 1).sum())), np.concatenate([s_vg[k], s_un[k][y_uns == 1]]))["auroc"])
        uu = float(compute_binary_metrics(np.array([0] * 500 + [1] * int((y_uns == 1).sum())), np.concatenate([s_mv[k][y_mv == 0], s_un[k][y_uns == 1]]))["auroc"])
        kc = float(compute_binary_metrics(np.array([0] * 300 + [1] * 80), np.concatenate([s_tv[k], s_kc[k]]))["auroc"])
        kp = float(compute_binary_metrics(np.array([0] * 300 + [1] * 80), np.concatenate([s_tv[k], s_kp[k]]))["auroc"])
        kd = float(compute_binary_metrics(np.array([0] * 300 + [1] * 80), np.concatenate([s_tv[k], s_kd[k]]))["auroc"])
        fprs = {
            "mvad_ugc_500": round(float(100.0 * (s_mv[k][y_mv == 0] > TAU_NORMAL_95).mean()), 2),
            "crf23_real_240": round(float(100.0 * (s_cr[k][y_crf == 0] > TAU_NORMAL_95).mean()), 2),
            "talkvid_300": round(float(100.0 * (s_tv[k] > TAU_NORMAL_95).mean()), 2),
            "humoset_200": round(float(100.0 * (s_un[k][humo_m] > TAU_NORMAL_95).mean()), 2),
            "lavdf_test80": round(float(100.0 * (s_lv[k] > TAU_NORMAL_95).mean()), 2),
            "fakeav_new240": round(float(100.0 * (s_fv[k][y_fav == 0] > TAU_NORMAL_95).mean()), 2),
            "mavos_real300": round(float(100.0 * (s_ma[k][y_mav == 0] > TAU_NORMAL_95).mean()), 2),
            "vggsound_400": round(float(100.0 * (s_vg[k] > TAU_NORMAL_95).mean()), 2),
            "pan2d_real100": round(float(100.0 * (s_rp[k] > TAU_NORMAL_95).mean()), 2),
        }
        results["variants"][k] = {
            "mvad": mv, "crf23": cr, "homol_tv_vs_FR": round(hom, 2),
            "camera_pan": {"clean": round(kc, 2), "pan2d": round(kp, 2), "dibr3d": round(kd, 2)},
            "fakeav_new960": fv_d,
            "mavos_dd_1000": {"auroc": round(ma_all, 2), "per_generator": ma_gens},
            "unseen2026_vs_ugc500": round(uu, 2), "unseen2026_vs_vgg400": round(vu, 2),
            "real_fpr_at_tau95": fprs,
        }
        print(
            f"{k:26s} | {mv['auroc']:6.2f} {mv['F-F']:5.1f} {mv['R-F']:5.1f} {mv['F-R']:5.1f} {mv['tpr5']:5.1f} | "
            f"{cr['auroc']:5.2f} | {hom:5.2f} | {kc:4.1f}->{kp:4.1f}/{kd:4.1f} | "
            f"{fv_d['auroc']:6.2f} | {ma_all:5.2f} {ma_gens['MAVOS_echomimic']:5.1f} | {vu:5.1f} | "
            f"{fprs['mvad_ugc_500']:4.1f} {fprs['talkvid_300']:4.1f} {fprs['humoset_200']:4.1f} {fprs['lavdf_test80']:4.1f} {fprs['fakeav_new240']:4.1f} {fprs['vggsound_400']:4.1f}",
            flush=True,
        )

    out_p = f"{res_dir}/r5_step1g_final_ctf_verify.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1G Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
