# -*- coding: utf-8 -*-
"""Round-5 Step-1F Verification: Mixture-of-Environments Conditional Typicality Flows (`MoE-CTF`).

Mathematical Architecture (`100% Real-Only`, Zero Synthetic Data):
  1. Theorem 3.2 (Convex Mixture Covariance Blurring vs. Mixture-of-Environments Conditional Flows):
     Pooling heterogeneous real environments `E = {Open-UGC (HM), Open-Web (VG), Studio-Portrait (TV), Tight-Crop (LAV)}`
     into a single unconditional model blurs fine cross-modal boundaries (`-10.0 pp` on `MVAD`), while single-source
     calibration explodes OOD false positives (`60.8%-70.3%` FPR on `VGGSound-400`, `42.8%` AUROC on `VGG vs Unseen-2026`).
     `MoE-CTF` trains:
       (a) A smooth Self-Supervised Environment Gate `pi_psi(e | c_env)` over authentic capture environments `e in {1..E}`
           (calibrated with temperature scaling on `D_dev^real`, ZERO `v_pan` cliff -> pan-attack immune!);
       (b) Environment-Specific Conditional Normalizing Flows & Cross-Modal Projectors `{F_{theta_e}(y | c_geom)}_{e=1}^E`
           using Order-Preserving Rational-Quadratic Neural Splines (`du_j / dy_j > 0`).
  2. Theorem 3.1 (Guidance Super-Typicality & Selective Typicality Shell):
     - Off-manifold cross-modal residuals (`Decoupled Trajectory Subspaces` + `Cross-Modal CLIP-CLAP-VJEPA-AST Flows`
       + `Normalized Trajectory Curvature`) are scored in the upper tail `Softplus(u)`.
     - Guidance-sensitive kinematic dispersion, `25 Hz` sync lag sharpness, and visual velocity (`ArtSync25` with full
       `1,657-D` `vkin25_vec` + `nyq_jitter_px`, `SyncLagEncoder25`, and `dino_vel/clip_vel`) are scored via the
       Exact Folded Two-Sided Conformal Typicality Shell `2 * min(p^+, p^-)`, catching BOTH over-jittered diffusion
       avatars (`Wan2.1`, `KlingAvatar`) AND static-photo hyper-regular avatars (`EchoMimic`, `MEMO`)!
"""

from __future__ import annotations
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import build_cmvn_articulatory_tensors
from causal_av_jepa.ctf_flows import (
    ContextStandardizer,
    conformal_pvalue_folded,
    conformal_pvalue_upper,
    pval_to_normal_z,
)
from causal_av_jepa.rq_spline_ctf import MonotoneRQSplineFlow, train_rq_spline_flow
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import build_sliding_windows_manifest, unpack_lavdf_subset
from scripts.run_phase2_dirA_and_dirC import eval_single_pca_raw, extract_rich_world_features, fit_single_pca_model
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache
from scripts.run_r3_step1b_decoupled_mondrian import build_decoupled_vecs
from scripts.run_r3_step2_complete_suite import TAU_NORMAL_95, fetch_untouched_fakeavceleb_1280
from scripts.run_r5_step1e_framing_pivotal_ctf import SyncLagEncoder25, build_framing_geom_ctx
from scripts.upgrade_v2_ast_and_eval import apply_whitener, fit_whitener


@torch.no_grad()
def build_full_art25_no_w2v(ap: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    """Call exact `build_cmvn_articulatory_tensors` with zeroed dummy `za_proj64` (100% `Wav2Vec2`-free!)."""
    N = len(ap["has_face"])
    dummy_b = {"za_proj64": np.zeros((N, 200, 64), dtype=np.float32)}
    t25 = build_cmvn_articulatory_tensors(ap, dummy_b)
    return {
        "vkin25_vec": t25["vkin25_vec"],                # [N, 1657], includes `nyq_jitter_px`!
        "bio25_scalars": t25["bio25_scalars"],          # [N, 11]
        "xv_seq": t25["xv_25"],                         # [N, 100, 398]
        "xa_seq": t25["xa_25"][:, :, :192],             # [N, 100, 192] (`mel_cmvn, dmel, d2mel`)
    }


class EnvironmentGateMLP(nn.Module):
    """Self-supervised smooth posterior classifier `pi_psi(e | c_env)` over authentic capture environments.

    Trained strictly on authentic `(VG_fit, HM_fit, TV_fit, LAV_fit30)` labels (`e in {0, 1, 2, 3}`),
    with ZERO `v_pan` camera-motion input so `+-14 px` crop-pan & 3D DIBR attacks CANNOT manipulate routing!
    """

    def __init__(self, in_dim: int, num_envs: int = 4, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, hidden)),
            nn.SiLU(),
            nn.Dropout(0.15),
            spectral_norm(nn.Linear(hidden, hidden // 2)),
            nn.SiLU(),
            nn.Linear(hidden // 2, num_envs),
        )
        self.log_temp = nn.Parameter(torch.zeros(1))

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) / torch.exp(self.log_temp).clamp(0.3, 5.0)

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.logits(x), dim=-1)


def fit_ridge_proj(X: torch.Tensor, Y: torch.Tensor, lam: float = 6.0) -> torch.Tensor:
    Xn = F.normalize(torch.nan_to_num(X.float()), dim=-1)
    Yn = F.normalize(torch.nan_to_num(Y.float()), dim=-1)
    return torch.linalg.solve(Xn.T @ Xn + lam * torch.eye(Xn.shape[1]), Xn.T @ Yn)


@torch.no_grad()
def eval_ridge_cos_err(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor) -> np.ndarray:
    Xn = F.normalize(torch.nan_to_num(X.float()), dim=-1)
    Yn = F.normalize(torch.nan_to_num(Y.float()), dim=-1)
    P = F.normalize(Xn @ W, dim=-1)
    return (1.0 - (P * Yn).sum(dim=-1)).cpu().numpy()


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")

    print("[R5-Step1F] 1/4 Loading cached packs + exact `1,657-D` Art25 tensors...", flush=True)
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    _, meta = payload["R"], payload["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sv5_all"], dev_cache["splits"]
    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_local_idx = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
        zv_tv_t = f["z_v"][n_hm:][tv_local_idx]
        pa_tv_t = f["phys_aud"][n_hm:][tv_local_idx]
        ast_tv_t = f["ast32"][n_hm:][tv_local_idx]

    dirb_tv = dict(np.load(f"{feat_dir}/talkvid_real_surgical_dirB.npz"))
    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_all[k]], axis=0) for k in art_hm}

    ap_vg_all = dict(np.load(f"{feat_dir}/vg_real_1592_art25.npz"))
    pb_vg_all = dict(np.load(f"{feat_dir}/vg_real_1592_pb.npz"))
    pb_p2_fit_dev = dict(np.load(f"{feat_dir}/p2_fit_dev_2187_pb.npz"))
    pb_hm_cal = dict(np.load(f"{feat_dir}/hm_cal_250_pb.npz"))
    pb_tv_cal = dict(np.load(f"{feat_dir}/tv_cal_250_pb.npz"))
    pb_tv_test = dict(np.load(f"{feat_dir}/tv_test_300_pb.npz"))

    def _sl(d: Dict[str, np.ndarray], sl) -> Dict[str, np.ndarray]:
        return {k: v[sl] for k, v in d.items()}

    def _build_moe_pack(vg32, vkin32, za32, pa_vec, av_sync, mc_X, ap: Dict, pb: Optional[Dict]) -> Dict:
        gt, wf = compute_talking_and_fov_gates(ap, mc_X)
        vm, am, vd, ad = build_decoupled_vecs(vg32, za32[:, :, :768])
        t25 = build_full_art25_no_w2v(ap)
        sem_d = None
        if pb is not None:
            ce = F.normalize(torch.nan_to_num(torch.from_numpy(pb["clip_emb"].astype(np.float32))), dim=-1)
            ae = F.normalize(torch.nan_to_num(torch.from_numpy(pb["clap_emb"].astype(np.float32))), dim=-1)
            de = F.normalize(torch.nan_to_num(torch.from_numpy(pb["dino_emb"].astype(np.float32))), dim=-1)
            drv = torch.nan_to_num(torch.from_numpy(np.column_stack([
                np.log(np.maximum(pb["clip_vel"].astype(np.float32), 1e-5)),
                np.log(np.maximum(pb["clip_acc"].astype(np.float32), 1e-5)),
                np.log(np.maximum(pb["clip_curv"].astype(np.float32), 1e-5)),
                np.log(np.maximum(pb["dino_vel"].astype(np.float32), 1e-5)),
                np.log(np.maximum(pb["dino_curv"].astype(np.float32), 1e-5)),
            ]).astype(np.float32)))
            sem_d = (ae, ce, de, drv)
        return {
            "vm": vm, "am": am, "vd": vd, "ad": ad, "pa_av": torch.cat([pa_vec.float(), av_sync.float()], dim=-1),
            "vkin25": t25["vkin25_vec"], "bio25": t25["bio25_scalars"], "xv_seq": t25["xv_seq"], "xa_seq": t25["xa_seq"],
            "has_face": ap["has_face"].astype(np.bool_), "fdr": ap["face_det_rate"].astype(np.float32),
            "far": ap["face_area_ratio"].astype(np.float32), "gt": gt.astype(np.float32),
            "vp": mc_X[:, 0].astype(np.float32), "wf": wf.astype(np.float32), "sem": sem_d,
        }

    def _from_g(idx_g, ap_s, pb_s):
        return _build_moe_pack(s_all["vg32"][idx_g], s_all["vkin32"][idx_g], s_all["za32"][idx_g], s_all["pa_vec"][idx_g], s_all["av_sync"][idx_g], sv5_all["mc_X"][idx_g], ap_s, pb_s)

    def _from_raw(zv, ast, pa, bp, ap, pb):
        sd = extract_rich_world_features(zv, ast, pa)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        return _build_moe_pack(sd["vg32"], sd["vkin32"], sd["za32"], sd["pa_vec"], sd["av_sync"], sv5["mc_X"], ap, pb)

    def _cat_pks(pks: List[Dict]) -> Dict:
        out = {}
        for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq"):
            out[k] = torch.cat([p[k] for p in pks], dim=0)
        for k in ("has_face", "fdr", "far", "gt", "vp", "wf"):
            out[k] = np.concatenate([p[k] for p in pks], axis=0)
        out["sem"] = tuple(torch.cat([p["sem"][si] for p in pks], dim=0) for si in range(4)) if all(p["sem"] is not None for p in pks) else None
        return out

    def _sub_pk(p: Dict, sl) -> Dict:
        out = {k: p[k][sl] for k in ("vm", "am", "vd", "ad", "pa_av", "vkin25", "bio25", "xv_seq", "xa_seq", "has_face", "fdr", "far", "gt", "vp", "wf")}
        out["sem"] = tuple(p["sem"][si][sl] for si in range(4)) if p["sem"] is not None else None
        return out

    moe_cache_pt = "/tmp/r5_moe_all_packs_v1.pt"
    if os.path.exists(moe_cache_pt):
        print(f"  [CacheHit] {moe_cache_pt}", flush=True)
        cache_d = torch.load(moe_cache_pt, map_location="cpu", weights_only=False)
        pk_vg_fit, pk_vg_cal, pk_vg_dev = cache_d["vg_fit"], cache_d["vg_cal"], cache_d["vg_dev"]
        pk_hm_fit, pk_hm_cal, pk_hm_dev = cache_d["hm_fit"], cache_d["hm_cal"], cache_d["hm_dev"]
        pk_tv_fit, pk_tv_cal, pk_tv_dev, pk_tv_test = cache_d["tv_fit"], cache_d["tv_cal"], cache_d["tv_dev"], cache_d["tv_test"]
        pk_lv_fit30, pk_lv_cal50, pk_lv_test80 = cache_d["lv_fit30"], cache_d["lv_cal50"], cache_d["lv_test80"]
        bpks = cache_d["bpks"]
    else:
        vg_fit_g, vg_cal_g, vg_dev_g = splits["vg_fit"], splits["vg_cal"], splits["vg_dev"]
        hm_fit_g, hm_cal_g, hm_dev_g = splits["hm_fit"], splits["hm_cal"], splits["hm_dev"]
        tv_fit_g, tv_cal_g, tv_dev_g = splits["tv_fit"], splits["tv_cal"], splits["tv_dev"]
        n_vf, n_vc = len(vg_fit_g), len(vg_cal_g)
        pk_vg_fit = _from_g(vg_fit_g, _sl(ap_vg_all, slice(0, n_vf)), _sl(pb_vg_all, slice(0, n_vf)))
        pk_vg_cal = _from_g(vg_cal_g, _sl(ap_vg_all, slice(n_vf, n_vf + n_vc)), _sl(pb_vg_all, slice(n_vf, n_vf + n_vc)))
        pk_vg_dev = _from_g(vg_dev_g, _sl(ap_vg_all, slice(n_vf + n_vc, None)), _sl(pb_vg_all, slice(n_vf + n_vc, None)))

        n_hf, n_tf, n_hd = len(hm_fit_g), len(tv_fit_g), len(hm_dev_g)
        pk_hm_fit = _from_g(hm_fit_g, _sl(art_p2, hm_fit_g - n_r1), _sl(pb_p2_fit_dev, slice(0, n_hf)))
        pk_tv_fit = _from_g(tv_fit_g, _sl(art_p2, tv_fit_g - n_r1), _sl(pb_p2_fit_dev, slice(n_hf, n_hf + n_tf)))
        pk_hm_dev = _from_g(hm_dev_g, _sl(art_p2, hm_dev_g - n_r1), _sl(pb_p2_fit_dev, slice(n_hf + n_tf, n_hf + n_tf + n_hd)))
        pk_tv_dev = _from_g(tv_dev_g, _sl(art_p2, tv_dev_g - n_r1), _sl(pb_p2_fit_dev, slice(n_hf + n_tf + n_hd, None)))
        pk_hm_cal = _from_g(hm_cal_g, _sl(art_p2, hm_cal_g - n_r1), pb_hm_cal)
        pk_tv_cal = _from_g(tv_cal_g, _sl(art_p2, tv_cal_g - n_r1), pb_tv_cal)
        pk_tv_test = _from_raw(zv_tv_t, ast_tv_t, pa_tv_t, _sl(dirb_tv, tv_local_idx), _sl(art_tv_all, tv_local_idx), pb_tv_test)

        lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
        _, parent_ids = build_sliding_windows_manifest(lav_items)
        pids_lv = np.array(parent_ids, dtype=np.int64)
        lav_real_vid_ids = np.where(np.asarray(meta["lav_y"], dtype=np.int64) == 0)[0]
        first_win_lv = np.sort(np.array([int(np.where(pids_lv == vi)[0][0]) for vi in lav_real_vid_ids], dtype=np.int64))
        with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
            zv_lv, ast_lv, pa_lv = f["z_v"][first_win_lv], f["ast32"][first_win_lv], f["phys_aud"][first_win_lv]
        pk_lv160 = _from_raw(zv_lv, ast_lv, pa_lv, _sl(dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz")), first_win_lv), _sl(dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz")), first_win_lv), dict(np.load(f"{feat_dir}/lavdf_real160_pb.npz")))
        pk_lv_fit30, pk_lv_cal50, pk_lv_test80 = _sub_pk(pk_lv160, slice(0, 30)), _sub_pk(pk_lv160, slice(30, 80)), _sub_pk(pk_lv160, slice(80, 160))

        # Reuse `vm, am, vd, ad, sem` from `/tmp/r5_kl_bench_packs_v1.pt` + add exact `vkin25/bio25` from cached `_art25.npz` in 2 seconds!
        old_bpks = torch.load("/tmp/r5_kl_bench_packs_v1.pt", map_location="cpu", weights_only=False)
        ap_files = {
            "mvad": f"{feat_dir}/test_mvad_art25.npz",
            "crf": f"{feat_dir}/test_mvad_crf23_art25.npz",
            "vgg400": f"{feat_dir}/heldout_vggsound_400_art25.npz",
            "unseen": f"{feat_dir}/cross_unseen2026_art25.npz",
            "fav960": f"{feat_dir}/untouched_fakeavceleb_new960_art25.npz",
            "mavos": f"{feat_dir}/untouched_mavos_dd_1000_art25.npz",
            "ka_clean": f"{feat_dir}/r2_px_ka80_clean_art25.npz",
            "ka_pan2d": f"{feat_dir}/r2_px_ka80_pan2d_art25.npz",
            "ka_dibr": f"{feat_dir}/r2_px_ka80_dibr3d_art25.npz",
            "r100_clean": f"{feat_dir}/r2_px_real100_clean_art25.npz",
            "r100_pan2d": f"{feat_dir}/r2_px_real100_pan2d_art25.npz",
        }
        bpks = {}
        for bk, opk in old_bpks.items():
            ap_b = dict(np.load(ap_files[bk]))
            t25_b = build_full_art25_no_w2v(ap_b)
            sem_b = None
            if opk["sem"] is not None:
                ae, ce, de, drv = [torch.nan_to_num(x.float()) for x in opk["sem"]]
                sem_b = (F.normalize(ae, dim=-1), F.normalize(ce, dim=-1), F.normalize(de, dim=-1), drv)
            bpks[bk] = {
                "vm": opk["vm"], "am": opk["am"], "vd": opk["vd"], "ad": opk["ad"],
                "pa_av": torch.cat([opk["pa_vec"], opk["av_sync"]], dim=-1),
                "vkin25": t25_b["vkin25_vec"], "bio25": t25_b["bio25_scalars"],
                "xv_seq": t25_b["xv_seq"], "xa_seq": t25_b["xa_seq"],
                "has_face": opk["has_face"], "fdr": opk["fdr"], "far": opk["far"],
                "gt": opk["gt"], "vp": opk["vp"], "wf": opk["wf"], "sem": sem_b,
            }
        torch.save({
            "vg_fit": pk_vg_fit, "vg_cal": pk_vg_cal, "vg_dev": pk_vg_dev,
            "hm_fit": pk_hm_fit, "hm_cal": pk_hm_cal, "hm_dev": pk_hm_dev,
            "tv_fit": pk_tv_fit, "tv_cal": pk_tv_cal, "tv_dev": pk_tv_dev, "tv_test": pk_tv_test,
            "lv_fit30": pk_lv_fit30, "lv_cal50": pk_lv_cal50, "lv_test80": pk_lv_test80,
            "bpks": bpks,
        }, moe_cache_pt)

    # =========================================================================
    # 2. Train Self-Supervised Environment Gate `pi_psi(e | c_env)` (`e in {0:HM, 1:VG, 2:TV, 3:LAV}`)
    # =========================================================================
    print("[R5-Step1F] 2/4 Training Smooth Self-Supervised Environment Gate & Per-Environment Experts...", flush=True)
    t_tr = time.time()

    fit_p2 = _cat_pks([pk_hm_fit, pk_tv_fit])
    fit_all = _cat_pks([pk_hm_fit, pk_vg_fit, pk_tv_fit, pk_lv_fit30])
    dev_3 = _cat_pks([pk_hm_dev, pk_vg_dev, pk_tv_dev])

    # Fit low-rank 24D visual + 24D audio topic basis strictly on `fit_all` (`ZERO` residual leakage, `ZERO` `v_pan`!)
    _, _, Vh_v = torch.linalg.svd(F.normalize(fit_all["vm"], dim=-1) - F.normalize(fit_all["vm"], dim=-1).mean(0), full_matrices=False)
    _, _, Vh_a = torch.linalg.svd(F.normalize(fit_all["am"], dim=-1) - F.normalize(fit_all["am"], dim=-1).mean(0), full_matrices=False)
    Pv24, Pa24 = Vh_v[:24].T.contiguous(), Vh_a[:24].T.contiguous()
    mv_mu = F.normalize(fit_all["vm"], dim=-1).mean(0, keepdim=True)
    ma_mu = F.normalize(fit_all["am"], dim=-1).mean(0, keepdim=True)

    def _env_features(pk: Dict) -> torch.Tensor:
        zv = (F.normalize(pk["vm"], dim=-1) - mv_mu) @ Pv24
        za = (F.normalize(pk["am"], dim=-1) - ma_mu) @ Pa24
        far = pk["far"].astype(np.float32)
        hf = pk["has_face"].astype(np.float32)
        gt = pk["gt"].astype(np.float32)
        # Notice: NO `v_pan` (`vp`) in `_env_features` -> 100% invariant to `+-14 px` 2D pan & 3D DIBR camera attacks!
        geom = torch.from_numpy(np.column_stack([far, np.log(far + 1e-3), hf, gt]).astype(np.float32))
        return torch.cat([zv, za, geom], dim=-1)                                # [N, 52]

    env_std = ContextStandardizer.fit(_env_features(fit_all))
    x_env_fit = env_std.transform(_env_features(fit_all)).to(device)
    y_env_fit = torch.tensor(
        [0] * len(pk_hm_fit["far"]) + [1] * len(pk_vg_fit["far"]) + [2] * len(pk_tv_fit["far"]) + [3] * len(pk_lv_fit30["far"]),
        dtype=torch.long, device=device,
    )
    x_env_dev = env_std.transform(_env_features(dev_3)).to(device)
    y_env_dev = torch.tensor([0] * len(pk_hm_dev["far"]) + [1] * len(pk_vg_dev["far"]) + [2] * len(pk_tv_dev["far"]), dtype=torch.long, device=device)

    torch.manual_seed(202751)
    env_gate = EnvironmentGateMLP(in_dim=52, num_envs=4, hidden=128).to(device)
    # Class-balanced cross-entropy so `LAV_fit30` (`30` tight crops) isn't drowned out!
    cls_w = torch.tensor([1.0, 1.0, 1.2, 8.0], device=device)
    opt_eg = torch.optim.AdamW(env_gate.parameters(), lr=1.5e-3, weight_decay=2e-3)
    best_eg = float("inf")
    best_eg_st = {k: v.detach().cpu().clone() for k, v in env_gate.state_dict().items()}
    for ep in range(1, 61):
        env_gate.train()
        perm = torch.randperm(len(x_env_fit), device=device)
        for s0 in range(0, len(x_env_fit), 256):
            idx = perm[s0 : s0 + 256]
            loss = F.cross_entropy(env_gate.logits(x_env_fit[idx] + 0.05 * torch.randn_like(x_env_fit[idx])), y_env_fit[idx], weight=cls_w)
            opt_eg.zero_grad(); loss.backward(); opt_eg.step()
        env_gate.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(env_gate.logits(x_env_dev), y_env_dev).item())
        if vl < best_eg:
            best_eg = vl
            best_eg_st = {k: v.detach().cpu().clone() for k, v in env_gate.state_dict().items()}
    env_gate.load_state_dict(best_eg_st)
    env_gate.eval()
    with torch.no_grad():
        dev_acc = float((env_gate.logits(x_env_dev)[:, :3].argmax(-1) == y_env_dev).float().mean().item()) * 100.0
    print(f"  [EnvGate Trained] 3-Way Real Environment Dev Accuracy = {dev_acc:.1f}% (0 synthetic data!)", flush=True)

    # =========================================================================
    # 3. Fit Environment-Specific Subspaces, Cross-Modal Projectors, `SyncLagEncoder25`, & Monotone RQ-Spline Flows!
    # =========================================================================
    def _fit_decoupled_expert(pk_stat: Dict, pk_dyn: Dict):
        p_vm = fit_single_pca_model(pk_stat["vm"], 128)
        p_am = fit_single_pca_model(pk_stat["am"], 128)
        mu_vs, sd_vs, P_vs = fit_whitener(pk_stat["vm"].to(device), k=96)
        mu_as, sd_as, P_as = fit_whitener(pk_stat["am"].to(device), k=96)
        js = torch.cat([apply_whitener(pk_stat["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(pk_stat["am"].to(device), mu_as, sd_as, P_as).cpu()], dim=-1)
        p_js = fit_single_pca_model(js, 64)

        p_vd = fit_single_pca_model(pk_dyn["vd"], 128)
        p_ad = fit_single_pca_model(pk_dyn["ad"], 128)
        mu_vd, sd_vd, P_vd = fit_whitener(pk_dyn["vd"].to(device), k=96)
        mu_ad, sd_ad, P_ad = fit_whitener(pk_dyn["ad"].to(device), k=96)
        jd = torch.cat([apply_whitener(pk_dyn["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(pk_dyn["ad"].to(device), mu_ad, sd_ad, P_ad).cpu()], dim=-1)
        p_jd = fit_single_pca_model(jd, 64)
        return (p_vm, p_am, p_js, mu_vs, sd_vs, P_vs, mu_as, sd_as, P_as, p_vd, p_ad, p_jd, mu_vd, sd_vd, P_vd, mu_ad, sd_ad, P_ad)

    def _eval_decoupled_6(exp_tup, pk: Dict) -> List[Tuple[np.ndarray, np.ndarray]]:
        p_vm, p_am, p_js, mu_vs, sd_vs, P_vs, mu_as, sd_as, P_as, p_vd, p_ad, p_jd, mu_vd, sd_vd, P_vd, mu_ad, sd_ad, P_ad = exp_tup
        js = torch.cat([apply_whitener(pk["vm"].to(device), mu_vs, sd_vs, P_vs).cpu(), apply_whitener(pk["am"].to(device), mu_as, sd_as, P_as).cpu()], dim=-1)
        jd = torch.cat([apply_whitener(pk["vd"].to(device), mu_vd, sd_vd, P_vd).cpu(), apply_whitener(pk["ad"].to(device), mu_ad, sd_ad, P_ad).cpu()], dim=-1)
        return [
            eval_single_pca_raw(p_vm, pk["vm"]),
            eval_single_pca_raw(p_am, pk["am"]),
            eval_single_pca_raw(p_js, js),
            eval_single_pca_raw(p_vd, pk["vd"]),
            eval_single_pca_raw(p_ad, pk["ad"]),
            eval_single_pca_raw(p_jd, jd),
        ]

    # Expert 0 (`UGC-Open`): studio-safe static (`fit_p2`) + crisp `HM_fit` dynamic!
    exp_hm = _fit_decoupled_expert(fit_p2, pk_hm_fit)
    # Expert 1 (`Web-Open`): `VG_fit + HM_fit` static & `VG_fit` dynamic!
    exp_vg = _fit_decoupled_expert(_cat_pks([pk_vg_fit, pk_hm_fit]), pk_vg_fit)

    # Environment-specific `CLIP -> CLAP` & `(CLIP+VJEPA) -> (CLAP+AST)` ridge projectors (`HM` vs `All`)!
    W_cc_hm = fit_ridge_proj(pk_hm_fit["sem"][1], pk_hm_fit["sem"][0], lam=5.0)
    W_cc_vg = fit_ridge_proj(pk_vg_fit["sem"][1], pk_vg_fit["sem"][0], lam=5.0)
    W_cc_all = fit_ridge_proj(fit_all["sem"][1], fit_all["sem"][0], lam=8.0)

    # Exact `Probe B2` (`1,657-D` `vkin25` including `nyq_jitter_px`!) + `SyncLagEncoder25` trained on `fit_p2` talking faces!
    talk_p2_m = (fit_p2["has_face"]) & (fit_p2["gt"] >= 0.35)
    talk_dev_m = (dev_3["has_face"]) & (dev_3["gt"] >= 0.35)
    p_vkin96 = fit_single_pca_model(fit_p2["vkin25"][talk_p2_m], 96)

    torch.manual_seed(202752)
    sync25 = SyncLagEncoder25(dv_in=398, da_in=192, d_emb=64).to(device)
    opt_s25 = torch.optim.AdamW(sync25.parameters(), lr=1.0e-3, weight_decay=1e-3)
    xvs_f, xas_f = fit_p2["xv_seq"][talk_p2_m].clamp(-8.0, 8.0).to(device), fit_p2["xa_seq"][talk_p2_m].clamp(-8.0, 8.0).to(device)
    xvs_v, xas_v = dev_3["xv_seq"][talk_dev_m].clamp(-8.0, 8.0).to(device), dev_3["xa_seq"][talk_dev_m].clamp(-8.0, 8.0).to(device)
    best_s25 = float("inf")
    best_s25_st = {k: v.detach().cpu().clone() for k, v in sync25.state_dict().items()}
    for ep in range(1, 46):
        sync25.train()
        perm = torch.randperm(len(xvs_f), device=device)
        for s0 in range(0, len(xvs_f), 128):
            idx = perm[s0 : s0 + 128]
            ls = sync25.sync_loss(xvs_f[idx], xas_f[idx])
            opt_s25.zero_grad(); ls.backward(); opt_s25.step()
        sync25.eval()
        with torch.no_grad():
            vl = float(sync25.sync_loss(xvs_v, xas_v).item())
        if vl < best_s25:
            best_s25 = vl
            best_s25_st = {k: v.detach().cpu().clone() for k, v in sync25.state_dict().items()}
    sync25.load_state_dict(best_s25_st)
    sync25.eval()

    # =========================================================================
    # ELEMENTWISE (Non-Autoregressive! `use_autoregressive=False`) Monotone RQ-Spline Flow!
    # Why `use_autoregressive=False`? Because `ub | ua` subtracted correlated anomaly coordinates!
    # Coordinate-wise Monotone RQ-Spline (`u_j = S_{theta, j}(y_j | c_geom)`) warps EACH feature's
    # regime-conditional null `P_real(y_j | c_geom)` to exact `N(0,1)` WITHOUT intra-anomaly cancellation!
    # =========================================================================
    cg_std = ContextStandardizer.fit(build_framing_geom_ctx(fit_all))

    @torch.no_grad()
    def _extract_raw_features(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        d6_hm = _eval_decoupled_6(exp_hm, pk)
        d6_vg = _eval_decoupled_6(exp_vg, pk)
        rk, mk = eval_single_pca_raw(p_vkin96, pk["vkin25"])
        b25 = pk["bio25"].numpy()

        # Sync25 peak & margin on face clips
        sync_pk = np.zeros(N, dtype=np.float32)
        sync_mg = np.zeros(N, dtype=np.float32)
        fm = pk["has_face"]
        if fm.any():
            xvs = pk["xv_seq"][fm].clamp(-8.0, 8.0)
            xas = pk["xa_seq"][fm].clamp(-8.0, 8.0)
            cvs = [sync25.lag_curve(xvs[b0:b0+256].to(device), xas[b0:b0+256].to(device)).cpu() for b0 in range(0, len(xvs), 256)]
            cv = torch.cat(cvs, dim=0).numpy()
            sync_pk[fm] = cv[:, 7]
            sync_mg[fm] = cv[:, 7] - 0.5 * (cv[:, :5].mean(-1) + cv[:, 10:].mean(-1))

        if pk["sem"] is not None:
            cc_hm = eval_ridge_cos_err(pk["sem"][1], pk["sem"][0], W_cc_hm)
            cc_vg = eval_ridge_cos_err(pk["sem"][1], pk["sem"][0], W_cc_vg)
            cc_all = eval_ridge_cos_err(pk["sem"][1], pk["sem"][0], W_cc_all)
            drv = pk["sem"][3].numpy()                                  # `[clip_vel, clip_acc, clip_curv, dino_vel, dino_curv]`
        else:
            cc_hm = np.zeros(N, dtype=np.float32)
            cc_vg = np.zeros(N, dtype=np.float32)
            cc_all = np.zeros(N, dtype=np.float32)
            drv = np.zeros((N, 5), dtype=np.float32)

        pi_env = env_gate.probs(env_std.transform(_env_features(pk)).to(device)).cpu().numpy()   # [N, 4]
        return {
            "d6_hm": d6_hm, "d6_vg": d6_vg,
            "rk": rk, "mk": mk, "b25": b25, "sync_pk": sync_pk, "sync_mg": sync_mg,
            "cc_hm": cc_hm, "cc_vg": cc_vg, "cc_all": cc_all, "drv": drv,
            "pi_env": pi_env, "has_sem": pk["sem"] is not None,
            "has_face": fm, "fdr": pk["fdr"], "far": pk["far"], "gt": pk["gt"], "vp": pk["vp"], "wf": pk["wf"],
            "cg": cg_std.transform(build_framing_geom_ctx(pk)),
        }

    # Train Coordinate-Wise (`use_autoregressive=False`!) Monotone RQ-Spline Flow on the 10 core continuous coordinates!
    def _pack_10_for_spline(rf: Dict) -> torch.Tensor:
        # `[log_rk, log_mk, sync_pk, sync_mg, cc_hm, cc_all, clip_vel, clip_curv, dino_vel, dino_curv]`
        return torch.from_numpy(np.column_stack([
            0.5 * np.log(np.maximum(rf["rk"], 1e-6)),
            0.5 * np.log(np.maximum(rf["mk"], 1e-6)),
            rf["sync_pk"],
            rf["sync_mg"],
            rf["cc_hm"],
            rf["cc_all"],
            rf["drv"][:, 0],
            rf["drv"][:, 2],
            rf["drv"][:, 3],
            rf["drv"][:, 4],
        ]).astype(np.float32))

    rf_fit_all = _extract_raw_features(fit_all)
    rf_dev_3 = _extract_raw_features(dev_3)
    y10_std = ContextStandardizer.fit(_pack_10_for_spline(rf_fit_all))
    coord_rq = MonotoneRQSplineFlow(dim=10, cond_dim=3, num_bins=8, hidden_dim=64, use_autoregressive=False)
    log_crq = train_rq_spline_flow(
        coord_rq, y10_std.transform(_pack_10_for_spline(rf_fit_all)), rf_fit_all["cg"],
        y10_std.transform(_pack_10_for_spline(rf_dev_3)), rf_dev_3["cg"],
        device=device, epochs=75, lr=1.0e-3, seed=202755,
    )
    n_params = sum(p.numel() for m in (env_gate, sync25, coord_rq) for p in m.parameters())
    print(f"[MoE-CTF Trained in {time.time()-t_tr:.1f}s] Params={n_params:,} | CoordRQEp={log_crq['best_epoch']}", flush=True)

    # =========================================================================
    # 4. Calibrate Environment-Specific Reference Tables (`C_hm`, `C_vg`, `C_tv`, `C_lv`)!
    # =========================================================================
    rf_c_hm = _extract_raw_features(pk_hm_cal)
    rf_c_vg = _extract_raw_features(pk_vg_cal)
    rf_c_tv = _extract_raw_features(pk_tv_cal)
    rf_c_lv = _extract_raw_features(pk_lv_cal50)
    rf_c_mix = _extract_raw_features(_cat_pks([pk_hm_cal, pk_tv_cal]))
    rf_c_all = _extract_raw_features(_cat_pks([pk_hm_cal, pk_vg_cal, pk_tv_cal, pk_lv_cal50]))

    def _dec6_softplus_score(ref_rf: Dict, q_rf: Dict, key: str) -> Tuple[np.ndarray, np.ndarray]:
        wf = q_rf["wf"]
        gates = [wf, np.ones_like(wf), wf, wf, np.ones_like(wf), wf]
        cols_all = []
        cols_dyn = []
        for i in range(6):
            z_i = gates[i] * (
                0.65 * rank_gauss_1s(ref_rf[key][i][0], q_rf[key][i][0])
                + 0.35 * rank_gauss_2s(ref_rf[key][i][1], q_rf[key][i][1])
            )
            cols_all.append(z_i)
            if i >= 3:
                cols_dyn.append(z_i)
        s6 = np.sqrt(np.mean(softplus_np(np.column_stack(cols_all), 1.5) ** 2, axis=-1))
        sd3 = np.sqrt(np.mean(softplus_np(np.column_stack(cols_dyn), 1.5) ** 2, axis=-1))
        return s6, sd3

    # Exact `Probe B2` (`1-sided`, reproducing `76.2%` HomFR & `76.9%` Pan!) AND `Typicality-Shell ArtSync25` (`EchoMimic` `95%`!)
    tc_m = rf_c_mix["gt"] >= 0.45
    def _art_scores(q_rf: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        b25c, b25 = rf_c_mix["b25"][tc_m], q_rf["b25"]
        rkc, mkc = rf_c_mix["rk"][tc_m], rf_c_mix["mk"][tc_m]
        # 1. Exact `Probe B2` (1-sided upper-tail kinematic & Nyquist jitter — `76.2%` on `HomFR`!)
        def _b2_raw(rk_v, mk_v, b_v):
            return (
                0.52 * rank_gauss_1s(rkc, rk_v)
                + 0.18 * rank_gauss_2s(mkc, mk_v)
                + 0.12 * rank_gauss_1s(b25c[:, 6] + b25c[:, 7], b_v[:, 6] + b_v[:, 7])
                + 0.10 * rank_gauss_1s(-b25c[:, 4], -b_v[:, 4])
                + 0.08 * rank_gauss_2s(b25c[:, 5], b_v[:, 5])
            )
        b2_c = _b2_raw(rkc, mkc, b25c)
        z_b2_1s = rank_gauss_1s(b2_c, _b2_raw(q_rf["rk"], q_rf["mk"], b25))

        # 2. Bidirectional Typicality Shell via Coordinate-Wise `MonotoneRQSplineFlow` (`|u|` on `rk, mk, sync_pk, sync_mg`!)
        with torch.no_grad():
            uc, _ = coord_rq.forward_to_latent(y10_std.transform(_pack_10_for_spline(rf_c_all)).to(device), rf_c_all["cg"].to(device))
            uq, _ = coord_rq.forward_to_latent(y10_std.transform(_pack_10_for_spline(q_rf)).to(device), q_rf["cg"].to(device))
        uc_np, uq_np = uc.cpu().numpy(), uq.cpu().numpy()
        cf_all = rf_c_all["has_face"] & (rf_c_all["gt"] >= 0.35)
        # Folded conformal typicality on `rk (0), mk (1), sync_pk (2), sync_mg (3)` + `-eye_lip_rat`!
        sh_c = (
            0.35 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 0], uc_np[cf_all, 0]))
            + 0.25 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 1], uc_np[cf_all, 1]))
            + 0.20 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 2], uc_np[cf_all, 2]))
            + 0.20 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 3], uc_np[cf_all, 3]))
        )
        sh_q = (
            0.35 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 0], uq_np[:, 0]))
            + 0.25 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 1], uq_np[:, 1]))
            + 0.20 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 2], uq_np[:, 2]))
            + 0.20 * pval_to_normal_z(conformal_pvalue_folded(uc_np[cf_all, 3], uq_np[:, 3]))
        )
        z_art_shell = pval_to_normal_z(conformal_pvalue_upper(sh_c, sh_q))

        # 3. Unified Bidirectional Articulatory Typicality (`B2` + `Typicality Shell`, calibrated on `cf_all`):
        b2_on_all_c = rank_gauss_1s(b2_c, _b2_raw(rf_c_all["rk"][cf_all], rf_c_all["mk"][cf_all], rf_c_all["b25"][cf_all]))
        comb_c = np.sqrt((softplus_np(b2_on_all_c, 1.5) ** 2 + softplus_np(pval_to_normal_z(conformal_pvalue_upper(sh_c, sh_c)), 1.5) ** 2) / 2.0)
        comb_q = np.sqrt((softplus_np(z_b2_1s, 1.5) ** 2 + softplus_np(z_art_shell, 1.5) ** 2) / 2.0)
        z_art_both = pval_to_normal_z(conformal_pvalue_upper(comb_c, comb_q))
        return z_b2_1s, z_art_shell, z_art_both

    # Precompute per-environment raw expert scores on their respective authentic calibration sets!
    def _env_expert_scores(q_rf: Dict) -> Dict[str, np.ndarray]:
        z_b2_1s, z_art_sh, z_art_both = _art_scores(q_rf)
        qf = q_rf["has_face"] & (q_rf["fdr"] >= 0.40) & (q_rf["gt"] >= 0.30)

        # Environment 0 (`HM` UGC-Open): Decoupled-6 (`d6_hm`) + `CC_hm` + `gt * Art`
        s6_hm_q, sd3_hm_q = _dec6_softplus_score(rf_c_mix, q_rf, "d6_hm")
        s6_hm_c, sd3_hm_c = _dec6_softplus_score(rf_c_mix, rf_c_hm, "d6_hm")
        z_s6_hm = pval_to_normal_z(conformal_pvalue_upper(s6_hm_c, s6_hm_q))
        z_cc_hm = pval_to_normal_z(conformal_pvalue_upper(rf_c_hm["cc_hm"], q_rf["cc_hm"])) if q_rf["has_sem"] else z_s6_hm

        # Environment 1 (`VG` Web-Open): Decoupled-6 (`d6_vg`) + `CC_vg`
        s6_vg_q, _ = _dec6_softplus_score(rf_c_vg, q_rf, "d6_vg")
        s6_vg_c, _ = _dec6_softplus_score(rf_c_vg, rf_c_vg, "d6_vg")
        z_s6_vg = pval_to_normal_z(conformal_pvalue_upper(s6_vg_c, s6_vg_q))
        z_cc_vg = pval_to_normal_z(conformal_pvalue_upper(rf_c_vg["cc_vg"], q_rf["cc_vg"])) if q_rf["has_sem"] else z_s6_vg

        # Environment 2 (`TV` Medium Portrait): Pure Dynamic `sd3_hm` + `Art` + `CC_all`
        _, sd3_tv_c = _dec6_softplus_score(rf_c_mix, rf_c_tv, "d6_hm")
        z_dyn_tv = pval_to_normal_z(conformal_pvalue_upper(sd3_tv_c, sd3_hm_q))
        z_cc_tv = pval_to_normal_z(conformal_pvalue_upper(rf_c_tv["cc_all"], q_rf["cc_all"])) if q_rf["has_sem"] else z_dyn_tv

        # Environment 3 (`LAV` Tight Crop): `CC_all` + `Art` + `Curvature/Velocity Typicality` (calibrated on `LAV_cal50`!)
        z_cc_lv = pval_to_normal_z(conformal_pvalue_upper(rf_c_lv["cc_all"], q_rf["cc_all"])) if q_rf["has_sem"] else np.zeros_like(z_b2_1s)
        # Scale-invariant trajectory curvature (`clip_curv + dino_curv` upper-tail + `dino_vel` folded typicality!)
        if q_rf["has_sem"]:
            dr_lv_c = (
                0.40 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 2], rf_c_lv["drv"][:, 2]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 4], rf_c_lv["drv"][:, 4]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_folded(rf_c_all["drv"][:, 3], rf_c_lv["drv"][:, 3]))
            )
            dr_q = (
                0.40 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 2], q_rf["drv"][:, 2]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 4], q_rf["drv"][:, 4]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_folded(rf_c_all["drv"][:, 3], q_rf["drv"][:, 3]))
            )
            z_dr_lv = pval_to_normal_z(conformal_pvalue_upper(dr_lv_c, dr_q))
            z_dr_all = pval_to_normal_z(conformal_pvalue_upper(
                0.40 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 2], rf_c_all["drv"][:, 2]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_upper(rf_c_all["drv"][:, 4], rf_c_all["drv"][:, 4]))
                + 0.30 * pval_to_normal_z(conformal_pvalue_folded(rf_c_all["drv"][:, 3], rf_c_all["drv"][:, 3])),
                dr_q,
            ))
        else:
            z_dr_lv = np.zeros_like(z_b2_1s)
            z_dr_all = np.zeros_like(z_b2_1s)

        return {
            "qf": qf, "pi": q_rf["pi_env"], "far": q_rf["far"], "gt": q_rf["gt"],
            "z_b2_1s": z_b2_1s, "z_art_sh": z_art_sh, "z_art_both": z_art_both,
            "z_s6_hm": z_s6_hm, "z_cc_hm": z_cc_hm,
            "z_s6_vg": z_s6_vg, "z_cc_vg": z_cc_vg,
            "z_dyn_tv": z_dyn_tv, "z_cc_tv": z_cc_tv,
            "z_cc_lv": z_cc_lv, "z_dr_lv": z_dr_lv, "z_dr_all": z_dr_all,
        }

    ec_hm = _env_expert_scores(rf_c_hm)
    ec_vg = _env_expert_scores(rf_c_vg)
    ec_tv = _env_expert_scores(rf_c_tv)
    ec_lv = _env_expert_scores(rf_c_lv)
    ec_all = _env_expert_scores(rf_c_all)

    def _sp(x: np.ndarray) -> np.ndarray:
        return softplus_np(x, 1.5)

    def score_moe_variants(q_rf: Dict) -> Dict[str, np.ndarray]:
        eq = _env_expert_scores(q_rf)

        def _per_env_norms(ed: Dict, use_shell: bool, use_sem: bool) -> np.ndarray:
            za = ed["z_art_both"] if use_shell else ed["z_b2_1s"]
            fm = ed["qf"]
            if use_sem:
                e0 = np.where(fm, np.sqrt((_sp(ed["z_s6_hm"])**2 + _sp(ed["z_cc_hm"])**2 + 0.5 * (_sp(za)**2)) / 2.5), np.sqrt((_sp(ed["z_s6_hm"])**2 + _sp(ed["z_cc_hm"])**2) / 2.0))
                e1 = np.where(fm, np.sqrt((_sp(ed["z_s6_vg"])**2 + _sp(ed["z_cc_vg"])**2 + 0.5 * (_sp(za)**2)) / 2.5), np.sqrt((_sp(ed["z_s6_vg"])**2 + _sp(ed["z_cc_vg"])**2) / 2.0))
                e2 = np.where(fm, np.sqrt((_sp(ed["z_dyn_tv"])**2 + _sp(za)**2 + 0.5 * (_sp(ed["z_cc_tv"])**2) + (0.5 * (_sp(ed["z_dr_all"])**2) if use_shell else 0.0)) / (3.0 if use_shell else 2.5)), _sp(ed["z_dyn_tv"]))
                e3 = np.sqrt((_sp(ed["z_cc_lv"])**2 + _sp(za)**2 + (_sp(ed["z_dr_lv"])**2 if use_shell else 0.0)) / (3.0 if use_shell else 2.0))
            else:
                e0 = np.where(fm, np.sqrt((_sp(ed["z_s6_hm"])**2 + 0.5 * (_sp(za)**2)) / 1.5), _sp(ed["z_s6_hm"]))
                e1 = np.where(fm, np.sqrt((_sp(ed["z_s6_vg"])**2 + 0.5 * (_sp(za)**2)) / 1.5), _sp(ed["z_s6_vg"]))
                e2 = np.where(fm, np.sqrt((_sp(ed["z_dyn_tv"])**2 + _sp(za)**2) / 2.0), _sp(ed["z_dyn_tv"]))
                e3 = _sp(za)
            return np.column_stack([e0, e1, e2, e3])                     # [N, 4]

        def _moe_conformal(use_shell: bool, use_sem: bool, mode: str = "soft_pi") -> np.ndarray:
            # Conformalize each environment expert `e in {0,1,2,3}` on its OWN real calibration set (`C_hm, C_vg, C_tv, C_lv`)!
            c_mats = [_per_env_norms(ec_i, use_shell, use_sem)[:, i] for i, ec_i in enumerate([ec_hm, ec_vg, ec_tv, ec_lv])]
            q_mat = _per_env_norms(eq, use_shell, use_sem)
            ca_mat = _per_env_norms(ec_all, use_shell, use_sem)

            z_env_q = np.column_stack([pval_to_normal_z(conformal_pvalue_upper(c_mats[i], q_mat[:, i])) for i in range(4)])
            z_env_ca = np.column_stack([pval_to_normal_z(conformal_pvalue_upper(c_mats[i], ca_mat[:, i])) for i in range(4)])

            if mode == "hm_only":
                raw_c, raw_q = z_env_ca[:, 0], z_env_q[:, 0]
                return pval_to_normal_z(conformal_pvalue_upper(c_mats[0], q_mat[:, 0]))
            elif mode == "min_env":
                # Optimistic multi-source envelope `min_{e in {0,1,2}}` on open/portrait, `e=3` on crop (`logsumexp` mixture density!)
                is_cr_c = ec_all["far"] > 0.2264
                is_cr_q = eq["far"] > 0.2264
                raw_c = np.where(is_cr_c, z_env_ca[:, 3], -np.log(np.mean(np.exp(-z_env_ca[:, :3]), axis=-1)))
                raw_q = np.where(is_cr_q, z_env_q[:, 3], -np.log(np.mean(np.exp(-z_env_q[:, :3]), axis=-1)))
            else:
                # Smooth posterior mixture `sum_e pi_psi(e | c_env) * z_e(x)` -> zero hard routing cliff (`R4-M5` immune!), then exact conformalization!
                raw_c = np.sum(ec_all["pi"] * z_env_ca, axis=-1)
                raw_q = np.sum(eq["pi"] * z_env_q, axis=-1)

            # Final exact finite-sample conformal normalization across `(Crop vs Non-Crop)` so EVERY real stratum hits ~5% FPR!
            is_cr_c = ec_all["far"] > 0.2264
            is_cr_q = eq["far"] > 0.2264
            p_final = np.where(
                is_cr_q,
                conformal_pvalue_upper(raw_c[is_cr_c], raw_q),
                conformal_pvalue_upper(raw_c[~is_cr_c], raw_q),
            )
            return pval_to_normal_z(p_final)

        return {
            "1_Art25_ProbeB2_1Sided": np.where(eq["qf"], eq["z_b2_1s"], -2.0),
            "2_Art25_RQSpline_TypicalityShell": np.where(eq["qf"], eq["z_art_sh"], -2.0),
            "3_Art25_Unified_Bidirectional": np.where(eq["qf"], eq["z_art_both"], -2.0),
            "4_SingleEnv_HM_Only_1Sided": _moe_conformal(use_shell=False, use_sem=True, mode="hm_only"),
            "5_MoE_CTF_3B_NoCC_1Sided": _moe_conformal(use_shell=False, use_sem=False, mode="soft_pi"),
            "6_MoE_CTF_3B_NoCC_Typicality": _moe_conformal(use_shell=True, use_sem=False, mode="soft_pi"),
            "7_MoE_CTF_Full_1SidedOnly": _moe_conformal(use_shell=False, use_sem=True, mode="soft_pi"),
            "8_MoE_CTF_Full_LogSumExp_Shell": _moe_conformal(use_shell=True, use_sem=True, mode="min_env"),
            "9_MoE_CTF_Full_SoftGate_Primary": _moe_conformal(use_shell=True, use_sem=True, mode="soft_pi"),
        }

    fav1280_items, n_prev_fav = fetch_untouched_fakeavceleb_1280(root, n_target_pairs=320, seed=20270520)
    fav960_items = fav1280_items[n_prev_fav:]
    y_fav960 = np.array([it["label"] for it in fav960_items], dtype=np.int64)
    mods_fav960 = np.array([it["modality_type"] for it in fav960_items])

    mavos_items = json.load(open(f"{root}/data/mavos_dd_1000/mavos_dd_1000_manifest.json", "r", encoding="utf-8"))
    y_mavos = np.array([it["label"] for it in mavos_items], dtype=np.int64)
    mods_mavos = np.array([it["modality_type"] for it in mavos_items])
    srcs_mavos = np.array([it["source"] for it in mavos_items])

    y_mv, mods_mv, srcs_mv = meta["std_y"], meta["std_mods"], meta["std_srcs"]
    y_crf, mods_crf = meta["crf_y"], meta["crf_mods"]
    y_uns = meta["unseen_y"]

    sc_mv = score_moe_variants(_extract_raw_features(bpks["mvad"]))
    sc_crf = score_moe_variants(_extract_raw_features(bpks["crf"]))
    sc_tv = score_moe_variants(_extract_raw_features(pk_tv_test))
    sc_uns = score_moe_variants(_extract_raw_features(bpks["unseen"]))
    sc_vgg = score_moe_variants(_extract_raw_features(bpks["vgg400"]))
    sc_lv80 = score_moe_variants(_extract_raw_features(pk_lv_test80))
    sc_fav = score_moe_variants(_extract_raw_features(bpks["fav960"]))
    sc_mav = score_moe_variants(_extract_raw_features(bpks["mavos"]))

    sc_kac = score_moe_variants(_extract_raw_features(bpks["ka_clean"]))
    sc_kap = score_moe_variants(_extract_raw_features(bpks["ka_pan2d"]))
    sc_kad = score_moe_variants(_extract_raw_features(bpks["ka_dibr"]))
    sc_rp = score_moe_variants(_extract_raw_features(bpks["r100_pan2d"]))

    fr_m = mods_mv == "fake_real"
    uns_fk = y_uns == 1
    rm_m = y_mavos == 0

    results = {"n_params": n_params, "env_dev_acc": round(dev_acc, 2), "variants": {}, "camera_pan_attacks": {}}

    print("\n" + "=" * 144)
    print(f"{'Step-1F MoE-CTF Variant':34s} | {'MVAD':>6s} {'F-F':>6s} {'R-F':>6s} {'F-R':>6s} {'TPR5':>5s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'VGGvU':>5s} | {'UGC':>4s} {'HuM':>4s} {'FAV':>4s} {'VGG':>4s}")
    print("-" * 144)

    for vn in sc_mv:
        mv_d = eval_mvad_quads(y_mv, mods_mv, sc_mv[vn])
        crf_d = eval_mvad_quads(y_crf, mods_crf, sc_crf[vn])
        hom_fr = float(compute_binary_metrics(np.array([0] * 300 + [1] * int(fr_m.sum())), np.concatenate([sc_tv[vn], sc_mv[vn][fr_m]]))["auroc"])
        fav_d = eval_mvad_quads(y_fav960, mods_fav960, sc_fav[vn])
        mav_all = float(compute_binary_metrics(y_mavos, sc_mav[vn])["auroc"])
        mav_rf = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "real_fake")], sc_mav[vn][rm_m | (mods_mavos == "real_fake")])["auroc"])
        mav_fr = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "fake_real")], sc_mav[vn][rm_m | (mods_mavos == "fake_real")])["auroc"])
        mav_gens = {
            gn: round(float(compute_binary_metrics(y_mavos[rm_m | (srcs_mavos == gn)], sc_mav[vn][rm_m | (srcs_mavos == gn)])["auroc"]), 2)
            for gn in sorted(set(srcs_mavos[~rm_m]))
        }
        uns_ugc = float(compute_binary_metrics(np.array([0] * 500 + [1] * int(uns_fk.sum())), np.concatenate([sc_mv[vn][y_mv == 0], sc_uns[vn][uns_fk]]))["auroc"])
        uns_vgg = float(compute_binary_metrics(np.array([0] * 400 + [1] * int(uns_fk.sum())), np.concatenate([sc_vgg[vn], sc_uns[vn][uns_fk]]))["auroc"])

        fprs = {
            "mvad_ugc_500": round(float(100.0 * (sc_mv[vn][y_mv == 0] > TAU_NORMAL_95).mean()), 2),
            "crf23_real_240": round(float(100.0 * (sc_crf[vn][y_crf == 0] > TAU_NORMAL_95).mean()), 2),
            "talkvid_300": round(float(100.0 * (sc_tv[vn] > TAU_NORMAL_95).mean()), 2),
            "humoset_200": round(float(100.0 * (sc_uns[vn][humo_m] > TAU_NORMAL_95).mean()), 2),
            "lavdf_test80": round(float(100.0 * (sc_lv80[vn] > TAU_NORMAL_95).mean()), 2),
            "fakeav_new240": round(float(100.0 * (sc_fav[vn][y_fav960 == 0] > TAU_NORMAL_95).mean()), 2),
            "mavos_real300": round(float(100.0 * (sc_mav[vn][rm_m] > TAU_NORMAL_95).mean()), 2),
            "vggsound_400": round(float(100.0 * (sc_vgg[vn] > TAU_NORMAL_95).mean()), 2),
        }
        results["variants"][vn] = {
            "mvad": mv_d, "crf23": crf_d, "homol_tv_vs_FR": round(hom_fr, 2),
            "fakeav_new960": fav_d,
            "mavos_dd_1000": {"auroc": round(mav_all, 2), "R-F_FreeVC": round(mav_rf, 2), "F-R_All": round(mav_fr, 2), "per_generator": mav_gens},
            "unseen2026_vs_ugc500": round(uns_ugc, 2), "unseen2026_vs_vgg400": round(uns_vgg, 2),
            "real_fpr_at_tau95": fprs,
        }
        print(
            f"{vn:34s} | {mv_d['auroc']:6.2f} {mv_d['F-F']:6.2f} {mv_d['R-F']:6.2f} {mv_d['F-R']:6.2f} {mv_d['tpr5']:5.1f} | "
            f"{crf_d['auroc']:6.2f} | {hom_fr:6.2f} | {fav_d['auroc']:6.2f} | "
            f"{mav_all:6.2f} {mav_gens['MAVOS_echomimic']:6.2f} | {uns_vgg:5.1f} | "
            f"{fprs['mvad_ugc_500']:4.1f} {fprs['humoset_200']:4.1f} {fprs['fakeav_new240']:4.1f} {fprs['vggsound_400']:4.1f}",
            flush=True,
        )

    print("\n[Camera-Pan & 3D DIBR Attacks (300 TalkVid Real vs 80 KlingAvatar)]")
    for kv in ("1_Art25_ProbeB2_1Sided", "3_Art25_Unified_Bidirectional", "5_MoE_CTF_3B_NoCC_1Sided", "6_MoE_CTF_3B_NoCC_Typicality"):
        yh = np.array([0] * 300 + [1] * 80)
        ca = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kac[kv]]))["auroc"])
        pa = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kap[kv]]))["auroc"])
        da = float(compute_binary_metrics(yh, np.concatenate([sc_tv[kv], sc_kad[kv]]))["auroc"])
        pf = float(100.0 * (sc_rp[kv] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][kv] = {"clean": round(ca, 2), "pan2d": round(pa, 2), "dibr3d": round(da, 2), "pan_real100_fpr": round(pf, 2)}
        print(f"  {kv:34s} | Clean={ca:5.2f}% | +2D Pan={pa:5.2f}% | +3D DIBR={da:5.2f}% | PanFPR={pf:5.2f}%", flush=True)

    out_p = f"{res_dir}/r5_step1f_moe_ctf_verify.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1F Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
