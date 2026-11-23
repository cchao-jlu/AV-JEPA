# -*- coding: utf-8 -*-
"""Round-5 Step-1 Fast Verification Suite: Conditional Typicality Flows (`CTF-Conformal`).

Strictly 100% Real-Only Training, Validation, and Conformal Calibration:
  - `D_fit^real` (`N = 3,109` real clips): `VG_fit (1,192)` + `HM_fit (1,100)` + `TV_fit (787)` + `LAV_Real[0:30]`
  - `D_dev^real` (`N = 450` real clips):   `VG_dev (150)`   + `HM_dev (150)`   + `TV_dev (150)` (strictly for NLL early stopping!)
  - `D_cal^real` (`N = 800` real clips):   `VG_cal (250)`   + `HM_cal (250)`   + `TV_cal (250)` + `LAV_Real[30:80]` (`50` tight crops)
  - `ZERO` synthetic videos or test benchmarks touched during representation whitening, flow training, or calibration!

Evaluates side-by-side:
  1. Theorem 3.1 Controlled Verification: 1-Sided PCA vs. 2-Sided PCA vs. Unconditional Flow vs.
     Conditional Non-Pivotal NLL vs. Conditional 1-Sided Radius vs. Conditional Pivotal Typicality Shell (`|Z_WH|`).
  2. Theorem 3.2 Controlled Verification: Source-shift invariance (`VGGSound-400` OOD Real FPR & real-vs.-real AUROC)
     and regime-shift invariance (`TalkVid`, `HuMoSet`, `LAV-DF[80:160]`, `FakeAV-New-240`, `CRF=23`).
  3. Full Benchmark Suite: `MVAD (1,616)`, `CRF=23 (996)`, `Homologous Portrait (540)`,
     `Camera-Pan & 3D DIBR Attacks (180)`, `FakeAVCeleb-New-960`, and `MAVOS-DD-1000`.
"""

from __future__ import annotations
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.articulatory25 import extract_or_load_articulatory25_cache
from causal_av_jepa.ctf_flows import (
    ConditionalCouplingFlow,
    ContextStandardizer,
    CylindricalSubspaceMap,
    TemporalArticulatoryFlow25,
    conformal_pvalue_folded,
    conformal_pvalue_upper,
    pval_to_normal_z,
    train_conditional_flow,
    wilson_hilferty_z,
)
from scripts.eval_zero_shot import compute_binary_metrics
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.p0_routeA_step1_dev_lock_v7 import compute_talking_and_fov_gates
from scripts.phase4_baselines_and_cross_bench import (
    build_sliding_windows_manifest,
    extract_public_baselines_cache,
    unpack_lavdf_subset,
)
from scripts.run_phase2_dirA_and_dirC import extract_rich_world_features
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5
from scripts.run_r2_step1_fast_verify import eval_mvad_quads, rank_gauss_1s, rank_gauss_2s
from scripts.run_r2_step2_complete_suite import build_or_load_cache, full_metrics_ci
from scripts.run_r3_step2_complete_suite import TAU_NORMAL_95, fetch_untouched_fakeavceleb_1280


# =============================================================================
# 1. Pure Within-Clip Self-Normalized Dynamic & Context Feature Builders
# =============================================================================
@torch.no_grad()
def build_macro_dyn_and_ctx(vg32: torch.Tensor, vkin32: torch.Tensor, za32: torch.Tensor, pa_vec: torch.Tensor, av_sync: torch.Tensor, far: np.ndarray, gt: np.ndarray, vp: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct `(X_dyn, X_aud_cond, C_ctx)` purely from `V-JEPA 2` (`8Hz`) + `AST` (`8Hz`) + scalar gates.

    Crucially, `X_dyn` combines:
      - Scale-invariant multi-horizon spectral roughness ratios `Std_t(Delta_h Z) / (Std_t(Delta_1 Z) + eps)`
        for `h in {2, 4, 8}` and curvature `Std_t(Delta^2 Z) / (Std_t(Delta_1 Z) + eps)` -> platform-invariant!
      - Raw multi-horizon increment dispersions `log(Std_t(Delta_h Z) + eps)` -> sensitive to trajectory freeze/jitter!
      - Cross-modal `8 Hz` synchrony & physical audio envelope summaries (`av_sync`, `pa_vec`).
    """
    zv = F.normalize(vg32.float(), dim=-1)                  # [N, 32, 1024]
    zk = F.normalize(vkin32.float(), dim=-1)                # [N, 32, 1024]
    za = F.normalize(za32[:, :, :768].float(), dim=-1)      # [N, 32, 768]

    def _mh_feats(seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_s = F.normalize(seq.mean(dim=1), dim=-1)
        d1 = (seq[:, 1:] - seq[:, :-1]).std(dim=1) + 1e-4
        d2 = (seq[:, 2:] - seq[:, :-2]).std(dim=1) + 1e-4
        d4 = (seq[:, 4:] - seq[:, :-4]).std(dim=1) + 1e-4
        d8 = (seq[:, 8:] - seq[:, :-8]).std(dim=1) + 1e-4
        acc = (seq[:, 2:] - 2.0 * seq[:, 1:-1] + seq[:, :-2]).std(dim=1) + 1e-4
        # Scale-invariant log spectral ratios (Hurst / temporal roughness profile) + log base speed
        r2 = torch.log(d2 / d1)
        r4 = torch.log(d4 / d1)
        r8 = torch.log(d8 / d1)
        racc = torch.log(acc / d1)
        l_d1 = torch.log(d1)
        # Global scalar step-norm statistics (captures frame-to-frame smoothness variance!)
        step_n = (seq[:, 1:] - seq[:, :-1]).norm(dim=-1)    # [N, 31]
        sn_mu = step_n.mean(dim=-1, keepdim=True)
        sn_sd = step_n.std(dim=-1, keepdim=True)
        sn_cv = sn_sd / (sn_mu + 1e-4)
        sn_q = torch.quantile(step_n, 0.90, dim=-1, keepdim=True) / (torch.quantile(step_n, 0.10, dim=-1, keepdim=True) + 1e-4)
        dyn_v = torch.cat([r2, r4, r8, racc, 0.35 * l_d1, sn_mu, sn_sd, sn_cv, torch.log(sn_q.clamp_min(1e-3))], dim=-1)
        return mean_s, dyn_v

    mv, dv = _mh_feats(zv)
    _, dk = _mh_feats(zk)
    ma, da = _mh_feats(za)

    # Focal-to-global motion ratio
    fg_rat = torch.log(((zk[:, 1:] - zk[:, :-1]).norm(dim=-1).mean(dim=-1, keepdim=True) + 1e-4) /
                       ((zv[:, 1:] - zv[:, :-1]).norm(dim=-1).mean(dim=-1, keepdim=True) + 1e-4))

    far_t = torch.from_numpy(np.asarray(far, dtype=np.float32)).unsqueeze(-1)
    gt_t = torch.from_numpy(np.asarray(gt, dtype=np.float32)).unsqueeze(-1)
    vp_t = torch.from_numpy(np.asarray(vp, dtype=np.float32)).unsqueeze(-1)
    meta_c = torch.cat([far_t, torch.log(far_t + 1e-3), gt_t, vp_t], dim=-1)

    x_dyn = torch.cat([dv, 0.5 * dk, da, fg_rat, pa_vec.float(), av_sync.float()], dim=-1)
    x_aud_stat = torch.cat([ma, pa_vec.float()], dim=-1)
    c_raw = torch.cat([mv, ma, meta_c], dim=-1)
    return x_dyn, x_aud_stat, c_raw


@torch.no_grad()
def build_art25_flow_inputs(ap: Dict[str, np.ndarray], vp: np.ndarray) -> Dict[str, torch.Tensor]:
    """Build 100% `Wav2Vec2`-free `25 Hz` articulatory tensors (`vlip96, vjaw96, veye96, opt16, mel64`)."""
    vlip = torch.from_numpy(ap["vlip96"].astype(np.float32))        # [N, 100, 96]
    vjaw = torch.from_numpy(ap["vjaw96"].astype(np.float32))        # [N, 100, 96]
    veye = torch.from_numpy(ap["veye96"].astype(np.float32))        # [N, 100, 96]
    opt = torch.from_numpy(ap["opt16"].astype(np.float32))          # [N, 100, 16]
    mel = torch.from_numpy(ap["mel64"].astype(np.float32))          # [N, 100, 64]

    vl_c = vlip - vlip.mean(dim=1, keepdim=True)
    vj_c = vjaw - vjaw.mean(dim=1, keepdim=True)
    ve_c = veye - veye.mean(dim=1, keepdim=True)
    dvl = torch.zeros_like(vlip); dvl[:, 1:] = vlip[:, 1:] - vlip[:, :-1]
    d2vl = torch.zeros_like(vlip); d2vl[:, 1:-1] = vlip[:, 2:] - 2.0 * vlip[:, 1:-1] + vlip[:, :-2]
    dvj = torch.zeros_like(vjaw); dvj[:, 1:] = vjaw[:, 1:] - vjaw[:, :-1]
    dve = torch.zeros_like(veye); dve[:, 1:] = veye[:, 1:] - veye[:, :-1]
    opt_c = opt[:, :, :14] - opt[:, :, :14].mean(dim=1, keepdim=True)

    xv_seq_raw = torch.cat([vl_c, dvl, d2vl, dvj, 0.5 * dve, opt_c], dim=-1)   # [N, 100, 494]

    mel_cmvn = (mel - mel.mean(dim=1, keepdim=True)) / (mel.std(dim=1, keepdim=True) + 1e-3)
    dmel = torch.zeros_like(mel_cmvn); dmel[:, 1:] = mel_cmvn[:, 1:] - mel_cmvn[:, :-1]
    d2mel = torch.zeros_like(mel_cmvn); d2mel[:, 1:-1] = mel_cmvn[:, 2:] - 2.0 * mel_cmvn[:, 1:-1] + mel_cmvn[:, :-2]
    xa_seq = torch.cat([mel_cmvn, dmel, d2mel], dim=-1)                         # [N, 100, 192]

    def _corr_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        an = (a - a.mean(dim=-1, keepdim=True)) / (a.std(dim=-1, keepdim=True) + 1e-4)
        bn = (b - b.mean(dim=-1, keepdim=True)) / (b.std(dim=-1, keepdim=True) + 1e-4)
        return (an * bn).mean(dim=-1)

    lip_open = opt[:, :, 0] + 2.0 * opt[:, :, 1]
    lip_vel = dvl.norm(dim=-1)
    jaw_vel = dvj.norm(dim=-1)
    eye_vel = dve.norm(dim=-1)
    aud_rms25 = mel[:, :, 4:48].mean(dim=-1)
    aud_flux25 = dmel.norm(dim=-1)

    ev_z = (eye_vel - eye_vel.mean(dim=-1, keepdim=True)) / (eye_vel.std(dim=-1, keepdim=True) + 1e-4)
    blink_kurt = torch.log(ev_z.pow(4).clamp(min=0.1, max=50.0).mean(dim=-1))
    nyq_d = torch.log((d2vl.norm(dim=-1).mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4))
    jaw_lip_rat = torch.log((jaw_vel.mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4))
    eye_lip_rat = torch.log((eye_vel.mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4))

    bio_s = torch.stack([
        _corr_t(lip_vel, aud_flux25),
        _corr_t(lip_open, aud_rms25),
        _corr_t(lip_vel, jaw_vel),
        jaw_lip_rat,
        eye_lip_rat,
        _corr_t(lip_open, opt[:, :, 4]),
        blink_kurt,
        nyq_d,
        _corr_t(eye_vel, aud_rms25).abs(),
        torch.log(lip_vel.mean(dim=-1) + 1e-4),
        torch.log(eye_vel.mean(dim=-1) + 1e-4),
        torch.log(opt_c.std(dim=1).mean(dim=-1) + 1e-4),
    ], dim=-1)                                                                  # [N, 12]

    # Log-transformed kinematic dispersions (`log(std + eps)` makes multiplicative CFG contraction additive!)
    vkin_raw = torch.from_numpy(ap["vkin_vec"].astype(np.float32)).clamp_min(0.0)
    x_kin = torch.cat([
        torch.log(vkin_raw + 1e-3),
        torch.log(dve.std(dim=1) + 1e-3),
        torch.log(opt_c.std(dim=1) + 1e-3),
        bio_s,
    ], dim=-1)                                                                  # [N, 1658]

    far = np.asarray(ap["face_area_ratio"], dtype=np.float32)
    fsc = np.asarray(ap["face_score_mean"], dtype=np.float32)
    fdr = np.asarray(ap["face_det_rate"], dtype=np.float32)
    voi = np.asarray(ap["voiced_ratio25"], dtype=np.float32)
    vp_a = np.asarray(vp, dtype=np.float32)
    c_qual = torch.from_numpy(np.column_stack([
        fsc, far, np.log(far + 1e-3), vp_a, voi, fdr
    ]).astype(np.float32))

    return {
        "xv_seq_raw": xv_seq_raw,
        "xa_seq": xa_seq,
        "x_kin": x_kin,
        "c_qual": c_qual,
        "has_face": torch.from_numpy(ap["has_face"].astype(np.bool_)),
        "fdr": torch.from_numpy(fdr),
    }


@torch.no_grad()
def build_sem_pb_inputs(pb: Dict[str, np.ndarray], mv: torch.Tensor, ma: torch.Tensor, far: np.ndarray, vp: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build semantic-acoustic & visual-drift vectors when `CLIP+CLAP+DINOv2` cache is available."""
    ce = F.normalize(torch.from_numpy(pb["clip_emb"].astype(np.float32)), dim=-1)
    ae = F.normalize(torch.from_numpy(pb["clap_emb"].astype(np.float32)), dim=-1)
    de = F.normalize(torch.from_numpy(pb["dino_emb"].astype(np.float32)), dim=-1)
    far_t = torch.from_numpy(np.asarray(far, dtype=np.float32)).unsqueeze(-1)
    vp_t = torch.from_numpy(np.asarray(vp, dtype=np.float32)).unsqueeze(-1)

    drift_vec = torch.from_numpy(np.column_stack([
        np.log(np.maximum(pb["clip_vel"].astype(np.float32), 1e-5)),
        np.log(np.maximum(pb["clip_acc"].astype(np.float32), 1e-5)),
        np.log(np.maximum(pb["clip_curv"].astype(np.float32), 1e-5)),
        np.log(np.maximum(pb["dino_vel"].astype(np.float32), 1e-5)),
        np.log(np.maximum(pb["dino_curv"].astype(np.float32), 1e-5)),
    ]).astype(np.float32))

    y_sem_aud = torch.cat([ae, ma], dim=-1)                                     # [N, 512 + 768 = 1280]
    c_sem_vis = torch.cat([ce, de, mv, far_t, torch.log(far_t + 1e-3), vp_t], dim=-1)
    return y_sem_aud, c_sem_vis, drift_vec


# =============================================================================
# 2. Main Training & Multi-Benchmark Verification Pipeline
# =============================================================================
def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    os.makedirs(res_dir, exist_ok=True)
    device = torch.device("cuda:0")

    yunet_onnx = f"{root}/models/face_detection_yunet_2023mar.onnx"
    dino_dir = f"{root}/models/dinov2-small"
    clip_dir = f"{root}/models/clip-vit-b16"
    clap_dir = f"{root}/models/clap-htsat"

    print("[R5-Step1] 1/5 Loading real-only splits & completing missing real-only caches...", flush=True)
    payload = build_or_load_cache("/tmp/r2_fast_R.pt")
    _, meta = payload["R"], payload["meta"]
    humo_m = meta["unseen_srcs"] == "HumoSet_Real"

    dev_cache = torch.load(f"{feat_dir}/p0_dev_only_extracted_v6_cache.pt", map_location="cpu", weights_only=False)
    s_all, sv5_all, splits = dev_cache["s_all"], dev_cache["sv5_all"], dev_cache["splits"]

    with h5py.File(f"{feat_dir}/train_real.h5", "r") as f:
        n_r1 = len(f["z_v"])
        r1_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    with h5py.File(f"{feat_dir}/train_real_phase2_mvad.h5", "r") as f:
        sp2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        p2_paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        n_hm = int((sp2 == "HarmonySet").sum())
        tv_local_idx = splits["tv_test_locked_offset"] - (n_r1 + n_hm)
        zv_tv_t = f["z_v"][n_hm:][tv_local_idx]
        pa_tv_t = f["phys_aud"][n_hm:][tv_local_idx]
        ast_tv_t = f["ast32"][n_hm:][tv_local_idx]

    vg_fit_g, vg_cal_g, vg_dev_g = splits["vg_fit"], splits["vg_cal"], splits["vg_dev"]
    hm_fit_g, hm_cal_g, hm_dev_g = splits["hm_fit"], splits["hm_cal"], splits["hm_dev"]
    tv_fit_g, tv_cal_g, tv_dev_g = splits["tv_fit"], splits["tv_cal"], splits["tv_dev"]
    tv_test_g = splits["tv_test_locked_offset"]
    all_tr_cal_dev = set(vg_fit_g) | set(vg_cal_g) | set(vg_dev_g) | set(hm_fit_g) | set(hm_cal_g) | set(hm_dev_g) | set(tv_fit_g) | set(tv_cal_g) | set(tv_dev_g)
    assert len(all_tr_cal_dev & set(tv_test_g)) == 0, "Split overlap with tv_test_g!"

    # Cache `art25` for `vg_cal (250)` + `vg_dev (150)` (`400` clips, ~75s once) & `vg_fit` (`1,192` clips -> fast face check!)
    vg_all_idx = np.concatenate([vg_fit_g, vg_cal_g, vg_dev_g])
    vg_all_paths = [r1_paths[i] for i in vg_all_idx]
    ap_vg_all = extract_or_load_articulatory25_cache(f"{feat_dir}/vg_real_1592_art25.npz", vg_all_paths, yunet_onnx, dino_dir, device)
    pb_vg_all = extract_public_baselines_cache(f"{feat_dir}/vg_real_1592_pb.npz", vg_all_paths, clip_dir, clap_dir, dino_dir, device)

    p2_fit_dev_idx = np.concatenate([hm_fit_g, tv_fit_g, hm_dev_g, tv_dev_g])
    p2_fit_dev_paths = [p2_paths[i - n_r1] for i in p2_fit_dev_idx]
    pb_p2_fit_dev = extract_public_baselines_cache(f"{feat_dir}/p2_fit_dev_2187_pb.npz", p2_fit_dev_paths, clip_dir, clap_dir, dino_dir, device)

    pb_hm_cal = extract_public_baselines_cache(f"{feat_dir}/hm_cal_250_pb.npz", [p2_paths[i - n_r1] for i in hm_cal_g], clip_dir, clap_dir, dino_dir, device)
    pb_tv_cal = extract_public_baselines_cache(f"{feat_dir}/tv_cal_250_pb.npz", [p2_paths[i - n_r1] for i in tv_cal_g], clip_dir, clap_dir, dino_dir, device)
    pb_tv_test = extract_public_baselines_cache(f"{feat_dir}/tv_test_300_pb.npz", [p2_paths[i - n_r1] for i in tv_test_g], clip_dir, clap_dir, dino_dir, device)

    art_hm = dict(np.load(f"{feat_dir}/harmony_real_art25.npz"))
    art_tv_all = dict(np.load(f"{feat_dir}/talkvid_real_art25.npz"))
    art_p2 = {k: np.concatenate([art_hm[k], art_tv_all[k]], axis=0) for k in art_hm}

    # Unpack LAV-DF Real 160 (`0:30` -> fit, `30:80` -> cal, `80:160` -> strictly held-out test!)
    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    _, parent_ids = build_sliding_windows_manifest(lav_items)
    pids_lv = np.array(parent_ids, dtype=np.int64)
    y_lav = np.asarray(meta["lav_y"], dtype=np.int64)
    lav_real_vid_ids = np.where(y_lav == 0)[0]
    first_win_lv = np.sort(np.array([int(np.where(pids_lv == vi)[0][0]) for vi in lav_real_vid_ids], dtype=np.int64))
    with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
        zv_lv_160, ast_lv_160, pa_lv_160 = f["z_v"][first_win_lv], f["ast32"][first_win_lv], f["phys_aud"][first_win_lv]
    bp_lv_all = dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz"))
    ap_lv_all = dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz"))
    pb_lv_real160 = dict(np.load(f"{feat_dir}/lavdf_real160_pb.npz"))

    # Helper to assemble a uniform dict for any dataset!
    def _pack_from_raw(zv, ast, pa, bp, ap, pb: Optional[Dict] = None) -> Dict:
        sd = extract_rich_world_features(zv, ast, pa)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        gt, wf = compute_talking_and_fov_gates(ap, sv5["mc_X"])
        vp = sv5["mc_X"][:, 0]
        far = ap["face_area_ratio"]
        x_dyn, x_aud_s, c_raw = build_macro_dyn_and_ctx(sd["vg32"], sd["vkin32"], sd["za32"], sd["pa_vec"], sd["av_sync"], far, gt, vp)
        art_d = build_art25_flow_inputs(ap, vp)
        mv = F.normalize(sd["vg32"].float().mean(dim=1), dim=-1)
        ma = F.normalize(sd["za32"][:, :, :768].float().mean(dim=1), dim=-1)
        sem_d = build_sem_pb_inputs(pb, mv, ma, far, vp) if pb is not None else None
        return {
            "x_dyn": x_dyn, "x_aud_s": x_aud_s, "c_raw": c_raw,
            "mv": mv, "ma": ma, "art": art_d, "sem": sem_d,
            "far": far, "gt": gt, "vp": vp, "wf": wf,
        }

    def _pack_from_cached_global(idx_g: np.ndarray, ap_sub: Dict[str, np.ndarray], pb_sub: Dict[str, np.ndarray]) -> Dict:
        vp = sv5_all["mc_X"][idx_g, 0]
        gt, wf = compute_talking_and_fov_gates(ap_sub, sv5_all["mc_X"][idx_g])
        far = ap_sub["face_area_ratio"]
        x_dyn, x_aud_s, c_raw = build_macro_dyn_and_ctx(
            s_all["vg32"][idx_g], s_all["vkin32"][idx_g], s_all["za32"][idx_g],
            s_all["pa_vec"][idx_g], s_all["av_sync"][idx_g], far, gt, vp,
        )
        art_d = build_art25_flow_inputs(ap_sub, vp)
        mv = F.normalize(s_all["vg32"][idx_g].float().mean(dim=1), dim=-1)
        ma = F.normalize(s_all["za32"][idx_g, :, :768].float().mean(dim=1), dim=-1)
        sem_d = build_sem_pb_inputs(pb_sub, mv, ma, far, vp)
        return {
            "x_dyn": x_dyn, "x_aud_s": x_aud_s, "c_raw": c_raw,
            "mv": mv, "ma": ma, "art": art_d, "sem": sem_d,
            "far": far, "gt": gt, "vp": vp, "wf": wf,
        }

    def _slice_dict(d: Dict[str, np.ndarray], sl) -> Dict[str, np.ndarray]:
        return {k: v[sl] for k, v in d.items()}

    def _concat_packs(packs: List[Dict]) -> Dict:
        out = {}
        for k in ("x_dyn", "x_aud_s", "c_raw", "mv", "ma"):
            out[k] = torch.cat([p[k] for p in packs], dim=0)
        for k in ("far", "gt", "vp", "wf"):
            out[k] = np.concatenate([p[k] for p in packs], axis=0)
        out["art"] = {ak: torch.cat([p["art"][ak] for p in packs], dim=0) for ak in packs[0]["art"]}
        if all(p["sem"] is not None for p in packs):
            out["sem"] = tuple(torch.cat([p["sem"][si] for p in packs], dim=0) for si in range(3))
        else:
            out["sem"] = None
        return out

    n_vf, n_vc = len(vg_fit_g), len(vg_cal_g)
    pk_vg_fit = _pack_from_cached_global(vg_fit_g, _slice_dict(ap_vg_all, slice(0, n_vf)), _slice_dict(pb_vg_all, slice(0, n_vf)))
    pk_vg_cal = _pack_from_cached_global(vg_cal_g, _slice_dict(ap_vg_all, slice(n_vf, n_vf + n_vc)), _slice_dict(pb_vg_all, slice(n_vf, n_vf + n_vc)))
    pk_vg_dev = _pack_from_cached_global(vg_dev_g, _slice_dict(ap_vg_all, slice(n_vf + n_vc, None)), _slice_dict(pb_vg_all, slice(n_vf + n_vc, None)))

    n_hf, n_tf, n_hd = len(hm_fit_g), len(tv_fit_g), len(hm_dev_g)
    pk_hm_fit = _pack_from_cached_global(hm_fit_g, _slice_dict(art_p2, hm_fit_g - n_r1), _slice_dict(pb_p2_fit_dev, slice(0, n_hf)))
    pk_tv_fit = _pack_from_cached_global(tv_fit_g, _slice_dict(art_p2, tv_fit_g - n_r1), _slice_dict(pb_p2_fit_dev, slice(n_hf, n_hf + n_tf)))
    pk_hm_dev = _pack_from_cached_global(hm_dev_g, _slice_dict(art_p2, hm_dev_g - n_r1), _slice_dict(pb_p2_fit_dev, slice(n_hf + n_tf, n_hf + n_tf + n_hd)))
    pk_tv_dev = _pack_from_cached_global(tv_dev_g, _slice_dict(art_p2, tv_dev_g - n_r1), _slice_dict(pb_p2_fit_dev, slice(n_hf + n_tf + n_hd, None)))

    pk_hm_cal = _pack_from_cached_global(hm_cal_g, _slice_dict(art_p2, hm_cal_g - n_r1), pb_hm_cal)
    pk_tv_cal = _pack_from_cached_global(tv_cal_g, _slice_dict(art_p2, tv_cal_g - n_r1), pb_tv_cal)
    pk_tv_test = _pack_from_cached_global(tv_test_g, _slice_dict(art_p2, tv_test_g - n_r1), pb_tv_test)

    pk_lv_real160 = _pack_from_raw(
        zv_lv_160, ast_lv_160, pa_lv_160,
        _slice_dict(bp_lv_all, first_win_lv), _slice_dict(ap_lv_all, first_win_lv), pb_lv_real160,
    )
    del zv_lv_160, ast_lv_160, pa_lv_160, bp_lv_all, ap_lv_all
    def _sub_pack(pk: Dict, sl) -> Dict:
        return {
            "x_dyn": pk["x_dyn"][sl], "x_aud_s": pk["x_aud_s"][sl], "c_raw": pk["c_raw"][sl],
            "mv": pk["mv"][sl], "ma": pk["ma"][sl],
            "art": {ak: av[sl] for ak, av in pk["art"].items()},
            "sem": tuple(sv[sl] for sv in pk["sem"]) if pk["sem"] is not None else None,
            "far": pk["far"][sl], "gt": pk["gt"][sl], "vp": pk["vp"][sl], "wf": pk["wf"][sl],
        }

    pk_lv_fit30 = _sub_pack(pk_lv_real160, slice(0, 30))
    pk_lv_cal50 = _sub_pack(pk_lv_real160, slice(30, 80))
    pk_lv_test80 = _sub_pack(pk_lv_real160, slice(80, 160))

    fit_pk = _concat_packs([pk_vg_fit, pk_hm_fit, pk_tv_fit, pk_lv_fit30])
    dev_pk = _concat_packs([pk_vg_dev, pk_hm_dev, pk_tv_dev])
    cal_pk = _concat_packs([pk_vg_cal, pk_hm_cal, pk_tv_cal, pk_lv_cal50])
    print(f"[Splits Ready] D_fit^real={len(fit_pk['far'])}, D_dev^real={len(dev_pk['far'])}, D_cal^real={len(cal_pk['far'])}", flush=True)

    # =========================================================================
    # 3. Fit Cylindrical Subspace Maps & Train All Conditional Flows (`100% Real-Only`)
    # =========================================================================
    print("[R5-Step1] 2/5 Training Conditional Typicality Flows (`DynFlow`, `ArtFlow25`, `SemFlow3B`, `SemFlowCC`) on D_fit^real...", flush=True)
    t_tr = time.time()

    # Context low-rank compression (`mv -> 28D`, `ma -> 28D` + 4 scalar regime cues = `60D`)
    ctx_mv_map = CylindricalSubspaceMap.fit(fit_pk["mv"], d_active=28, shrinkage=2e-2, device=device)
    ctx_ma_map = CylindricalSubspaceMap.fit(fit_pk["ma"], d_active=28, shrinkage=2e-2, device=device)

    def _encode_ctx_dyn(pk: Dict) -> torch.Tensor:
        cv = ctx_mv_map.transform(pk["mv"])
        ca = ctx_ma_map.transform(pk["ma"])
        meta_c = pk["c_raw"][:, -4:]
        return torch.cat([cv, ca, meta_c], dim=-1)

    c_dyn_fit_raw = _encode_ctx_dyn(fit_pk)
    c_dyn_std = ContextStandardizer.fit(c_dyn_fit_raw)
    c_dyn_fit = c_dyn_std.transform(c_dyn_fit_raw)
    c_dyn_dev = c_dyn_std.transform(_encode_ctx_dyn(dev_pk))

    # Flow 1: `DynFlow-8Hz` (`d_active=79 -> dim=80`)
    dyn_map = CylindricalSubspaceMap.fit(fit_pk["x_dyn"], d_active=79, shrinkage=2e-2, device=device)
    y_dyn_fit = dyn_map.transform(fit_pk["x_dyn"])
    y_dyn_dev = dyn_map.transform(dev_pk["x_dyn"])

    dyn_flow = ConditionalCouplingFlow(dim=y_dyn_fit.shape[1], cond_dim=c_dyn_fit.shape[1], num_layers=4, hidden_dim=192, seed=202701)
    log_dyn = train_conditional_flow(dyn_flow, y_dyn_fit, c_dyn_fit, y_dyn_dev, c_dyn_dev, device=device, epochs=85, lr=1.4e-3, seed=202701)

    # Also train an UNCONDITIONAL flow (`c = 0`) on `y_dyn` for Theorem 3.2 ablation!
    uncond_flow = ConditionalCouplingFlow(dim=y_dyn_fit.shape[1], cond_dim=1, num_layers=4, hidden_dim=192, seed=202799)
    log_uncond = train_conditional_flow(
        uncond_flow, y_dyn_fit, torch.zeros(len(y_dyn_fit), 1), y_dyn_dev, torch.zeros(len(y_dyn_dev), 1),
        device=device, epochs=85, lr=1.4e-3, seed=202799,
    )

    # Flow 2a: `SemFlow-3B` (`V-JEPA 2` visual context -> `AST` static acoustic manifold, `dim=64`)
    aud3b_map = CylindricalSubspaceMap.fit(fit_pk["x_aud_s"], d_active=63, shrinkage=2e-2, device=device)
    def _encode_ctx_vis3b(pk: Dict) -> torch.Tensor:
        cv = ctx_mv_map.transform(pk["mv"])
        return torch.cat([cv, pk["c_raw"][:, -4:]], dim=-1)
    c_vis3b_std = ContextStandardizer.fit(_encode_ctx_vis3b(fit_pk))
    c_vis3b_fit = c_vis3b_std.transform(_encode_ctx_vis3b(fit_pk))
    c_vis3b_dev = c_vis3b_std.transform(_encode_ctx_vis3b(dev_pk))
    y_aud3b_fit = aud3b_map.transform(fit_pk["x_aud_s"])
    y_aud3b_dev = aud3b_map.transform(dev_pk["x_aud_s"])
    sem3b_flow = ConditionalCouplingFlow(dim=y_aud3b_fit.shape[1], cond_dim=c_vis3b_fit.shape[1], num_layers=4, hidden_dim=160, seed=202703)
    log_sem3b = train_conditional_flow(
        sem3b_flow, y_aud3b_fit, c_vis3b_fit,
        y_aud3b_dev, c_vis3b_dev,
        device=device, epochs=85, lr=1.4e-3, seed=202703,
    )

    # Flow 2b: `SemFlow-CC` (`CLIP+DINOv2+V-JEPA 2` visual context -> `CLAP+AST` acoustic manifold, `dim=64`) + `DriftFlow`
    semcc_aud_map = CylindricalSubspaceMap.fit(fit_pk["sem"][0], d_active=63, shrinkage=2e-2, device=device)
    semcc_vis_map = CylindricalSubspaceMap.fit(fit_pk["sem"][1][:, :-3], d_active=47, shrinkage=2e-2, device=device)
    def _encode_ctx_semcc(pk: Dict) -> torch.Tensor:
        return torch.cat([semcc_vis_map.transform(pk["sem"][1][:, :-3]), pk["sem"][1][:, -3:]], dim=-1)
    c_semcc_std = ContextStandardizer.fit(_encode_ctx_semcc(fit_pk))
    c_semcc_fit = c_semcc_std.transform(_encode_ctx_semcc(fit_pk))
    c_semcc_dev = c_semcc_std.transform(_encode_ctx_semcc(dev_pk))
    y_semcc_fit = semcc_aud_map.transform(fit_pk["sem"][0])
    y_semcc_dev = semcc_aud_map.transform(dev_pk["sem"][0])
    semcc_flow = ConditionalCouplingFlow(dim=y_semcc_fit.shape[1], cond_dim=c_semcc_fit.shape[1], num_layers=4, hidden_dim=192, seed=202704)
    log_semcc = train_conditional_flow(
        semcc_flow, y_semcc_fit, c_semcc_fit,
        y_semcc_dev, c_semcc_dev,
        device=device, epochs=85, lr=1.4e-3, seed=202704,
    )

    drift_std = ContextStandardizer.fit(fit_pk["sem"][2])
    y_drift_fit = drift_std.transform(fit_pk["sem"][2])
    y_drift_dev = drift_std.transform(dev_pk["sem"][2])
    drift_flow = ConditionalCouplingFlow(dim=y_drift_fit.shape[1], cond_dim=c_semcc_fit.shape[1], num_layers=3, hidden_dim=96, seed=202705)
    log_drift = train_conditional_flow(
        drift_flow, y_drift_fit, c_semcc_fit,
        y_drift_dev, c_semcc_dev,
        device=device, epochs=80, lr=1.4e-3, seed=202705,
    )

    # Flow 3: `ArtFlow-25Hz` (`TemporalArticulatoryFlow25` trained strictly on real face clips in `D_fit^real`!)
    fit_face_m = (fit_pk["art"]["has_face"]) & (fit_pk["art"]["fdr"] >= 0.45)
    dev_face_m = (dev_pk["art"]["has_face"]) & (dev_pk["art"]["fdr"] >= 0.45)
    print(f"  [ArtFlow-25Hz] Real face clips: fit={int(fit_face_m.sum())}, dev={int(dev_face_m.sum())}", flush=True)

    # Fit framewise PCA (`494 -> 47 + 1 = 48`) and clip-kinematic PCA (`1658 -> 63 + 1 = 64`) on real face clips
    xv_fit_flat = fit_pk["art"]["xv_seq_raw"][fit_face_m].reshape(-1, 494)
    # Subsample 30,000 frames for fast exact SVD
    g_svd = torch.Generator().manual_seed(2027)
    sub_f = torch.randperm(len(xv_fit_flat), generator=g_svd)[:30000]
    art_seq_map = CylindricalSubspaceMap.fit(xv_fit_flat[sub_f], d_active=47, shrinkage=2e-2, device=device)
    art_kin_map = CylindricalSubspaceMap.fit(fit_pk["art"]["x_kin"][fit_face_m], d_active=63, shrinkage=2e-2, device=device)
    c_qual_std = ContextStandardizer.fit(fit_pk["art"]["c_qual"][fit_face_m])

    def _prep_art_tensors(art_d: Dict[str, torch.Tensor], mask: Optional[torch.Tensor] = None):
        xvs = art_d["xv_seq_raw"][mask] if mask is not None else art_d["xv_seq_raw"]
        xas = art_d["xa_seq"][mask] if mask is not None else art_d["xa_seq"]
        xk = art_d["x_kin"][mask] if mask is not None else art_d["x_kin"]
        cq = art_d["c_qual"][mask] if mask is not None else art_d["c_qual"]
        B, T, D = xvs.shape
        y_seq = art_seq_map.transform(xvs.reshape(B * T, D)).reshape(B, T, -1)
        y_kin = art_kin_map.transform(xk)
        c_q = c_qual_std.transform(cq)
        return y_seq, y_kin, xas.clamp(-8.0, 8.0), c_q

    yv_s_fit, y_k_fit, xa_s_fit, cq_fit = _prep_art_tensors(fit_pk["art"], fit_face_m)
    yv_s_dev, y_k_dev, xa_s_dev, cq_dev = _prep_art_tensors(dev_pk["art"], dev_face_m)

    torch.manual_seed(202706)
    art_flow = TemporalArticulatoryFlow25(frame_dim=yv_s_fit.shape[-1], kin_dim=y_k_fit.shape[-1], aud_seq_dim=192, qual_dim=6, hidden_tcn=96).to(device)
    opt_art = torch.optim.AdamW(art_flow.parameters(), lr=1.3e-3, weight_decay=2e-4)
    sch_art = torch.optim.lr_scheduler.CosineAnnealingLR(opt_art, T_max=80, eta_min=8e-5)

    yvs_f_d, yk_f_d, xas_f_d, cqf_d = yv_s_fit.to(device), y_k_fit.to(device), xa_s_fit.to(device), cq_fit.to(device)
    yvs_v_d, yk_v_d, xas_v_d, cqv_d = yv_s_dev.to(device), y_k_dev.to(device), xa_s_dev.to(device), cq_dev.to(device)
    best_art_dev = float("inf")
    best_art_st = {k: v.detach().cpu().clone() for k, v in art_flow.state_dict().items()}
    best_art_ep = 0
    Nf = len(yvs_f_d)

    for ep in range(1, 81):
        art_flow.train()
        perm = torch.randperm(Nf, device=device)
        for s0 in range(0, Nf, 128):
            idx = perm[s0 : s0 + 128]
            out = art_flow.forward_all(
                yvs_f_d[idx] + 0.04 * torch.randn_like(yvs_f_d[idx]),
                yk_f_d[idx] + 0.05 * torch.randn_like(yk_f_d[idx]),
                xas_f_d[idx],
                cqf_d[idx] + 0.02 * torch.randn_like(cqf_d[idx]),
            )
            opt_art.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(art_flow.parameters(), 3.0)
            opt_art.step()
        sch_art.step()

        art_flow.eval()
        with torch.no_grad():
            dev_loss = float(art_flow.forward_all(yvs_v_d, yk_v_d, xas_v_d, cqv_d)["loss"].item())
        if dev_loss < best_art_dev:
            best_art_dev = dev_loss
            best_art_st = {k: v.detach().cpu().clone() for k, v in art_flow.state_dict().items()}
            best_art_ep = ep

    art_flow.load_state_dict(best_art_st)
    art_flow.eval()
    n_trainable_params = sum(p.numel() for m in (dyn_flow, sem3b_flow, semcc_flow, drift_flow, art_flow) for p in m.parameters())
    print(f"[Flows Trained in {time.time()-t_tr:.1f}s] Total trainable flow params={n_trainable_params:,} | DynEp={log_dyn['best_epoch']} SemCCEp={log_semcc['best_epoch']} ArtEp={best_art_ep}", flush=True)

    # =========================================================================
    # 4. Score Extractor & Conformal Calibration Engine on `D_cal^real` (`N = 800`)
    # =========================================================================
    @torch.no_grad()
    def extract_ctf_components(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        yd = dyn_map.transform(pk["x_dyn"]).to(device)
        cd = c_dyn_std.transform(_encode_ctx_dyn(pk)).to(device)
        u_dyn, ld_dyn = dyn_flow.forward_to_latent(yd, cd)
        u_unc, _ = uncond_flow.forward_to_latent(yd, torch.zeros(N, 1, device=device))

        d_dyn = yd.shape[1]
        z_dyn_wh = wilson_hilferty_z(u_dyn.pow(2).mean(dim=-1).cpu().numpy(), d_dyn)
        z_unc_wh = wilson_hilferty_z(u_unc.pow(2).mean(dim=-1).cpu().numpy(), d_dyn)
        nll_dyn = (0.5 * u_dyn.pow(2).sum(dim=-1) - ld_dyn).cpu().numpy() / float(d_dyn)
        pca_dyn_r = yd.pow(2).mean(dim=-1).cpu().numpy()

        ya3 = aud3b_map.transform(pk["x_aud_s"]).to(device)
        cv3 = c_vis3b_std.transform(_encode_ctx_vis3b(pk)).to(device)
        u_sem3b, _ = sem3b_flow.forward_to_latent(ya3, cv3)
        z_sem3b_wh = wilson_hilferty_z(u_sem3b.pow(2).mean(dim=-1).cpu().numpy(), ya3.shape[1])

        if pk["sem"] is not None:
            ysc = semcc_aud_map.transform(pk["sem"][0]).to(device)
            csc = c_semcc_std.transform(_encode_ctx_semcc(pk)).to(device)
            u_semcc, _ = semcc_flow.forward_to_latent(ysc, csc)
            z_semcc_wh = wilson_hilferty_z(u_semcc.pow(2).mean(dim=-1).cpu().numpy(), ysc.shape[1])

            ydr = drift_std.transform(pk["sem"][2]).to(device)
            u_dr, _ = drift_flow.forward_to_latent(ydr, csc)
            z_drift_wh = wilson_hilferty_z(u_dr.pow(2).mean(dim=-1).cpu().numpy(), ydr.shape[1])
        else:
            z_semcc_wh = z_sem3b_wh.copy()
            z_drift_wh = np.zeros(N, dtype=np.float64)

        # Articulatory flow ONLY on clips with valid detected faces (`has_face & fdr >= 0.40`)
        face_m = (pk["art"]["has_face"].numpy()) & (pk["art"]["fdr"].numpy() >= 0.40)
        z_art_kin = np.zeros(N, dtype=np.float64)
        z_art_seq = np.zeros(N, dtype=np.float64)
        lag_c = np.zeros(N, dtype=np.float64)
        pca_art_r = np.zeros(N, dtype=np.float64)

        if face_m.any():
            f_idx = np.where(face_m)[0]
            yvs, yk, xas, cq = _prep_art_tensors(pk["art"], torch.from_numpy(face_m))
            pca_art_r[f_idx] = yk.pow(2).mean(dim=-1).numpy()
            for b0 in range(0, len(f_idx), 256):
                sl = slice(b0, b0 + 256)
                out_a = art_flow.forward_all(yvs[sl].to(device), yk[sl].to(device), xas[sl].to(device), cq[sl].to(device))
                z_art_kin[f_idx[sl]] = wilson_hilferty_z(out_a["u_kin"].pow(2).mean(dim=-1).cpu().numpy(), yk.shape[-1])
                z_art_seq[f_idx[sl]] = wilson_hilferty_z(out_a["u_seq"].pow(2).mean(dim=(1, 2)).cpu().numpy(), yvs.shape[-1] * 12.0)
                lag_c[f_idx[sl]] = out_a["lag_contrast"].cpu().numpy()

        return {
            "z_dyn_wh": z_dyn_wh,
            "z_unc_wh": z_unc_wh,
            "nll_dyn": nll_dyn,
            "pca_dyn_r": pca_dyn_r,
            "z_sem3b_wh": z_sem3b_wh,
            "z_semcc_wh": z_semcc_wh,
            "z_drift_wh": z_drift_wh,
            "z_art_kin": z_art_kin,
            "z_art_seq": z_art_seq,
            "lag_c": lag_c,
            "pca_art_r": pca_art_r,
            "face_m": face_m,
            "far": pk["far"],
            "gt": pk["gt"],
            "vp": pk["vp"],
        }

    cal_c = extract_ctf_components(cal_pk)
    cal_face = cal_c["face_m"]
    tau_crop = float(np.quantile(pk_tv_fit["far"], 0.998))
    cal_crop = cal_c["far"] > tau_crop
    cal_noncrop = ~cal_crop

    def score_ctf_variants(qc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        qf = qc["face_m"]
        q_crop = qc["far"] > tau_crop

        # 1. Theorem 3.1 & 3.2 Controlled Ablation Scores:
        # (a) Linear PCA 1-sided vs 2-sided on Articulatory + Dynamic
        z_pca_dyn_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["pca_dyn_r"][cal_noncrop], qc["pca_dyn_r"]))
        z_pca_art_1s = np.where(qf, pval_to_normal_z(conformal_pvalue_upper(cal_c["pca_art_r"][cal_face], qc["pca_art_r"])), 0.0)
        z_pca_art_2s = np.where(qf, pval_to_normal_z(conformal_pvalue_folded(cal_c["pca_art_r"][cal_face], qc["pca_art_r"])), 0.0)

        # (b) Unconditional Flow vs Conditional Non-Pivotal NLL vs Conditional Pivotal 1-Sided vs Pivotal Typicality Shell!
        z_unc_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_unc_wh"], qc["z_unc_wh"]))
        z_nll_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["nll_dyn"], qc["nll_dyn"]))
        z_dyn_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_dyn_wh"], qc["z_dyn_wh"]))
        z_dyn_shell = pval_to_normal_z(conformal_pvalue_folded(cal_c["z_dyn_wh"], qc["z_dyn_wh"]))

        # Articulatory Flow: 1-Sided vs Pivotal Typicality Shell (`|Z_WH|`) + Lag Typicality!
        p_akin_1s = conformal_pvalue_upper(cal_c["z_art_kin"][cal_face], qc["z_art_kin"])
        p_akin_sh = conformal_pvalue_folded(cal_c["z_art_kin"][cal_face], qc["z_art_kin"])
        p_aseq_sh = conformal_pvalue_folded(cal_c["z_art_seq"][cal_face], qc["z_art_seq"])
        p_alag_sh = conformal_pvalue_folded(cal_c["lag_c"][cal_face], qc["lag_c"])

        raw_art_1s_cal = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_art_kin"][cal_face], cal_c["z_art_kin"][cal_face]))
        raw_art_sh_cal = (
            pval_to_normal_z(conformal_pvalue_folded(cal_c["z_art_kin"][cal_face], cal_c["z_art_kin"][cal_face]))
            + 0.65 * pval_to_normal_z(conformal_pvalue_folded(cal_c["z_art_seq"][cal_face], cal_c["z_art_seq"][cal_face]))
            + 0.45 * pval_to_normal_z(conformal_pvalue_folded(cal_c["lag_c"][cal_face], cal_c["lag_c"][cal_face]))
        )
        raw_art_sh_q = pval_to_normal_z(p_akin_sh) + 0.65 * pval_to_normal_z(p_aseq_sh) + 0.45 * pval_to_normal_z(p_alag_sh)
        z_art_1s = np.where(qf, pval_to_normal_z(p_akin_1s), -2.0)
        z_art_shell = np.where(qf, pval_to_normal_z(conformal_pvalue_upper(raw_art_sh_cal, raw_art_sh_q)), -2.0)

        # Semantic-Acoustic & Visual Drift Flows
        z_sem3b_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_sem3b_wh"], qc["z_sem3b_wh"]))
        z_semcc_1s = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_semcc_wh"], qc["z_semcc_wh"]))
        z_drift_sh = pval_to_normal_z(conformal_pvalue_folded(cal_c["z_drift_wh"], qc["z_drift_wh"]))

        # --- Routing-Free Pivotal Aggregation (Calibrated Strictly on All 800 Reals in `D_cal^real` -> Exact 5% Global Conformal Level!) ---
        def _combine_and_conformalize(fn_raw) -> np.ndarray:
            r_cal = fn_raw(
                z_dyn_1s_c, z_dyn_sh_c, z_sem3b_c, z_semcc_c, z_drift_c, z_art_1s_c, z_art_sh_c,
                cal_c["face_m"], cal_c["far"] > tau_crop,
            )
            r_q = fn_raw(
                z_dyn_1s, z_dyn_shell, z_sem3b_1s, z_semcc_1s, z_drift_sh, z_art_1s, z_art_shell,
                qf, q_crop,
            )
            # Also evaluate Crop-Aware Conformalization (`cal_crop` vs `cal_noncrop`) vs Pure Single-Pool Pivotal!
            p_global = conformal_pvalue_upper(r_cal, r_q)
            p_2pool = np.where(
                q_crop,
                conformal_pvalue_upper(r_cal[cal_crop], r_q),
                conformal_pvalue_upper(r_cal[cal_noncrop], r_q),
            )
            return pval_to_normal_z(p_global), pval_to_normal_z(p_2pool)

        # Precompute calibration self-coordinates
        z_dyn_1s_c = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_dyn_wh"], cal_c["z_dyn_wh"]))
        z_dyn_sh_c = pval_to_normal_z(conformal_pvalue_folded(cal_c["z_dyn_wh"], cal_c["z_dyn_wh"]))
        z_sem3b_c = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_sem3b_wh"], cal_c["z_sem3b_wh"]))
        z_semcc_c = pval_to_normal_z(conformal_pvalue_upper(cal_c["z_semcc_wh"], cal_c["z_semcc_wh"]))
        z_drift_c = pval_to_normal_z(conformal_pvalue_folded(cal_c["z_drift_wh"], cal_c["z_drift_wh"]))
        z_art_1s_c = np.full(len(cal_face), -2.0, dtype=np.float64)
        z_art_1s_c[cal_face] = raw_art_1s_cal
        z_art_sh_c = np.full(len(cal_face), -2.0, dtype=np.float64)
        z_art_sh_c[cal_face] = pval_to_normal_z(conformal_pvalue_upper(raw_art_sh_cal, raw_art_sh_cal))

        def _sp(arr: np.ndarray) -> np.ndarray:
            return softplus_np(arr, 1.5)

        # Variant 1: `CTF-3B (1-Sided Flows Only)` — tests what happens WITHOUT typicality shell!
        ctf3b_1s_g, ctf3b_1s_2p = _combine_and_conformalize(
            lambda d1, dsh, s3, scc, dr, a1, ash, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.2 * d1, d1)) ** 2 + _sp(s3) ** 2 + _sp(a1) ** 2) / 3.0),
                np.sqrt((_sp(d1) ** 2 + _sp(s3) ** 2) / 2.0),
            )
        )

        # Variant 2: `CTF-3B (Pivotal Typicality Shell — V-JEPA 2 + AST + Art25 ONLY, ZERO CLIP/CLAP!)`
        ctf3b_sh_g, ctf3b_sh_2p = _combine_and_conformalize(
            lambda d1, dsh, s3, scc, dr, a1, ash, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.25 * dsh, 0.75 * d1 + 0.25 * dsh)) ** 2 + _sp(s3) ** 2 + 1.25 * (_sp(ash) ** 2)) / 3.25),
                np.sqrt((_sp(0.80 * d1 + 0.20 * dsh) ** 2 + _sp(s3) ** 2) / 2.0),
            )
        )

        # Variant 3: `CTF-Full (Tri-Stream Pivotal Typicality Flow: DynFlow + ArtFlow25 + SemFlowCC)` — ZERO `v_pan` routing!
        ctffull_g, ctffull_2p = _combine_and_conformalize(
            lambda d1, dsh, s3, scc, dr, a1, ash, fm, cr: np.where(
                fm,
                np.sqrt((
                    _sp(np.where(cr, 0.25 * dsh, 0.75 * d1 + 0.25 * dsh)) ** 2
                    + _sp(0.75 * scc + 0.25 * s3) ** 2
                    + 0.45 * (_sp(dr) ** 2)
                    + 1.25 * (_sp(ash) ** 2)
                ) / 3.70),
                np.sqrt((
                    _sp(0.80 * d1 + 0.20 * dsh) ** 2
                    + _sp(0.75 * scc + 0.25 * s3) ** 2
                    + 0.35 * (_sp(dr) ** 2)
                ) / 2.35),
            )
        )

        # Variant 4: Equal-Weight Unit-Norm `CTF-Equal` (`w = 1` across active streams, zero tuned weights!)
        ctfeq_g, ctfeq_2p = _combine_and_conformalize(
            lambda d1, dsh, s3, scc, dr, a1, ash, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, dsh, d1)) ** 2 + _sp(scc) ** 2 + _sp(dr) ** 2 + _sp(ash) ** 2) / 4.0),
                np.sqrt((_sp(d1) ** 2 + _sp(scc) ** 2 + _sp(dr) ** 2) / 3.0),
            )
        )

        return {
            "PCA_Dyn+Art_1Sided": np.where(qf, (z_pca_dyn_1s + z_pca_art_1s) / math.sqrt(2.0), z_pca_dyn_1s),
            "PCA_Dyn+Art_2Sided": np.where(qf, (z_pca_dyn_1s + z_pca_art_2s) / math.sqrt(2.0), z_pca_dyn_1s),
            "UncondFlow_Dyn_1Sided": z_unc_1s,
            "CondFlow_Dyn_NonPivotal_NLL": z_nll_1s,
            "CondFlow_Dyn_Pivotal_1Sided": z_dyn_1s,
            "ArtFlow25_1Sided_FaceOnly": z_art_1s,
            "ArtFlow25_TypicalityShell_FaceOnly": z_art_shell,
            "SemFlowCC_Alone": z_semcc_1s,
            "CTF_3B_1Sided_NoShell": ctf3b_1s_2p,
            "CTF_3B_TypicalityShell_SinglePool": ctf3b_sh_g,
            "CTF_3B_TypicalityShell_2Pool": ctf3b_sh_2p,
            "CTF_Equal_UnitWeight_SinglePool": ctfeq_g,
            "CTF_Equal_UnitWeight_2Pool": ctfeq_2p,
            "CTF_Full_SinglePool": ctffull_g,
            "CTF_Full_2Pool": ctffull_2p,
        }

    # =========================================================================
    # 5. Load All 7 Test Benchmarks + Camera-Pan Attacks & Evaluate!
    # =========================================================================
    print("[R5-Step1] 3/5 Loading all evaluation benchmarks & running single-pass verification...", flush=True)

    def _load_bench(pref: str, has_pb: bool = True, h5_override: Optional[str] = None, ast_override: Optional[str] = None, dirb_override: Optional[str] = None, pb_override: Optional[str] = None) -> Dict:
        import gc
        h5_p = h5_override or f"{pref}_base.h5"
        print(f"  [EvalLoad] {os.path.basename(h5_p)}...", flush=True)
        with h5py.File(h5_p, "r") as f:
            N_b = len(f["z_v"])
            # Chunked feature extraction (512 clips/chunk -> <2 GB peak RAM!)
            packs_b = []
            bp_all = dict(np.load(dirb_override or f"{pref}_dirB.npz"))
            ap_all = dict(np.load(f"{pref}_art25.npz"))
            pb_all = dict(np.load(pb_override or f"{pref}_pb.npz")) if has_pb else None
            ast_full = np.load(ast_override) if ast_override else None
            for c0 in range(0, N_b, 512):
                c1 = min(N_b, c0 + 512)
                sl = slice(c0, c1)
                zv_c = f["z_v"][sl]
                pa_c = f["phys_aud"][sl]
                ast_c = ast_full[sl] if ast_full is not None else f["ast32"][sl]
                packs_b.append(_pack_from_raw(
                    zv_c, ast_c, pa_c,
                    _slice_dict(bp_all, sl), _slice_dict(ap_all, sl),
                    _slice_dict(pb_all, sl) if pb_all is not None else None,
                ))
        gc.collect()
        return _concat_packs(packs_b)

    bench_cache_pt = "/tmp/r5_bench_packs_v1.pt"
    if os.path.exists(bench_cache_pt):
        print(f"  [EvalCacheHit] Loading {bench_cache_pt}...", flush=True)
        bpks = torch.load(bench_cache_pt, map_location="cpu", weights_only=False)
    else:
        bpks = {
            "mvad": _load_bench(f"{feat_dir}/test_mvad", h5_override=f"{feat_dir}/test_mvad.h5", ast_override=f"{feat_dir}/test_mvad_ast32.npy", dirb_override=f"{feat_dir}/test_mvad_surgical_dirB.npz", pb_override=f"{feat_dir}/test_mvad_public_baselines.npz"),
            "crf": _load_bench(f"{feat_dir}/test_mvad_crf23", h5_override=f"{feat_dir}/test_mvad_crf23.h5", ast_override=f"{feat_dir}/test_mvad_crf23_ast32.npy", dirb_override=f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz", pb_override=f"{feat_dir}/test_mvad_crf23_public_baselines.npz"),
            "vgg400": _load_bench(f"{feat_dir}/heldout_vggsound_400"),
            "unseen": _load_bench(f"{feat_dir}/cross_unseen2026"),
            "fav960": _load_bench(f"{feat_dir}/untouched_fakeavceleb_new960"),
            "mavos": _load_bench(f"{feat_dir}/untouched_mavos_dd_1000"),
            "ka_clean": _load_bench(f"{feat_dir}/r2_px_ka80_clean", has_pb=False),
            "ka_pan2d": _load_bench(f"{feat_dir}/r2_px_ka80_pan2d", has_pb=False),
            "ka_dibr": _load_bench(f"{feat_dir}/r2_px_ka80_dibr3d", has_pb=False),
            "r100_clean": _load_bench(f"{feat_dir}/r2_px_real100_clean", has_pb=False),
            "r100_pan2d": _load_bench(f"{feat_dir}/r2_px_real100_pan2d", has_pb=False),
        }
        torch.save(bpks, bench_cache_pt)
    pk_mvad, pk_crf, pk_vgg400, pk_unseen = bpks["mvad"], bpks["crf"], bpks["vgg400"], bpks["unseen"]
    pk_fav960, pk_mavos = bpks["fav960"], bpks["mavos"]
    pk_ka_clean, pk_ka_pan2d, pk_ka_dibr = bpks["ka_clean"], bpks["ka_pan2d"], bpks["ka_dibr"]
    pk_r100_clean, pk_r100_pan2d = bpks["r100_clean"], bpks["r100_pan2d"]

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

    # Score all benchmarks
    sc_mv = score_ctf_variants(extract_ctf_components(pk_mvad))
    sc_crf = score_ctf_variants(extract_ctf_components(pk_crf))
    sc_tv = score_ctf_variants(extract_ctf_components(pk_tv_test))
    sc_uns = score_ctf_variants(extract_ctf_components(pk_unseen))
    sc_vgg = score_ctf_variants(extract_ctf_components(pk_vgg400))
    sc_lv80 = score_ctf_variants(extract_ctf_components(pk_lv_test80))
    sc_fav = score_ctf_variants(extract_ctf_components(pk_fav960))
    sc_mav = score_ctf_variants(extract_ctf_components(pk_mavos))

    sc_kac = score_ctf_variants(extract_ctf_components(pk_ka_clean))
    sc_kap = score_ctf_variants(extract_ctf_components(pk_ka_pan2d))
    sc_kad = score_ctf_variants(extract_ctf_components(pk_ka_dibr))
    sc_rc = score_ctf_variants(extract_ctf_components(pk_r100_clean))
    sc_rp = score_ctf_variants(extract_ctf_components(pk_r100_pan2d))

    fr_m = mods_mv == "fake_real"
    ka_m = srcs_mv == "KlingAvatar"
    uns_fk = y_uns == 1

    results = {
        "training_summary": {
            "n_fit_real": len(fit_pk["far"]),
            "n_dev_real": len(dev_pk["far"]),
            "n_cal_real": len(cal_pk["far"]),
            "n_trainable_flow_params": n_trainable_params,
            "dyn_flow": log_dyn,
            "uncond_flow": log_uncond,
            "sem3b_flow": log_sem3b,
            "semcc_flow": log_semcc,
            "drift_flow": log_drift,
            "art_flow_best_ep": best_art_ep,
            "art_flow_dev_loss": round(best_art_dev, 4),
        },
        "variants": {},
        "camera_pan_attacks": {},
    }

    print("\n" + "=" * 122)
    print(f"{'Variant':36s} | {'MVAD':>6s} {'F-R':>6s} {'TPR5':>6s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'UGC_F':>5s} {'HuMoF':>5s} {'FAV_F':>5s} {'VGG_F':>5s}")
    print("-" * 122)

    for vname in sc_mv:
        mv_d = eval_mvad_quads(y_mv, mods_mv, sc_mv[vname])
        crf_d = eval_mvad_quads(y_crf, mods_crf, sc_crf[vname])
        hom_fr = float(compute_binary_metrics(np.array([0] * 300 + [1] * int(fr_m.sum())), np.concatenate([sc_tv[vname], sc_mv[vname][fr_m]]))["auroc"])
        hom_ka = float(compute_binary_metrics(np.array([0] * 300 + [1] * int(ka_m.sum())), np.concatenate([sc_tv[vname], sc_mv[vname][ka_m]]))["auroc"])

        fav_d = eval_mvad_quads(y_fav960, mods_fav960, sc_fav[vname])
        rm_m = y_mavos == 0
        mav_all = float(compute_binary_metrics(y_mavos, sc_mav[vname])["auroc"])
        mav_rf = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "real_fake")], sc_mav[vname][rm_m | (mods_mavos == "real_fake")])["auroc"])
        mav_fr = float(compute_binary_metrics(y_mavos[rm_m | (mods_mavos == "fake_real")], sc_mav[vname][rm_m | (mods_mavos == "fake_real")])["auroc"])
        mav_gens = {
            gn: round(float(compute_binary_metrics(y_mavos[rm_m | (srcs_mavos == gn)], sc_mav[vname][rm_m | (srcs_mavos == gn)])["auroc"]), 2)
            for gn in sorted(set(srcs_mavos[~rm_m]))
        }

        uns_vs_ugc = float(compute_binary_metrics(np.array([0] * 500 + [1] * int(uns_fk.sum())), np.concatenate([sc_mv[vname][y_mv == 0], sc_uns[vname][uns_fk]]))["auroc"])
        uns_vs_vgg = float(compute_binary_metrics(np.array([0] * 400 + [1] * int(uns_fk.sum())), np.concatenate([sc_vgg[vname], sc_uns[vname][uns_fk]]))["auroc"])
        real_shift_ugc_vgg = float(compute_binary_metrics(np.array([0] * 500 + [1] * 400), np.concatenate([sc_mv[vname][y_mv == 0], sc_vgg[vname]]))["auroc"])

        fprs = {
            "mvad_ugc_500": round(float(100.0 * (sc_mv[vname][y_mv == 0] > TAU_NORMAL_95).mean()), 2),
            "crf23_real_240": round(float(100.0 * (sc_crf[vname][y_crf == 0] > TAU_NORMAL_95).mean()), 2),
            "talkvid_300": round(float(100.0 * (sc_tv[vname] > TAU_NORMAL_95).mean()), 2),
            "humoset_200": round(float(100.0 * (sc_uns[vname][humo_m] > TAU_NORMAL_95).mean()), 2),
            "lavdf_test80": round(float(100.0 * (sc_lv80[vname] > TAU_NORMAL_95).mean()), 2),
            "fakeav_new240": round(float(100.0 * (sc_fav[vname][y_fav960 == 0] > TAU_NORMAL_95).mean()), 2),
            "mavos_real300": round(float(100.0 * (sc_mav[vname][rm_m] > TAU_NORMAL_95).mean()), 2),
            "vggsound_400": round(float(100.0 * (sc_vgg[vname] > TAU_NORMAL_95).mean()), 2),
        }
        tprs = {
            "mvad_1116": round(float(100.0 * (sc_mv[vname][y_mv == 1] > TAU_NORMAL_95).mean()), 2),
            "klingavatar_120": round(float(100.0 * (sc_mv[vname][ka_m] > TAU_NORMAL_95).mean()), 2),
            "fakeav_new720": round(float(100.0 * (sc_fav[vname][y_fav960 == 1] > TAU_NORMAL_95).mean()), 2),
            "mavos_fake700": round(float(100.0 * (sc_mav[vname][~rm_m] > TAU_NORMAL_95).mean()), 2),
        }

        results["variants"][vname] = {
            "mvad": mv_d,
            "crf23": crf_d,
            "homol_tv_vs_FR": round(hom_fr, 2),
            "homol_tv_vs_KA": round(hom_ka, 2),
            "fakeav_new960": fav_d,
            "mavos_dd_1000": {
                "auroc": round(mav_all, 2),
                "R-F_FreeVC": round(mav_rf, 2),
                "F-R_All": round(mav_fr, 2),
                "per_generator": mav_gens,
            },
            "unseen2026_vs_ugc500": round(uns_vs_ugc, 2),
            "unseen2026_vs_vgg400": round(uns_vs_vgg, 2),
            "real_shift_ugc_vs_vgg": round(real_shift_ugc_vgg, 2),
            "real_fpr_at_tau95": fprs,
            "fake_tpr_at_tau95": tprs,
        }

        print(
            f"{vname:36s} | {mv_d['auroc']:6.2f} {mv_d['F-R']:6.2f} {mv_d['tpr5']:6.2f} | "
            f"{crf_d['auroc']:6.2f} | {hom_fr:6.2f} | {fav_d['auroc']:6.2f} | "
            f"{mav_all:6.2f} {mav_gens['MAVOS_echomimic']:6.2f} | "
            f"{fprs['mvad_ugc_500']:5.1f} {fprs['humoset_200']:5.1f} {fprs['fakeav_new240']:5.1f} {fprs['vggsound_400']:5.1f}",
            flush=True,
        )

    # Camera-Pan & 3D DIBR Evaluation on 3-Backbone (`CTF_3B`) & `ArtFlow25`
    print("\n[Camera-Pan & 3D DIBR Attacks (300 TalkVid Real / 100 Panned Real vs 80 KlingAvatar)]")
    for k_atk in ("ArtFlow25_1Sided_FaceOnly", "ArtFlow25_TypicalityShell_FaceOnly", "CTF_3B_TypicalityShell_SinglePool", "CTF_3B_TypicalityShell_2Pool"):
        y_hom_atk = np.array([0] * 300 + [1] * 80)
        c_auc = float(compute_binary_metrics(y_hom_atk, np.concatenate([sc_tv[k_atk], sc_kac[k_atk]]))["auroc"])
        p_auc = float(compute_binary_metrics(y_hom_atk, np.concatenate([sc_tv[k_atk], sc_kap[k_atk]]))["auroc"])
        d_auc = float(compute_binary_metrics(y_hom_atk, np.concatenate([sc_tv[k_atk], sc_kad[k_atk]]))["auroc"])
        pan_r_fpr = float(100.0 * (sc_rp[k_atk] > TAU_NORMAL_95).mean())
        clean_r_fpr = float(100.0 * (sc_rc[k_atk] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][k_atk] = {
            "clean_homol_auroc": round(c_auc, 2),
            "pan2d_homol_auroc": round(p_auc, 2),
            "dibr3d_homol_auroc": round(d_auc, 2),
            "clean_real100_fpr": round(clean_r_fpr, 2),
            "pan2d_real100_fpr": round(pan_r_fpr, 2),
        }
        print(f"  {k_atk:36s} | Clean={c_auc:5.2f}% | +2D Pan={p_auc:5.2f}% | +3D DIBR={d_auc:5.2f}% | PanFPR={pan_r_fpr:5.2f}%", flush=True)

    out_json = f"{res_dir}/r5_step1_ctf_fast_verify.json"
    with open(out_json, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1 Complete in {time.time()-t0:.1f}s] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
