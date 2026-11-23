# -*- coding: utf-8 -*-
"""Round-5 Step-1B Verification: Karhunen-Loeve Spectral Conditional Typicality Flows (`KL-CTF`).

Key Mathematical Principle (Theorem 3.1 & Theorem 3.2):
  - In raw feature space `x in R^D`, guidance contraction (`gamma < 1`, e.g., `EchoMimic`, `MEMO`)
    shrinks residual norms toward `0`, inverting all 1-sided residual detectors (`AUROC -> 0`),
    while marginal nuisance variance (`HarmonySet` vs `VGGSound`) inflates OOD real FPR (`60.8%`).
  - Mapping multi-horizon spatiotemporal & `25 Hz` articulatory trajectories into Karhunen-Loeve
    multi-band log-spectral coordinates `e(x) = [0.5 * log(BandEnergy_b(x))]_{b=1}^B` converts
    multiplicative variance contraction/expansion (`gamma != 1`) AND off-manifold tail leakage
    into additive shifts in `R^B`.
  - Training exact bijective Conditional Coupling Flows `u = f_theta(e(x) | c)` strictly on
    multi-source authentic videos `D_fit^real` (`VG_fit + HM_fit + TV_fit + LAV_fit30`, `N = 3,109`,
    early-stopped strictly on `D_dev^real` NLL) produces pivotal latents `u ~ N(0, I_B)` where
    BOTH hyper-regular diffusion avatars (`u_b << 0`) and off-manifold forgeries (`u_b >> 0`)
    map into the exterior upper tail `||u||_2^2 >> B`!
"""

from __future__ import annotations
from dataclasses import dataclass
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.ctf_flows import (
    ConditionalCouplingFlow,
    ContextStandardizer,
    CylindricalSubspaceMap,
    DilatedAcousticTCN25,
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
    unpack_lavdf_subset,
)
from scripts.run_phase2_dirA_and_dirC import extract_rich_world_features
from scripts.run_priority2_mc3d_multihorizon_v5 import extract_mc3d_and_multihorizon_v5
from scripts.run_r2_step1_fast_verify import eval_mvad_quads
from scripts.run_r2_step2_complete_suite import build_or_load_cache
from scripts.run_r3_step1b_decoupled_mondrian import build_decoupled_vecs
from scripts.run_r3_step2_complete_suite import TAU_NORMAL_95, fetch_untouched_fakeavceleb_1280


@dataclass
class KLSpectralBandMap:
    """Exact Parseval Karhunen-Loeve Multi-Band Log-Energy Decomposition fit on `D_fit^real`."""
    mean: torch.Tensor              # [D]
    basis: torch.Tensor             # [D, r]
    bands: List[Tuple[int, int]]    # Partition of [0, r]
    D_total: int
    r_proj: int
    band_mu: torch.Tensor           # [B]
    band_sd: torch.Tensor           # [B]

    @staticmethod
    @torch.no_grad()
    def fit(
        X: torch.Tensor,
        band_edges: Tuple[int, ...] = (0, 16, 32, 64, 128, 256),
        device: Optional[torch.device] = None,
    ) -> "KLSpectralBandMap":
        if device is None:
            device = X.device
        Xf = X.to(device=device, dtype=torch.float32)
        N, D = Xf.shape
        r_max = min(band_edges[-1], N - 2, D - 1)
        mu = Xf.mean(dim=0)
        Xc = Xf - mu
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        V_r = Vh[:r_max].T.contiguous()

        edges = [e for e in band_edges if e < r_max] + [r_max]
        bands = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]

        tmp = KLSpectralBandMap(
            mean=mu.cpu(), basis=V_r.cpu(), bands=bands, D_total=D, r_proj=r_max,
            band_mu=torch.zeros(len(bands) + 1), band_sd=torch.ones(len(bands) + 1),
        )
        raw_e = tmp._raw_log_bands(Xf.cpu())
        b_mu = raw_e.mean(dim=0)
        b_sd = raw_e.std(dim=0).clamp_min(1e-3)
        tmp.band_mu = b_mu
        tmp.band_sd = b_sd
        return tmp

    @torch.no_grad()
    def _raw_log_bands(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        Xc = Xf - self.mean.to(Xf.device)
        V_r = self.basis.to(Xf.device)
        proj = Xc @ V_r                                     # [N, r]
        proj_sq = proj.pow(2)
        cols = []
        for a, b in self.bands:
            e_ab = 0.5 * torch.log(proj_sq[:, a:b].mean(dim=-1) + 1e-6)
            cols.append(e_ab)
        rem_dim = max(self.D_total - self.r_proj, 1)
        tail_sq = (Xc.pow(2).sum(dim=-1) - proj_sq.sum(dim=-1)).clamp_min(1e-6) / float(rem_dim)
        cols.append(0.5 * torch.log(tail_sq))
        return torch.stack(cols, dim=-1)                     # [N, B]

    @torch.no_grad()
    def transform(self, X: torch.Tensor) -> torch.Tensor:
        raw_e = self._raw_log_bands(X)
        dev = raw_e.device
        return ((raw_e - self.band_mu.to(dev)) / self.band_sd.to(dev)).clamp(-10.0, 10.0)


@torch.no_grad()
def extract_kl_pack_from_tensors(
    vg32: torch.Tensor,
    vkin32: torch.Tensor,
    za32: torch.Tensor,
    pa_vec: torch.Tensor,
    av_sync: torch.Tensor,
    mc_X: np.ndarray,
    ap: Dict[str, np.ndarray],
    pb: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """Extract clean decoupled trajectories + raw `25 Hz` articulatory kinematics + optional `CLIP/CLAP`."""
    gt, wf = compute_talking_and_fov_gates(ap, mc_X)
    vp = mc_X[:, 0].astype(np.float32)
    far = ap["face_area_ratio"].astype(np.float32)

    vm, am, vd, ad = build_decoupled_vecs(vg32, za32[:, :, :768])
    _, _, vkd, _ = build_decoupled_vecs(vkin32, za32[:, :, :768])

    # Raw (un-logged!) `25 Hz` articulatory dispersion vectors so `KLSpectralBandMap` measures exact log-band energy!
    vlip = torch.from_numpy(ap["vlip96"].astype(np.float32))
    vjaw = torch.from_numpy(ap["vjaw96"].astype(np.float32))
    veye = torch.from_numpy(ap["veye96"].astype(np.float32))
    opt = torch.from_numpy(ap["opt16"].astype(np.float32))
    mel = torch.from_numpy(ap["mel64"].astype(np.float32))

    vl_c = vlip - vlip.mean(dim=1, keepdim=True)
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

    bio_s = torch.stack([
        _corr_t(lip_vel, aud_flux25),
        _corr_t(lip_open, aud_rms25),
        _corr_t(lip_vel, jaw_vel),
        torch.log((jaw_vel.mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4)),
        torch.log((eye_vel.mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4)),
        _corr_t(lip_open, opt[:, :, 4]),
        torch.log(ev_z.pow(4).clamp(min=0.1, max=50.0).mean(dim=-1)),
        torch.log((d2vl.norm(dim=-1).mean(dim=-1) + 1e-4) / (lip_vel.mean(dim=-1) + 1e-4)),
        _corr_t(eye_vel, aud_rms25).abs(),
    ], dim=-1)                                                                  # [N, 9]

    vkin_raw = torch.cat([
        torch.from_numpy(ap["vkin_vec"].astype(np.float32)),                    # [N, 1536]
        dve.std(dim=1),                                                         # [N, 96]
        opt_c.std(dim=1),                                                       # [N, 14]
    ], dim=-1)                                                                  # [N, 1646]

    fsc = ap["face_score_mean"].astype(np.float32)
    fdr = ap["face_det_rate"].astype(np.float32)
    voi = ap["voiced_ratio25"].astype(np.float32)
    c_qual = torch.from_numpy(np.column_stack([
        fsc, far, np.log(far + 1e-3), vp, voi, fdr
    ]).astype(np.float32))

    sem_tup = None
    if pb is not None:
        ce = F.normalize(torch.from_numpy(pb["clip_emb"].astype(np.float32)), dim=-1)
        ae = F.normalize(torch.from_numpy(pb["clap_emb"].astype(np.float32)), dim=-1)
        de = F.normalize(torch.from_numpy(pb["dino_emb"].astype(np.float32)), dim=-1)
        drift_v = torch.from_numpy(np.column_stack([
            np.log(np.maximum(pb["clip_vel"].astype(np.float32), 1e-5)),
            np.log(np.maximum(pb["clip_acc"].astype(np.float32), 1e-5)),
            np.log(np.maximum(pb["clip_curv"].astype(np.float32), 1e-5)),
            np.log(np.maximum(pb["dino_vel"].astype(np.float32), 1e-5)),
            np.log(np.maximum(pb["dino_curv"].astype(np.float32), 1e-5)),
        ]).astype(np.float32))
        sem_tup = (ae, ce, de, drift_v)

    return {
        "vm": vm, "am": am, "vd": vd, "ad": ad, "vkd": vkd,
        "pa_vec": pa_vec.float(), "av_sync": av_sync.float(),
        "xv_seq_raw": xv_seq_raw, "xa_seq": xa_seq, "vkin_raw": vkin_raw, "bio_s": bio_s, "c_qual": c_qual,
        "has_face": ap["has_face"].astype(np.bool_), "fdr": fdr,
        "far": far, "gt": gt.astype(np.float32), "vp": vp, "wf": wf.astype(np.float32),
        "sem": sem_tup,
    }


def _concat_kl_packs(packs: List[Dict]) -> Dict:
    out = {}
    for k in ("vm", "am", "vd", "ad", "vkd", "pa_vec", "av_sync", "xv_seq_raw", "xa_seq", "vkin_raw", "bio_s", "c_qual"):
        out[k] = torch.cat([p[k] for p in packs], dim=0)
    for k in ("has_face", "fdr", "far", "gt", "vp", "wf"):
        out[k] = np.concatenate([p[k] for p in packs], axis=0)
    if all(p["sem"] is not None for p in packs):
        out["sem"] = tuple(torch.cat([p["sem"][si] for p in packs], dim=0) for si in range(4))
    else:
        out["sem"] = None
    return out


def _sub_kl_pack(p: Dict, sl) -> Dict:
    out = {}
    for k in ("vm", "am", "vd", "ad", "vkd", "pa_vec", "av_sync", "xv_seq_raw", "xa_seq", "vkin_raw", "bio_s", "c_qual"):
        out[k] = p[k][sl]
    for k in ("has_face", "fdr", "far", "gt", "vp", "wf"):
        out[k] = p[k][sl]
    out["sem"] = tuple(p["sem"][si][sl] for si in range(4)) if p["sem"] is not None else None
    return out


def main() -> None:
    t0 = time.time()
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = f"{root}/features"
    res_dir = f"{root}/results"
    device = torch.device("cuda:0")

    print("[R5-Step1B] 1/4 Assembling all cached real splits & uncorrupted TalkVid_test...", flush=True)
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

    def _sl_np(d: Dict[str, np.ndarray], sl) -> Dict[str, np.ndarray]:
        return {k: v[sl] for k, v in d.items()}

    def _from_global_slice(idx_g: np.ndarray, ap_s: Dict, pb_s: Dict) -> Dict:
        return extract_kl_pack_from_tensors(
            s_all["vg32"][idx_g], s_all["vkin32"][idx_g], s_all["za32"][idx_g],
            s_all["pa_vec"][idx_g], s_all["av_sync"][idx_g], sv5_all["mc_X"][idx_g], ap_s, pb_s,
        )

    def _from_raw_tensors(zv, ast, pa, bp, ap, pb: Optional[Dict] = None) -> Dict:
        sd = extract_rich_world_features(zv, ast, pa)
        sv5 = extract_mc3d_and_multihorizon_v5(zv, ast, pa, bp)
        return extract_kl_pack_from_tensors(
            sd["vg32"], sd["vkin32"], sd["za32"], sd["pa_vec"], sd["av_sync"], sv5["mc_X"], ap, pb,
        )

    vg_fit_g, vg_cal_g, vg_dev_g = splits["vg_fit"], splits["vg_cal"], splits["vg_dev"]
    hm_fit_g, hm_cal_g, hm_dev_g = splits["hm_fit"], splits["hm_cal"], splits["hm_dev"]
    tv_fit_g, tv_cal_g, tv_dev_g = splits["tv_fit"], splits["tv_cal"], splits["tv_dev"]

    n_vf, n_vc = len(vg_fit_g), len(vg_cal_g)
    pk_vg_fit = _from_global_slice(vg_fit_g, _sl_np(ap_vg_all, slice(0, n_vf)), _sl_np(pb_vg_all, slice(0, n_vf)))
    pk_vg_cal = _from_global_slice(vg_cal_g, _sl_np(ap_vg_all, slice(n_vf, n_vf + n_vc)), _sl_np(pb_vg_all, slice(n_vf, n_vf + n_vc)))
    pk_vg_dev = _from_global_slice(vg_dev_g, _sl_np(ap_vg_all, slice(n_vf + n_vc, None)), _sl_np(pb_vg_all, slice(n_vf + n_vc, None)))

    n_hf, n_tf, n_hd = len(hm_fit_g), len(tv_fit_g), len(hm_dev_g)
    pk_hm_fit = _from_global_slice(hm_fit_g, _sl_np(art_p2, hm_fit_g - n_r1), _sl_np(pb_p2_fit_dev, slice(0, n_hf)))
    pk_tv_fit = _from_global_slice(tv_fit_g, _sl_np(art_p2, tv_fit_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf, n_hf + n_tf)))
    pk_hm_dev = _from_global_slice(hm_dev_g, _sl_np(art_p2, hm_dev_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf + n_tf, n_hf + n_tf + n_hd)))
    pk_tv_dev = _from_global_slice(tv_dev_g, _sl_np(art_p2, tv_dev_g - n_r1), _sl_np(pb_p2_fit_dev, slice(n_hf + n_tf + n_hd, None)))

    pk_hm_cal = _from_global_slice(hm_cal_g, _sl_np(art_p2, hm_cal_g - n_r1), pb_hm_cal)
    pk_tv_cal = _from_global_slice(tv_cal_g, _sl_np(art_p2, tv_cal_g - n_r1), pb_tv_cal)

    # Genuine uncorrupted TalkVid_test (`300` clips loaded directly from H5, NOT zero-masked `s_all[tv_test_g]`!)
    pk_tv_test = _from_raw_tensors(zv_tv_t, ast_tv_t, pa_tv_t, _sl_np(dirb_tv, tv_local_idx), _sl_np(art_tv_all, tv_local_idx), pb_tv_test)
    del zv_tv_t, ast_tv_t, pa_tv_t

    lav_items = unpack_lavdf_subset(f"{root}/data/lavdf_raw", f"{root}/data/lavdf_videos", per_quad=160, seed=3072)
    _, parent_ids = build_sliding_windows_manifest(lav_items)
    pids_lv = np.array(parent_ids, dtype=np.int64)
    lav_real_vid_ids = np.where(np.asarray(meta["lav_y"], dtype=np.int64) == 0)[0]
    first_win_lv = np.sort(np.array([int(np.where(pids_lv == vi)[0][0]) for vi in lav_real_vid_ids], dtype=np.int64))
    with h5py.File(f"{feat_dir}/cross_lavdf_win_base.h5", "r") as f:
        zv_lv, ast_lv, pa_lv = f["z_v"][first_win_lv], f["ast32"][first_win_lv], f["phys_aud"][first_win_lv]
    bp_lv = _sl_np(dict(np.load(f"{feat_dir}/cross_lavdf_win_dirB.npz")), first_win_lv)
    ap_lv = _sl_np(dict(np.load(f"{feat_dir}/cross_lavdf_win_art25.npz")), first_win_lv)
    pb_lv160 = dict(np.load(f"{feat_dir}/lavdf_real160_pb.npz"))
    pk_lv160 = _from_raw_tensors(zv_lv, ast_lv, pa_lv, bp_lv, ap_lv, pb_lv160)
    del zv_lv, ast_lv, pa_lv

    pk_lv_fit30 = _sub_kl_pack(pk_lv160, slice(0, 30))
    pk_lv_cal50 = _sub_kl_pack(pk_lv160, slice(30, 80))
    pk_lv_test80 = _sub_kl_pack(pk_lv160, slice(80, 160))

    fit_pk = _concat_kl_packs([pk_vg_fit, pk_hm_fit, pk_tv_fit, pk_lv_fit30])
    dev_pk = _concat_kl_packs([pk_vg_dev, pk_hm_dev, pk_tv_dev])
    cal_pk = _concat_kl_packs([pk_vg_cal, pk_hm_cal, pk_tv_cal, pk_lv_cal50])

    # =========================================================================
    # 2. Fit Karhunen-Loeve Spectral Band Maps & Train Conditional Flows (`100% Real-Only`)
    # =========================================================================
    print("[R5-Step1B] 2/4 Fitting KL Multi-Band Spectral Maps & Training Conditional Flows...", flush=True)
    t_tr = time.time()

    # KL Spectral Maps across Static (`vm, am`), Multi-Horizon Dynamic (`vd, ad, vkd`), & Joint
    kl_vm = KLSpectralBandMap.fit(fit_pk["vm"], band_edges=(0, 16, 48, 128, 256), device=device)
    kl_am = KLSpectralBandMap.fit(fit_pk["am"], band_edges=(0, 16, 48, 128, 256), device=device)
    kl_vd = KLSpectralBandMap.fit(fit_pk["vd"], band_edges=(0, 16, 48, 128, 256), device=device)
    kl_ad = KLSpectralBandMap.fit(fit_pk["ad"], band_edges=(0, 16, 48, 128, 256), device=device)
    kl_vkd = KLSpectralBandMap.fit(fit_pk["vkd"], band_edges=(0, 32, 128, 256), device=device)
    kl_pa = KLSpectralBandMap.fit(torch.cat([fit_pk["pa_vec"], fit_pk["av_sync"]], dim=-1), band_edges=(0, 12, 28), device=device)

    ctx_vm_proj = CylindricalSubspaceMap.fit(fit_pk["vm"], d_active=24, shrinkage=2e-2, device=device)
    ctx_am_proj = CylindricalSubspaceMap.fit(fit_pk["am"], d_active=24, shrinkage=2e-2, device=device)

    def _build_y_and_c_macro(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        # Spectral energy profile across all 6 decoupled trajectory spaces (`5+5+5+5+4+3 = 27` -> pad/concat to 28D!)
        e_vec = torch.cat([
            kl_vd.transform(pk["vd"]),
            kl_ad.transform(pk["ad"]),
            kl_vkd.transform(pk["vkd"]),
            kl_vm.transform(pk["vm"]),
            kl_am.transform(pk["am"]),
            kl_pa.transform(torch.cat([pk["pa_vec"], pk["av_sync"]], dim=-1)),
        ], dim=-1)
        meta_c = torch.from_numpy(np.column_stack([
            pk["far"], np.log(pk["far"] + 1e-3), pk["gt"], pk["vp"], pk["wf"]
        ]).astype(np.float32))
        c_vec = torch.cat([ctx_vm_proj.transform(pk["vm"]), ctx_am_proj.transform(pk["am"]), meta_c], dim=-1)
        return e_vec, c_vec

    y_mac_fit, c_mac_fit_raw = _build_y_and_c_macro(fit_pk)
    y_mac_dev, c_mac_dev_raw = _build_y_and_c_macro(dev_pk)
    c_mac_std = ContextStandardizer.fit(c_mac_fit_raw)
    c_mac_fit = c_mac_std.transform(c_mac_fit_raw)
    c_mac_dev = c_mac_std.transform(c_mac_dev_raw)

    macro_flow = ConditionalCouplingFlow(dim=y_mac_fit.shape[1], cond_dim=c_mac_fit.shape[1], num_layers=4, hidden_dim=160, seed=202711)
    log_mac = train_conditional_flow(macro_flow, y_mac_fit, c_mac_fit, y_mac_dev, c_mac_dev, device=device, epochs=90, lr=1.4e-3, seed=202711)

    uncond_mac_flow = ConditionalCouplingFlow(dim=y_mac_fit.shape[1], cond_dim=1, num_layers=4, hidden_dim=160, seed=202712)
    log_uncond = train_conditional_flow(
        uncond_mac_flow, y_mac_fit, torch.zeros(len(y_mac_fit), 1), y_mac_dev, torch.zeros(len(y_mac_dev), 1),
        device=device, epochs=90, lr=1.4e-3, seed=202712,
    )

    # Flow 2: `ArtSpecFlow-25Hz` (`TCN` framewise audio-to-lip innovation + `KL` Multi-Band Kinematic Spectral Flow!)
    fit_face = (fit_pk["has_face"]) & (fit_pk["fdr"] >= 0.45)
    dev_face = (dev_pk["has_face"]) & (dev_pk["fdr"] >= 0.45)

    xv_flat = fit_pk["xv_seq_raw"][fit_face].reshape(-1, 494)
    sub_f = torch.randperm(len(xv_flat), generator=torch.Generator().manual_seed(2027))[:30000]
    art_seq_proj = CylindricalSubspaceMap.fit(xv_flat[sub_f], d_active=47, shrinkage=2e-2, device=device)
    kl_vkin = KLSpectralBandMap.fit(fit_pk["vkin_raw"][fit_face], band_edges=(0, 16, 32, 64, 128, 256, 512), device=device)
    bio_std = ContextStandardizer.fit(fit_pk["bio_s"][fit_face])
    cq_std = ContextStandardizer.fit(fit_pk["c_qual"][fit_face])

    # Step 2a: Train `DilatedAcousticTCN25` strictly on real talking faces (`D_fit^real` -> early stop on `D_dev^real`)
    def _prep_tcn(pk: Dict, mask: Optional[np.ndarray] = None):
        xvs = pk["xv_seq_raw"][mask] if mask is not None else pk["xv_seq_raw"]
        xas = pk["xa_seq"][mask] if mask is not None else pk["xa_seq"]
        cq = pk["c_qual"][mask] if mask is not None else pk["c_qual"]
        B, T, D = xvs.shape
        y_seq = art_seq_proj.transform(xvs.reshape(B * T, D)).reshape(B, T, -1)
        return y_seq, xas.clamp(-8.0, 8.0), cq_std.transform(cq)

    yvs_f, xas_f, cqf = _prep_tcn(fit_pk, fit_face)
    yvs_v, xas_v, cqv = _prep_tcn(dev_pk, dev_face)

    torch.manual_seed(202713)
    tcn25 = DilatedAcousticTCN25(in_dim=192, qual_dim=6, hidden_dim=96, out_dim=yvs_f.shape[-1]).to(device)
    opt_tcn = torch.optim.AdamW(tcn25.parameters(), lr=1.4e-3, weight_decay=2e-4)
    sch_tcn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tcn, T_max=70, eta_min=8e-5)
    yvs_fd, xas_fd, cqfd = yvs_f.to(device), xas_f.to(device), cqf.to(device)
    yvs_vd, xas_vd, cqvd = yvs_v.to(device), xas_v.to(device), cqv.to(device)
    best_tcn_v = float("inf")
    best_tcn_st = {k: v.detach().cpu().clone() for k, v in tcn25.state_dict().items()}
    for ep in range(1, 71):
        tcn25.train()
        perm = torch.randperm(len(yvs_fd), device=device)
        for s0 in range(0, len(yvs_fd), 128):
            idx = perm[s0 : s0 + 128]
            u_s, ld_s, _ = tcn25.forward_innovations(yvs_fd[idx] + 0.04 * torch.randn_like(yvs_fd[idx]), xas_fd[idx], cqfd[idx])
            loss_t = ((0.5 * u_s.pow(2).sum(-1) - ld_s).mean(-1) / float(yvs_f.shape[-1])).mean()
            opt_tcn.zero_grad(); loss_t.backward(); opt_tcn.step()
        sch_tcn.step()
        tcn25.eval()
        with torch.no_grad():
            u_sv, ld_sv, _ = tcn25.forward_innovations(yvs_vd, xas_vd, cqvd)
            v_l = float(((0.5 * u_sv.pow(2).sum(-1) - ld_sv).mean(-1) / float(yvs_f.shape[-1])).mean().item())
        if v_l < best_tcn_v:
            best_tcn_v = v_l
            best_tcn_st = {k: v.detach().cpu().clone() for k, v in tcn25.state_dict().items()}
    tcn25.load_state_dict(best_tcn_st)
    tcn25.eval()

    # Step 2b: Extract TCN log-innovation energy + lag contrast + `KL` spectral bands -> train `ArtSpecFlow`!
    @torch.no_grad()
    def _build_art_flow_vec(pk: Dict, mask: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        yvs, xas, cq = _prep_tcn(pk, mask)
        vkr = pk["vkin_raw"][mask] if mask is not None else pk["vkin_raw"]
        bios = pk["bio_s"][mask] if mask is not None else pk["bio_s"]
        N_sub = len(vkr)
        e_inno_list, lag_list, hp_list = [], [], []
        for b0 in range(0, N_sub, 256):
            sl = slice(b0, b0 + 256)
            yb, xb, cb = yvs[sl].to(device), xas[sl].to(device), cq[sl].to(device)
            u0, _, hp = tcn25.forward_innovations(yb, xb, cb)
            e0 = u0.pow(2).mean(dim=(1, 2))
            esh = []
            for sh in (-20, -10, 10, 20):
                us, _, _ = tcn25.forward_innovations(yb, torch.roll(xb, shifts=sh, dims=1), cb)
                esh.append(us.pow(2).mean(dim=(1, 2)))
            e_sh_m = torch.stack(esh, dim=0).mean(dim=0)
            e_inno_list.append(0.5 * torch.log(e0 + 1e-6).cpu())
            lag_list.append((e0 - e_sh_m).cpu())
            hp_list.append(hp.cpu())
        log_inno = torch.cat(e_inno_list, dim=0).unsqueeze(-1)
        lag_c = torch.cat(lag_list, dim=0).unsqueeze(-1)
        h_pool = torch.cat(hp_list, dim=0)
        y_art = torch.cat([kl_vkin.transform(vkr), bio_std.transform(bios), log_inno, lag_c], dim=-1)
        c_art = torch.cat([h_pool, cq], dim=-1)
        return y_art, c_art

    y_art_fit_raw, c_art_fit_raw = _build_art_flow_vec(fit_pk, fit_face)
    y_art_dev_raw, c_art_dev_raw = _build_art_flow_vec(dev_pk, dev_face)
    y_art_std = ContextStandardizer.fit(y_art_fit_raw)
    c_art_std = ContextStandardizer.fit(c_art_fit_raw)
    y_art_fit, c_art_fit = y_art_std.transform(y_art_fit_raw), c_art_std.transform(c_art_fit_raw)
    y_art_dev, c_art_dev = y_art_std.transform(y_art_dev_raw), c_art_std.transform(c_art_dev_raw)

    art_spec_flow = ConditionalCouplingFlow(dim=y_art_fit.shape[1], cond_dim=c_art_fit.shape[1], num_layers=4, hidden_dim=144, seed=202714)
    log_art = train_conditional_flow(art_spec_flow, y_art_fit, c_art_fit, y_art_dev, c_art_dev, device=device, epochs=90, lr=1.3e-3, seed=202714)

    # Flow 3: `SemFlowCC` (`CLIP+DINOv2+V-JEPA 2` visual context -> `CLAP+AST` acoustic manifold) + `DriftFlow`
    def _build_sem_vecs(pk: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ae, ce, de, drv = pk["sem"]
        y_aud = torch.cat([ae, F.normalize(pk["am"], dim=-1)], dim=-1)
        meta_c = torch.from_numpy(np.column_stack([pk["far"], np.log(pk["far"] + 1e-3), pk["vp"]]).astype(np.float32))
        c_vis = torch.cat([ce, de, F.normalize(pk["vm"], dim=-1), meta_c], dim=-1)
        return y_aud, c_vis, drv

    ya_f, cv_f, drv_f = _build_sem_vecs(fit_pk)
    ya_v, cv_v, drv_v = _build_sem_vecs(dev_pk)
    sem_aud_map = CylindricalSubspaceMap.fit(ya_f, d_active=63, shrinkage=2e-2, device=device)
    sem_vis_map = CylindricalSubspaceMap.fit(cv_f[:, :-3], d_active=47, shrinkage=2e-2, device=device)
    c_sem_std = ContextStandardizer.fit(torch.cat([sem_vis_map.transform(cv_f[:, :-3]), cv_f[:, -3:]], dim=-1))
    drv_std = ContextStandardizer.fit(drv_f)

    def _enc_sem(pk: Dict):
        ya, cv, drv = _build_sem_vecs(pk)
        ys = sem_aud_map.transform(ya)
        cs = c_sem_std.transform(torch.cat([sem_vis_map.transform(cv[:, :-3]), cv[:, -3:]], dim=-1))
        yd = drv_std.transform(drv)
        return ys, cs, yd

    ys_f, cs_f, yd_f = _enc_sem(fit_pk)
    ys_v, cs_v, yd_v = _enc_sem(dev_pk)
    sem_flow = ConditionalCouplingFlow(dim=ys_f.shape[1], cond_dim=cs_f.shape[1], num_layers=4, hidden_dim=192, seed=202715)
    log_sem = train_conditional_flow(sem_flow, ys_f, cs_f, ys_v, cs_v, device=device, epochs=85, lr=1.4e-3, seed=202715)

    drift_flow = ConditionalCouplingFlow(dim=yd_f.shape[1], cond_dim=cs_f.shape[1], num_layers=3, hidden_dim=96, seed=202716)
    log_drv = train_conditional_flow(drift_flow, yd_f, cs_f, yd_v, cs_v, device=device, epochs=80, lr=1.3e-3, seed=202716)

    n_params = sum(p.numel() for m in (macro_flow, tcn25, art_spec_flow, sem_flow, drift_flow) for p in m.parameters())
    print(f"[KL-CTF Trained in {time.time()-t_tr:.1f}s] Params={n_params:,} | MacEp={log_mac['best_epoch']} ArtEp={log_art['best_epoch']} SemEp={log_sem['best_epoch']}", flush=True)

    # =========================================================================
    # 3. Extract Pivotal Latents & Calibrate on `D_cal^real` (`N = 800`)
    # =========================================================================
    @torch.no_grad()
    def extract_kl_ctf_latents(pk: Dict) -> Dict[str, np.ndarray]:
        N = len(pk["far"])
        ym, cm_raw = _build_y_and_c_macro(pk)
        ym_d, cm_d = ym.to(device), c_mac_std.transform(cm_raw).to(device)
        u_mac, ld_mac = macro_flow.forward_to_latent(ym_d, cm_d)
        u_unc, _ = uncond_mac_flow.forward_to_latent(ym_d, torch.zeros(N, 1, device=device))

        # Notice: In `ym` (`KLSpectralBandMap`), last band of each group (`4, 9, 14, 19, 23`) is the exact PCA tail log-energy!
        tail_idx = [4, 9, 14, 19, 23]
        raw_pca_tail_1s = ym[:, tail_idx].mean(dim=-1).numpy()          # 1-sided raw KL tail energy (analog of SDM!)
        z_mac_all = wilson_hilferty_z(u_mac.pow(2).mean(dim=-1).cpu().numpy(), ym.shape[1])
        z_unc_all = wilson_hilferty_z(u_unc.pow(2).mean(dim=-1).cpu().numpy(), ym.shape[1])
        nll_mac = (0.5 * u_mac.pow(2).sum(dim=-1) - ld_mac).cpu().numpy() / float(ym.shape[1])
        # Upper-tail signed conditional flow coordinate on tail bands vs bidirectional spectral norm!
        u_mac_np = u_mac.cpu().numpy()
        z_mac_pos = np.mean(np.maximum(ym_d.cpu().numpy()[:, tail_idx], 0.0), axis=-1)

        face_m = (pk["has_face"]) & (pk["fdr"] >= 0.40)
        z_art_kl = np.zeros(N, dtype=np.float64)
        raw_art_1s = np.zeros(N, dtype=np.float64)
        if face_m.any():
            ya_r, ca_r = _build_art_flow_vec(pk, face_m)
            ya_n = y_art_std.transform(ya_r).to(device)
            ca_n = c_art_std.transform(ca_r).to(device)
            u_art, _ = art_spec_flow.forward_to_latent(ya_n, ca_n)
            # Bidirectional KL-Flow norm `||u_art||^2` catches BOTH `u_b >> 0` (Wan2.1/KlingAvatar jitter) AND `u_b << 0` (EchoMimic/MEMO damping)!
            z_art_kl[face_m] = wilson_hilferty_z(u_art.pow(2).mean(dim=-1).cpu().numpy(), ya_n.shape[1])
            # Compare against 1-sided raw `vkin` tail band (`ya_r[:, 6]`) to prove Theorem 3.1 directly!
            raw_art_1s[face_m] = ya_r[:, 6].numpy()

        if pk["sem"] is not None:
            ys, cs, yd = _enc_sem(pk)
            u_sem, _ = sem_flow.forward_to_latent(ys.to(device), cs.to(device))
            u_drv, _ = drift_flow.forward_to_latent(yd.to(device), cs.to(device))
            z_sem = wilson_hilferty_z(u_sem.pow(2).mean(dim=-1).cpu().numpy(), ys.shape[1])
            z_drv = wilson_hilferty_z(u_drv.pow(2).mean(dim=-1).cpu().numpy(), yd.shape[1])
        else:
            z_sem = z_mac_all.copy()
            z_drv = np.zeros(N, dtype=np.float64)

        return {
            "raw_pca_tail_1s": raw_pca_tail_1s,
            "z_unc_all": z_unc_all,
            "nll_mac": nll_mac,
            "z_mac_all": z_mac_all,
            "z_mac_pos": z_mac_pos,
            "raw_art_1s": raw_art_1s,
            "z_art_kl": z_art_kl,
            "z_sem": z_sem,
            "z_drv": z_drv,
            "face_m": face_m,
            "far": pk["far"],
            "gt": pk["gt"],
            "vp": pk["vp"],
        }

    cal_l = extract_kl_ctf_latents(cal_pk)
    cf = cal_l["face_m"]
    tau_crop = float(np.quantile(pk_tv_fit["far"], 0.998))
    c_crop = cal_l["far"] > tau_crop
    c_open = ~c_crop

    def score_kl_variants(ql: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        qf = ql["face_m"]
        q_crop = ql["far"] > tau_crop

        def _z1(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
            return pval_to_normal_z(conformal_pvalue_upper(ref, q))

        # Individual calibrated conformal normal scores on `D_cal^real`
        zm_c, zm_q = _z1(cal_l["z_mac_all"][c_open], cal_l["z_mac_all"]), _z1(cal_l["z_mac_all"][c_open], ql["z_mac_all"])
        zs_c, zs_q = _z1(cal_l["z_sem"], cal_l["z_sem"]), _z1(cal_l["z_sem"], ql["z_sem"])
        zd_c, zd_q = _z1(cal_l["z_drv"], cal_l["z_drv"]), _z1(cal_l["z_drv"], ql["z_drv"])

        za1_c = np.full(len(cf), -2.0); za1_c[cf] = _z1(cal_l["raw_art_1s"][cf], cal_l["raw_art_1s"][cf])
        za1_q = np.where(qf, _z1(cal_l["raw_art_1s"][cf], ql["raw_art_1s"]), -2.0)

        zak_c = np.full(len(cf), -2.0); zak_c[cf] = _z1(cal_l["z_art_kl"][cf], cal_l["z_art_kl"][cf])
        zak_q = np.where(qf, _z1(cal_l["z_art_kl"][cf], ql["z_art_kl"]), -2.0)

        def _sp(x: np.ndarray) -> np.ndarray:
            return softplus_np(x, 1.5)

        def _cal_both(fn) -> Tuple[np.ndarray, np.ndarray]:
            rc = fn(zm_c, zs_c, zd_c, za1_c, zak_c, cf, c_crop)
            rq = fn(zm_q, zs_q, zd_q, za1_q, zak_q, qf, q_crop)
            pg = conformal_pvalue_upper(rc, rq)
            p2 = np.where(q_crop, conformal_pvalue_upper(rc[c_crop], rq), conformal_pvalue_upper(rc[c_open], rq))
            return pval_to_normal_z(pg), pval_to_normal_z(p2)

        # 3-Backbone KL-CTF (`MacroFlow + ArtSpecFlow25` ONLY, ZERO `CLIP/CLAP` -> works on camera-pan & perturbations too!)
        kl3b_1s_g, kl3b_1s_2p = _cal_both(
            lambda zm, zs, zd, za1, zak, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.2 * zm, zm)) ** 2 + _sp(za1) ** 2) / 2.0),
                _sp(zm),
            )
        )
        kl3b_ctf_g, kl3b_ctf_2p = _cal_both(
            lambda zm, zs, zd, za1, zak, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.2 * zm, zm)) ** 2 + 1.2 * (_sp(zak) ** 2)) / 2.2),
                _sp(zm),
            )
        )

        # Full Tri-Stream `KL-CTF` (`MacroSpecFlow + ArtSpecFlow25 + SemFlowCC`, ZERO `v_pan` routing, unit weights `w=1`!)
        klfull_eq_g, klfull_eq_2p = _cal_both(
            lambda zm, zs, zd, za1, zak, fm, cr: np.where(
                fm,
                np.sqrt((_sp(np.where(cr, 0.25 * zm, zm)) ** 2 + _sp(zs) ** 2 + _sp(zd) ** 2 + _sp(zak) ** 2) / 4.0),
                np.sqrt((_sp(zm) ** 2 + _sp(zs) ** 2 + _sp(zd) ** 2) / 3.0),
            )
        )

        # Conformal Simes / Minimum p-value Max-Expert across `(Macro, Sem, Art)` (`w=1`, zero tuning!)
        kl_simes_g, kl_simes_2p = _cal_both(
            lambda zm, zs, zd, za1, zak, fm, cr: np.where(
                fm,
                np.maximum(np.maximum(np.where(cr, -2.0, zm), zs), np.maximum(0.85 * zd, zak)),
                np.maximum(zm, np.maximum(zs, 0.85 * zd)),
            )
        )

        return {
            "1_Raw_KL_Tail_1Sided": _z1(cal_l["raw_pca_tail_1s"][c_open], ql["raw_pca_tail_1s"]),
            "2_Uncond_KLFlow_Macro": _z1(cal_l["z_unc_all"][c_open], ql["z_unc_all"]),
            "3_Cond_KLFlow_NonPivotal_NLL": _z1(cal_l["nll_mac"][c_open], ql["nll_mac"]),
            "4_Cond_KLFlow_Macro_Pivotal": zm_q,
            "5_Art25_Raw_1Sided_Face": za1_q,
            "6_Art25_KLSpecFlow_Face": zak_q,
            "7_SemFlowCC_Pivotal": zs_q,
            "8_KL_CTF_3B_1SidedArt": kl3b_1s_2p,
            "9_KL_CTF_3B_SpecFlow": kl3b_ctf_2p,
            "10_KL_CTF_Full_Equal_SinglePool": klfull_eq_g,
            "11_KL_CTF_Full_Equal_2Pool": klfull_eq_2p,
            "12_KL_CTF_Full_MaxSimes_2Pool": kl_simes_2p,
        }

    # =========================================================================
    # 4. Load All 7 Benchmarks + Camera-Pan Attacks & Evaluate!
    # =========================================================================
    print("[R5-Step1B] 3/4 Loading evaluation benchmarks...", flush=True)
    bench_kl_pt = "/tmp/r5_kl_bench_packs_v1.pt"
    if os.path.exists(bench_kl_pt):
        print(f"  [CacheHit] {bench_kl_pt}", flush=True)
        bpks = torch.load(bench_kl_pt, map_location="cpu", weights_only=False)
    else:
        def _ld(pref: str, has_pb: bool = True, h5_o: Optional[str] = None, ast_o: Optional[str] = None, db_o: Optional[str] = None, pb_o: Optional[str] = None) -> Dict:
            h5_p = h5_o or f"{pref}_base.h5"
            print(f"  [EvalLoad] {os.path.basename(h5_p)}...", flush=True)
            with h5py.File(h5_p, "r") as f:
                Nb = len(f["z_v"])
                bp_a = dict(np.load(db_o or f"{pref}_dirB.npz"))
                ap_a = dict(np.load(f"{pref}_art25.npz"))
                pb_a = dict(np.load(pb_o or f"{pref}_pb.npz")) if has_pb else None
                ast_f = np.load(ast_o) if ast_o else None
                pks = []
                for c0 in range(0, Nb, 512):
                    sl = slice(c0, min(Nb, c0 + 512))
                    pks.append(_from_raw_tensors(
                        f["z_v"][sl], ast_f[sl] if ast_f is not None else f["ast32"][sl], f["phys_aud"][sl],
                        _sl_np(bp_a, sl), _sl_np(ap_a, sl), _sl_np(pb_a, sl) if pb_a is not None else None,
                    ))
            gc.collect()
            return _concat_kl_packs(pks)

        bpks = {
            "mvad": _ld(f"{feat_dir}/test_mvad", h5_o=f"{feat_dir}/test_mvad.h5", ast_o=f"{feat_dir}/test_mvad_ast32.npy", db_o=f"{feat_dir}/test_mvad_surgical_dirB.npz", pb_o=f"{feat_dir}/test_mvad_public_baselines.npz"),
            "crf": _ld(f"{feat_dir}/test_mvad_crf23", h5_o=f"{feat_dir}/test_mvad_crf23.h5", ast_o=f"{feat_dir}/test_mvad_crf23_ast32.npy", db_o=f"{feat_dir}/test_mvad_crf23_surgical_dirB.npz", pb_o=f"{feat_dir}/test_mvad_crf23_public_baselines.npz"),
            "vgg400": _ld(f"{feat_dir}/heldout_vggsound_400"),
            "unseen": _ld(f"{feat_dir}/cross_unseen2026"),
            "fav960": _ld(f"{feat_dir}/untouched_fakeavceleb_new960"),
            "mavos": _ld(f"{feat_dir}/untouched_mavos_dd_1000"),
            "ka_clean": _ld(f"{feat_dir}/r2_px_ka80_clean", has_pb=False),
            "ka_pan2d": _ld(f"{feat_dir}/r2_px_ka80_pan2d", has_pb=False),
            "ka_dibr": _ld(f"{feat_dir}/r2_px_ka80_dibr3d", has_pb=False),
            "r100_clean": _ld(f"{feat_dir}/r2_px_real100_clean", has_pb=False),
            "r100_pan2d": _ld(f"{feat_dir}/r2_px_real100_pan2d", has_pb=False),
        }
        torch.save(bpks, bench_kl_pt)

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

    sc_mv = score_kl_variants(extract_kl_ctf_latents(bpks["mvad"]))
    sc_crf = score_kl_variants(extract_kl_ctf_latents(bpks["crf"]))
    sc_tv = score_kl_variants(extract_kl_ctf_latents(pk_tv_test))
    sc_uns = score_kl_variants(extract_kl_ctf_latents(bpks["unseen"]))
    sc_vgg = score_kl_variants(extract_kl_ctf_latents(bpks["vgg400"]))
    sc_lv80 = score_kl_variants(extract_kl_ctf_latents(pk_lv_test80))
    sc_fav = score_kl_variants(extract_kl_ctf_latents(bpks["fav960"]))
    sc_mav = score_kl_variants(extract_kl_ctf_latents(bpks["mavos"]))

    sc_kac = score_kl_variants(extract_kl_ctf_latents(bpks["ka_clean"]))
    sc_kap = score_kl_variants(extract_kl_ctf_latents(bpks["ka_pan2d"]))
    sc_kad = score_kl_variants(extract_kl_ctf_latents(bpks["ka_dibr"]))
    sc_rc = score_kl_variants(extract_kl_ctf_latents(bpks["r100_clean"]))
    sc_rp = score_kl_variants(extract_kl_ctf_latents(bpks["r100_pan2d"]))

    fr_m = mods_mv == "fake_real"
    ka_m = srcs_mv == "KlingAvatar"
    uns_fk = y_uns == 1
    rm_m = y_mavos == 0

    results = {"n_params": n_params, "variants": {}, "camera_pan_attacks": {}}

    print("\n" + "=" * 130)
    print(f"{'KL-CTF Variant':34s} | {'MVAD':>6s} {'F-F':>6s} {'R-F':>6s} {'F-R':>6s} {'TPR5':>5s} | {'CRF23':>6s} | {'HomFR':>6s} | {'FAV960':>6s} | {'MAVOS':>6s} {'EchoM':>6s} | {'UGC':>4s} {'HuM':>4s} {'FAV':>4s} {'VGG':>4s}")
    print("-" * 130)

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
            f"{mav_all:6.2f} {mav_gens['MAVOS_echomimic']:6.2f} | "
            f"{fprs['mvad_ugc_500']:4.1f} {fprs['humoset_200']:4.1f} {fprs['fakeav_new240']:4.1f} {fprs['vggsound_400']:4.1f}",
            flush=True,
        )

    print("\n[Camera-Pan & 3D DIBR Attacks (300 TalkVid Real vs 80 KlingAvatar)]")
    for ka_vn in ("5_Art25_Raw_1Sided_Face", "6_Art25_KLSpecFlow_Face", "8_KL_CTF_3B_1SidedArt", "9_KL_CTF_3B_SpecFlow"):
        yh = np.array([0] * 300 + [1] * 80)
        ca = float(compute_binary_metrics(yh, np.concatenate([sc_tv[ka_vn], sc_kac[ka_vn]]))["auroc"])
        pa = float(compute_binary_metrics(yh, np.concatenate([sc_tv[ka_vn], sc_kap[ka_vn]]))["auroc"])
        da = float(compute_binary_metrics(yh, np.concatenate([sc_tv[ka_vn], sc_kad[ka_vn]]))["auroc"])
        pf = float(100.0 * (sc_rp[ka_vn] > TAU_NORMAL_95).mean())
        results["camera_pan_attacks"][ka_vn] = {"clean": round(ca, 2), "pan2d": round(pa, 2), "dibr3d": round(da, 2), "pan_real100_fpr": round(pf, 2)}
        print(f"  {ka_vn:34s} | Clean={ca:5.2f}% | +2D Pan={pa:5.2f}% | +3D DIBR={da:5.2f}% | PanFPR={pf:5.2f}%", flush=True)

    out_p = f"{res_dir}/r5_step1b_kl_ctf_verify.json"
    with open(out_p, "w", encoding="utf-8") as fo:
        json.dump(results, fo, indent=2)
    print(f"\n[R5-Step1B Complete in {time.time()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
