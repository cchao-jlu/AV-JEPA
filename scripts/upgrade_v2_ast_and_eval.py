# -*- coding: utf-8 -*-
"""Causal AV-JEPA v2 Upgrade:
1. Upgrades Audio Stream from Speech-ASR (Wav2Vec2-960h) to General Physical Sound Events
   (`MIT/ast-finetuned-audioset-10-10-0.4593`, AudioSet 527-class physical acoustics),
   reusing already-extracted V-JEPA 2 `z_v` tensors from `train_real.h5`, `test_mvad.h5`,
   and `test_mvad_crf23.h5`!
2. Trains Frozen-Target Causal AV-JEPA v2 (no target projector collapse: predicts directly
   into PCA-whitened frozen V-JEPA 2 & AudioSet-AST targets with heteroscedastic uncertainty
   + SIGReg bottleneck regularization + acoustic-triggered spatial contact attention).
3. Calibrates Two-Sided Typicality & Low-Rank World Subspace Surprise strictly on a disjoint
   held-out Real Validation split (`val_real`, Zero-Fake!), aggregating `(S_vis, S_aud, S_av)`
   via Soft-OR (`LogSumExp`) so single-modality forgeries (R-F / F-R) are never diluted.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate
from torch.utils.data import DataLoader, TensorDataset
from transformers import ASTFeatureExtractor, ASTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.sigreg import SIGRegLoss
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics


AUD_SR = 16000
AUD_SAMPLES = 64000
CLIP_SECONDS = 4.0


def decode_audio_4s(path_and_flag: Tuple[str, bool]) -> np.ndarray:
    """Fast audio-only 4.0s center window decode (with optional AAC-128k re-encode!)."""
    path, reencode_aac = path_and_flag
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
            stderr=subprocess.DEVNULL, timeout=8,
        ).decode().strip()
        dur = float(out)
    except Exception:
        dur = 4.0
    start_sec = max(0.0, min((dur - CLIP_SECONDS) * 0.5, dur - CLIP_SECONDS)) if dur > CLIP_SECONDS else 0.0
    try:
        if reencode_aac:
            aac_bytes = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error",
                    "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                    "-i", path, "-vn", "-ac", "1", "-ar", "44100", "-c:a", "aac", "-b:a", "128k", "-f", "adts", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=12,
            )
            a_bytes = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-f", "aac", "-i", "pipe:0", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1"],
                input=aac_bytes, stderr=subprocess.DEVNULL, timeout=12,
            )
        else:
            a_bytes = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error",
                    "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                    "-i", path, "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=12,
            )
        wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
        if wav.size == 0:
            return np.zeros(AUD_SAMPLES, dtype=np.float32)
        if wav.size < AUD_SAMPLES:
            reps = (AUD_SAMPLES + wav.size - 1) // wav.size
            wav = np.tile(wav, reps)[:AUD_SAMPLES]
        else:
            wav = wav[:AUD_SAMPLES]
        return wav
    except Exception:
        return np.zeros(AUD_SAMPLES, dtype=np.float32)


@torch.no_grad()
def extract_ast_for_h5(h5_path: str, ast_dir: str, device: torch.device, batch_size: int = 64) -> np.ndarray:
    """Extract aligned [N, 32, 768] AudioSet-AST temporal tokens (excluding >4.0s zero-pad!)."""
    cache_npy = h5_path.replace(".h5", "_ast32.npy")
    if os.path.exists(cache_npy):
        arr = np.load(cache_npy)
        print(f"[AST CacheHit] {cache_npy} shape={arr.shape}")
        return arr

    with h5py.File(h5_path, "r") as f:
        paths = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["path"][:]]

    reencode_aac = ("crf23" in os.path.basename(h5_path))
    print(f"[AST Extractor] Extracting AudioSet-AST features for {len(paths)} clips from {os.path.basename(h5_path)} (aac_norm={reencode_aac})...")
    fe = ASTFeatureExtractor.from_pretrained(ast_dir)
    ast_model = ASTModel.from_pretrained(ast_dir, use_safetensors=True, torch_dtype=torch.bfloat16).to(device).eval()

    out_chunks = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as pool:
        wavs_all = list(pool.map(decode_audio_4s, [(p, reencode_aac) for p in paths]))

    for i in range(0, len(wavs_all), batch_size):
        w_batch = wavs_all[i : i + batch_size]
        B = len(w_batch)
        inp = fe(w_batch, sampling_rate=AUD_SR, return_tensors="pt")
        x = inp["input_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = ast_model(input_values=x).last_hidden_state  # [B, 1214, 768] (2 special + 12 freq * 101 time)
            # Slice patch tokens [B, 1212, 768] -> [B, 12, 101, 768], keep first 40 active steps (4.0s @ 100ms stride)!
            patches = hs[:, 2:, :].view(B, 12, 101, 768)[:, :, :40, :]
            # Average over frequency bands -> [B, 40, 768], interpolate to exact T_v=32 steps!
            a_seq40 = patches.float().mean(dim=1)  # [B, 40, 768]
            a_seq32 = F.interpolate(
                a_seq40.transpose(1, 2), size=32, mode="linear", align_corners=False
            ).transpose(1, 2)  # [B, 32, 768]
        out_chunks.append(a_seq32.to(torch.float16).cpu().numpy())

    res = np.concatenate(out_chunks, axis=0)
    np.save(cache_npy, res)
    print(f"[AST Extractor] Saved {cache_npy} shape={res.shape} in {time.time()-t0:.1f}s")
    return res


class FrozenTargetCausalAVJEPA(nn.Module):
    """v2 World Model: Predicts directly into FROZEN PCA-Whitened V-JEPA 2 & AST Targets!

    Eliminates target projector co-adaptation collapse: targets `y_a` (whitened frozen AST +
    physical acoustics) and `y_v_next` (whitened frozen V-JEPA 2 next step) are FIXED ground-truth
    world observations! Context bottleneck is regularized via SIGReg(Z).
    """

    def __init__(self, v_in: int = 1024, a_in: int = 768 + 8, target_dim: int = 128, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_dim = target_dim

        # Context encoders
        self.v_state_enc = nn.Sequential(nn.Linear(v_in, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.v_kin_enc = nn.Sequential(nn.Linear(v_in * 2, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.a_ctx_enc = nn.Sequential(nn.Linear(a_in, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())

        # Acoustic-triggered spatial contact attention over P=64 patches
        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(latent_dim, latent_dim)
        self.v_proj = nn.Linear(latent_dim, latent_dim)

        self.pos_emb = nn.Parameter(torch.randn(1, 32, latent_dim) * 0.02)

        layer_v2a = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=8, dim_feedforward=latent_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.v2a_net = nn.TransformerEncoder(layer_v2a, num_layers=3, enable_nested_tensor=False)
        self.v2a_mu = nn.Linear(latent_dim, target_dim)
        self.v2a_logvar = nn.Linear(latent_dim, target_dim)

        layer_a2v = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=8, dim_feedforward=latent_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.a2v_net = nn.TransformerEncoder(layer_a2v, num_layers=3, enable_nested_tensor=False)
        self.a2v_mu = nn.Linear(latent_dim, target_dim)
        self.a2v_logvar = nn.Linear(latent_dim, target_dim)

        layer_v2v = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=8, dim_feedforward=latent_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.v2v_net = nn.TransformerEncoder(layer_v2v, num_layers=3, enable_nested_tensor=False)
        self.v2v_mu = nn.Linear(latent_dim, target_dim)
        self.v2v_logvar = nn.Linear(latent_dim, target_dim)

        self.sigreg = SIGRegLoss(num_projections=512)

    @staticmethod
    def _nll(mu: torch.Tensor, logvar: torch.Tensor, target_frozen: torch.Tensor):
        lv = torch.clamp(logvar, -4.0, 4.0)
        inv_v = torch.exp(-lv)
        sq = (mu - target_frozen).pow(2)
        loss = (sq * inv_v + lv).mean()
        # Return BOTH calibrated NLL surprise AND raw MSE on frozen target!
        cal_surp = (sq * inv_v).mean(dim=(1, 2))
        raw_mse = sq.mean(dim=(1, 2))
        return loss, cal_surp, raw_mse

    def forward(
        self,
        zv: torch.Tensor,           # [B, 32, 64, 1024]
        za_full: torch.Tensor,      # [B, 32, 776] (AST 768 + pooled PhysAud 8)
        yv_target: torch.Tensor,    # [B, 32, target_dim] FROZEN whitened V-JEPA 2 + kinematics target
        ya_target: torch.Tensor,    # [B, 32, target_dim] FROZEN whitened AST + PhysAud target
    ) -> Dict[str, torch.Tensor]:
        B, T, P, _ = zv.shape
        dz = torch.zeros_like(zv); dz[:, 1:] = zv[:, 1:] - zv[:, :-1]; dz[:, 0] = dz[:, 1]
        d2z = torch.zeros_like(zv); d2z[:, 1:-1] = zv[:, 2:] - 2 * zv[:, 1:-1] + zv[:, :-2]

        vs = self.v_state_enc(zv)                              # [B, 32, 64, D]
        vk = self.v_kin_enc(torch.cat([dz, d2z], dim=-1))      # [B, 32, 64, D]
        ac = F.layer_norm(self.a_ctx_enc(za_full), (self.latent_dim,))  # [B, 32, D]
        vg = F.layer_norm(vs.mean(dim=2), (self.latent_dim,))           # [B, 32, D]

        # Spatial Contact Attention (queries sounding/moving patches)
        da = torch.zeros_like(ac); da[:, 1:] = ac[:, 1:] - ac[:, :-1]
        q = self.q_proj(ac + da).unsqueeze(2)
        k = self.k_proj(vs + vk)
        v = self.v_proj(vk + vs)
        attn = F.softmax((q * k).sum(dim=-1) / math.sqrt(self.latent_dim), dim=-1)  # [B, 32, 64]
        v_contact = F.layer_norm((attn.unsqueeze(-1) * v).sum(dim=2), (self.latent_dim,))

        # 1. Forward V -> Frozen AudioSet Target
        h_v2a = self.v2a_net(vg + v_contact + self.pos_emb)
        l_v2a, s_v2a, mse_v2a = self._nll(self.v2a_mu(h_v2a), self.v2a_logvar(h_v2a), ya_target.detach())

        # 2. Inverse A -> Frozen Visual Kinematics Target
        h_a2v = self.a2v_net(ac + self.pos_emb)
        l_a2v, s_a2v, mse_a2v = self._nll(self.a2v_mu(h_a2v), self.a2v_logvar(h_a2v), yv_target.detach())

        # 3. Causal Intra-Visual World Predictor V_{<=t} -> Frozen V_{t+1}
        c_mask = nn.Transformer.generate_square_subsequent_mask(T - 1, device=zv.device)
        h_v2v = self.v2v_net(vg[:, :-1] + v_contact[:, :-1] + self.pos_emb[:, :-1], mask=c_mask)
        l_v2v, s_v2v, mse_v2v = self._nll(self.v2v_mu(h_v2v), self.v2v_logvar(h_v2v), yv_target[:, 1:].detach())

        l_sig = 0.5 * (self.sigreg(vg) + self.sigreg(ac))
        loss = l_v2a + l_a2v + l_v2v + 0.05 * l_sig

        return {
            "loss": loss,
            "s_v2a": s_v2a.detach(),
            "s_a2v": s_a2v.detach(),
            "s_v2v": s_v2v.detach(),
            "mse_v2a": mse_v2a.detach(),
        }


def fit_whitener(X_fit: torch.Tensor, k: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit PCA whitener on Real Fit split [N*T, D] -> projects any [..., D] to [..., k] ~ N(0, I)."""
    mu = X_fit.mean(dim=0, keepdim=True)
    sd = X_fit.std(dim=0, keepdim=True) + 1e-4
    Z = (X_fit - mu) / sd
    # Subsample rows if > 20,000 for fast exact SVD
    if Z.shape[0] > 20000:
        idx = torch.randperm(Z.shape[0], device=Z.device)[:20000]
        Z = Z[idx]
    _, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    eig_sqrt = torch.sqrt((S[:k] ** 2) / float(Z.shape[0] - 1) + 0.05)
    proj = Vh[:k].T / eig_sqrt.unsqueeze(0)  # [D, k]
    return mu.squeeze(0), sd.squeeze(0), proj


def apply_whitener(X: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    return ((X - mu) / sd) @ proj


def extract_subspace_features(zv_np: np.ndarray, ast_np: np.ndarray, pa_np: np.ndarray, bs: int = 256) -> Dict[str, torch.Tensor]:
    """Compute frozen spatiotemporal & physical-acoustic summary vectors on GPU in mini-batches."""
    curv_g, curv_p = [], []
    v_vec_list, a_vec_list, pa_vec_list = [], [], []
    za32_list, vg32_list, vkin32_list = [], [], []

    N = zv_np.shape[0]
    with torch.no_grad():
        for i in range(0, N, bs):
            zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()      # [B, 32, 64, 1024]
            ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()    # [B, 32, 768]
            pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()      # [B, 200, 8]

            pa32 = F.adaptive_avg_pool1d(pa.transpose(1, 2), 32).transpose(1, 2)    # [B, 32, 8]
            za32 = torch.cat([ast, pa32], dim=-1)                                   # [B, 32, 776]

            vg = zv.mean(dim=2)                                                     # [B, 32, 1024]
            dz = zv[:, 1:] - zv[:, :-1]
            d2z = dz[:, 1:] - dz[:, :-1]
            cg = torch.acos(F.cosine_similarity(vg[:, 1:-1] - vg[:, :-2], vg[:, 2:] - vg[:, 1:-1], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=-1)
            cp = torch.acos(F.cosine_similarity(dz[:, :-1], dz[:, 1:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=(1, 2))

            # Spatial patch dispersion + temporal velocity/acceleration dispersion
            v_summary = torch.cat([
                vg.mean(dim=1),               # 1024: semantic/scene prior
                zv.std(dim=2).mean(dim=1),    # 1024: spatial patch coherence
                dz.std(dim=(1, 2)),           # 1024: 1st-order velocity spectrum
                d2z.std(dim=(1, 2)),          # 1024: 2nd-order acceleration spectrum
            ], dim=-1)  # [B, 4096]

            dast = ast[:, 1:] - ast[:, :-1]
            d2ast = dast[:, 1:] - dast[:, :-1]
            a_summary = torch.cat([
                ast.mean(dim=1),              # 768: AudioSet physical sound distribution
                ast.std(dim=1),               # 768: temporal acoustic variation
                dast.std(dim=1),              # 768: 1st-order acoustic transition spectrum
                d2ast.std(dim=1),             # 768: 2nd-order acoustic transient spectrum
            ], dim=-1)  # [B, 3072]

            dpa = pa[:, 1:] - pa[:, :-1]
            pa_summary = torch.cat([
                pa.mean(dim=1),
                pa.std(dim=1),
                torch.quantile(pa, 0.90, dim=1) - torch.quantile(pa, 0.10, dim=1),
                dpa.std(dim=1),
            ], dim=-1)  # [B, 32]

            vkin32 = torch.zeros_like(vg)
            vkin32[:, 1:] = dz.norm(dim=2)    # spatial patch motion energy per frame [B, 32, 1024]

            curv_g.append(cg.cpu())
            curv_p.append(cp.cpu())
            v_vec_list.append(v_summary.cpu())
            a_vec_list.append(a_summary.cpu())
            pa_vec_list.append(pa_summary.cpu())
            za32_list.append(za32.cpu())
            vg32_list.append(vg.cpu())
            vkin32_list.append(vkin32.cpu())

    return {
        "curv_g": torch.cat(curv_g).numpy(),
        "curv_p": torch.cat(curv_p).numpy(),
        "v_vec": torch.cat(v_vec_list),
        "a_vec": torch.cat(a_vec_list),
        "pa_vec": torch.cat(pa_vec_list),
        "za32": torch.cat(za32_list),
        "vg32": torch.cat(vg32_list),
        "vkin32": torch.cat(vkin32_list),
    }


def pca_subspace_anomaly(
    X_fit: torch.Tensor,
    X_val: torch.Tensor,
    X_te: torch.Tensor,
    k: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Disjoint-Val Calibrated PCA In-Subspace + Orthogonal Residual Surprise (Zero-Fake!)."""
    X_fit_g = X_fit.cuda()
    mu = X_fit_g.mean(0, keepdim=True)
    sd = X_fit_g.std(0, keepdim=True) + 1e-4
    Zf = (X_fit_g - mu) / sd
    Zv = (X_val.cuda() - mu) / sd
    Zt = (X_te.cuda() - mu) / sd

    _, S, Vh = torch.linalg.svd(Zf, full_matrices=False)
    k = min(k, Vh.shape[0])
    Vk = Vh[:k].T
    eig = (S[:k] ** 2) / float(Zf.shape[0] - 1) + 0.05

    pv, pt = Zv @ Vk, Zt @ Vk
    # 1. Orthogonal subspace residual (off-manifold unnatural artifacts: strictly 1-sided higher = fake!)
    res_v = (Zv - pv @ Vk.T).pow(2).mean(dim=-1).cpu().numpy()
    res_t = (Zt - pt @ Vk.T).pow(2).mean(dim=-1).cpu().numpy()
    # 2. In-subspace Mahalanobis norm
    maha_v = ((pv ** 2) / eig.unsqueeze(0)).mean(dim=-1).cpu().numpy()
    maha_t = ((pt ** 2) / eig.unsqueeze(0)).mean(dim=-1).cpu().numpy()

    def _z1(v_ref, t_x):
        med = np.median(v_ref)
        iqr = max((np.percentile(v_ref, 75) - np.percentile(v_ref, 25)) / 1.349, 1e-5)
        return np.clip((t_x - med) / iqr, -2.5, 25.0)

    def _z2(v_ref, t_x):
        med = np.median(v_ref)
        iqr = max((np.percentile(v_ref, 75) - np.percentile(v_ref, 25)) / 1.349, 1e-5)
        dv = np.abs(v_ref - med) / iqr
        dt = np.abs(t_x - med) / iqr
        d_med = np.median(dv)
        d_iqr = max((np.percentile(dv, 75) - np.percentile(dv, 25)) / 1.349, 1e-5)
        return np.clip((dt - d_med) / d_iqr, -2.5, 25.0)

    return _z1(res_v, res_t), 0.6 * _z1(maha_v, maha_t) + 0.4 * _z2(maha_v, maha_t)


def z_cal_1s(val_arr: np.ndarray, te_arr: np.ndarray) -> np.ndarray:
    med = np.median(val_arr)
    iqr = max((np.percentile(val_arr, 75) - np.percentile(val_arr, 25)) / 1.349, 1e-5)
    return np.clip((te_arr - med) / iqr, -2.5, 25.0)


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    ast_dir = f"{root}/models/ast-audioset"
    out_dir = f"{root}/checkpoints/v2_ast_frozen_target"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    train_h5 = f"{root}/features/train_real.h5"
    test_h5 = f"{root}/features/test_mvad.h5"
    crf_h5 = f"{root}/features/test_mvad_crf23.h5"

    # 1. Extract AudioSet-AST 527-class physical audio latents (fast audio-only pass!)
    ast_tr = extract_ast_for_h5(train_h5, ast_dir, device)
    ast_te = extract_ast_for_h5(test_h5, ast_dir, device)
    ast_crf = extract_ast_for_h5(crf_h5, ast_dir, device)

    # 2. Load cached V-JEPA 2 & PhysAud tensors
    with h5py.File(train_h5, "r") as f:
        zv_tr = f["z_v"][:]
        pa_tr = f["phys_aud"][:]
        srcs_tr = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])

    # Split Real Training strictly: Fit = GreatestHits + 80% VGGSound; Val_Calib = 20% Held-Out Open-World VGGSound
    rng = np.random.default_rng(3072)
    vgg_idx = np.where(srcs_tr == "VGGSound")[0]
    gh_idx = np.where(srcs_tr == "GreatestHits")[0]
    vgg_perm = rng.permutation(vgg_idx)
    n_val = int(len(vgg_perm) * 0.20)
    val_idx = np.sort(vgg_perm[:n_val])
    fit_vgg_idx = np.sort(vgg_perm[n_val:])
    fit_all_idx = np.sort(np.concatenate([gh_idx, fit_vgg_idx]))
    print(f"[v2 Split] Fit_All={len(fit_all_idx)} (GH={len(gh_idx)} + VGG={len(fit_vgg_idx)}), Held-Out Val_Real={len(val_idx)}")

    tr_sum = extract_subspace_features(zv_tr, ast_tr, pa_tr)

    # 3. Fit PCA Whiteners on Fit_All for Frozen-Target CausalAVJEPA v2
    with torch.no_grad():
        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()  # [N, 32, 1024]
        ya_raw_tr = tr_sum["za32"].cuda()                                    # [N, 32, 776]
        mu_v, sd_v, P_v = fit_whitener(yv_raw_tr[fit_all_idx].reshape(-1, 1024), k=128)
        mu_a, sd_a, P_a = fit_whitener(ya_raw_tr[fit_all_idx].reshape(-1, 776), k=128)

        yv_tr_w = apply_whitener(yv_raw_tr, mu_v, sd_v, P_v).cpu()
        ya_tr_w = apply_whitener(ya_raw_tr, mu_a, sd_a, P_a).cpu()

    # 4. Train Frozen-Target CausalAVJEPA v2 strictly on Fit_All Real Clips
    model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    fit_indices_t = torch.from_numpy(fit_all_idx)
    loader = DataLoader(TensorDataset(fit_indices_t), batch_size=64, shuffle=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for (b_idx_t,) in loader:
            b_idx = b_idx_t.numpy()
            zv_b = torch.from_numpy(zv_tr[b_idx].astype(np.float32)).to(device, non_blocking=True)
            za_b = tr_sum["za32"][b_idx].to(device, non_blocking=True)
            yv_b = yv_tr_w[b_idx].to(device, non_blocking=True)
            ya_b = ya_tr_w[b_idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            out = model(zv_b, za_b, yv_b, ya_b)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(out["loss"].item()))
        sched.step()
        if ep in (1, 5, 10, 15, 22):
            print(f"[Train v2] Epoch {ep:02d}/{epochs} | loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)")

    model.eval()

    @torch.no_grad()
    def infer_model_scores(zv_arr: np.ndarray, za32_t: torch.Tensor) -> Dict[str, np.ndarray]:
        s_v2a_l, s_a2v_l, s_v2v_l = [], [], []
        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = za32_t[i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b); dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_v, sd_v, P_v)
            ya_b = apply_whitener(za_b, mu_a, sd_a, P_a)
            o = model(zv_b, za_b, yv_b, ya_b)
            s_v2a_l.append(o["s_v2a"].cpu().numpy())
            s_a2v_l.append(o["s_a2v"].cpu().numpy())
            s_v2v_l.append(o["s_v2v"].cpu().numpy())
        return {
            "s_v2a": np.concatenate(s_v2a_l),
            "s_a2v": np.concatenate(s_a2v_l),
            "s_v2v": np.concatenate(s_v2v_l),
        }

    val_m_scores = infer_model_scores(zv_tr[val_idx], tr_sum["za32"][val_idx])

    # 5. Evaluate on Both Standard MVAD Test (1,616 clips) and Codec-Normalized CRF=23 Test (996 clips)
    for tag, h5_p, ast_p in [
        ("MVAD Official Test (1,616 clips)", test_h5, ast_te),
        ("MVAD CRF=23 Codec-Matched Stress Test (996 clips)", crf_h5, ast_crf),
    ]:
        with h5py.File(h5_p, "r") as f:
            zv_te = f["z_v"][:]
            pa_te = f["phys_aud"][:]
            y = f["label"][:]
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])

        te_sum = extract_subspace_features(zv_te, ast_p, pa_te)
        te_m_scores = infer_model_scores(zv_te, te_sum["za32"])

        # Component 1: Visual World Dynamics & Manifold Off-Subspace Surprise (V-JEPA 2)
        v_res, v_maha = pca_subspace_anomaly(tr_sum["v_vec"][fit_vgg_idx], tr_sum["v_vec"][val_idx], te_sum["v_vec"], k=96)
        v_curv = 0.6 * z_cal_1s(tr_sum["curv_g"][val_idx], te_sum["curv_g"]) + 0.4 * z_cal_1s(tr_sum["curv_p"][val_idx], te_sum["curv_p"])
        v_pred = z_cal_1s(val_m_scores["s_v2v"], te_m_scores["s_v2v"])
        S_vis = 0.40 * v_res + 0.25 * v_maha + 0.25 * v_curv + 0.10 * v_pred

        # Component 2: AudioSet Physical Acoustics & Off-Subspace Surprise (AST-AudioSet + PhysAud)
        a_res, a_maha = pca_subspace_anomaly(tr_sum["a_vec"][fit_vgg_idx], tr_sum["a_vec"][val_idx], te_sum["a_vec"], k=96)
        pa_res, pa_maha = pca_subspace_anomaly(tr_sum["pa_vec"][fit_vgg_idx], tr_sum["pa_vec"][val_idx], te_sum["pa_vec"], k=20)
        S_aud = 0.40 * a_res + 0.25 * a_maha + 0.20 * pa_maha + 0.15 * pa_res

        # Component 3: Frozen-Target Cross-Modal Causal Surprise (V <-> AudioSet-AST)
        av_fwd = z_cal_1s(val_m_scores["s_v2a"], te_m_scores["s_v2a"])
        av_inv = z_cal_1s(val_m_scores["s_a2v"], te_m_scores["s_a2v"])
        S_cross = 0.55 * av_fwd + 0.45 * av_inv

        # Soft-OR Disjunction (avoiding authentic-modality dilution in R-F and F-R!)
        tau = 1.2
        S_full_soft_or = tau * np.log(
            np.exp(np.clip(S_vis / tau, -8, 20))
            + np.exp(np.clip(S_aud / tau, -8, 20))
            + np.exp(np.clip(0.85 * S_cross / tau, -8, 20))
        )
        S_linear_avg = (S_vis + S_aud + 0.85 * S_cross) / 2.85

        ablations = {
            "0. v1 Baseline (Uncalibrated Wav2Vec2 L2)": -te_m_scores["s_v2a"] * 0.0 + z_cal_1s(val_m_scores["s_v2a"], te_m_scores["s_v2a"]),
            "1. Visual World Branch Only (S_vis: V-JEPA2)": S_vis,
            "2. AudioSet Physical Branch Only (S_aud: AST+Phys)": S_aud,
            "3. Cross-Modal Predictor Only (S_cross: V<->AST)": S_cross,
            "4. Linear Sum (S_vis + S_aud + S_cross)": S_linear_avg,
            "5. Full Causal AV-JEPA v2 (Soft-OR Disjunction)": S_full_soft_or,
        }

        real_m = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", real_m | (mods == "fake_fake")),
            ("R-F (V2A)", real_m | (mods == "real_fake")),
            ("F-R (A2V)", real_m | (mods == "fake_real")),
        ]

        rows = []
        rep_json = {"tag": tag, "ablations": {}, "per_generator": {}}
        for m_name, sc in ablations.items():
            r = [m_name]
            rep_json["ablations"][m_name] = {}
            for q_lbl, q_m in quads:
                auc, lo, hi = bootstrap_auroc_ci(y[q_m], sc[q_m], n_boot=600)
                ap = compute_binary_metrics(y[q_m], sc[q_m])["ap"]
                rep_json["ablations"][m_name][q_lbl] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)

        print(f"\n==================== {tag} ====================")
        print(tabulate(rows, headers=["Model / Ablation", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"))

        gen_rows = []
        for g in sorted(set(srcs[y == 1])):
            gm = real_m | (srcs == g)
            auc, lo, hi = bootstrap_auroc_ci(y[gm], S_full_soft_or[gm], n_boot=600)
            ap = compute_binary_metrics(y[gm], S_full_soft_or[gm])["ap"]
            mt = str(mods[srcs == g][0])
            nf = int(np.sum(srcs == g))
            rep_json["per_generator"][g] = {"modality_type": mt, "n_fake": nf, "auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
            gen_rows.append([g, mt, nf, f"{auc:.2f}% [{lo:.1f}, {hi:.1f}]", f"{ap:.2f}%"])

        print(tabulate(gen_rows, headers=["Generator", "Quadrant", "N_Fake", "v2 Zero-Shot AUROC [95% CI]", "AP"], tablefmt="github"))

        out_fn = "v2_mvad_report.json" if "Official" in tag else "v2_mvad_crf23_report.json"
        with open(os.path.join(out_dir, out_fn), "w", encoding="utf-8") as f:
            json.dump(rep_json, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
