# -*- coding: utf-8 -*-
"""Surgical Direction B (`Causal AV-JEPA v4` — Lightweight Dual Physical Patch, 100% Zero-Fake):

Directly addresses the ONLY two residual bottlenecks identified by the Phase-2 Diagnostic Gate
(skipping redundant multi-scale high-res visual ROI cropping):

  1. **Surgical Probe B1 (`Depth Anything V2` 3D Geometry-Kinematics & Reverberation Coupling)**:
     - Extracts dense `280x280` monocular inverse-depth maps & 3D surface-normal ViT tokens at
       `T=32` frames (`8 fps`, 1-to-1 aligned with `V-JEPA 2`), computing scale-invariant 3D depth
       quantiles, occlusion boundary sharpness, pixel-level 2nd-order non-rigid depth warp, `8x8`
       patch depth trajectories, and explicit coupling against 50 Hz acoustic `DRR` (Direct-to-
       Reverberant Ratio) & `HF/LF` air absorption via `DepthAcousticsCouplingNet`.
     - Targets cinematic wide-depth / dry-audio mismatches in `Sora 2` and `Kling 3.0`.

  2. **Surgical Probe B2 (`50 Hz` / `20 ms` Phoneme-Viseme Micro-Phase & Avatar Biomechanics)**:
     - Reuses `50 Hz Wav2Vec2` (`[200, 768]`, `20 ms` frame stride) + `50 Hz PhysAud` (`[200, 8]`)
       paired with central-facial vs. peripheral `V-JEPA 2` & `3D Depth` kinematics via a `50 Hz`
       Dilated ConvNet (`PhonemeVisemePhaseNet`, `+-140 ms` receptive field) and `+-60 ms` micro-lag
       cross-correlation + avatar biomechanical freeze/rigidity typicality.
     - Targets `KlingAvatar`, `Wan 2.1 A2V`, and human-dialogue clips in `Sora 2` / `Kling 3.0`.

Evaluates full step-by-step ablations (`v2 -> v3 -> v3+B1 -> v3+B2 -> v4 Full`) under:
  - 100% Zero-Fake (`K=0`) on `MVAD Official Test (1,616 clips)`
  - 100% Zero-Fake (`K=0`) on `MVAD CRF=23 + AAC 128k Codec-Matched Stress Test (996 clips)`
  - Updated Cross-Generator Few-Shot Curve (`K in {0, 6, 12, 24, 48, 96, 192}`) across 20 seeds!
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForDepthEstimation, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.sigreg import SIGRegLoss
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.extract_features_h5 import AUD_SAMPLES, AUD_SR, AUD_STEPS, CLIP_SECONDS, probe_duration
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_prior_anchored_logreg,
    fit_single_pca_model,
    predict_logreg,
    robust_z1,
    robust_z2,
)
from scripts.upgrade_v2_ast_and_eval import (
    FrozenTargetCausalAVJEPA,
    apply_whitener,
    fit_whitener,
)


DEPTH_FPS = 8
DEPTH_FRAMES = 32
DEPTH_SIZE = 280  # Exact 20 * 14 patch grid for DINOv2 ViT-S/14 in Depth-Anything-V2!

# Central-upper 3x4 facial/focal subject zone vs 52 outer peripheral patches on an 8x8 grid
FACE_PATCH_IDX = [10, 11, 12, 13, 18, 19, 20, 21, 26, 27, 28, 29, 34, 35, 36, 37]
PERIPH_PATCH_IDX = [i for i in range(64) if i not in set(FACE_PATCH_IDX)]


def decode_32frames_and_optional_wav(
    args_tuple: Tuple[str, bool, int, bool],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode aligned 4.0s [32, 280, 280, 3] RGB @ 8fps (and optional 16kHz wav if z_a missing)."""
    video_path, normalize_codec, crf, need_wav = args_tuple
    dur = probe_duration(video_path)
    start_sec = max(0.0, min((dur - CLIP_SECONDS) * 0.5, dur - CLIP_SECONDS)) if dur > CLIP_SECONDS else 0.0

    src_path = video_path
    tmp_file = None
    try:
        if normalize_codec:
            fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            tmp_file = tmp_path
            norm_cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                "-i", video_path,
                "-vf", f"fps=24,scale={DEPTH_SIZE}:{DEPTH_SIZE}:force_original_aspect_ratio=increase,crop={DEPTH_SIZE}:{DEPTH_SIZE}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1",
                tmp_path,
            ]
            subprocess.run(norm_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            src_path = tmp_path
            start_sec = 0.0

        vf_chain = (
            f"fps={DEPTH_FPS},"
            f"scale={DEPTH_SIZE}:{DEPTH_SIZE}:force_original_aspect_ratio=increase,"
            f"crop={DEPTH_SIZE}:{DEPTH_SIZE}"
        )
        v_cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
            "-i", src_path,
            "-vf", vf_chain,
            "-frames:v", str(DEPTH_FRAMES),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        v_bytes = subprocess.check_output(v_cmd, stderr=subprocess.DEVNULL, timeout=15)
        f_bytes = DEPTH_SIZE * DEPTH_SIZE * 3
        nf = len(v_bytes) // f_bytes
        if nf < 4:
            frames = np.zeros((DEPTH_FRAMES, DEPTH_SIZE, DEPTH_SIZE, 3), dtype=np.uint8)
        else:
            frames = np.frombuffer(v_bytes[: nf * f_bytes], dtype=np.uint8).reshape(nf, DEPTH_SIZE, DEPTH_SIZE, 3).copy()
            if nf < DEPTH_FRAMES:
                reps = (DEPTH_FRAMES + nf - 1) // nf
                frames = np.tile(frames, (reps, 1, 1, 1))[:DEPTH_FRAMES]
            else:
                frames = frames[:DEPTH_FRAMES]

        wav = None
        if need_wav:
            a_cmd = [
                "ffmpeg", "-v", "error",
                "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                "-i", src_path,
                "-vn", "-ac", "1", "-ar", str(AUD_SR),
                "-f", "f32le", "pipe:1",
            ]
            a_bytes = subprocess.check_output(a_cmd, stderr=subprocess.DEVNULL, timeout=15)
            w = np.frombuffer(a_bytes, dtype=np.float32).copy()
            if w.size == 0:
                wav = np.zeros(AUD_SAMPLES, dtype=np.float32)
            elif w.size < AUD_SAMPLES:
                reps_a = (AUD_SAMPLES + w.size - 1) // w.size
                wav = np.tile(w, reps_a)[:AUD_SAMPLES]
            else:
                wav = w[:AUD_SAMPLES]

        return frames, wav
    except Exception:
        return (
            np.zeros((DEPTH_FRAMES, DEPTH_SIZE, DEPTH_SIZE, 3), dtype=np.uint8),
            np.zeros(AUD_SAMPLES, dtype=np.float32) if need_wav else None,
        )
    finally:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass


@torch.no_grad()
def extract_or_load_surgical_dirB_cache(
    cache_npz: str,
    paths: List[str],
    existing_za: Optional[np.ndarray],
    depth_model,
    w2v_fe,
    w2v_model,
    device: torch.device,
    normalize_codec: bool = False,
    batch_clips: int = 8,
    num_workers: int = 16,
) -> Dict[str, np.ndarray]:
    """Extract & cache 3D Depth (`d_grid`, `d_phys`, `d_lat_vec`) + 50Hz Wav2Vec2 summaries/tokens."""
    if os.path.exists(cache_npz):
        data = np.load(cache_npz)
        if "d_grid" in data and data["d_grid"].shape[0] == len(paths):
            print(f"[Dir-B CacheHit] {os.path.basename(cache_npz)} (N={len(paths)})", flush=True)
            return {k: data[k] for k in data.files}

    need_wav = (existing_za is None)
    print(
        f"[Dir-B Extractor] Extracting Depth-Anything-V2 (and w2v={need_wav}) for {len(paths)} clips -> {os.path.basename(cache_npz)}...",
        flush=True,
    )
    t0 = time.time()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)

    d_grid_l, d_phys_l, d_lat_l = [], [], []
    w2v_vec_l, za_proj_l = [], []

    # Fixed orthogonal random projection [768 -> 64] on GPU to keep compact [N, 200, 64] 50Hz phoneme sequence!
    g_rng = torch.Generator(device=device).manual_seed(20261119)
    Q_orth, _ = torch.linalg.qr(torch.randn(768, 64, generator=g_rng, device=device))

    step_n = batch_clips * 8  # decode 64 clips at a time across 16 workers
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for s0 in range(0, len(paths), step_n):
            sub_paths = paths[s0 : s0 + step_n]
            tasks = [(p, normalize_codec, 23, need_wav) for p in sub_paths]
            decoded = list(pool.map(decode_32frames_and_optional_wav, tasks))

            for b0 in range(0, len(decoded), batch_clips):
                batch = decoded[b0 : b0 + batch_clips]
                B = len(batch)
                frames_np = np.stack([it[0] for it in batch], axis=0)  # [B, 32, 280, 280, 3]
                x = (
                    torch.from_numpy(frames_np).to(device, non_blocking=True)
                    .view(B * 32, DEPTH_SIZE, DEPTH_SIZE, 3)
                    .permute(0, 3, 1, 2)
                    .to(torch.bfloat16)
                    / 255.0
                )
                x = (x - im_mean) / im_std

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dout = depth_model(pixel_values=x, output_hidden_states=True)
                    d_raw = dout.predicted_depth.float().view(B, 32, DEPTH_SIZE, DEPTH_SIZE)  # [B, 32, 280, 280]
                    h_last = dout.hidden_states[-1][:, 1:, :].float().view(B, 32, 400, 384)   # [B, 32, 400, 384]

                # Scale-and-shift invariant clip depth normalization: d* = (d - clip_median) / (clip_IQR + 1e-3)
                d_flat_clip = d_raw.reshape(B, -1)
                d_med = d_flat_clip.median(dim=-1).values.view(B, 1, 1, 1)
                d_iqr = (
                    torch.quantile(d_flat_clip, 0.75, dim=-1) - torch.quantile(d_flat_clip, 0.25, dim=-1)
                ).view(B, 1, 1, 1) + 1e-3
                dn = ((d_raw - d_med) / d_iqr).clamp(-6.0, 6.0)  # [B, 32, 280, 280]

                # 1. Exact 8x8 spatial depth grid [B, 32, 64] aligned 1-to-1 with V-JEPA 2!
                dg8 = F.adaptive_avg_pool2d(dn.view(B * 32, 1, DEPTH_SIZE, DEPTH_SIZE), (8, 8)).view(B, 32, 64)

                # 2. High-Res 280x280 3D Geometry & Temporal Depth Warp Quantities [B, 32, 12]
                dn_f = dn.view(B, 32, -1)
                q10 = torch.quantile(dn_f, 0.10, dim=-1)
                q25 = torch.quantile(dn_f, 0.25, dim=-1)
                q50 = torch.quantile(dn_f, 0.50, dim=-1)
                q75 = torch.quantile(dn_f, 0.75, dim=-1)
                q90 = torch.quantile(dn_f, 0.90, dim=-1)
                d_std = dn_f.std(dim=-1)

                gx = (dn[:, :, :, 1:] - dn[:, :, :, :-1]).abs()
                gy = (dn[:, :, 1:, :] - dn[:, :, :-1, :]).abs()
                grad_mean = gx.mean(dim=(-2, -1)) + gy.mean(dim=(-2, -1))
                grad_q95 = torch.quantile(gx.reshape(B, 32, -1), 0.95, dim=-1)
                lap_mean = (
                    dn[:, :, 1:-1, 2:] + dn[:, :, 1:-1, :-2] + dn[:, :, 2:, 1:-1] + dn[:, :, :-2, 1:-1] - 4.0 * dn[:, :, 1:-1, 1:-1]
                ).abs().mean(dim=(-2, -1))

                # Center subject box [70:210, 70:210] vs outer periphery relief
                center_d = dn[:, :, 70:210, 70:210].mean(dim=(-2, -1))
                periph_d = (dn.sum(dim=(-2, -1)) - dn[:, :, 70:210, 70:210].sum(dim=(-2, -1))) / float(280 * 280 - 140 * 140)
                popout = center_d - periph_d

                flicker = torch.zeros(B, 32, device=device)
                flicker[:, 1:] = (dn[:, 1:] - dn[:, :-1]).abs().mean(dim=(-2, -1))
                warp_acc = torch.zeros(B, 32, device=device)
                warp_acc[:, 1:-1] = (dn[:, 2:] - 2.0 * dn[:, 1:-1] + dn[:, :-2]).abs().mean(dim=(-2, -1))

                d_phys = torch.stack(
                    [q10, q25, q50, q75, q90, d_std, grad_mean, grad_q95, lap_mean, popout, flicker, warp_acc],
                    dim=-1,
                )  # [B, 32, 12]

                # 3. 3D Surface/Depth ViT Latent Spatiotemporal Summary [B, 1536]
                gf = h_last.mean(dim=2)                        # [B, 32, 384]
                dgf = gf[:, 1:] - gf[:, :-1]                   # [B, 31, 384]
                d2gf = dgf[:, 1:] - dgf[:, :-1]                # [B, 30, 384]
                d_lat = torch.cat([
                    gf.mean(dim=1),                            # 384: 3D layout prior
                    h_last.std(dim=2).mean(dim=1),             # 384: 3D surface normal spatial dispersion
                    dgf.std(dim=1),                            # 384: 1st-order 3D geometric velocity
                    d2gf.std(dim=1),                           # 384: 2nd-order 3D geometric acceleration
                ], dim=-1)                                     # [B, 1536]

                # 4. 50Hz Wav2Vec2 Phoneme Summary [B, 3072] + Compact Sequence [B, 200, 64]
                idx_global = slice(s0 + b0, s0 + b0 + B)
                if existing_za is not None:
                    za = torch.from_numpy(existing_za[idx_global].astype(np.float32)).to(device)
                else:
                    wav_list = [it[1] for it in batch]
                    ain = w2v_fe(wav_list, sampling_rate=AUD_SR, return_tensors="pt", padding=False)
                    ax = ain["input_values"].to(device, dtype=torch.bfloat16)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ao = w2v_model(input_values=ax).last_hidden_state.float()
                    if ao.shape[1] != AUD_STEPS:
                        ao = F.interpolate(ao.transpose(1, 2), size=AUD_STEPS, mode="linear", align_corners=False).transpose(1, 2)
                    za = ao

                dza = za[:, 1:] - za[:, :-1]                   # 20ms phonetic velocity!
                d2za = dza[:, 1:] - dza[:, :-1]                # 20ms plosive acceleration!
                w2v_vec = torch.cat([
                    za.mean(dim=1),
                    za.std(dim=1),
                    dza.std(dim=1),
                    d2za.std(dim=1),
                ], dim=-1)                                     # [B, 3072]
                za_p64 = za @ Q_orth                           # [B, 200, 64]

                d_grid_l.append(dg8.to(torch.float16).cpu().numpy())
                d_phys_l.append(d_phys.to(torch.float16).cpu().numpy())
                d_lat_l.append(d_lat.to(torch.float16).cpu().numpy())
                w2v_vec_l.append(w2v_vec.to(torch.float16).cpu().numpy())
                za_proj_l.append(za_p64.to(torch.float16).cpu().numpy())

            done_n = min(s0 + step_n, len(paths))
            if (s0 // step_n) % 6 == 0 or done_n == len(paths):
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"  [Dir-B Progress] {os.path.basename(cache_npz)}: {done_n}/{len(paths)} "
                    f"({done_n/dt:.1f} clips/s, {dt:.0f}s)",
                    flush=True,
                )

    pack = {
        "d_grid": np.concatenate(d_grid_l, axis=0),
        "d_phys": np.concatenate(d_phys_l, axis=0),
        "d_lat_vec": np.concatenate(d_lat_l, axis=0),
        "w2v_vec": np.concatenate(w2v_vec_l, axis=0),
        "za_proj64": np.concatenate(za_proj_l, axis=0),
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_npz)), exist_ok=True)
    np.savez(cache_npz, **pack)
    print(f"[Dir-B Saved] {cache_npz} in {time.time()-t0:.1f}s", flush=True)
    return pack


class SurgicalDualProbeNet(nn.Module):
    """Lightweight Dual Zero-Fake Physical Probe Network:
      1. `DepthAcousticsCoupling`: 3D Depth + 3D Kinematics <-> Frozen Whitened Acoustic Reverb/AST (`T=32`)
      2. `PhonemeVisemePhase50Hz`: `50 Hz` (`20 ms`) Wav2Vec2 + PhysAud -> Frozen Whitened Facial/Focal
         Visual + 3D Depth Kinematics (`T=200`, Dilated 1D ConvNet with +-140ms co-articulation window!)
    """

    def __init__(self, d3d_in: int = 204, aud32_dim: int = 96, aud50_in: int = 72, vis50_dim: int = 64):
        super().__init__()
        # Sub-net B1: 3D Geometry <-> Acoustic Space Transformer (T=32)
        h1 = 192
        self.d3d_enc = nn.Sequential(nn.Linear(d3d_in, h1), nn.LayerNorm(h1), nn.GELU())
        self.a32_enc = nn.Sequential(nn.Linear(aud32_dim, h1), nn.LayerNorm(h1), nn.GELU())
        self.pos32 = nn.Parameter(torch.randn(1, 32, h1) * 0.02)

        enc_l1 = nn.TransformerEncoderLayer(
            d_model=h1, nhead=6, dim_feedforward=h1 * 4, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.d2a_tr = nn.TransformerEncoder(enc_l1, num_layers=2, enable_nested_tensor=False)
        self.d2a_mu = nn.Linear(h1, aud32_dim)
        self.d2a_lv = nn.Linear(h1, aud32_dim)

        enc_l2 = nn.TransformerEncoderLayer(
            d_model=h1, nhead=6, dim_feedforward=h1 * 4, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.a2d_tr = nn.TransformerEncoder(enc_l2, num_layers=2, enable_nested_tensor=False)
        self.a2d_mu = nn.Linear(h1, 64)
        self.a2d_lv = nn.Linear(h1, 64)

        # Sub-net B2: 50Hz (20ms) Dilated ConvNet Phoneme -> Facial/Focal + 3D Kinematics (T=200)
        h2 = 160
        self.p50_in = nn.Conv1d(aud50_in, h2, kernel_size=3, padding=1)
        self.p50_blocks = nn.ModuleList([
            nn.Sequential(
                nn.GELU(),
                nn.Conv1d(h2, h2, kernel_size=3, padding=dil, dilation=dil),
                nn.GroupNorm(8, h2),
                nn.GELU(),
                nn.Conv1d(h2, h2, kernel_size=1),
            )
            for dil in (1, 2, 4)  # receptive field = +-140ms @ 20ms stride!
        ])
        self.p50_mu = nn.Conv1d(h2, vis50_dim, kernel_size=1)
        self.p50_lv = nn.Conv1d(h2, vis50_dim, kernel_size=1)

        self.sigreg = SIGRegLoss(num_projections=256)

    @staticmethod
    def _nll(mu: torch.Tensor, lv: torch.Tensor, target: torch.Tensor):
        lv_c = torch.clamp(lv, -4.0, 4.0)
        sq = (mu - target).pow(2)
        inv = torch.exp(-lv_c)
        loss = (sq * inv + lv_c).mean()
        surp = (sq * inv).mean(dim=(1, 2))
        return loss, surp

    def forward(
        self,
        x_d3d: torch.Tensor,       # [B, 32, 204]
        y_d3d_t: torch.Tensor,     # [B, 32, 64] frozen whitened 3D depth state+vel
        y_a32_t: torch.Tensor,     # [B, 32, 96] frozen whitened [DRR/HFLF/PhysAud + AST]
        x_a50: torch.Tensor,       # [B, 200, 72] (za_proj64 + phys_aud8 @ 50Hz)
        y_v50_t: torch.Tensor,     # [B, 200, 64] frozen whitened 50Hz upsampled facial/focal + 3D vel
    ) -> Dict[str, torch.Tensor]:
        hd = F.layer_norm(self.d3d_enc(x_d3d), (192,))
        ha = F.layer_norm(self.a32_enc(y_a32_t), (192,))

        o_d2a = self.d2a_tr(hd + self.pos32)
        l_d2a, s_d2a = self._nll(self.d2a_mu(o_d2a), self.d2a_lv(o_d2a), y_a32_t.detach())

        o_a2d = self.a2d_tr(ha + self.pos32)
        l_a2d, s_a2d = self._nll(self.a2d_mu(o_a2d), self.a2d_lv(o_a2d), y_d3d_t.detach())

        # 50Hz Dilated ConvNet forward
        h50 = self.p50_in(x_a50.transpose(1, 2))
        for blk in self.p50_blocks:
            h50 = h50 + blk(h50)
        mu50 = self.p50_mu(h50).transpose(1, 2)
        lv50 = self.p50_lv(h50).transpose(1, 2)
        l_p50, s_p50 = self._nll(mu50, lv50, y_v50_t.detach())

        l_sig = self.sigreg(hd)
        loss = l_d2a + l_a2d + l_p50 + 0.05 * l_sig
        return {
            "loss": loss,
            "s_d2a": s_d2a.detach(),
            "s_a2d": s_a2d.detach(),
            "s_p50": s_p50.detach(),
        }


@torch.no_grad()
def build_surgical_dirB_tensors(
    zv_np: np.ndarray,
    ast_np: np.ndarray,
    pa_np: np.ndarray,
    b_pack: Dict[str, np.ndarray],
    bs: int = 256,
) -> Dict[str, torch.Tensor]:
    """Build 3D-Reverb coupling summaries, 50Hz micro-phase cross-correlations, and sequence inputs."""
    d_phys_sum_l, d_av_sync_l, bio_50hz_l = [], [], []
    x_d3d_l, d3d_raw64_l, a32_raw_l, x_a50_l, v50_raw_l = [], [], [], [], []

    face_idx_t = torch.tensor(FACE_PATCH_IDX, device="cuda", dtype=torch.long)
    periph_idx_t = torch.tensor(PERIPH_PATCH_IDX, device="cuda", dtype=torch.long)

    N = zv_np.shape[0]
    for i in range(0, N, bs):
        zv = torch.from_numpy(zv_np[i : i + bs].astype(np.float32)).cuda()                # [B, 32, 64, 1024]
        ast = torch.from_numpy(ast_np[i : i + bs].astype(np.float32)).cuda()              # [B, 32, 768]
        pa = torch.from_numpy(pa_np[i : i + bs].astype(np.float32)).cuda()                # [B, 200, 8]
        dg = torch.from_numpy(b_pack["d_grid"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 64]
        dp = torch.from_numpy(b_pack["d_phys"][i : i + bs].astype(np.float32)).cuda()     # [B, 32, 12]
        zp64 = torch.from_numpy(b_pack["za_proj64"][i : i + bs].astype(np.float32)).cuda()# [B, 200, 64]
        B = zv.shape[0]

        # 1. 3D Physical Summary [B, 48]
        ddp = dp[:, 1:] - dp[:, :-1]
        d_phys_sum = torch.cat([
            dp.mean(dim=1),
            dp.std(dim=1),
            torch.quantile(dp, 0.90, dim=1) - torch.quantile(dp, 0.10, dim=1),
            ddp.std(dim=1),
        ], dim=-1)  # [B, 48]

        # 2. 3D Depth <-> Acoustic DRR / HF-LF / RMS Coupling Features [B, 16]
        pa32 = F.adaptive_avg_pool1d(pa.transpose(1, 2), 32).transpose(1, 2)  # [B, 32, 8]
        ddg = torch.zeros_like(dg)
        ddg[:, 1:] = dg[:, 1:] - dg[:, :-1]

        dz_v = torch.zeros(B, 32, 64, device="cuda")
        dz_v[:, 1:] = (zv[:, 1:] - zv[:, :-1]).norm(dim=-1)

        def _nt(s: torch.Tensor) -> torch.Tensor:
            return (s - s.mean(dim=-1, keepdim=True)) / (s.std(dim=-1, keepdim=True) + 1e-4)

        # Foreground depth (q90), scene depth span (q90-q10), depth flicker (ch10), depth warp_acc (ch11)
        d_fg = _nt(dp[:, :, 4])
        d_span = _nt(dp[:, :, 4] - dp[:, :, 0])
        d_vel = _nt(ddg.abs().mean(dim=-1))
        # Acoustic channels: 0=rms, 1=flux, 3=hf_lf, 4=drr
        a_rms = _nt(pa32[:, :, 0])
        a_flx = _nt(pa32[:, :, 1])
        a_hflf = _nt(pa32[:, :, 3])
        a_drr = _nt(pa32[:, :, 4])

        # Also measure 2D-motion vs 3D-depth-change coherence across the 64 spatial patches!
        v_p_n = (dz_v[:, 1:] - dz_v[:, 1:].mean(dim=-1, keepdim=True)) / (dz_v[:, 1:].std(dim=-1, keepdim=True) + 1e-4)
        d_p_n = (ddg[:, 1:].abs() - ddg[:, 1:].abs().mean(dim=-1, keepdim=True)) / (ddg[:, 1:].abs().std(dim=-1, keepdim=True) + 1e-4)
        vd_patch_coh = (v_p_n * d_p_n).mean(dim=(1, 2))  # 2D patch motion <-> 3D patch depth motion coherence!

        # Static ratio mismatch: scene 3D depth span vs mean DRR & mean HF/LF
        span_mean = (dp[:, :, 4] - dp[:, :, 0]).mean(dim=1)
        drr_mean = pa[:, :, 4].mean(dim=1)
        drr_std = pa[:, :, 4].std(dim=1)
        hflf_mean = pa[:, :, 3].mean(dim=1)

        d_av_sync = torch.stack([
            (d_fg * a_rms).mean(dim=-1),
            (d_fg * a_drr).mean(dim=-1),
            (d_fg * a_hflf).mean(dim=-1),
            (d_span * a_drr).mean(dim=-1),
            (d_span * a_hflf).mean(dim=-1),
            (d_vel * a_flx).mean(dim=-1),
            (d_vel * a_rms).mean(dim=-1),
            vd_patch_coh,
            span_mean,
            drr_mean,
            drr_std,
            hflf_mean,
            dp[:, :, 10].mean(dim=1),   # mean depth flicker
            dp[:, :, 11].mean(dim=1),   # mean 2nd-order depth warp acceleration
            dp[:, :, 9].mean(dim=1),    # center-periphery 3D popout
            dp[:, :, 9].std(dim=1),     # temporal stability of 3D subject popout
        ], dim=-1)  # [B, 16]

        # 3. 50Hz (20ms) Phoneme-Viseme Micro-Phase & Avatar Biomechanical Rigidity [B, 24]
        face_v_vel32 = dz_v[:, :, face_idx_t].mean(dim=-1)          # [B, 32]
        periph_v_vel32 = dz_v[:, :, periph_idx_t].mean(dim=-1)      # [B, 32]
        face_d_vel32 = ddg[:, :, face_idx_t].abs().mean(dim=-1)     # [B, 32]
        periph_d_vel32 = ddg[:, :, periph_idx_t].abs().mean(dim=-1) # [B, 32]

        # Upsample visual/3D focal envelopes to 200 steps (50Hz / 20ms!)
        vis_env32 = torch.stack([face_v_vel32, periph_v_vel32, face_d_vel32, periph_d_vel32], dim=1)  # [B, 4, 32]
        vis_env200 = F.interpolate(vis_env32, size=200, mode="linear", align_corners=False)           # [B, 4, 200]

        # 50Hz phoneme velocity from za_proj64 [B, 200, 64]
        d_zp = torch.zeros(B, 200, device="cuda")
        d_zp[:, 1:] = (zp64[:, 1:] - zp64[:, :-1]).norm(dim=-1)
        p_vel = _nt(d_zp)
        p_rms = _nt(pa[:, :, 0])
        p_flx = _nt(pa[:, :, 1])
        f_vel = _nt(vis_env200[:, 0, :])
        bg_vel = _nt(vis_env200[:, 1, :])
        fd_vel = _nt(vis_env200[:, 2, :])

        # Micro-lags at 20ms resolution: -3 (-60ms), -2 (-40ms), -1 (-20ms), 0 (0ms), +1 (+20ms), +2 (+40ms), +3 (+60ms)
        lag_corrs = []
        for lag in (-3, -2, -1, 0, 1, 2, 3):
            if lag < 0:
                k = -lag
                lag_corrs.append((f_vel[:, k:] * p_vel[:, :-k]).mean(dim=-1))
            elif lag == 0:
                lag_corrs.append((f_vel * p_vel).mean(dim=-1))
            else:
                lag_corrs.append((f_vel[:, :-lag] * p_vel[:, lag:]).mean(dim=-1))
        lag_stack = torch.stack(lag_corrs, dim=-1)  # [B, 7]
        sync_peak = lag_stack[:, 2:5].max(dim=-1).values          # best sync within [-20ms, +20ms]
        sync_sharpness = sync_peak - lag_stack.mean(dim=-1)       # phase-locking sharpness!
        acausal_50hz = lag_stack[:, :2].max(dim=-1).values - sync_peak

        # Avatar Biomechanical Freeze & Peripheral Rigidity Ratios
        periph_to_face_v = torch.log((periph_v_vel32.mean(dim=-1) + 1e-3) / (face_v_vel32.mean(dim=-1) + 1e-3))
        periph_to_face_d = torch.log((periph_d_vel32.mean(dim=-1) + 1e-3) / (face_d_vel32.mean(dim=-1) + 1e-3))
        periph_v_std = periph_v_vel32.std(dim=-1)
        face_v_std = face_v_vel32.std(dim=-1)
        # Speech-active peripheral freeze: during top-50% speech energy frames, how frozen is periphery/3D head?
        sp_high = (pa[:, :, 0] > pa[:, :, 0].median(dim=-1, keepdim=True).values).float()
        active_bg_mot = (vis_env200[:, 1, :] * sp_high).sum(dim=-1) / (sp_high.sum(dim=-1) + 1.0)
        active_3d_mot = (vis_env200[:, 2, :] * sp_high).sum(dim=-1) / (sp_high.sum(dim=-1) + 1.0)

        bio_50hz = torch.cat([
            lag_stack,                                        # 7: exact -60..+60ms phoneme-viseme xcorr curve
            sync_peak.unsqueeze(-1),                          # 1
            sync_sharpness.unsqueeze(-1),                     # 1
            acausal_50hz.unsqueeze(-1),                       # 1
            (f_vel * p_rms).mean(dim=-1, keepdim=True),       # 1
            (f_vel * p_flx).mean(dim=-1, keepdim=True),       # 1
            (fd_vel * p_vel).mean(dim=-1, keepdim=True),      # 1: 3D facial depth <-> 50Hz phoneme velocity
            (bg_vel * p_vel).mean(dim=-1, keepdim=True),      # 1
            periph_to_face_v.unsqueeze(-1),                   # 1: avatar peripheral freeze ratio (2D)
            periph_to_face_d.unsqueeze(-1),                   # 1: avatar peripheral freeze ratio (3D)
            periph_v_std.unsqueeze(-1),                       # 1
            face_v_std.unsqueeze(-1),                         # 1
            active_bg_mot.unsqueeze(-1),                      # 1
            active_3d_mot.unsqueeze(-1),                      # 1
            d_zp.mean(dim=-1, keepdim=True),                  # 1
            d_zp.std(dim=-1, keepdim=True),                   # 1
        ], dim=-1)  # [B, 22]

        # Sequence tensors for SurgicalDualProbeNet
        x_d3d = torch.cat([dg, ddg, dp, dz_v], dim=-1)        # [B, 32, 64+64+12+64 = 204]
        d3d_raw = torch.cat([dg, ddg, dp], dim=-1)            # [B, 32, 140] -> whitened to 64
        # Scale-emphasized reverb/acoustics + AST target [B, 32, 768 + 24] -> whitened to 96
        a32_raw = torch.cat([ast, pa32.repeat(1, 1, 3)], dim=-1)
        x_a50 = torch.cat([zp64, pa], dim=-1)                 # [B, 200, 72]

        # Rich 50Hz visual+3D target: upsample [face_patches_dz (16), top_periph_dz (16), dg (64), dp (12)] -> [B, 200, 108]
        v_t32 = torch.cat([
            dz_v[:, :, face_idx_t],                           # [B, 32, 16]
            dz_v[:, :, periph_idx_t[:16]],                    # [B, 32, 16]
            dg,                                               # [B, 32, 64]
            dp,                                               # [B, 32, 12]
        ], dim=-1)                                            # [B, 32, 108]
        v50_raw = F.interpolate(v_t32.transpose(1, 2), size=200, mode="linear", align_corners=False).transpose(1, 2)

        d_phys_sum_l.append(d_phys_sum.cpu())
        d_av_sync_l.append(d_av_sync.cpu())
        bio_50hz_l.append(bio_50hz.cpu())
        x_d3d_l.append(x_d3d.cpu())
        d3d_raw64_l.append(d3d_raw.cpu())
        a32_raw_l.append(a32_raw.cpu())
        x_a50_l.append(x_a50.cpu())
        v50_raw_l.append(v50_raw.cpu())

    return {
        "d_phys_sum": torch.cat(d_phys_sum_l),
        "d_av_sync": torch.cat(d_av_sync_l),
        "bio_50hz": torch.cat(bio_50hz_l),
        "d_lat_vec": torch.from_numpy(b_pack["d_lat_vec"].astype(np.float32)),
        "w2v_vec": torch.from_numpy(b_pack["w2v_vec"].astype(np.float32)),
        "x_d3d": torch.cat(x_d3d_l),
        "d3d_raw": torch.cat(d3d_raw64_l),
        "a32_raw": torch.cat(a32_raw_l),
        "x_a50": torch.cat(x_a50_l),
        "v50_raw": torch.cat(v50_raw_l),
    }


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    out_dir = os.path.join(root, "checkpoints", "v4_surgical_dirB")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    print("==================================================================", flush=True)
    print("[Step 1] Extracting / Loading Surgical Dir-B Features (Depth V2 + 50Hz Wav2Vec2)", flush=True)
    print("==================================================================", flush=True)

    depth_dir = os.path.join(root, "models", "depth-anything-v2-small")
    w2v_dir = os.path.join(root, "models", "wav2vec2-base")
    depth_model = AutoModelForDepthEstimation.from_pretrained(
        depth_dir, use_safetensors=True, dtype=torch.bfloat16
    ).to(device).eval()
    w2v_fe = Wav2Vec2FeatureExtractor.from_pretrained(w2v_dir)
    w2v_model = AutoModel.from_pretrained(w2v_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()

    # 1a. MVP Real (`train_real.h5`: 2,592 clips, already has z_a!)
    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        paths_r1 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        za_r1 = f["z_a"][:]
        zv_r1 = f["z_v"][:]
        pa_r1 = f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))
    b_r1 = extract_or_load_surgical_dirB_cache(
        os.path.join(feat_dir, "train_real_surgical_dirB.npz"),
        paths_r1, za_r1, depth_model, w2v_fe, w2v_model, device, normalize_codec=False,
    )
    del za_r1

    # 1b. HarmonySet Open-World Real (`train_real_phase2_mvad.h5` filtered to HarmonySet = 1,500 clips!)
    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2_all = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        hm_mask_p2 = (src_p2_all == "HarmonySet")
        hm_indices_p2 = np.where(hm_mask_p2)[0]
        paths_hm = [
            (f["path"][i].decode() if isinstance(f["path"][i], bytes) else str(f["path"][i]))
            for i in hm_indices_p2
        ]
        zv_hm = f["z_v"][hm_mask_p2]
        ast_hm = f["ast32"][hm_mask_p2]
        pa_hm = f["phys_aud"][hm_mask_p2]
        src_hm = src_p2_all[hm_mask_p2]
    b_hm = extract_or_load_surgical_dirB_cache(
        os.path.join(feat_dir, "harmony_real_surgical_dirB.npz"),
        paths_hm, None, depth_model, w2v_fe, w2v_model, device, normalize_codec=False,
    )

    # 1c. Official Test (`test_mvad.h5`: 1,616 clips, already has z_a!)
    with h5py.File(os.path.join(feat_dir, "test_mvad.h5"), "r") as f:
        paths_te = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        za_te = f["z_a"][:]
    b_te = extract_or_load_surgical_dirB_cache(
        os.path.join(feat_dir, "test_mvad_surgical_dirB.npz"),
        paths_te, za_te, depth_model, w2v_fe, w2v_model, device, normalize_codec=False,
    )
    del za_te

    # 1d. Codec-Matched Stress Test (`test_mvad_crf23.h5`: 996 clips, strictly normalize_codec=True, crf=23!)
    with h5py.File(os.path.join(feat_dir, "test_mvad_crf23.h5"), "r") as f:
        paths_crf = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        za_crf = f["z_a"][:]
    b_crf = extract_or_load_surgical_dirB_cache(
        os.path.join(feat_dir, "test_mvad_crf23_surgical_dirB.npz"),
        paths_crf, za_crf, depth_model, w2v_fe, w2v_model, device, normalize_codec=True,
    )
    del za_crf

    # 1e. Balanced Legacy Fake Pool (`775` clips for Few-Shot Curve with Surgical Dir-B!)
    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_dirC.h5"), "r") as f1, h5py.File(
        os.path.join(feat_dir, "train_legacy_mux_part.h5"), "r"
    ) as f2:
        paths_leg = [x.decode() if isinstance(x, bytes) else str(x) for x in f1["path"][:]] + [
            x.decode() if isinstance(x, bytes) else str(x) for x in f2["path"][:]
        ]
    b_leg = extract_or_load_surgical_dirB_cache(
        os.path.join(feat_dir, "train_legacy_balanced4_surgical_dirB.npz"),
        paths_leg, None, depth_model, w2v_fe, w2v_model, device, normalize_codec=False,
    )

    # Free backbone models from VRAM before training SurgicalDualProbeNet
    del depth_model, w2v_model
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Step 2: Assemble Open-World Zero-Fake Corpus (4,092 Real Clips, 0 Fake!)
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 2] Training Surgical Dual Physical Probes (100% Zero-Fake)", flush=True)
    print("==================================================================", flush=True)

    zv_tr = np.concatenate([zv_r1, zv_hm], axis=0)
    ast_tr = np.concatenate([ast_r1, ast_hm], axis=0)
    pa_tr = np.concatenate([pa_r1, pa_hm], axis=0)
    srcs_tr = np.concatenate([src_r1, src_hm], axis=0)
    b_tr = {k: np.concatenate([b_r1[k], b_hm[k]], axis=0) for k in b_r1.keys()}
    del zv_r1, zv_hm, ast_r1, ast_hm, pa_r1, pa_hm, b_r1, b_hm

    rng = np.random.default_rng(3072)
    gh_idx = np.where(srcs_tr == "GreatestHits")[0]
    vg_perm = rng.permutation(np.where(srcs_tr == "VGGSound")[0])
    hm_perm = rng.permutation(np.where(srcs_tr == "HarmonySet")[0])

    hm_val, hm_fit = np.sort(hm_perm[:300]), np.sort(hm_perm[300:])
    vg_val, vg_fit = np.sort(vg_perm[:300]), np.sort(vg_perm[300:])
    open_fit = np.sort(np.concatenate([hm_fit, vg_fit]))
    open_val = np.sort(np.concatenate([hm_val, vg_val]))
    world_fit = np.sort(np.concatenate([gh_idx, hm_fit, vg_fit]))

    tr_sum = extract_rich_world_features(zv_tr, ast_tr, pa_tr)
    tr_b = build_surgical_dirB_tensors(zv_tr, ast_tr, pa_tr, b_tr)

    # Fit v3 Base Subspaces & Load v3 World Predictor (exact reproduction of v3 baseline for clean ablation!)
    pv_hm = fit_single_pca_model(tr_sum["v_vec"][hm_fit], k=128)
    pa_hm = fit_single_pca_model(tr_sum["a_vec"][hm_fit], k=128)
    pv_op = fit_single_pca_model(tr_sum["v_vec"][open_fit], k=128)
    pa_op = fit_single_pca_model(tr_sum["a_vec"][open_fit], k=128)
    ppa_hm = fit_single_pca_model(tr_sum["pa_vec"][hm_fit], k=20)

    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(tr_sum["v_vec"][open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(tr_sum["a_vec"][open_fit].cuda(), k=128)
        static_tr = torch.cat([tr_sum["v_static"], tr_sum["a_static"]], dim=-1)
        mu_st, sd_st, P_st = fit_whitener(static_tr[open_fit].cuda(), k=128)

        def make_v3_joint(sd_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            vw = apply_whitener(sd_dict["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(sd_dict["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, sd_dict["pa_vec"], sd_dict["av_sync"]], dim=-1)

        joint_tr = make_v3_joint(tr_sum)
        pj_hm = fit_single_pca_model(joint_tr[hm_fit], k=80)

        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()
        ya_raw_tr = tr_sum["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_raw_tr[open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_raw_tr[open_fit].reshape(-1, 776), k=128)
        del yv_raw_tr, ya_raw_tr

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_ckpt = os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "causal_av_jepa_v3_openworld.pt")
    v3_model.load_state_dict(torch.load(v3_ckpt, map_location=device))
    v3_model.eval()

    # Fit Surgical Probe B1 (3D Depth Geometry & Acoustic Reverb Coupling) Subspaces on Open-World Real!
    pd_lat_hm = fit_single_pca_model(tr_b["d_lat_vec"][hm_fit], k=128)
    pd_lat_op = fit_single_pca_model(tr_b["d_lat_vec"][open_fit], k=128)
    pd_phys_hm = fit_single_pca_model(tr_b["d_phys_sum"][hm_fit], k=28)

    with torch.no_grad():
        mu_dl, sd_dl, P_dl = fit_whitener(tr_b["d_lat_vec"][open_fit].cuda(), k=96)

        def make_3d_reverb_joint(sb: Dict[str, torch.Tensor], sd_base: Dict[str, torch.Tensor]) -> torch.Tensor:
            dlw = apply_whitener(sb["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu()
            aw = apply_whitener(sd_base["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64]
            return torch.cat([dlw, sb["d_phys_sum"], sd_base["pa_vec"], sb["d_av_sync"], aw], dim=-1)  # [N, 256]

        j3d_tr = make_3d_reverb_joint(tr_b, tr_sum)
        pj3d_hm = fit_single_pca_model(j3d_tr[hm_fit], k=72)

    # Fit Surgical Probe B2 (50Hz Phoneme & Avatar Biomechanics) Subspaces on Open-World Real!
    pw2v_hm = fit_single_pca_model(tr_b["w2v_vec"][hm_fit], k=128)
    pw2v_op = fit_single_pca_model(tr_b["w2v_vec"][open_fit], k=128)
    pbio_hm = fit_single_pca_model(tr_b["bio_50hz"][hm_fit], k=14)

    # Fit Frozen PCA-Whitened Targets for SurgicalDualProbeNet & Train on `world_fit` (3,492 Zero-Fake clips!)
    with torch.no_grad():
        mu_d3t, sd_d3t, P_d3t = fit_whitener(tr_b["d3d_raw"][open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(tr_b["a32_raw"][open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(tr_b["v50_raw"][open_fit].cuda().reshape(-1, 108), k=64)

        yd3_tr_w = apply_whitener(tr_b["d3d_raw"].cuda(), mu_d3t, sd_d3t, P_d3t).cpu()
        ya3_tr_w = apply_whitener(tr_b["a32_raw"].cuda(), mu_a3t, sd_a3t, P_a3t).cpu()
        yv5_tr_w = apply_whitener(tr_b["v50_raw"].cuda(), mu_v5t, sd_v5t, P_v5t).cpu()

        # Standardize x_d3d and x_a50 inputs using open_fit statistics
        xd3_mu = tr_b["x_d3d"][open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = tr_b["x_d3d"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = tr_b["x_a50"][open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = tr_b["x_a50"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    opt_p = torch.optim.AdamW(probe_net.parameters(), lr=3e-4, weight_decay=1e-2)
    ep_p = 22
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=ep_p, eta_min=1e-5)
    loader_p = DataLoader(TensorDataset(torch.from_numpy(world_fit)), batch_size=64, shuffle=True)

    t0 = time.time()
    for ep in range(1, ep_p + 1):
        probe_net.train()
        losses = []
        for (bi_t,) in loader_p:
            bi = bi_t.numpy()
            xd = ((tr_b["x_d3d"][bi] - xd3_mu) / xd3_sd).to(device, non_blocking=True)
            yd = yd3_tr_w[bi].to(device, non_blocking=True)
            ya = ya3_tr_w[bi].to(device, non_blocking=True)
            xa = ((tr_b["x_a50"][bi] - xa5_mu) / xa5_sd).to(device, non_blocking=True)
            yv5 = yv5_tr_w[bi].to(device, non_blocking=True)

            opt_p.zero_grad(set_to_none=True)
            out = probe_net(xd, yd, ya, xa, yv5)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(probe_net.parameters(), 2.0)
            opt_p.step()
            losses.append(float(out["loss"].item()))
        sched_p.step()
        if ep in (1, 6, 12, 18, 22):
            print(f"  [Train SurgicalDualProbeNet] Epoch {ep:02d}/{ep_p} | loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)", flush=True)

    probe_net.eval()
    torch.save(probe_net.state_dict(), os.path.join(out_dir, "surgical_dual_probe_v4.pt"))

    @torch.no_grad()
    def infer_all_neural(zv_arr: np.ndarray, za32_t: torch.Tensor, sb: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        sv2a, sa2v, sv2v = [], [], []
        sd2a, sa2d, sp50 = [], [], []
        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = za32_t[i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b)
            dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)
            o3 = v3_model(zv_b, za_b, yv_b, ya_b)
            sv2a.append(o3["s_v2a"].cpu().numpy())
            sa2v.append(o3["s_a2v"].cpu().numpy())
            sv2v.append(o3["s_v2v"].cpu().numpy())

            xd = ((sb["x_d3d"][i : i + 64] - xd3_mu) / xd3_sd).to(device)
            yd = apply_whitener(sb["d3d_raw"][i : i + 64].to(device), mu_d3t, sd_d3t, P_d3t)
            ya3 = apply_whitener(sb["a32_raw"][i : i + 64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb["x_a50"][i : i + 64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb["v50_raw"][i : i + 64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd, ya3, xa5, yv5)
            sd2a.append(ob["s_d2a"].cpu().numpy())
            sa2d.append(ob["s_a2d"].cpu().numpy())
            sp50.append(ob["s_p50"].cpu().numpy())

        return {
            "s_v2a": np.concatenate(sv2a),
            "s_a2v": np.concatenate(sa2v),
            "s_v2v": np.concatenate(sv2v),
            "s_d2a": np.concatenate(sd2a),
            "s_a2d": np.concatenate(sa2d),
            "s_p50": np.concatenate(sp50),
        }

    # Precompute Disjoint Held-Out Open-World Calibration References (`hm_val` & `open_val`, Zero-Fake!)
    rv_vhm, mv_vhm = eval_single_pca_raw(pv_hm, tr_sum["v_vec"][hm_val])
    rv_vop, _ = eval_single_pca_raw(pv_op, tr_sum["v_vec"][open_val])
    rv_ahm, mv_ahm = eval_single_pca_raw(pa_hm, tr_sum["a_vec"][hm_val])
    rv_aop, _ = eval_single_pca_raw(pa_op, tr_sum["a_vec"][open_val])
    rv_pa, _ = eval_single_pca_raw(ppa_hm, tr_sum["pa_vec"][hm_val])
    rv_jhm, _ = eval_single_pca_raw(pj_hm, joint_tr[hm_val])

    rv_dlhm, mv_dlhm = eval_single_pca_raw(pd_lat_hm, tr_b["d_lat_vec"][hm_val])
    rv_dlop, _ = eval_single_pca_raw(pd_lat_op, tr_b["d_lat_vec"][open_val])
    rv_dphm, mv_dphm = eval_single_pca_raw(pd_phys_hm, tr_b["d_phys_sum"][hm_val])
    rv_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d_tr[hm_val])

    rv_w2vhm, mv_w2vhm = eval_single_pca_raw(pw2v_hm, tr_b["w2v_vec"][hm_val])
    rv_w2vop, _ = eval_single_pca_raw(pw2v_op, tr_b["w2v_vec"][open_val])
    rv_biohm, mv_biohm = eval_single_pca_raw(pbio_hm, tr_b["bio_50hz"][hm_val])

    hm_val_b_sub = {k: v[hm_val] for k, v in tr_b.items()}
    val_ns = infer_all_neural(zv_tr[hm_val], tr_sum["za32"][hm_val], hm_val_b_sub)
    ref_cg = tr_sum["curv_g"][hm_val]
    ref_cp = tr_sum["curv_p"][hm_val]
    ref_pre = tr_sum["av_sync"][hm_val, 1].numpy()
    ref_flicker = tr_b["d_av_sync"][hm_val, 12].numpy()
    ref_warp = tr_b["d_av_sync"][hm_val, 13].numpy()
    ref_periph_ratio = tr_b["bio_50hz"][hm_val, 14].numpy()

    def score_v4_dataset(
        zv_arr: np.ndarray,
        ast_arr: np.ndarray,
        pa_arr: np.ndarray,
        b_pack: Dict[str, np.ndarray],
        pre_sum=None,
        pre_b=None,
    ) -> Dict[str, np.ndarray]:
        sd = pre_sum if pre_sum is not None else extract_rich_world_features(zv_arr, ast_arr, pa_arr)
        sb = pre_b if pre_b is not None else build_surgical_dirB_tensors(zv_arr, ast_arr, pa_arr, b_pack)
        ns = infer_all_neural(zv_arr, sd["za32"], sb)

        jv = make_v3_joint(sd)
        j3d = make_3d_reverb_joint(sb, sd)

        # Base v3 branches
        rt_vhm, mt_vhm = eval_single_pca_raw(pv_hm, sd["v_vec"])
        rt_vop, _ = eval_single_pca_raw(pv_op, sd["v_vec"])
        rt_ahm, mt_ahm = eval_single_pca_raw(pa_hm, sd["a_vec"])
        rt_aop, _ = eval_single_pca_raw(pa_op, sd["a_vec"])
        rt_pa, _ = eval_single_pca_raw(ppa_hm, sd["pa_vec"])
        rt_jhm, _ = eval_single_pca_raw(pj_hm, jv)

        zv_hm = robust_z1(rv_vhm, rt_vhm)
        zv_op = robust_z1(rv_vop, rt_vop)
        zm_vhm = robust_z2(mv_vhm, mt_vhm)
        z_cg = robust_z1(ref_cg, sd["curv_g"])
        z_cp = robust_z1(ref_cp, sd["curv_p"])
        z_v2v = robust_z1(val_ns["s_v2v"], ns["s_v2v"])

        za_hm = robust_z1(rv_ahm, rt_ahm)
        za_op = robust_z1(rv_aop, rt_aop)
        zm_ahm = robust_z2(mv_ahm, mt_ahm)
        z_pares = robust_z1(rv_pa, rt_pa)

        zj_hm = robust_z1(rv_jhm, rt_jhm)
        z_v2a = robust_z1(val_ns["s_v2a"], ns["s_v2a"])
        z_a2v = robust_z1(val_ns["s_a2v"], ns["s_a2v"])
        z_pre = robust_z1(ref_pre, sd["av_sync"][:, 1].numpy())

        S_vis_v3 = 0.44 * zv_hm + 0.18 * zv_op + 0.18 * zm_vhm + 0.14 * (0.6 * z_cg + 0.4 * z_cp) + 0.06 * z_v2v
        S_aud_v3 = 0.52 * za_hm + 0.20 * za_op + 0.16 * z_pares + 0.12 * zm_ahm
        S_cross_v3 = 0.55 * zj_hm + 0.22 * z_v2a + 0.15 * z_a2v + 0.08 * z_pre

        S_v3_or = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
        )

        # Surgical Probe B1: 3D Depth-Kinematics & Acoustic Reverberation Coupling
        rt_dlhm, mt_dlhm = eval_single_pca_raw(pd_lat_hm, sb["d_lat_vec"])
        rt_dlop, _ = eval_single_pca_raw(pd_lat_op, sb["d_lat_vec"])
        rt_dphm, mt_dphm = eval_single_pca_raw(pd_phys_hm, sb["d_phys_sum"])
        rt_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d)

        z_dlhm = robust_z1(rv_dlhm, rt_dlhm)
        z_dlop = robust_z1(rv_dlop, rt_dlop)
        zm_dlhm = robust_z2(mv_dlhm, mt_dlhm)
        z_dphm = 0.65 * robust_z1(rv_dphm, rt_dphm) + 0.35 * robust_z2(mv_dphm, mt_dphm)
        z_j3d = robust_z1(rv_j3d, rt_j3d)
        z_d2a = robust_z1(val_ns["s_d2a"], ns["s_d2a"])
        z_a2d = robust_z1(val_ns["s_a2d"], ns["s_a2d"])
        z_warp = 0.5 * robust_z2(ref_flicker, sb["d_av_sync"][:, 12].numpy()) + 0.5 * robust_z2(ref_warp, sb["d_av_sync"][:, 13].numpy())

        # Pure 3D Visual-Geometric Dynamics vs 3D-Acoustic Reverberation Coupling
        S_B1_3d_geom = 0.45 * z_dlhm + 0.20 * z_dlop + 0.15 * zm_dlhm + 0.10 * z_dphm + 0.10 * z_warp
        S_B1_3d_reverb = 0.50 * z_j3d + 0.28 * z_d2a + 0.22 * z_a2d
        S_B1 = 0.55 * S_B1_3d_geom + 0.45 * S_B1_3d_reverb

        # Surgical Probe B2: 50Hz (20ms) Phoneme-Viseme Micro-Phase & Avatar Biomechanics
        rt_w2vhm, mt_w2vhm = eval_single_pca_raw(pw2v_hm, sb["w2v_vec"])
        rt_w2vop, _ = eval_single_pca_raw(pw2v_op, sb["w2v_vec"])
        rt_biohm, mt_biohm = eval_single_pca_raw(pbio_hm, sb["bio_50hz"])

        z_w2vhm = robust_z1(rv_w2vhm, rt_w2vhm)
        z_w2vop = robust_z1(rv_w2vop, rt_w2vop)
        zm_w2vhm = robust_z2(mv_w2vhm, mt_w2vhm)
        z_p50 = robust_z1(val_ns["s_p50"], ns["s_p50"])
        z_bio = 0.50 * robust_z1(rv_biohm, rt_biohm) + 0.30 * robust_z2(mv_biohm, mt_biohm) + 0.20 * robust_z2(ref_periph_ratio, sb["bio_50hz"][:, 14].numpy())

        # Keep 50Hz phoneme-viseme/avatar-biomechanics separate from audio-only 50Hz phonetic subspace so F-R clean speech never cancels!
        S_B2_viseme_bio = 0.55 * z_p50 + 0.45 * z_bio
        S_B2_phon_aud = 0.55 * z_w2vhm + 0.25 * z_w2vop + 0.20 * zm_w2vhm
        S_B2 = np.hypot(softplus_np(S_B2_viseme_bio, beta=1.5), softplus_np(0.75 * S_B2_phon_aud, beta=1.5))

        # Step-by-step combinations with v3!
        S_v3_plus_B1 = np.sqrt(
            softplus_np(0.72 * S_vis_v3 + 0.28 * S_B1_3d_geom, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.35 * S_cross_v3 + 0.30 * S_B1_3d_reverb, beta=1.5) ** 2
        )
        S_v3_plus_B2 = np.sqrt(
            softplus_np(0.80 * S_vis_v3 + 0.20 * S_B2_viseme_bio, beta=1.5) ** 2
            + softplus_np(0.70 * S_aud_v3 + 0.25 * S_B2_phon_aud, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
        )

        # Full Causal AV-JEPA v4 (v3 + Surgical B1 3D-Depth-Reverb + Surgical B2 50Hz-Phoneme-Phase):
        V_total = 0.65 * S_vis_v3 + 0.22 * S_B1_3d_geom + 0.13 * S_B2_viseme_bio
        A_total = 0.72 * S_aud_v3 + 0.28 * S_B2_phon_aud
        C_total = 0.50 * S_cross_v3 + 0.32 * S_B1_3d_reverb + 0.18 * z_p50

        S_v4_or = np.sqrt(
            softplus_np(V_total, beta=1.5) ** 2
            + softplus_np(0.85 * A_total, beta=1.5) ** 2
            + softplus_np(0.55 * C_total, beta=1.5) ** 2
        )
        S_v4_hybrid = 0.65 * S_v4_or + 0.35 * ((V_total + 0.85 * A_total + 0.55 * C_total) / 2.40)

        with torch.no_grad():
            st_cat = torch.cat([sd["v_static"], sd["a_static"]], dim=-1).cuda()
            phi_static = apply_whitener(st_cat, mu_st, sd_st, P_st).cpu().numpy()
            dl_w = apply_whitener(sb["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu().numpy()
            w2v_mu_f = tr_b["w2v_vec"][open_fit].mean(0, keepdim=True)
            w2v_sd_f = tr_b["w2v_vec"][open_fit].std(0, keepdim=True) + 1e-4

        phi_world_v4 = np.column_stack([
            S_vis_v3, S_aud_v3, S_cross_v3, S_B1_3d_geom, S_B1_3d_reverb, S_B2_viseme_bio, S_B2_phon_aud, S_v4_hybrid,
            zv_hm, zv_op, zm_vhm, z_cg, z_cp, z_v2v,
            za_hm, za_op, zm_ahm, z_pares,
            zj_hm, z_v2a, z_a2v, z_pre,
            z_dlhm, z_dlop, zm_dlhm, z_dphm, z_j3d, z_d2a, z_a2d, z_warp,
            z_w2vhm, z_w2vop, zm_w2vhm, z_p50, z_bio,
        ])
        phi_dyn_v4 = np.concatenate([jv.numpy(), dl_w, sb["d_av_sync"].numpy(), sb["bio_50hz"].numpy()], axis=-1)

        return {
            "S_v3": S_v3_or,
            "S_B1_only": S_B1,
            "S_B2_only": S_B2,
            "S_v3_plus_B1": S_v3_plus_B1,
            "S_v3_plus_B2": S_v3_plus_B2,
            "S_v4_or": S_v4_or,
            "S_v4": S_v4_hybrid,
            "phi_static": phi_static,
            "phi_dyn_v4": phi_dyn_v4,
            "phi_full_v4": np.concatenate([phi_world_v4, phi_dyn_v4], axis=-1),
        }

    val_sum_sub = {k: (v[open_val] if isinstance(v, (torch.Tensor, np.ndarray)) else v) for k, v in tr_sum.items()}
    val_b_sub = {k: v[open_val] for k, v in tr_b.items()}
    val_v4 = score_v4_dataset(zv_tr[open_val], ast_tr[open_val], pa_tr[open_val], {}, pre_sum=val_sum_sub, pre_b=val_b_sub)
    del zv_tr, ast_tr, pa_tr, b_tr

    def eval_split_v4(h5_p: str, ast_p: str, b_pack: Dict[str, np.ndarray]) -> Dict:
        with h5py.File(h5_p, "r") as f:
            zv = f["z_v"][:]
            pa = f["phys_aud"][:]
            y = f["label"][:]
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        ast = np.load(ast_p)
        sc = score_v4_dataset(zv, ast, pa, b_pack)
        sc.update({"y": y, "mods": mods, "srcs": srcs})
        return sc

    te_std = eval_split_v4(os.path.join(feat_dir, "test_mvad.h5"), os.path.join(feat_dir, "test_mvad_ast32.npy"), b_te)
    te_crf = eval_split_v4(os.path.join(feat_dir, "test_mvad_crf23.h5"), os.path.join(feat_dir, "test_mvad_crf23_ast32.npy"), b_crf)

    v3_rep_p = os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "v3_final_dirA_dirC_report.json")
    v3_rep = json.load(open(v3_rep_p, "r", encoding="utf-8")) if os.path.exists(v3_rep_p) else {}

    report = {"surgical_dirB_zero_fake": {}, "surgical_dirB_plus_dirC_fewshot": {}}

    for tag, eb in [
        ("MVAD Official Test (1,616 clips)", te_std),
        ("MVAD CRF=23 Codec-Matched Stress Test (996 clips)", te_crf),
    ]:
        y, mods, srcs = eb["y"], eb["mods"], eb["srcs"]
        rm = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", rm | (mods == "fake_fake")),
            ("R-F (V2A)", rm | (mods == "real_fake")),
            ("F-R (A2V)", rm | (mods == "fake_real")),
        ]
        ablations = {
            "0. Causal AV-JEPA v3 Baseline (Dir-A Open-World OR)": eb["S_v3"],
            "1. Surgical Probe B1 Alone (Depth-Anything-V2 3D <-> Reverb)": eb["S_B1_only"],
            "2. Surgical Probe B2 Alone (50Hz Phoneme-Viseme & Bio)": eb["S_B2_only"],
            "3. v3 + Probe B1 (3D Depth-Reverb Coupling)": eb["S_v3_plus_B1"],
            "4. v3 + Probe B2 (50Hz Phoneme-Viseme Coupling)": eb["S_v3_plus_B2"],
            "5. Causal AV-JEPA v4 (Pure Rectified Euclidean OR)": eb["S_v4_or"],
            "6. Full Causal AV-JEPA v4 (Surgical B1 + B2 Hybrid OR)": eb["S_v4"],
        }

        rows = []
        sec = {"ablations": {}, "per_generator": {}}
        for m_name, sc in ablations.items():
            r = [m_name]
            sec["ablations"][m_name] = {}
            for q_lbl, q_m in quads:
                auc, lo, hi = bootstrap_auroc_ci(y[q_m], sc[q_m], n_boot=500)
                ap = compute_binary_metrics(y[q_m], sc[q_m])["ap"]
                sec["ablations"][m_name][q_lbl] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)

        print(f"\n==================== [Surgical Direction B: 100% Zero-Fake] {tag} ====================", flush=True)
        print(tabulate(rows, headers=["Model / Ablation", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"), flush=True)

        k_sec = "official_mvad" if "Official" in tag else "crf23_mvad"
        v3_pg = v3_rep.get("direction_A_zero_fake", {}).get(k_sec, {}).get("per_generator", {})
        gen_rows = []
        for g in sorted(set(srcs[y == 1])):
            gm = rm | (srcs == g)
            auc_or, _, _ = bootstrap_auroc_ci(y[gm], eb["S_v4_or"][gm], n_boot=300)
            auc, lo, hi = bootstrap_auroc_ci(y[gm], eb["S_v4"][gm], n_boot=500)
            ap = compute_binary_metrics(y[gm], eb["S_v4"][gm])["ap"]
            mt = str(mods[srcs == g][0])
            nf = int((srcs == g).sum())
            v3_g = v3_pg.get(g, {}).get("v3_auroc", None)
            d_str = f"{auc - v3_g:+.2f} pp" if v3_g is not None else "-"
            sec["per_generator"][g] = {
                "modality_type": mt, "n_fake": nf, "v3_auroc": v3_g,
                "v4_or_auroc": round(auc_or, 2),
                "v4_auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2),
                "delta_vs_v3": round(auc - v3_g, 2) if v3_g is not None else None,
            }
            gen_rows.append([g, mt, nf, f"{v3_g:.2f}%" if v3_g else "-", f"{auc_or:.2f}%", f"{auc:.2f}% [{lo:.1f}, {hi:.1f}]", d_str])

        print(tabulate(gen_rows, headers=["Generator", "Quadrant", "N_Fake", "v3 (Dir-A)", "v4 (Pure OR)", "v4 (Full Hybrid) [95% CI]", "Delta vs v3"], tablefmt="github"), flush=True)
        report["surgical_dirB_zero_fake"][k_sec] = sec

    # -------------------------------------------------------------------------
    # Step 3: Updated Cross-Generator Few-Shot Curve (v4 + Legacy MVAD Train)
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 3] Cross-Generator Few-Shot with Surgical Dir-B (`Causal AV-JEPA v4`)", flush=True)
    print("==================================================================", flush=True)

    with h5py.File(os.path.join(feat_dir, "train_legacy_fake_balanced4.h5"), "r") as f:
        zv_leg = f["z_v"][:]
        ast_leg = f["ast32"][:]
        pa_leg = f["phys_aud"][:]
        mod_leg = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])

    leg_v4 = score_v4_dataset(zv_leg, ast_leg, pa_leg, b_leg)
    quad_types = ["fake_fake", "real_fake", "fake_real"]

    f_mu = val_v4["phi_full_v4"].mean(axis=0, keepdims=True)
    f_sd = val_v4["phi_full_v4"].std(axis=0, keepdims=True) + 1e-3
    d_mu = val_v4["phi_dyn_v4"].mean(axis=0, keepdims=True)
    d_sd = val_v4["phi_dyn_v4"].std(axis=0, keepdims=True) + 1e-3

    def _nf(a, m, s):
        return np.clip((a - m) / s, -8.0, 8.0)

    X_r_st, X_r_dy, X_r_v4, P_r_v4 = val_v4["phi_static"], _nf(val_v4["phi_dyn_v4"], d_mu, d_sd), _nf(val_v4["phi_full_v4"], f_mu, f_sd), val_v4["S_v4"]
    X_f_st, X_f_dy, X_f_v4, P_f_v4 = leg_v4["phi_static"], _nf(leg_v4["phi_dyn_v4"], d_mu, d_sd), _nf(leg_v4["phi_full_v4"], f_mu, f_sd), leg_v4["S_v4"]
    X_t_st, X_t_dy, X_t_v4, P_t_v4 = te_std["phi_static"], _nf(te_std["phi_dyn_v4"], d_mu, d_sd), _nf(te_std["phi_full_v4"], f_mu, f_sd), te_std["S_v4"]
    X_c_v4, P_c_v4 = _nf(te_crf["phi_full_v4"], f_mu, f_sd), te_crf["S_v4"]

    y_std, srcs_std = te_std["y"], te_std["srcs"]
    unseen9_m = (y_std == 0) | (srcs_std != "FoleyCrafter")

    c_rows = []
    dirBC = {}
    for K in [0, 6, 12, 24, 48, 96, 192]:
        if K == 0:
            a_all = compute_binary_metrics(y_std, P_t_v4)["auroc"]
            a_u9 = compute_binary_metrics(y_std[unseen9_m], P_t_v4[unseen9_m])["auroc"]
            a_crf = compute_binary_metrics(te_crf["y"], P_c_v4)["auroc"]
            dirBC["K=0 (Zero-Fake)"] = {"ours_v4_all": round(a_all, 2), "ours_v4_unseen9": round(a_u9, 2), "ours_v4_crf23": round(a_crf, 2)}
            c_rows.append(["K=0 (Zero-Fake)", "-", "-", f"{a_all:.2f}%", f"{a_u9:.2f}%", f"{a_crf:.2f}%"])
            continue

        per_q = K // 3
        n_seeds = 20
        st_l, dy_l, v4_l, u9_l, crf_l = [], [], [], [], []
        ens_sc = np.zeros_like(P_t_v4, dtype=np.float64)
        reg_v4 = 16.0 / math.sqrt(float(K))
        reg_b = 8.0 / math.sqrt(float(K))

        for sd_i in range(n_seeds):
            srng = np.random.default_rng(9000 + K * 37 + sd_i)
            f_idx = np.concatenate([srng.choice(np.where(mod_leg == qt)[0], size=min(per_q, int((mod_leg == qt).sum())), replace=False) for qt in quad_types])
            r_idx = srng.choice(len(X_r_v4), size=min(len(X_r_v4), max(150, K * 3)), replace=False)
            yk = np.concatenate([np.zeros(len(r_idx)), np.ones(len(f_idx))])

            w_st, _ = fit_prior_anchored_logreg(np.concatenate([X_r_st[r_idx], X_f_st[f_idx]]), yk, None, l2_reg=reg_b)
            st_l.append(compute_binary_metrics(y_std, predict_logreg(w_st, X_t_st, None))["auroc"])

            w_dy, _ = fit_prior_anchored_logreg(np.concatenate([X_r_dy[r_idx], X_f_dy[f_idx]]), yk, None, l2_reg=reg_b)
            dy_l.append(compute_binary_metrics(y_std, predict_logreg(w_dy, X_t_dy, None))["auroc"])

            w_v4, _ = fit_prior_anchored_logreg(
                np.concatenate([X_r_v4[r_idx], X_f_v4[f_idx]]),
                yk,
                prior_tr=np.concatenate([P_r_v4[r_idx], P_f_v4[f_idx]]),
                l2_reg=reg_v4,
            )
            sc_t = predict_logreg(w_v4, X_t_v4, P_t_v4)
            sc_c = predict_logreg(w_v4, X_c_v4, P_c_v4)
            v4_l.append(compute_binary_metrics(y_std, sc_t)["auroc"])
            u9_l.append(compute_binary_metrics(y_std[unseen9_m], sc_t[unseen9_m])["auroc"])
            crf_l.append(compute_binary_metrics(te_crf["y"], sc_c)["auroc"])
            ens_sc += sc_t / float(n_seeds)

        dirBC[f"K={K} ({per_q}/quad)"] = {
            "static_probe_all": [round(float(np.mean(st_l)), 2), round(float(np.std(st_l)), 2)],
            "scratch_dyn_v4_all": [round(float(np.mean(dy_l)), 2), round(float(np.std(dy_l)), 2)],
            "ours_v4_all": [round(float(np.mean(v4_l)), 2), round(float(np.std(v4_l)), 2)],
            "ours_v4_unseen9": [round(float(np.mean(u9_l)), 2), round(float(np.std(u9_l)), 2)],
            "ours_v4_crf23": [round(float(np.mean(crf_l)), 2), round(float(np.std(crf_l)), 2)],
        }
        if K in (12, 48, 192):
            dirBC[f"K={K} ({per_q}/quad)"]["per_generator_mean_score_auroc"] = {
                g: round(compute_binary_metrics(y_std[(y_std == 0) | (srcs_std == g)], ens_sc[(y_std == 0) | (srcs_std == g)])["auroc"], 2)
                for g in sorted(set(srcs_std[y_std == 1]))
            }

        c_rows.append([
            f"K={K} ({per_q}/quad)",
            f"{np.mean(st_l):.2f} ± {np.std(st_l):.2f}%",
            f"{np.mean(dy_l):.2f} ± {np.std(dy_l):.2f}%",
            f"{np.mean(v4_l):.2f} ± {np.std(v4_l):.2f}%",
            f"{np.mean(u9_l):.2f} ± {np.std(u9_l):.2f}%",
            f"{np.mean(crf_l):.2f} ± {np.std(crf_l):.2f}%",
        ])

    print(tabulate(
        c_rows,
        headers=["Legacy Train Shots", "Static V-JEPA2+AST", "Scratch Dyn+3D+50Hz", "Ours v4 (All 10 Test)", "Ours v4 (9 Unseen Gen)", "Ours v4 (CRF=23 Norm)"],
        tablefmt="github",
    ), flush=True)
    report["surgical_dirB_plus_dirC_fewshot"] = dirBC

    out_p = os.path.join(out_dir, "v4_surgical_dirB_report.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved Surgical Dir-B v4 Report] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
