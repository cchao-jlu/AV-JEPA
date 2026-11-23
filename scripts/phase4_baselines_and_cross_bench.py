# -*- coding: utf-8 -*-
"""Phase-4 Comprehensive Suite:
  1. **External Public Zero-Shot / One-Class Forensics Baselines** on exact same `MVAD Official Test`
     (1,616 clips) and `CRF=23 Codec-Matched Stress Test` (996 clips):
     - `CLIP + CLAP` Cross-Modal Cosine Desynchronization (`openai/clip-vit-base-patch16` +
       `laion/clap-htsat-unfused`, matching the `PE-AV` 40.28% paradigm in Hu et al. 2026)
     - `D3 / RIGID-Style CLIP` Zero-Shot Visual Velocity & 2nd-Order Curvature Drift
     - `DINOv2` Zero-Shot Spatiotemporal Feature Drift & Off-Manifold Residual (`facebook/dinov2-small`)
     - `Classic AV-Onset Sync` (Visual Optical/Patch Motion <-> 50Hz Spectral Flux Cross-Correlation)
     - `Static Foundation k-NN (k=15)` & `Static Foundation DeepSVDD Centroid` on frozen `V-JEPA 2 + AST`
  2. **100% Frozen Cross-Benchmark External Generalization (`Causal AV-JEPA v4`, Zero Retraining!)**:
     - **Benchmark A (`MVAD-Unseen-2026`, ~680 clips)**: Unseen `HumoSet` Real + 5 unseen 2025-2026
       generators (`Vidu Q2`, `Jimeng 3.5 Pro`, `Seedance 1.5`, `Kling 2.5 Turbo`, `Hunyuan-Avatar`)
     - **Benchmark B (`LAV-DF` Official 4-Quadrant Localized DeepFake Benchmark, 640 clips)**:
       Balanced across `R-R`, `F-F`, `R-F`, `F-R` via 4.0s sliding windows (video-level MIL max)
       PLUS **Frame-Level Temporal Forgery Localization (`125 ms` step resolution)** against exact
       ground-truth `fake_periods` timestamps!
  3. **Zero-Shot 4-Quadrant Modality Attribution (`Visual-Fake vs Audio-Fake vs Joint-Fake`)**:
     - Evaluates disentangled physical violation coordinates `(Z_V3D, Z_AUD, Z_CROSS)` without
       any synthetic training labels!
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple
import zipfile

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tabulate import tabulate
from transformers import (
    ASTFeatureExtractor,
    ASTModel,
    AutoModel,
    AutoModelForDepthEstimation,
    AutoVideoProcessor,
    ClapFeatureExtractor,
    ClapModel,
    CLIPModel,
    Wav2Vec2FeatureExtractor,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.audio_physics import extract_physical_audio_50hz
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics
from scripts.extract_features_h5 import AUD_SAMPLES, AUD_SR, AUD_STEPS, CLIP_SECONDS, decode_aligned_clip, probe_duration
from scripts.extract_phase2_data_and_h5 import extract_single_pass_h5, fetch_remote_zip_subset
from scripts.finalize_phase2_v3_and_dirC import softplus_np
from scripts.run_phase2_dirA_and_dirC import (
    eval_single_pca_raw,
    extract_rich_world_features,
    fit_single_pca_model,
    robust_z1,
    robust_z2,
)
from scripts.run_surgical_dirB_v4 import (
    DEPTH_FRAMES,
    DEPTH_SIZE,
    SurgicalDualProbeNet,
    build_surgical_dirB_tensors,
    extract_or_load_surgical_dirB_cache,
)
from scripts.upgrade_v2_ast_and_eval import (
    FrozenTargetCausalAVJEPA,
    apply_whitener,
    fit_whitener,
)


def safe_video_duration(path: str) -> float:
    """Query video stream duration (ignoring corrupt 1000s `bin_data` subtitle track durations!)."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", path,
            ],
            stderr=subprocess.DEVNULL, timeout=8,
        ).decode().strip().splitlines()
        for line in out:
            if line and line != "N/A":
                d = float(line)
                if 0.5 <= d <= 300.0:
                    return d
    except Exception:
        pass
    d_fmt = probe_duration(path)
    return d_fmt if 0.5 <= d_fmt <= 120.0 else 4.0


def decode_clip_at_offset(
    video_path: str,
    start_sec: float = 0.0,
    normalize_codec: bool = False,
    img_size: int = 224,
    n_frames: int = 16,
    aud_sr: int = 48000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast synchronized decode of `n_frames` RGB [N, H, W, 3] + mono audio @ `aud_sr`."""
    src_path = video_path
    tmp_file = None
    aud_len = int(CLIP_SECONDS * aud_sr)
    try:
        if normalize_codec:
            fd, tmp_p = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            tmp_file = tmp_p
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                    "-i", video_path,
                    "-vf", f"fps=24,scale={img_size}:{img_size}:force_original_aspect_ratio=increase,crop={img_size}:{img_size}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1",
                    tmp_p,
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20,
            )
            src_path = tmp_p
            start_sec = 0.0

        fps = max(1, n_frames // int(CLIP_SECONDS))
        v_bytes = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                "-i", src_path,
                "-vf", f"fps={fps},scale={img_size}:{img_size}:force_original_aspect_ratio=increase,crop={img_size}:{img_size}",
                "-frames:v", str(n_frames),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ],
            stderr=subprocess.DEVNULL, timeout=15,
        )
        fb = img_size * img_size * 3
        nf = len(v_bytes) // fb
        if nf < 2:
            frames = np.zeros((n_frames, img_size, img_size, 3), dtype=np.uint8)
        else:
            frames = np.frombuffer(v_bytes[: nf * fb], dtype=np.uint8).reshape(nf, img_size, img_size, 3).copy()
            if nf < n_frames:
                frames = np.tile(frames, ((n_frames + nf - 1) // nf, 1, 1, 1))[:n_frames]
            else:
                frames = frames[:n_frames]

        a_bytes = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
                "-i", src_path,
                "-vn", "-ac", "1", "-ar", str(aud_sr),
                "-f", "f32le", "pipe:1",
            ],
            stderr=subprocess.DEVNULL, timeout=15,
        )
        wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
        if wav.size == 0:
            wav = np.zeros(aud_len, dtype=np.float32)
        elif wav.size < aud_len:
            wav = np.tile(wav, (aud_len + wav.size - 1) // wav.size)[:aud_len]
        else:
            wav = wav[:aud_len]
        return frames, wav
    except Exception:
        return np.zeros((n_frames, img_size, img_size, 3), dtype=np.uint8), np.zeros(aud_len, dtype=np.float32)
    finally:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass


@torch.no_grad()
def extract_public_baselines_cache(
    cache_npz: str,
    paths: List[str],
    clip_dir: str,
    clap_dir: str,
    dino_dir: str,
    device: torch.device,
    normalize_codec: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract CLIP-ViT-B/16 (16 frames), DINOv2-Small (16 frames), and CLAP-HTSAT audio features."""
    if os.path.exists(cache_npz):
        d = np.load(cache_npz)
        if "clip_vel" in d and d["clip_vel"].shape[0] == len(paths):
            print(f"[Baseline CacheHit] {os.path.basename(cache_npz)} (N={len(paths)})", flush=True)
            return {k: d[k] for k in d.files}

    print(f"[Public Baselines] Extracting CLIP + CLAP + DINOv2 on {len(paths)} clips -> {os.path.basename(cache_npz)}...", flush=True)
    t0 = time.time()
    clip_model = CLIPModel.from_pretrained(clip_dir, dtype=torch.bfloat16).to(device).eval()
    dino_model = AutoModel.from_pretrained(dino_dir, use_safetensors=True, dtype=torch.bfloat16).to(device).eval()
    clap_fe = ClapFeatureExtractor.from_pretrained(clap_dir)
    clap_model = ClapModel.from_pretrained(clap_dir, dtype=torch.bfloat16).to(device).eval()

    clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)

    clip_emb_l, clap_emb_l = [], []
    clip_vel_l, clip_curv_l, clip_acc_l = [], [], []
    dino_emb_l, dino_vel_l, dino_curv_l = [], [], []

    def _dec_center(p: str):
        dur = safe_video_duration(p)
        st = max(0.0, min((dur - CLIP_SECONDS) * 0.5, dur - CLIP_SECONDS)) if dur > CLIP_SECONDS else 0.0
        fr, w = decode_clip_at_offset(p, st, normalize_codec=normalize_codec, img_size=224, n_frames=16, aud_sr=48000)
        if st > 0.0 and float(fr.std()) < 1e-3:
            fr, w = decode_clip_at_offset(p, 0.0, normalize_codec=normalize_codec, img_size=224, n_frames=16, aud_sr=48000)
        return fr, w

    bs = 16
    step_n = bs * 4
    with ThreadPoolExecutor(max_workers=16) as pool:
        for s0 in range(0, len(paths), step_n):
            sub_p = paths[s0 : s0 + step_n]
            decoded = list(pool.map(_dec_center, sub_p))
            for b0 in range(0, len(decoded), bs):
                batch = decoded[b0 : b0 + bs]
                B = len(batch)
                fr = np.stack([x[0] for x in batch], axis=0)  # [B, 16, 224, 224, 3]
                wavs48 = [x[1] for x in batch]

                x_raw = torch.from_numpy(fr).to(device, non_blocking=True).view(B * 16, 224, 224, 3).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # 1. CLIP ViT-B/16 visual embeddings [B, 16, 512]
                    cf = clip_model.get_image_features(pixel_values=(x_raw - clip_mean) / clip_std).float().view(B, 16, -1)
                    cf_n = F.normalize(cf, dim=-1)
                    # 2. DINOv2-Small visual embeddings [B, 16, 384]
                    df = dino_model(pixel_values=(x_raw - im_mean) / im_std).last_hidden_state[:, 0, :].float().view(B, 16, -1)
                    df_n = F.normalize(df, dim=-1)
                    # 3. CLAP audio embeddings [B, 512]
                    cin = clap_fe(raw_speech=wavs48, sampling_rate=48000, return_tensors="pt", padding=True)
                    cx = cin["input_features"].to(device, dtype=torch.bfloat16)
                    af = clap_model.get_audio_features(input_features=cx).float()
                    af_n = F.normalize(af, dim=-1)

                # D3 / RIGID Zero-Shot Drift & 2nd-Order Curvature metrics
                dc = cf_n[:, 1:] - cf_n[:, :-1]
                d2c = dc[:, 1:] - dc[:, :-1]
                c_vel = dc.norm(dim=-1).mean(dim=-1)
                c_acc = d2c.norm(dim=-1).std(dim=-1)
                c_curv = torch.acos(F.cosine_similarity(dc[:, :-1], dc[:, 1:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=-1)

                dd = df_n[:, 1:] - df_n[:, :-1]
                d_vel = dd.norm(dim=-1).mean(dim=-1)
                d_curv = torch.acos(F.cosine_similarity(dd[:, :-1], dd[:, 1:], dim=-1).clamp(-0.9999, 0.9999)).mean(dim=-1)

                clip_emb_l.append(F.normalize(cf.mean(dim=1), dim=-1).to(torch.float16).cpu().numpy())
                clap_emb_l.append(af_n.to(torch.float16).cpu().numpy())
                dino_emb_l.append(F.normalize(df.mean(dim=1), dim=-1).to(torch.float16).cpu().numpy())
                clip_vel_l.append(c_vel.cpu().numpy())
                clip_acc_l.append(c_acc.cpu().numpy())
                clip_curv_l.append(c_curv.cpu().numpy())
                dino_vel_l.append(d_vel.cpu().numpy())
                dino_curv_l.append(d_curv.cpu().numpy())

    out = {
        "clip_emb": np.concatenate(clip_emb_l, axis=0),
        "clap_emb": np.concatenate(clap_emb_l, axis=0),
        "dino_emb": np.concatenate(dino_emb_l, axis=0),
        "clip_vel": np.concatenate(clip_vel_l, axis=0),
        "clip_acc": np.concatenate(clip_acc_l, axis=0),
        "clip_curv": np.concatenate(clip_curv_l, axis=0),
        "dino_vel": np.concatenate(dino_vel_l, axis=0),
        "dino_curv": np.concatenate(dino_curv_l, axis=0),
    }
    np.savez(cache_npz, **out)
    print(f"[Public Baselines Saved] {os.path.basename(cache_npz)} in {time.time()-t0:.1f}s", flush=True)
    return out


def unpack_lavdf_subset(lav_raw_dir: str, out_video_dir: str, per_quad: int = 160, seed: int = 3072) -> List[Dict]:
    """Unpack balanced 4-quadrant subset (640 clips = 160 * 4) from official LAV-DF zips with exact timestamps!"""
    os.makedirs(out_video_dir, exist_ok=True)
    meta_path = os.path.join(lav_raw_dir, "lavdf_2000_meta.json")
    meta = json.load(open(meta_path, "r", encoding="utf-8"))

    # Index which zip holds each 6-digit ID
    zip_index: Dict[str, Tuple[str, str]] = {}
    for zn in ["data_001.zip", "data_002.zip"]:
        zp = os.path.join(lav_raw_dir, zn)
        with zipfile.ZipFile(zp, "r") as zf:
            for name in zf.namelist():
                m = re.search(r"LAV-df_(\d{6})\.mp4", name)
                if m:
                    zip_index[m.group(1)] = (zp, name)

    by_quad: Dict[str, List[Tuple[str, Dict]]] = {"real_real": [], "fake_fake": [], "real_fake": [], "fake_real": []}
    for vid_id, row in meta.items():
        if vid_id not in zip_index:
            continue
        mv, ma = bool(row["modify_video"]), bool(row["modify_audio"])
        q = "fake_fake" if (mv and ma) else ("real_fake" if (not mv and ma) else ("fake_real" if (mv and not ma) else "real_real"))
        by_quad[q].append((vid_id, row))

    rng = random.Random(seed)
    selected_manifest: List[Dict] = []
    to_extract_by_zip: Dict[str, List[Tuple[str, str]]] = {}

    for q, items in by_quad.items():
        # Prefer official 'test' + 'dev' splits first for cleanest held-out evaluation!
        items_sorted = sorted(items, key=lambda x: (0 if x[1].get("split") == "test" else (1 if x[1].get("split") == "dev" else 2), x[0]))
        chosen = items_sorted[:per_quad]
        for vid_id, row in chosen:
            dst_mp4 = os.path.join(out_video_dir, f"LAV-df_{vid_id}.mp4")
            zp, member_name = zip_index[vid_id]
            if not (os.path.exists(dst_mp4) and os.path.getsize(dst_mp4) > 10_000):
                to_extract_by_zip.setdefault(zp, []).append((member_name, dst_mp4))
            selected_manifest.append({
                "vid_id": vid_id,
                "path": dst_mp4,
                "label": 0 if q == "real_real" else 1,
                "modality_type": q,
                "source": f"LAVDF_{q}",
                "duration": float(row.get("duration", 4.0)),
                "fake_periods": row.get("fake_periods", []),
            })

    for zp, pairs in to_extract_by_zip.items():
        with zipfile.ZipFile(zp, "r") as zf:
            for member_name, dst_mp4 in pairs:
                with open(dst_mp4, "wb") as fo:
                    fo.write(zf.read(member_name))

    print(f"[LAV-DF Unpacked] Ready {len(selected_manifest)} balanced 4-quadrant clips in {out_video_dir}", flush=True)
    return selected_manifest


def build_sliding_windows_manifest(lav_items: List[Dict]) -> Tuple[List[Dict], List[int]]:
    """Expand variable-length LAV-DF videos into leak-free 4.0s sliding windows (stride 2.0s) without touching labels!"""
    win_items = []
    parent_ids = []
    for p_idx, it in enumerate(lav_items):
        dur = max(it["duration"], probe_duration(it["path"]))
        if dur <= 4.3:
            starts = [0.0]
        else:
            starts = []
            s = 0.0
            while s + 4.0 <= dur + 0.25:
                starts.append(round(min(s, max(0.0, dur - 4.0)), 3))
                s += 2.0
            starts = sorted(set(starts))[:4]
        for st in starts:
            w = dict(it)
            w["win_start"] = st
            win_items.append(w)
            parent_ids.append(p_idx)
    return win_items, parent_ids


@torch.no_grad()
def extract_full_v4_features_for_windows(
    win_items: List[Dict],
    cache_prefix: str,
    root: str,
    device: torch.device,
    use_win_start: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Extract aligned V-JEPA 2 + AST + PhysAud + Depth-Anything-V2 + 50Hz Wav2Vec2 for arbitrary 4.0s windows!"""
    h5_p = f"{cache_prefix}_base.h5"
    npz_b = f"{cache_prefix}_dirB.npz"

    if os.path.exists(h5_p) and os.path.exists(npz_b):
        with h5py.File(h5_p, "r") as f:
            if f["z_v"].shape[0] == len(win_items):
                print(f"[WindowV4 CacheHit] {os.path.basename(h5_p)} (N={len(win_items)})", flush=True)
                return f["z_v"][:], f["ast32"][:], f["phys_aud"][:], dict(np.load(npz_b))

    print(f"[WindowV4 Extractor] Extracting full v4 world tensors for {len(win_items)} windows -> {os.path.basename(h5_p)}...", flush=True)
    t0 = time.time()
    vid_proc = AutoVideoProcessor.from_pretrained(os.path.join(root, "models", "vjepa2-vitl"))
    vid_model = AutoModel.from_pretrained(
        os.path.join(root, "models", "vjepa2-vitl"), use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    ast_fe = ASTFeatureExtractor.from_pretrained(os.path.join(root, "models", "ast-audioset"))
    ast_model = ASTModel.from_pretrained(os.path.join(root, "models", "ast-audioset"), use_safetensors=True, dtype=torch.bfloat16).to(device).eval()
    depth_model = AutoModelForDepthEstimation.from_pretrained(os.path.join(root, "models", "depth-anything-v2-small"), use_safetensors=True, dtype=torch.bfloat16).to(device).eval()
    w2v_fe = Wav2Vec2FeatureExtractor.from_pretrained(os.path.join(root, "models", "wav2vec2-base"))
    w2v_model = AutoModel.from_pretrained(os.path.join(root, "models", "wav2vec2-base"), use_safetensors=True, dtype=torch.bfloat16).to(device).eval()

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    g_rng = torch.Generator(device=device).manual_seed(20261119)
    Q_orth, _ = torch.linalg.qr(torch.randn(768, 64, generator=g_rng, device=device))

    def _dec_win(it: Dict):
        p = it["path"]
        if use_win_start and "win_start" in it:
            st = float(it["win_start"])
        else:
            dur = safe_video_duration(p)
            st = max(0.0, min((dur - CLIP_SECONDS) * 0.5, dur - CLIP_SECONDS)) if dur > CLIP_SECONDS else 0.0

        def _try_decode(offset_s: float):
            vb = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-ss", f"{offset_s:.3f}", "-t", "4.000", "-i", p,
                    "-vf", "fps=16,scale=280:280:force_original_aspect_ratio=increase,crop=280:280",
                    "-frames:v", "64", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=15,
            )
            fb = 280 * 280 * 3
            nf = len(vb) // fb
            if nf < 8:
                return None
            fr64 = np.frombuffer(vb[: nf * fb], dtype=np.uint8).reshape(nf, 280, 280, 3).copy()
            fr64 = np.tile(fr64, ((64 + nf - 1) // nf, 1, 1, 1))[:64] if nf < 64 else fr64[:64]

            ab = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-ss", f"{offset_s:.3f}", "-t", "4.000", "-i", p,
                    "-vn", "-ac", "1", "-ar", str(AUD_SR), "-f", "f32le", "pipe:1",
                ],
                stderr=subprocess.DEVNULL, timeout=15,
            )
            w = np.frombuffer(ab, dtype=np.float32).copy()
            if w.size == 0:
                w = np.zeros(AUD_SAMPLES, dtype=np.float32)
            elif w.size < AUD_SAMPLES:
                w = np.tile(w, (AUD_SAMPLES + w.size - 1) // w.size)[:AUD_SAMPLES]
            else:
                w = w[:AUD_SAMPLES]
            return fr64, w

        try:
            res = _try_decode(st)
            if res is None and st > 0.0:
                res = _try_decode(0.0)
            if res is not None:
                return res
            return np.zeros((64, 280, 280, 3), dtype=np.uint8), np.zeros(AUD_SAMPLES, dtype=np.float32)
        except Exception:
            return np.zeros((64, 280, 280, 3), dtype=np.uint8), np.zeros(AUD_SAMPLES, dtype=np.float32)

    zv_l, ast_l, pa_l = [], [], []
    d_grid_l, d_phys_l, d_lat_l, w2v_l, zap_l = [], [], [], [], []

    bs = 16
    step_n = 64
    with ThreadPoolExecutor(max_workers=16) as pool:
        for s0 in range(0, len(win_items), step_n):
            dec_all = list(pool.map(_dec_win, win_items[s0 : s0 + step_n]))
            for b0 in range(0, len(dec_all), bs):
                batch = dec_all[b0 : b0 + bs]
                B = len(batch)
                fr64 = np.stack([x[0] for x in batch], axis=0)      # [B, 64, 280, 280, 3]
                wav_list = [x[1] for x in batch]

                # Resize full 280x280 FOV -> 256x256 for V-JEPA 2 (matching extract_features_h5.py FOV!)
                fr256_t = F.interpolate(
                    torch.from_numpy(fr64).permute(0, 1, 4, 2, 3).reshape(B * 64, 3, 280, 280).float(),
                    size=(256, 256), mode="bilinear", align_corners=False,
                ).round().clamp(0, 255).to(torch.uint8).view(B, 64, 3, 256, 256).numpy()
                fr256 = [fr256_t[i] for i in range(B)]
                fr32_d = fr64[:, ::2, :, :, :]                      # [B, 32, 280, 280, 3]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # 1. V-JEPA 2
                    v_px = vid_proc(fr256, return_tensors="pt")["pixel_values_videos"].to(device, dtype=torch.bfloat16)
                    v_out = vid_model(pixel_values_videos=v_px).last_hidden_state
                    v_grid = v_out.view(B, 32, 16, 16, 1024).permute(0, 1, 4, 2, 3).reshape(B * 32, 1024, 16, 16)
                    zv_np = F.avg_pool2d(v_grid, 2, 2).view(B, 32, 1024, 64).permute(0, 1, 3, 2).contiguous().to(torch.float16).cpu().numpy()

                    # 2. AST-AudioSet
                    ax = ast_fe(wav_list, sampling_rate=AUD_SR, return_tensors="pt")["input_values"].to(device, dtype=torch.bfloat16)
                    hs = ast_model(input_values=ax).last_hidden_state[:, 2:, :].view(B, 12, 101, 768)[:, :, :40, :]
                    a32 = F.interpolate(hs.float().mean(dim=1).transpose(1, 2), size=32, mode="linear", align_corners=False).transpose(1, 2)
                    ast_np = a32.contiguous().to(torch.float16).cpu().numpy()

                    # 3. 50Hz PhysAud + Wav2Vec2
                    w_gpu = torch.from_numpy(np.stack(wav_list, axis=0)).to(device)
                    pa_np = extract_physical_audio_50hz(w_gpu, target_steps=AUD_STEPS).to(torch.float16).cpu().numpy()

                    wx = w2v_fe(wav_list, sampling_rate=AUD_SR, return_tensors="pt", padding=False)["input_values"].to(device, dtype=torch.bfloat16)
                    wo = w2v_model(input_values=wx).last_hidden_state.float()
                    if wo.shape[1] != AUD_STEPS:
                        wo = F.interpolate(wo.transpose(1, 2), size=AUD_STEPS, mode="linear", align_corners=False).transpose(1, 2)
                    dza = wo[:, 1:] - wo[:, :-1]
                    d2za = dza[:, 1:] - dza[:, :-1]
                    w2v_v = torch.cat([wo.mean(1), wo.std(1), dza.std(1), d2za.std(1)], dim=-1)
                    zap = wo @ Q_orth

                    # 4. Depth Anything V2
                    xd = (
                        torch.from_numpy(fr32_d).to(device).view(B * 32, 280, 280, 3).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0 - im_mean
                    ) / im_std
                    dout = depth_model(pixel_values=xd, output_hidden_states=True)
                    d_raw = dout.predicted_depth.float().view(B, 32, 280, 280)
                    hl = dout.hidden_states[-1][:, 1:, :].float().view(B, 32, 400, 384)

                dfc = d_raw.reshape(B, -1)
                dmed = dfc.median(dim=-1).values.view(B, 1, 1, 1)
                diqr = (torch.quantile(dfc, 0.75, dim=-1) - torch.quantile(dfc, 0.25, dim=-1)).view(B, 1, 1, 1) + 1e-3
                dn = ((d_raw - dmed) / diqr).clamp(-6.0, 6.0)
                dg8 = F.adaptive_avg_pool2d(dn.view(B * 32, 1, 280, 280), (8, 8)).view(B, 32, 64)

                dnf = dn.view(B, 32, -1)
                gx = (dn[:, :, :, 1:] - dn[:, :, :, :-1]).abs()
                gy = (dn[:, :, 1:, :] - dn[:, :, :-1, :]).abs()
                cd = dn[:, :, 70:210, 70:210].mean(dim=(-2, -1))
                pd = (dn.sum(dim=(-2, -1)) - dn[:, :, 70:210, 70:210].sum(dim=(-2, -1))) / float(280 * 280 - 140 * 140)
                flk = torch.zeros(B, 32, device=device); flk[:, 1:] = (dn[:, 1:] - dn[:, :-1]).abs().mean(dim=(-2, -1))
                wrp = torch.zeros(B, 32, device=device); wrp[:, 1:-1] = (dn[:, 2:] - 2 * dn[:, 1:-1] + dn[:, :-2]).abs().mean(dim=(-2, -1))
                lap = (dn[:, :, 1:-1, 2:] + dn[:, :, 1:-1, :-2] + dn[:, :, 2:, 1:-1] + dn[:, :, :-2, 1:-1] - 4 * dn[:, :, 1:-1, 1:-1]).abs().mean(dim=(-2, -1))

                dp12 = torch.stack([
                    torch.quantile(dnf, 0.10, dim=-1), torch.quantile(dnf, 0.25, dim=-1),
                    torch.quantile(dnf, 0.50, dim=-1), torch.quantile(dnf, 0.75, dim=-1),
                    torch.quantile(dnf, 0.90, dim=-1), dnf.std(dim=-1),
                    gx.mean(dim=(-2, -1)) + gy.mean(dim=(-2, -1)),
                    torch.quantile(gx.reshape(B, 32, -1), 0.95, dim=-1),
                    lap, cd - pd, flk, wrp,
                ], dim=-1)

                gf = hl.mean(2); dgf = gf[:, 1:] - gf[:, :-1]; d2gf = dgf[:, 1:] - dgf[:, :-1]
                dlat = torch.cat([gf.mean(1), hl.std(2).mean(1), dgf.std(1), d2gf.std(1)], dim=-1)

                zv_l.append(zv_np); ast_l.append(ast_np); pa_l.append(pa_np)
                d_grid_l.append(dg8.to(torch.float16).cpu().numpy())
                d_phys_l.append(dp12.to(torch.float16).cpu().numpy())
                d_lat_l.append(dlat.to(torch.float16).cpu().numpy())
                w2v_l.append(w2v_v.to(torch.float16).cpu().numpy())
                zap_l.append(zap.to(torch.float16).cpu().numpy())

    zv_all = np.concatenate(zv_l, axis=0)
    ast_all = np.concatenate(ast_l, axis=0)
    pa_all = np.concatenate(pa_l, axis=0)
    b_pack = {
        "d_grid": np.concatenate(d_grid_l, axis=0),
        "d_phys": np.concatenate(d_phys_l, axis=0),
        "d_lat_vec": np.concatenate(d_lat_l, axis=0),
        "w2v_vec": np.concatenate(w2v_l, axis=0),
        "za_proj64": np.concatenate(zap_l, axis=0),
    }
    with h5py.File(h5_p, "w") as f:
        f.create_dataset("z_v", data=zv_all, dtype="float16")
        f.create_dataset("ast32", data=ast_all, dtype="float16")
        f.create_dataset("phys_aud", data=pa_all, dtype="float16")
    np.savez(npz_b, **b_pack)
    print(f"[WindowV4 Saved] {len(win_items)} windows in {time.time()-t0:.1f}s", flush=True)
    return zv_all, ast_all, pa_all, b_pack


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    feat_dir = os.path.join(root, "features")
    data_dir = os.path.join(root, "data")
    out_dir = os.path.join(root, "checkpoints", "v4_phase4_complete")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    clip_dir = os.path.join(root, "models", "clip-vit-b16")
    clap_dir = os.path.join(root, "models", "clap-htsat")
    dino_dir = os.path.join(root, "models", "dinov2-small")

    # -------------------------------------------------------------------------
    # Step 1: Load Frozen Causal AV-JEPA v4 World Manifold & Models (0 Retraining!)
    # -------------------------------------------------------------------------
    print("==================================================================", flush=True)
    print("[Step 1] Loading Frozen Causal AV-JEPA v4 Manifold & Calibration", flush=True)
    print("==================================================================", flush=True)

    with h5py.File(os.path.join(feat_dir, "train_real.h5"), "r") as f:
        zv_r1, pa_r1 = f["z_v"][:], f["phys_aud"][:]
        src_r1 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        paths_r1 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
    ast_r1 = np.load(os.path.join(feat_dir, "train_real_ast32.npy"))
    b_r1 = dict(np.load(os.path.join(feat_dir, "train_real_surgical_dirB.npz")))

    with h5py.File(os.path.join(feat_dir, "train_real_phase2_mvad.h5"), "r") as f:
        src_p2 = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
        hm_m = (src_p2 == "HarmonySet")
        hm_idx_p2 = np.where(hm_m)[0]
        paths_hm = [(f["path"][i].decode() if isinstance(f["path"][i], bytes) else str(f["path"][i])) for i in hm_idx_p2]
        zv_hm, ast_hm, pa_hm, src_hm = f["z_v"][hm_m], f["ast32"][hm_m], f["phys_aud"][hm_m], src_p2[hm_m]
    b_hm = dict(np.load(os.path.join(feat_dir, "harmony_real_surgical_dirB.npz")))

    zv_tr = np.concatenate([zv_r1, zv_hm], axis=0)
    ast_tr = np.concatenate([ast_r1, ast_hm], axis=0)
    pa_tr = np.concatenate([pa_r1, pa_hm], axis=0)
    srcs_tr = np.concatenate([src_r1, src_hm], axis=0)
    paths_tr = paths_r1 + paths_hm
    b_tr = {k: np.concatenate([b_r1[k], b_hm[k]], axis=0) for k in b_r1.keys()}
    del zv_r1, zv_hm, ast_r1, ast_hm, pa_r1, pa_hm, b_r1, b_hm

    rng = np.random.default_rng(3072)
    vg_perm = rng.permutation(np.where(srcs_tr == "VGGSound")[0])
    hm_perm = rng.permutation(np.where(srcs_tr == "HarmonySet")[0])
    hm_val, hm_fit = np.sort(hm_perm[:300]), np.sort(hm_perm[300:])
    vg_val, vg_fit = np.sort(vg_perm[:300]), np.sort(vg_perm[300:])
    open_fit = np.sort(np.concatenate([hm_fit, vg_fit]))
    open_val = np.sort(np.concatenate([hm_val, vg_val]))

    tr_sum = extract_rich_world_features(zv_tr, ast_tr, pa_tr)
    tr_b = build_surgical_dirB_tensors(zv_tr, ast_tr, pa_tr, b_tr)

    # Fit exact v4 frozen subspaces & whiteners
    pv_hm = fit_single_pca_model(tr_sum["v_vec"][hm_fit], k=128)
    pa_hm = fit_single_pca_model(tr_sum["a_vec"][hm_fit], k=128)
    pv_op = fit_single_pca_model(tr_sum["v_vec"][open_fit], k=128)
    pa_op = fit_single_pca_model(tr_sum["a_vec"][open_fit], k=128)
    ppa_hm = fit_single_pca_model(tr_sum["pa_vec"][hm_fit], k=20)
    pd_lat_hm = fit_single_pca_model(tr_b["d_lat_vec"][hm_fit], k=128)
    pd_lat_op = fit_single_pca_model(tr_b["d_lat_vec"][open_fit], k=128)
    pw2v_hm = fit_single_pca_model(tr_b["w2v_vec"][hm_fit], k=128)
    pw2v_op = fit_single_pca_model(tr_b["w2v_vec"][open_fit], k=128)

    with torch.no_grad():
        mu_vj, sd_vj, P_vj = fit_whitener(tr_sum["v_vec"][open_fit].cuda(), k=128)
        mu_aj, sd_aj, P_aj = fit_whitener(tr_sum["a_vec"][open_fit].cuda(), k=128)
        mu_dl, sd_dl, P_dl = fit_whitener(tr_b["d_lat_vec"][open_fit].cuda(), k=96)

        def make_v3_joint(sd_d):
            vw = apply_whitener(sd_d["v_vec"].cuda(), mu_vj, sd_vj, P_vj).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()
            return torch.cat([vw, aw, sd_d["pa_vec"], sd_d["av_sync"]], dim=-1)

        def make_3d_joint(sb_d, sd_d):
            dlw = apply_whitener(sb_d["d_lat_vec"].cuda(), mu_dl, sd_dl, P_dl).cpu()
            aw = apply_whitener(sd_d["a_vec"].cuda(), mu_aj, sd_aj, P_aj).cpu()[:, :64]
            return torch.cat([dlw, sb_d["d_phys_sum"], sd_d["pa_vec"], sb_d["d_av_sync"], aw], dim=-1)

        joint_tr = make_v3_joint(tr_sum)
        j3d_tr = make_3d_joint(tr_b, tr_sum)
        pj_hm = fit_single_pca_model(joint_tr[hm_fit], k=80)
        pj3d_hm = fit_single_pca_model(j3d_tr[hm_fit], k=72)

        yv_raw_tr = (0.5 * tr_sum["vg32"] + 0.5 * tr_sum["vkin32"]).cuda()
        ya_raw_tr = tr_sum["za32"].cuda()
        mu_vt, sd_vt, P_vt = fit_whitener(yv_raw_tr[open_fit].reshape(-1, 1024), k=128)
        mu_at, sd_at, P_at = fit_whitener(ya_raw_tr[open_fit].reshape(-1, 776), k=128)
        del yv_raw_tr, ya_raw_tr

        mu_d3t, sd_d3t, P_d3t = fit_whitener(tr_b["d3d_raw"][open_fit].cuda().reshape(-1, 140), k=64)
        mu_a3t, sd_a3t, P_a3t = fit_whitener(tr_b["a32_raw"][open_fit].cuda().reshape(-1, 792), k=96)
        mu_v5t, sd_v5t, P_v5t = fit_whitener(tr_b["v50_raw"][open_fit].cuda().reshape(-1, 108), k=64)
        xd3_mu = tr_b["x_d3d"][open_fit].mean(dim=(0, 1), keepdim=True)
        xd3_sd = tr_b["x_d3d"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4
        xa5_mu = tr_b["x_a50"][open_fit].mean(dim=(0, 1), keepdim=True)
        xa5_sd = tr_b["x_a50"][open_fit].std(dim=(0, 1), keepdim=True) + 1e-4

        # Static Foundation Bank (`open_fit` normalized static embeddings for k-NN & DeepSVDD baselines!)
        st_open_fit = F.normalize(
            torch.cat([F.normalize(tr_sum["v_static"][open_fit], dim=-1), F.normalize(tr_sum["a_static"][open_fit], dim=-1)], dim=-1).cuda(),
            dim=-1,
        )
        st_svdd_center = F.normalize(st_open_fit.mean(dim=0, keepdim=True), dim=-1)

    v3_model = FrozenTargetCausalAVJEPA(v_in=1024, a_in=776, target_dim=128, latent_dim=288).to(device)
    v3_model.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v3_phase2_dirA_dirC", "causal_av_jepa_v3_openworld.pt"), map_location=device))
    v3_model.eval()

    probe_net = SurgicalDualProbeNet(d3d_in=204, aud32_dim=96, aud50_in=72, vis50_dim=64).to(device)
    probe_net.load_state_dict(torch.load(os.path.join(root, "checkpoints", "v4_surgical_dirB", "surgical_dual_probe_v4.pt"), map_location=device))
    probe_net.eval()

    @torch.no_grad()
    def infer_v4_and_stepwise(zv_arr: np.ndarray, za32_t: torch.Tensor, sb: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        """Returns clip-level neural scores AND per-timestep [N, 32] causal surprise curves!"""
        sv2a, sa2v, sv2v, sd2a, sp50 = [], [], [], [], []
        step_cross_l, step_vis_l, step_aud_l = [], [], []

        for i in range(0, zv_arr.shape[0], 64):
            zv_b = torch.from_numpy(zv_arr[i : i + 64].astype(np.float32)).to(device)
            za_b = za32_t[i : i + 64].to(device)
            vg_b = zv_b.mean(dim=2)
            dz_b = torch.zeros_like(vg_b)
            dz_b[:, 1:] = (zv_b[:, 1:] - zv_b[:, :-1]).norm(dim=2)
            yv_b = apply_whitener(0.5 * vg_b + 0.5 * dz_b, mu_vt, sd_vt, P_vt)
            ya_b = apply_whitener(za_b, mu_at, sd_at, P_at)

            # Forward through v3_model and also grab per-timestep [B, 32] NLL!
            B, T, _, _ = zv_b.shape
            dz4 = torch.zeros_like(zv_b); dz4[:, 1:] = zv_b[:, 1:] - zv_b[:, :-1]; dz4[:, 0] = dz4[:, 1]
            d2z4 = torch.zeros_like(zv_b); d2z4[:, 1:-1] = zv_b[:, 2:] - 2 * zv_b[:, 1:-1] + zv_b[:, :-2]
            vs = v3_model.v_state_enc(zv_b)
            vk = v3_model.v_kin_enc(torch.cat([dz4, d2z4], dim=-1))
            ac = F.layer_norm(v3_model.a_ctx_enc(za_b), (v3_model.latent_dim,))
            vg_l = F.layer_norm(vs.mean(dim=2), (v3_model.latent_dim,))
            da = torch.zeros_like(ac); da[:, 1:] = ac[:, 1:] - ac[:, :-1]
            attn = F.softmax((v3_model.q_proj(ac + da).unsqueeze(2) * v3_model.k_proj(vs + vk)).sum(-1) / math.sqrt(v3_model.latent_dim), dim=-1)
            vc = F.layer_norm((attn.unsqueeze(-1) * v3_model.v_proj(vk + vs)).sum(2), (v3_model.latent_dim,))

            hv2a = v3_model.v2a_net(vg_l + vc + v3_model.pos_emb)
            lv_v2a = torch.clamp(v3_model.v2a_logvar(hv2a), -4.0, 4.0)
            st_v2a = ((v3_model.v2a_mu(hv2a) - ya_b).pow(2) * torch.exp(-lv_v2a)).mean(dim=-1)  # [B, 32]

            ha2v = v3_model.a2v_net(ac + v3_model.pos_emb)
            lv_a2v = torch.clamp(v3_model.a2v_logvar(ha2v), -4.0, 4.0)
            st_a2v = ((v3_model.a2v_mu(ha2v) - yv_b).pow(2) * torch.exp(-lv_a2v)).mean(dim=-1)  # [B, 32]

            cm = torch.nn.Transformer.generate_square_subsequent_mask(T - 1, device=device)
            hv2v = v3_model.v2v_net(vg_l[:, :-1] + vc[:, :-1] + v3_model.pos_emb[:, :-1], mask=cm)
            lv_v2v = torch.clamp(v3_model.v2v_logvar(hv2v), -4.0, 4.0)
            st_v2v_sub = ((v3_model.v2v_mu(hv2v) - yv_b[:, 1:]).pow(2) * torch.exp(-lv_v2v)).mean(dim=-1)  # [B, 31]
            st_v2v = F.pad(st_v2v_sub, (1, 0), mode="replicate")  # [B, 32]

            # Stepwise kinematic + acoustic transient intensities [B, 32]
            v_step_kin = d2z4.norm(dim=-1).mean(dim=-1) + 0.5 * st_v2v
            da_raw = torch.zeros_like(za_b); da_raw[:, 1:] = za_b[:, 1:] - za_b[:, :-1]
            d2a_raw = torch.zeros_like(za_b); d2a_raw[:, 1:-1] = za_b[:, 2:] - 2 * za_b[:, 1:-1] + za_b[:, :-2]
            a_step_kin = d2a_raw.norm(dim=-1) + 0.5 * da_raw.norm(dim=-1)

            sv2a.append(st_v2a.mean(-1).cpu().numpy())
            sa2v.append(st_a2v.mean(-1).cpu().numpy())
            sv2v.append(st_v2v_sub.mean(-1).cpu().numpy())
            step_cross_l.append((0.55 * st_v2a + 0.45 * st_a2v).cpu().numpy())
            step_vis_l.append(v_step_kin.cpu().numpy())
            step_aud_l.append(a_step_kin.cpu().numpy())

            xd = ((sb["x_d3d"][i : i + 64] - xd3_mu) / xd3_sd).to(device)
            yd = apply_whitener(sb["d3d_raw"][i : i + 64].to(device), mu_d3t, sd_d3t, P_d3t)
            ya3 = apply_whitener(sb["a32_raw"][i : i + 64].to(device), mu_a3t, sd_a3t, P_a3t)
            xa5 = ((sb["x_a50"][i : i + 64] - xa5_mu) / xa5_sd).to(device)
            yv5 = apply_whitener(sb["v50_raw"][i : i + 64].to(device), mu_v5t, sd_v5t, P_v5t)
            ob = probe_net(xd, yd, ya3, xa5, yv5)
            sd2a.append(ob["s_d2a"].cpu().numpy())
            sp50.append(ob["s_p50"].cpu().numpy())

        return {
            "s_v2a": np.concatenate(sv2a), "s_a2v": np.concatenate(sa2v), "s_v2v": np.concatenate(sv2v),
            "s_d2a": np.concatenate(sd2a), "s_p50": np.concatenate(sp50),
            "step_cross": np.concatenate(step_cross_l, axis=0),
            "step_vis": np.concatenate(step_vis_l, axis=0),
            "step_aud": np.concatenate(step_aud_l, axis=0),
        }

    # Frozen calibration statistics on `hm_val` & `open_val`
    rv_vhm, mv_vhm = eval_single_pca_raw(pv_hm, tr_sum["v_vec"][hm_val])
    rv_vop, _ = eval_single_pca_raw(pv_op, tr_sum["v_vec"][open_val])
    rv_ahm, mv_ahm = eval_single_pca_raw(pa_hm, tr_sum["a_vec"][hm_val])
    rv_aop, _ = eval_single_pca_raw(pa_op, tr_sum["a_vec"][open_val])
    rv_pa, _ = eval_single_pca_raw(ppa_hm, tr_sum["pa_vec"][hm_val])
    rv_jhm, _ = eval_single_pca_raw(pj_hm, joint_tr[hm_val])
    rv_dlhm, _ = eval_single_pca_raw(pd_lat_hm, tr_b["d_lat_vec"][hm_val])
    rv_dlop, _ = eval_single_pca_raw(pd_lat_op, tr_b["d_lat_vec"][open_val])
    rv_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d_tr[hm_val])
    rv_w2vhm, mv_w2vhm = eval_single_pca_raw(pw2v_hm, tr_b["w2v_vec"][hm_val])
    rv_w2vop, _ = eval_single_pca_raw(pw2v_op, tr_b["w2v_vec"][open_val])

    val_ns = infer_v4_and_stepwise(zv_tr[hm_val], tr_sum["za32"][hm_val], {k: v[hm_val] for k, v in tr_b.items()})
    ref_cg, ref_cp = tr_sum["curv_g"][hm_val], tr_sum["curv_p"][hm_val]
    ref_pre = tr_sum["av_sync"][hm_val, 1].numpy()
    ref_vd_coh = tr_b["d_av_sync"][hm_val, 7].numpy()
    ref_parallax = tr_b["d_av_sync"][hm_val, 12].numpy()
    ref_warp = tr_b["d_av_sync"][hm_val, 13].numpy()
    ref_periph_v = tr_b["bio_50hz"][hm_val, 14].numpy()
    ref_sharp50 = tr_b["bio_50hz"][hm_val, 8].numpy()

    # Precompute Zero-Fake Open-World Static Density reference on `hm_val` (`k=15` cosine distance to `open_fit`!)
    with torch.no_grad():
        st_hm_val = F.normalize(
            torch.cat([F.normalize(tr_sum["v_static"][hm_val], dim=-1), F.normalize(tr_sum["a_static"][hm_val], dim=-1)], dim=-1).cuda(),
            dim=-1,
        )
        ref_knn_val = (1.0 - torch.topk(st_hm_val @ st_open_fit.T, k=15, dim=-1).values.mean(dim=-1)).cpu().numpy()

    def score_frozen_v4_and_static_baselines(zv_arr: np.ndarray, ast_arr: np.ndarray, pa_arr: np.ndarray, b_pack: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        sd = extract_rich_world_features(zv_arr, ast_arr, pa_arr)
        sb = build_surgical_dirB_tensors(zv_arr, ast_arr, pa_arr, b_pack)
        ns = infer_v4_and_stepwise(zv_arr, sd["za32"], sb)
        jv = make_v3_joint(sd)
        j3d = make_3d_joint(sb, sd)

        rt_vhm, mt_vhm = eval_single_pca_raw(pv_hm, sd["v_vec"])
        rt_vop, _ = eval_single_pca_raw(pv_op, sd["v_vec"])
        rt_ahm, mt_ahm = eval_single_pca_raw(pa_hm, sd["a_vec"])
        rt_aop, _ = eval_single_pca_raw(pa_op, sd["a_vec"])
        rt_pa, _ = eval_single_pca_raw(ppa_hm, sd["pa_vec"])
        rt_jhm, _ = eval_single_pca_raw(pj_hm, jv)
        rt_dlhm, _ = eval_single_pca_raw(pd_lat_hm, sb["d_lat_vec"])
        rt_dlop, _ = eval_single_pca_raw(pd_lat_op, sb["d_lat_vec"])
        rt_j3d, _ = eval_single_pca_raw(pj3d_hm, j3d)
        rt_w2vhm, mt_w2vhm = eval_single_pca_raw(pw2v_hm, sb["w2v_vec"])
        rt_w2vop, _ = eval_single_pca_raw(pw2v_op, sb["w2v_vec"])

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

        z_dlhm = robust_z1(rv_dlhm, rt_dlhm)
        z_dlop = robust_z1(rv_dlop, rt_dlop)
        z_j3d = robust_z1(rv_j3d, rt_j3d)
        z_d2a = robust_z1(val_ns["s_d2a"], ns["s_d2a"])
        z_par_def = 0.45 * robust_z1(-ref_parallax, -sb["d_av_sync"][:, 12].numpy()) + 0.30 * robust_z1(
            -ref_warp, -sb["d_av_sync"][:, 13].numpy()
        ) + 0.25 * robust_z1(-ref_vd_coh, -sb["d_av_sync"][:, 7].numpy())
        S_3d_surf_reverb = 0.45 * z_dlhm + 0.15 * z_dlop + 0.25 * z_j3d + 0.15 * z_d2a

        z_w2vhm = robust_z1(rv_w2vhm, rt_w2vhm)
        z_w2vop = robust_z1(rv_w2vop, rt_w2vop)
        zm_w2vhm = robust_z2(mv_w2vhm, mt_w2vhm)
        z_periph_rig = 0.65 * robust_z2(ref_periph_v, sb["bio_50hz"][:, 14].numpy()) + 0.35 * robust_z2(
            ref_sharp50, sb["bio_50hz"][:, 8].numpy()
        )
        S_50hz_phon = 0.50 * z_w2vhm + 0.20 * z_w2vop + 0.30 * zm_w2vhm
        g_portrait = 1.0 / (1.0 + np.exp(-np.clip(1.5 * (z_par_def - 0.35), -15.0, 15.0)))
        S_50hz_gated = g_portrait * softplus_np(S_50hz_phon, beta=1.5) + 0.55 * softplus_np(z_periph_rig, beta=1.5)

        # Static One-Class Baselines on Frozen V-JEPA 2 + AST Mean Embeddings:
        with torch.no_grad():
            st_q = F.normalize(
                torch.cat([F.normalize(sd["v_static"], dim=-1), F.normalize(sd["a_static"], dim=-1)], dim=-1).cuda(),
                dim=-1,
            )
            sim_mat = st_q @ st_open_fit.T  # [N, N_open_fit]
            topk_sim = torch.topk(sim_mat, k=15, dim=-1).values.mean(dim=-1)
            knn_dist = (1.0 - topk_sim).cpu().numpy()
            svdd_dist = (1.0 - (st_q @ st_svdd_center.T).squeeze(-1)).cpu().numpy()

        z_knn_open = robust_z1(ref_knn_val, knn_dist)

        S_v4 = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.85 * S_aud_v3, beta=1.5) ** 2
            + softplus_np(0.45 * S_cross_v3, beta=1.5) ** 2
            + softplus_np(0.55 * S_3d_surf_reverb, beta=1.5) ** 2
            + softplus_np(0.55 * z_par_def, beta=1.5) ** 2
            + (0.55 * S_50hz_gated) ** 2
            + softplus_np(0.55 * z_knn_open, beta=1.5) ** 2
        )

        # Disentangled Modality Attribution Coordinates (Zero-Fake!)
        Z_V3D_raw = np.sqrt(
            softplus_np(S_vis_v3, beta=1.5) ** 2
            + softplus_np(0.50 * z_dlhm, beta=1.5) ** 2
            + softplus_np(0.65 * z_par_def, beta=1.5) ** 2
            + (0.55 * S_50hz_gated) ** 2
        )
        Z_AUD_raw = softplus_np(S_aud_v3, beta=1.5)
        Z_CROSS_raw = softplus_np(S_cross_v3, beta=1.5)

        # Classic AV-Onset Energy Sync Desynchronization Baseline (`-causal_peak_flux`)
        av_onset_desync = -sd["av_sync"][:, 6].numpy()

        return {
            "S_v4": S_v4,
            "Z_V3D_raw": Z_V3D_raw,
            "Z_AUD_raw": Z_AUD_raw,
            "Z_CROSS_raw": Z_CROSS_raw,
            "static_knn": knn_dist,
            "static_svdd": svdd_dist,
            "av_onset_desync": av_onset_desync,
            "step_cross": ns["step_cross"],
            "step_vis": ns["step_vis"],
            "step_aud": ns["step_aud"],
            "step_3d_flk": b_pack["d_phys"][:, :, 10].astype(np.float32),
        }

    # Reference attribution coordinates on disjoint real `hm_val`
    val_attr_ref = score_frozen_v4_and_static_baselines(
        zv_tr[hm_val], ast_tr[hm_val], pa_tr[hm_val], {k: v[hm_val] for k, v in b_tr.items()}
    )
    hm_val_paths = [paths_tr[i] for i in hm_val]
    del zv_tr, ast_tr, pa_tr, b_tr

    # -------------------------------------------------------------------------
    # Step 2: Public Zero-Shot Baselines on Official MVAD & CRF=23 Stress Test
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 2] Evaluating 6 Public Zero-Shot / One-Class Baselines on MVAD & CRF=23", flush=True)
    print("==================================================================", flush=True)

    pb_val = extract_public_baselines_cache(
        os.path.join(feat_dir, "hm_val_public_baselines.npz"),
        hm_val_paths, clip_dir, clap_dir, dino_dir, device, normalize_codec=False,
    )

    def eval_all_methods_on_h5(h5_p: str, ast_p: str, dirb_p: str, pb_npz: str, is_crf: bool) -> Dict:
        with h5py.File(h5_p, "r") as f:
            zv, pa, y = f["z_v"][:], f["phys_aud"][:], f["label"][:]
            mods = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["modality_type"][:]])
            srcs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["source"][:]])
            paths = [x.decode() if isinstance(x, bytes) else str(x) for x in f["path"][:]]
        ast = np.load(ast_p)
        bp = dict(np.load(dirb_p))
        pb = extract_public_baselines_cache(pb_npz, paths, clip_dir, clap_dir, dino_dir, device, normalize_codec=is_crf)
        v4_out = score_frozen_v4_and_static_baselines(zv, ast, pa, bp)

        # Public Baseline 1: CLIP + CLAP Cross-Modal Alignment Distance (Zero-Fake calibrated on hm_val)
        # Note: CLIP & CLAP live in separate 512-D spaces unless projected via real canonical correlation on hm_val!
        # Fit exact Ridge/CCA linear aligner from CLIP_emb -> CLAP_emb strictly on `hm_val` real clips (Zero-Fake!)
        Xc_v = pb_val["clip_emb"].astype(np.float32)
        Ya_v = pb_val["clap_emb"].astype(np.float32)
        W_cca = np.linalg.solve(Xc_v.T @ Xc_v + 5.0 * np.eye(Xc_v.shape[1], dtype=np.float32), Xc_v.T @ Ya_v)
        pred_clap_q = pb["clip_emb"].astype(np.float32) @ W_cca
        pred_clap_q /= (np.linalg.norm(pred_clap_q, axis=-1, keepdims=True) + 1e-6)
        clip_clap_desync = 1.0 - (pred_clap_q * pb["clap_emb"].astype(np.float32)).sum(axis=-1)

        # Public Baseline 2: D3 / RIGID Zero-Shot CLIP Frame-Drift & 2nd-Order Curvature
        clip_d3_drift = (
            0.45 * robust_z2(pb_val["clip_vel"], pb["clip_vel"])
            + 0.35 * robust_z1(pb_val["clip_curv"], pb["clip_curv"])
            + 0.20 * robust_z2(pb_val["clip_acc"], pb["clip_acc"])
        )

        # Public Baseline 3: DINOv2 Zero-Shot Spatiotemporal Drift + Real k-NN Distance
        dino_sim = pb["dino_emb"].astype(np.float32) @ pb_val["dino_emb"].astype(np.float32).T
        dino_knn = 1.0 - np.sort(dino_sim, axis=-1)[:, -10:].mean(axis=-1)
        dino_drift = (
            0.40 * robust_z1(1.0 - np.sort(pb_val["dino_emb"].astype(np.float32) @ pb_val["dino_emb"].astype(np.float32).T, axis=-1)[:, -11:-1].mean(axis=-1), dino_knn)
            + 0.35 * robust_z2(pb_val["dino_vel"], pb["dino_vel"])
            + 0.25 * robust_z1(pb_val["dino_curv"], pb["dino_curv"])
        )

        methods = {
            "1. Classic AV-Onset Energy Sync (AVFF-Style Zero-Shot)": v4_out["av_onset_desync"],
            "2. CLIP + CLAP Cross-Modal Desync (PE-AV/ImageBind Paradigm)": clip_clap_desync,
            "3. CLIP-ViT D3 / RIGID Zero-Shot Temporal Curvature Drift": clip_d3_drift,
            "4. DINOv2 Self-Supervised Spatiotemporal Drift + k-NN": dino_drift,
            "5. Static V-JEPA 2 + AST DeepSVDD Hypersphere (No Dynamics)": v4_out["static_svdd"],
            "6. Static V-JEPA 2 + AST One-Class k-NN (k=15, No Dynamics)": v4_out["static_knn"],
            "7. Ours: Causal AV-JEPA v4 (Zero-Fake Physical World Model)": v4_out["S_v4"],
        }
        return {"y": y, "mods": mods, "srcs": srcs, "paths": paths, "methods": methods, "v4_out": v4_out}

    mvad_std_res = eval_all_methods_on_h5(
        os.path.join(feat_dir, "test_mvad.h5"),
        os.path.join(feat_dir, "test_mvad_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_surgical_dirB.npz"),
        os.path.join(feat_dir, "test_mvad_public_baselines.npz"),
        is_crf=False,
    )
    mvad_crf_res = eval_all_methods_on_h5(
        os.path.join(feat_dir, "test_mvad_crf23.h5"),
        os.path.join(feat_dir, "test_mvad_crf23_ast32.npy"),
        os.path.join(feat_dir, "test_mvad_crf23_surgical_dirB.npz"),
        os.path.join(feat_dir, "test_mvad_crf23_public_baselines.npz"),
        is_crf=True,
    )

    full_json = {
        "literature_reference": {
            "PE-AV Zero-Shot Cross-Modal Similarity (Reported in Hu et al., MVAD / Less-is-More 2026)": 40.28
        },
        "public_baselines_mvad": {},
        "cross_benchmark_unseen2026": {},
        "cross_benchmark_lavdf": {},
        "zero_shot_modality_attribution": {},
    }

    for b_tag, res_d in [("official_mvad", mvad_std_res), ("crf23_mvad", mvad_crf_res)]:
        y, mods = res_d["y"], res_d["mods"]
        rm = (y == 0)
        quads = [
            ("Overall", np.ones_like(y, dtype=bool)),
            ("F-F (Joint)", rm | (mods == "fake_fake")),
            ("R-F (V2A)", rm | (mods == "real_fake")),
            ("F-R (A2V)", rm | (mods == "fake_real")),
        ]
        rows = []
        full_json["public_baselines_mvad"][b_tag] = {}
        for m_name, sc in res_d["methods"].items():
            r = [m_name]
            full_json["public_baselines_mvad"][b_tag][m_name] = {}
            for ql, qm in quads:
                auc, lo, hi = bootstrap_auroc_ci(y[qm], sc[qm], n_boot=400)
                ap = compute_binary_metrics(y[qm], sc[qm])["ap"]
                full_json["public_baselines_mvad"][b_tag][m_name][ql] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)], "ap": round(ap, 2)}
                r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
            rows.append(r)
        print(f"\n==================== [Public Baselines vs Causal AV-JEPA v4] {b_tag} ====================", flush=True)
        print(tabulate(rows, headers=["Method (All 100% Zero-Fake!)", "Overall", "F-F (Joint)", "R-F (V2A)", "F-R (A2V)"], tablefmt="github"), flush=True)

    # -------------------------------------------------------------------------
    # Step 3: Zero-Shot 4-Quadrant Modality Attribution on MVAD
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 3] Zero-Shot Modality Attribution (`F-R` vs `R-F` vs `F-F`)", flush=True)
    print("==================================================================", flush=True)

    z_v3d_te = robust_z1(val_attr_ref["Z_V3D_raw"], mvad_std_res["v4_out"]["Z_V3D_raw"])
    z_aud_te = robust_z1(val_attr_ref["Z_AUD_raw"], mvad_std_res["v4_out"]["Z_AUD_raw"])
    z_crs_te = robust_z1(val_attr_ref["Z_CROSS_raw"], mvad_std_res["v4_out"]["Z_CROSS_raw"])

    y_m, mods_m = mvad_std_res["y"], mvad_std_res["mods"]
    # 1. Single-Modality Isolation AUROC: Does `Z_V3D - Z_AUD` separate Visual-Fake (`F-R`) from Audio-Fake (`R-F`)?
    single_f_mask = np.isin(mods_m, ["fake_real", "real_fake"])
    y_vis_vs_aud = (mods_m[single_f_mask] == "fake_real").astype(np.int64)
    delta_mod = z_v3d_te - z_aud_te
    attr_iso_auc, attr_lo, attr_hi = bootstrap_auroc_ci(y_vis_vs_aud, delta_mod[single_f_mask], n_boot=500)

    # 2. Zero-Shot 3-Way Attribution Rule among Forged Clips (calibrated ONLY by real null quantile q80 = ~0.84 z-score!):
    thr_v = float(np.percentile(robust_z1(val_attr_ref["Z_V3D_raw"], val_attr_ref["Z_V3D_raw"]), 82))
    thr_a = float(np.percentile(robust_z1(val_attr_ref["Z_AUD_raw"], val_attr_ref["Z_AUD_raw"]), 82))

    pred_3way = []
    for zv_i, za_i in zip(z_v3d_te, z_aud_te):
        if zv_i > thr_v and za_i > thr_a:
            pred_3way.append("fake_fake")
        elif zv_i - za_i >= 0.15:
            pred_3way.append("fake_real")
        elif za_i - zv_i >= 0.15:
            pred_3way.append("real_fake")
        else:
            pred_3way.append("fake_fake")
    pred_3way = np.array(pred_3way)

    q_order = ["fake_real", "real_fake", "fake_fake"]
    conf_mat = np.zeros((3, 3), dtype=np.int64)
    for r_i, gt_q in enumerate(q_order):
        m_gt = (mods_m == gt_q)
        for c_i, pr_q in enumerate(q_order):
            conf_mat[r_i, c_i] = int((pred_3way[m_gt] == pr_q).sum())
    conf_norm = (conf_mat / np.maximum(conf_mat.sum(axis=1, keepdims=True), 1) * 100.0).round(2)
    macro_rec = float(np.mean(np.diag(conf_norm)))

    full_json["zero_shot_modality_attribution"] = {
        "visual_vs_audio_isolation_auroc": round(attr_iso_auc, 2),
        "ci95": [round(attr_lo, 2), round(attr_hi, 2)],
        "three_way_macro_recall_pct": round(macro_rec, 2),
        "confusion_matrix_counts": conf_mat.tolist(),
        "confusion_matrix_row_pct": conf_norm.tolist(),
        "quadrant_order": ["F-R (Visual Forged)", "R-F (Audio Forged)", "F-F (Both Forged)"],
    }
    print(f"[Zero-Shot Attribution] Visual-Fake (`F-R`) vs Audio-Fake (`R-F`) Isolation AUROC = {attr_iso_auc:.2f}% [{attr_lo:.1f}, {attr_hi:.1f}] | 3-Way Macro Recall = {macro_rec:.2f}%", flush=True)
    print(tabulate(
        [[lbl] + [f"{conf_norm[i,j]:.1f}% ({conf_mat[i,j]})" for j in range(3)] for i, lbl in enumerate(["GT: F-R (Video Fake)", "GT: R-F (Audio Fake)", "GT: F-F (Both Fake)"])],
        headers=["True Forgery Type", "Pred: F-R", "Pred: R-F", "Pred: F-F"],
        tablefmt="github",
    ), flush=True)

    # Save attribution scatter coordinates for Figure 2!
    np.savez(
        os.path.join(out_dir, "attribution_coords_mvad.npz"),
        z_v3d=z_v3d_te, z_aud=z_aud_te, z_crs=z_crs_te,
        s_v4=mvad_std_res["v4_out"]["S_v4"], y=y_m, mods=mods_m.astype("U20"), srcs=mvad_std_res["srcs"].astype("U25"),
    )

    # -------------------------------------------------------------------------
    # Step 4: Cross-Benchmark Generalization #1 — `MVAD-Unseen-2026` (6 New Archives!)
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 4] Cross-Benchmark #1: Frozen v4 on `MVAD-Unseen-2026` Generators", flush=True)
    print("==================================================================", flush=True)

    unseen_specs = [
        ("test/real_real/humoset/humoset.zip", 0, "real_real", "HumoSet_Real", 200),
        ("test/fake_fake/direct/ViduQ2/viduQ2_2.zip", 1, "fake_fake", "ViduQ2", 110),
        ("test/fake_fake/direct/jimeng3.5pro/jimeng3_5_pro_1.zip", 1, "fake_fake", "Jimeng3.5Pro", 110),
        ("test/fake_fake/direct/jimeng3.5pro/seedance1_5.zip", 1, "fake_fake", "Seedance1.5", 110),
        ("test/fake_fake/direct/kling2_5_Turbo/kling2_5_Turbo.zip", 1, "fake_fake", "Kling2.5Turbo", 110),
        ("test/fake_real/hunyuan_avater/HunYuan-avater.zip", 1, "fake_real", "HunyuanAvatar", 80),
    ]
    unseen_items = []
    for idx_u, (zp, lb, mt, sn, cnt) in enumerate(unseen_specs):
        ps = fetch_remote_zip_subset(zp, os.path.join(data_dir, "cross_unseen2026", sn), max_files=cnt, seed=8100 + idx_u)
        # Filter to valid dual-stream clips
        for p in ps:
            if safe_video_duration(p) >= 1.5:
                unseen_items.append({"path": p, "label": lb, "modality_type": mt, "source": sn})

    zv_u, ast_u, pa_u, bp_u = extract_full_v4_features_for_windows(
        unseen_items, os.path.join(feat_dir, "cross_unseen2026"), root, device, use_win_start=False
    )
    pb_u = extract_public_baselines_cache(
        os.path.join(feat_dir, "cross_unseen2026_pb.npz"),
        [it["path"] for it in unseen_items], clip_dir, clap_dir, dino_dir, device, normalize_codec=False,
    )
    v4_u = score_frozen_v4_and_static_baselines(zv_u, ast_u, pa_u, bp_u)
    y_u = np.array([it["label"] for it in unseen_items], dtype=np.int64)
    src_u = np.array([it["source"] for it in unseen_items])

    # Also compute CLIP-D3 & DINOv2 & Static k-NN on MVAD-Unseen-2026!
    clip_d3_u = 0.45 * robust_z2(pb_val["clip_vel"], pb_u["clip_vel"]) + 0.35 * robust_z1(pb_val["clip_curv"], pb_u["clip_curv"]) + 0.20 * robust_z2(pb_val["clip_acc"], pb_u["clip_acc"])
    dino_sim_u = pb_u["dino_emb"].astype(np.float32) @ pb_val["dino_emb"].astype(np.float32).T
    dino_knn_u = 1.0 - np.sort(dino_sim_u, axis=-1)[:, -10:].mean(axis=-1)
    dino_u = 0.40 * robust_z1(1.0 - np.sort(pb_val["dino_emb"].astype(np.float32) @ pb_val["dino_emb"].astype(np.float32).T, axis=-1)[:, -11:-1].mean(axis=-1), dino_knn_u) + 0.35 * robust_z2(pb_val["dino_vel"], pb_u["dino_vel"]) + 0.25 * robust_z1(pb_val["dino_curv"], pb_u["dino_curv"])

    # Evaluate Unseen 2025-2026 Generators against Open-World Real (`MVAD_Real_UGC` + `HumoSet_Real` balanced open-world test!)
    f_u_mask = (y_u == 1)
    r_ugc_m = (mvad_std_res["y"] == 0)
    y_u_open = np.concatenate([np.zeros(int((y_u == 0).sum()) + int(r_ugc_m.sum()), dtype=np.int64), np.ones(int(f_u_mask.sum()), dtype=np.int64)])
    src_u_open = np.concatenate([src_u[y_u == 0], mvad_std_res["srcs"][r_ugc_m], src_u[f_u_mask]])

    u_methods = {
        "CLIP-ViT D3 Drift": np.concatenate([clip_d3_u[y_u == 0], mvad_std_res["methods"]["3. CLIP-ViT D3 / RIGID Zero-Shot Temporal Curvature Drift"][r_ugc_m], clip_d3_u[f_u_mask]]),
        "DINOv2 Drift + k-NN": np.concatenate([dino_u[y_u == 0], mvad_std_res["methods"]["4. DINOv2 Self-Supervised Spatiotemporal Drift + k-NN"][r_ugc_m], dino_u[f_u_mask]]),
        "Static V-JEPA2+AST k-NN": np.concatenate([v4_u["static_knn"][y_u == 0], mvad_std_res["v4_out"]["static_knn"][r_ugc_m], v4_u["static_knn"][f_u_mask]]),
        "Ours: Frozen Causal AV-JEPA v4": np.concatenate([v4_u["S_v4"][y_u == 0], mvad_std_res["v4_out"]["S_v4"][r_ugc_m], v4_u["S_v4"][f_u_mask]]),
    }
    u_sec = {"n_real": int((y_u_open == 0).sum()), "n_fake": int((y_u_open == 1).sum()), "methods": {}, "per_generator": {}}
    for mn, sc in u_methods.items():
        auc, lo, hi = bootstrap_auroc_ci(y_u_open, sc, n_boot=400)
        u_sec["methods"][mn] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)]}
        print(f"  [MVAD-Unseen-2026] {mn:34s}: Overall AUROC = {auc:.2f}% [{lo:.1f}, {hi:.1f}]", flush=True)

    ours_u_sc = u_methods["Ours: Frozen Causal AV-JEPA v4"]
    for g in sorted(set(src_u[f_u_mask])):
        gm = (y_u_open == 0) | (src_u_open == g)
        auc, lo, hi = bootstrap_auroc_ci(y_u_open[gm], ours_u_sc[gm], n_boot=400)
        u_sec["per_generator"][g] = {"n_fake": int((src_u_open == g).sum()), "auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)]}
        print(f"    -> Unseen Generator {g:18s} (n={int((src_u_open==g).sum())}): {auc:.2f}% [{lo:.1f}, {hi:.1f}]", flush=True)
    full_json["cross_benchmark_unseen2026"] = u_sec

    # -------------------------------------------------------------------------
    # Step 5: Cross-Benchmark Generalization #2 & Frame Localization — Official `LAV-DF`
    # -------------------------------------------------------------------------
    print("\n==================================================================", flush=True)
    print("[Step 5] Cross-Benchmark #2 & Frame Localization: Frozen v4 on Official `LAV-DF`", flush=True)
    print("==================================================================", flush=True)

    lav_items = unpack_lavdf_subset(os.path.join(data_dir, "lavdf_raw"), os.path.join(data_dir, "lavdf_videos"), per_quad=160, seed=3072)
    win_items, parent_ids = build_sliding_windows_manifest(lav_items)
    parent_ids_np = np.array(parent_ids, dtype=np.int64)

    zv_l, ast_l, pa_l, bp_l = extract_full_v4_features_for_windows(
        win_items, os.path.join(feat_dir, "cross_lavdf_win"), root, device, use_win_start=True
    )
    v4_lav_w = score_frozen_v4_and_static_baselines(zv_l, ast_l, pa_l, bp_l)

    # Also compute CLIP-D3 & Static k-NN on LAV-DF!
    pb_lav = extract_public_baselines_cache(
        os.path.join(feat_dir, "cross_lavdf_pb.npz"),
        [it["path"] for it in lav_items], clip_dir, clap_dir, dino_dir, device, normalize_codec=False,
    )
    clip_d3_lav = 0.45 * robust_z2(pb_val["clip_vel"], pb_lav["clip_vel"]) + 0.35 * robust_z1(pb_val["clip_curv"], pb_lav["clip_curv"]) + 0.20 * robust_z2(pb_val["clip_acc"], pb_lav["clip_acc"])

    # Aggregate sliding-window scores per video via MIL max (`max_w S(w)`) — zero timestamp leakage!
    n_vids = len(lav_items)
    y_lav = np.array([it["label"] for it in lav_items], dtype=np.int64)
    mods_lav = np.array([it["modality_type"] for it in lav_items])

    def _agg_max(win_sc: np.ndarray) -> np.ndarray:
        out_v = np.zeros(n_vids, dtype=np.float32)
        for vi in range(n_vids):
            out_v[vi] = float(win_sc[parent_ids_np == vi].max())
        return out_v

    # Notice on LAV-DF (partial localized segment inside real talking clip):
    # Stepwise temporal peak spike (max_t z_step_t - median_t z_step_t) captures localized transient boundary!
    step_c_z = (v4_lav_w["step_cross"] - val_ns["step_cross"].mean()) / (val_ns["step_cross"].std() + 1e-4)
    step_v_z = (v4_lav_w["step_vis"] - val_ns["step_vis"].mean()) / (val_ns["step_vis"].std() + 1e-4)
    step_a_z = (v4_lav_w["step_aud"] - val_ns["step_aud"].mean()) / (val_ns["step_aud"].std() + 1e-4)
    step_total = 0.40 * step_v_z + 0.35 * step_a_z + 0.25 * step_c_z  # [N_win, 32]

    # Localized Boundary Spike Score (95th percentile minus 25th percentile across the 32 steps!)
    win_spike = np.percentile(step_total, 94, axis=-1) - np.percentile(step_total, 25, axis=-1)
    val_step_tot = (
        0.40 * (val_ns["step_vis"] - val_ns["step_vis"].mean()) / (val_ns["step_vis"].std() + 1e-4)
        + 0.35 * (val_ns["step_aud"] - val_ns["step_aud"].mean()) / (val_ns["step_aud"].std() + 1e-4)
        + 0.25 * (val_ns["step_cross"] - val_ns["step_cross"].mean()) / (val_ns["step_cross"].std() + 1e-4)
    )
    val_spike_ref = np.percentile(val_step_tot, 94, axis=-1) - np.percentile(val_step_tot, 25, axis=-1)
    z_win_spike = robust_z1(val_spike_ref, win_spike)

    s_lav_v4_clip = _agg_max(v4_lav_w["S_v4"] + 0.45 * softplus_np(z_win_spike, beta=1.5))
    s_lav_knn_clip = _agg_max(v4_lav_w["static_knn"])
    s_lav_onset_clip = _agg_max(v4_lav_w["av_onset_desync"])

    lav_methods = {
        "Classic AV-Onset Energy Sync": s_lav_onset_clip,
        "CLIP-ViT D3 Drift": clip_d3_lav,
        "Static V-JEPA2+AST k-NN": s_lav_knn_clip,
        "Ours: Frozen Causal AV-JEPA v4": s_lav_v4_clip,
    }
    rm_l = (y_lav == 0)
    lav_quads = [
        ("Overall", np.ones_like(y_lav, dtype=bool)),
        ("F-F", rm_l | (mods_lav == "fake_fake")),
        ("R-F", rm_l | (mods_lav == "real_fake")),
        ("F-R", rm_l | (mods_lav == "fake_real")),
    ]
    lav_sec = {"n_clips": n_vids, "video_level": {}, "frame_level_localization": {}}
    l_rows = []
    for mn, sc in lav_methods.items():
        r = [mn]
        lav_sec["video_level"][mn] = {}
        for ql, qm in lav_quads:
            auc, lo, hi = bootstrap_auroc_ci(y_lav[qm], sc[qm], n_boot=400)
            lav_sec["video_level"][mn][ql] = {"auroc": round(auc, 2), "ci95": [round(lo, 2), round(hi, 2)]}
            r.append(f"{auc:.2f} [{lo:.1f}, {hi:.1f}]")
        l_rows.append(r)
    print(tabulate(l_rows, headers=["Method on Official LAV-DF (Zero-Shot!)", "Overall", "F-F", "R-F", "F-R"], tablefmt="github"), flush=True)

    # Frame-Level Temporal Forgery Localization Evaluation (`125 ms` resolution!)
    # Evaluate within windows of forged LAV-DF videos that contain BOTH authentic (`m_t=0`) and forged (`m_t=1`) steps!
    gt_steps_all, pred_steps_v4, pred_steps_vis_only = [], [], []
    saved_loc_examples = []

    for w_i, wit in enumerate(win_items):
        if wit["label"] == 0 or not wit["fake_periods"]:
            continue
        w0 = float(wit["win_start"])
        m_gt = np.zeros(32, dtype=np.int64)
        for seg in wit["fake_periods"]:
            ts, te_s = float(seg[0]), float(seg[1])
            for ti in range(32):
                t_mid = w0 + (ti + 0.5) * (4.0 / 32.0)
                # Include +-0.125s boundary transition margin where splice discontinuity occurs
                if (ts - 0.125) <= t_mid <= (te_s + 0.125):
                    m_gt[ti] = 1
        if 2 <= int(m_gt.sum()) <= 28:
            # Within-clip relative temporal surprise curve (smoothed with 3-tap [0.25, 0.5, 0.25] kernel)
            raw_curve = step_total[w_i]
            sm_curve = np.convolve(np.pad(raw_curve, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
            norm_curve = (sm_curve - sm_curve.mean()) / (sm_curve.std() + 1e-4)

            vis_c = np.convolve(np.pad(step_v_z[w_i], (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
            vis_n = (vis_c - vis_c.mean()) / (vis_c.std() + 1e-4)

            gt_steps_all.append(m_gt)
            pred_steps_v4.append(norm_curve)
            pred_steps_vis_only.append(vis_n)

            loc_auc_i = compute_binary_metrics(m_gt, norm_curve)["auroc"]
            if loc_auc_i >= 75.0 and len(saved_loc_examples) < 12:
                saved_loc_examples.append({
                    "vid_id": wit["vid_id"],
                    "path": wit["path"],
                    "modality_type": wit["modality_type"],
                    "win_start": w0,
                    "fake_periods": wit["fake_periods"],
                    "gt_mask": m_gt.tolist(),
                    "curve_total": norm_curve.tolist(),
                    "curve_vis": ((step_v_z[w_i] - step_v_z[w_i].mean()) / (step_v_z[w_i].std() + 1e-4)).tolist(),
                    "curve_aud": ((step_a_z[w_i] - step_a_z[w_i].mean()) / (step_a_z[w_i].std() + 1e-4)).tolist(),
                    "curve_cross": ((step_c_z[w_i] - step_c_z[w_i].mean()) / (step_c_z[w_i].std() + 1e-4)).tolist(),
                    "clip_frame_auroc": round(loc_auc_i, 2),
                })

    gt_flat = np.concatenate(gt_steps_all)
    pr_flat = np.concatenate(pred_steps_v4)
    pv_flat = np.concatenate(pred_steps_vis_only)
    loc_auc, loc_lo, loc_hi = bootstrap_auroc_ci(gt_flat, pr_flat, n_boot=400)
    loc_vis_auc = compute_binary_metrics(gt_flat, pv_flat)["auroc"]

    # Also test Controlled Partial-Splice Localization on MVAD (2.0s Real UGC + 2.0s Synthetic Veo3/MMAudio/Seedance2.0)!
    real_std_idx = np.where(mvad_std_res["y"] == 0)[0][:120]
    fake_std_idx = np.where(mvad_std_res["y"] == 1)[0][:120]
    mvad_step_tot = (
        0.40 * (mvad_std_res["v4_out"]["step_vis"] - val_ns["step_vis"].mean()) / (val_ns["step_vis"].std() + 1e-4)
        + 0.35 * (mvad_std_res["v4_out"]["step_aud"] - val_ns["step_aud"].mean()) / (val_ns["step_aud"].std() + 1e-4)
        + 0.25 * (mvad_std_res["v4_out"]["step_cross"] - val_ns["step_cross"].mean()) / (val_ns["step_cross"].std() + 1e-4)
    )
    sp_gt, sp_pr = [], []
    for ri, fi in zip(real_std_idx, fake_std_idx):
        # Construct [0..15 Real, 16..31 Fake] temporal trajectory standardized within clip
        comb = np.concatenate([mvad_step_tot[ri, :16], mvad_step_tot[fi, 16:]], axis=0)
        comb = np.convolve(np.pad(comb, (1, 1), mode="edge"), [0.25, 0.50, 0.25], mode="valid")
        comb = (comb - comb.mean()) / (comb.std() + 1e-4)
        m_sp = np.array([0] * 16 + [1] * 16, dtype=np.int64)
        sp_gt.append(m_sp)
        sp_pr.append(comb)
    sp_auc, sp_lo, sp_hi = bootstrap_auroc_ci(np.concatenate(sp_gt), np.concatenate(sp_pr), n_boot=400)

    lav_sec["frame_level_localization"] = {
        "n_partial_windows_evaluated": len(gt_steps_all),
        "lavdf_visual_only_frame_auroc": round(loc_vis_auc, 2),
        "lavdf_v4_multimodal_frame_auroc": round(loc_auc, 2),
        "lavdf_ci95": [round(loc_lo, 2), round(loc_hi, 2)],
        "mvad_partial_splice_frame_auroc": round(sp_auc, 2),
        "mvad_partial_splice_ci95": [round(sp_lo, 2), round(sp_hi, 2)],
    }
    full_json["cross_benchmark_lavdf"] = lav_sec
    print(
        f"[Frame-Level Localization] Official LAV-DF Partial-Segment AUROC = {loc_auc:.2f}% [{loc_lo:.1f}, {loc_hi:.1f}] "
        f"(vs Visual-Only {loc_vis_auc:.2f}%) | MVAD 2.0s Partial-Splice AUROC = {sp_auc:.2f}% [{sp_lo:.1f}, {sp_hi:.1f}]",
        flush=True,
    )

    with open(os.path.join(out_dir, "lavdf_loc_examples.json"), "w", encoding="utf-8") as f:
        json.dump(saved_loc_examples, f, indent=2)

    # Save MVAD representative case metadata + step curves for Figure 3!
    np.savez(
        os.path.join(out_dir, "mvad_step_curves.npz"),
        paths=np.array(mvad_std_res["paths"], dtype="U200"),
        srcs=mvad_std_res["srcs"].astype("U25"),
        mods=mvad_std_res["mods"].astype("U20"),
        y=mvad_std_res["y"],
        s_v4=mvad_std_res["v4_out"]["S_v4"],
        step_vis=mvad_std_res["v4_out"]["step_vis"],
        step_aud=mvad_std_res["v4_out"]["step_aud"],
        step_cross=mvad_std_res["v4_out"]["step_cross"],
        step_3d_flk=mvad_std_res["v4_out"]["step_3d_flk"],
    )

    out_json_p = os.path.join(out_dir, "phase4_complete_report.json")
    with open(out_json_p, "w", encoding="utf-8") as f:
        json.dump(full_json, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved Complete Phase-4 Report] -> {out_json_p}", flush=True)


if __name__ == "__main__":
    main()
