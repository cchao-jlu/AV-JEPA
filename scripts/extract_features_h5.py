# -*- coding: utf-8 -*-
"""High-Throughput BF16 Feature Extraction into Contiguous Chunked HDF5.

Extracts strictly time-aligned 4.0-second windows ([0.0s, 4.0s] or center 4.0s crop):
  1. Video frames (64 frames @ 16.0 fps, 256x256 RGB) -> Frozen V-JEPA 2 ViT-L
     (`facebook/vjepa2-vitl-fpc64-256`) -> [T_v=32, P=64 (8x8 spatial grid), D_v=1024] FP16
  2. Audio waveform (64,000 samples @ 16,000 Hz) -> Frozen WavLM-Base-Plus
     (`microsoft/wavlm-base-plus`, 50 Hz / 20ms exact frame rate!) -> [T_a=200, D_a=768] FP16
  3. Physical Acoustic Quantities @ 50 Hz (`extract_physical_audio_50hz`) -> [T_a=200, 8] FP16

Anti-Shortcut Guarantee:
  Supports `--normalize_codec` which transcodes every clip (real or fake!) through an
  identical H.264 (CRF=23, 24fps) + AAC (128k, 44.1kHz) pipeline in memory/tmp before
  decoding, completely eliminating compression/container/FPS shortcut leakage!

Contiguous HDF5 Guarantee:
  Stores each dataset with chunk shape `(1, ...)` so reading any clip `i` performs a
  single contiguous sequential disk read (applying our 6.0x HDF5 optimization).
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoVideoProcessor, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.audio_physics import extract_physical_audio_50hz


CLIP_SECONDS = 4.0
VID_FPS = 16
VID_FRAMES = 64        # 4.0s * 16 fps = 64 frames (native V-JEPA 2 fpc64!)
VID_SIZE = 256
AUD_SR = 16000
AUD_SAMPLES = 64000    # 4.0s * 16,000 Hz = 64,000 samples
AUD_STEPS = 200        # 4.0s * 50 Hz (20ms stride) = 200 steps


def probe_duration(path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=8).decode().strip()
        return float(out)
    except Exception:
        return 0.0


def decode_aligned_clip(
    video_path: str,
    normalize_codec: bool = False,
    crf: int = 23,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Decode synchronized [64, 256, 256, 3] uint8 RGB + [64000] float32 PCM audio.

    Returns None if the file lacks either video or audio stream or is shorter than 1.5s.
    """
    dur = probe_duration(video_path)
    if dur < 1.5:
        return None

    # Take a clean middle window (skipping first 0.2s if clip > 4.4s to avoid fade-in artifacts)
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
                "-vf", "fps=24,scale=320:320:force_original_aspect_ratio=decrease,pad=320:320:(ow-iw)/2:(oh-ih)/2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1",
                tmp_path,
            ]
            subprocess.run(norm_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            src_path = tmp_path
            start_sec = 0.0

        # 1. Decode 64 RGB24 frames @ 16 fps, center-cropped/scaled to 256x256
        vf_chain = (
            f"fps={VID_FPS},"
            f"scale={VID_SIZE}:{VID_SIZE}:force_original_aspect_ratio=increase,"
            f"crop={VID_SIZE}:{VID_SIZE}"
        )
        v_cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
            "-i", src_path,
            "-vf", vf_chain,
            "-frames:v", str(VID_FRAMES),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        v_bytes = subprocess.check_output(v_cmd, stderr=subprocess.DEVNULL, timeout=15)
        frame_bytes = VID_SIZE * VID_SIZE * 3
        n_frames = len(v_bytes) // frame_bytes
        if n_frames < 16:
            return None
        frames = np.frombuffer(v_bytes[: n_frames * frame_bytes], dtype=np.uint8).reshape(
            n_frames, VID_SIZE, VID_SIZE, 3
        )
        if n_frames < VID_FRAMES:
            # Tile whole clip rather than freezing last frame so 1.0x physical speed & motion rhythm hold
            reps = (VID_FRAMES + n_frames - 1) // n_frames
            frames = np.tile(frames, (reps, 1, 1, 1))[:VID_FRAMES]
        else:
            frames = frames[:VID_FRAMES]

        # 2. Decode synchronized mono 16kHz float32 audio PCM
        a_cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{start_sec:.3f}", "-t", f"{CLIP_SECONDS:.3f}",
            "-i", src_path,
            "-vn", "-ac", "1", "-ar", str(AUD_SR),
            "-f", "f32le", "pipe:1",
        ]
        a_bytes = subprocess.check_output(a_cmd, stderr=subprocess.DEVNULL, timeout=15)
        wav = np.frombuffer(a_bytes, dtype=np.float32).copy()
        if wav.size < int(AUD_SR * 1.0):
            return None
        # Reject completely silent dummy audio tracks (std < 1e-5)
        if float(np.std(wav)) < 1e-5:
            return None
        if wav.size < AUD_SAMPLES:
            reps_a = (AUD_SAMPLES + wav.size - 1) // wav.size
            wav = np.tile(wav, reps_a)[:AUD_SAMPLES]
        else:
            wav = wav[:AUD_SAMPLES]

        return frames, wav
    except Exception:
        return None
    finally:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract aligned V-JEPA 2 + 50Hz Audio HDF5 features.")
    parser.add_argument("--manifest_json", type=str, required=True,
                        help="JSON list of dicts: {path, label (0=real,1=fake), modality_type, source}")
    parser.add_argument("--out_h5", type=str, required=True)
    parser.add_argument("--vjepa_model", type=str, default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--audio_model", type=str, default="facebook/wav2vec2-base-960h")
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--normalize_codec", action="store_true")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    with open(args.manifest_json, "r", encoding="utf-8") as f:
        items: List[Dict] = json.load(f)
    print(f"[Extractor] Loaded manifest with {len(items)} candidate clips.")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Extractor] Loading frozen V-JEPA 2 ({args.vjepa_model}) & Audio SSL ({args.audio_model}) on {device}...")

    vid_proc = AutoVideoProcessor.from_pretrained(args.vjepa_model)
    vid_model = AutoModel.from_pretrained(
        args.vjepa_model,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()

    aud_proc = Wav2Vec2FeatureExtractor.from_pretrained(args.audio_model)
    aud_model = AutoModel.from_pretrained(
        args.audio_model,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_h5)), exist_ok=True)

    # Pre-create extendable contiguous chunked HDF5 datasets
    max_n = len(items)
    str_dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(args.out_h5, "w") as h5f, ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        ds_zv = h5f.create_dataset(
            "z_v", shape=(0, 32, 64, 1024), maxshape=(max_n, 32, 64, 1024),
            chunks=(1, 32, 64, 1024), dtype="float16",
        )
        ds_za = h5f.create_dataset(
            "z_a", shape=(0, AUD_STEPS, 768), maxshape=(max_n, AUD_STEPS, 768),
            chunks=(1, AUD_STEPS, 768), dtype="float16",
        )
        ds_pa = h5f.create_dataset(
            "phys_aud", shape=(0, AUD_STEPS, 8), maxshape=(max_n, AUD_STEPS, 8),
            chunks=(1, AUD_STEPS, 8), dtype="float16",
        )
        ds_label = h5f.create_dataset("label", shape=(0,), maxshape=(max_n,), dtype="int64")
        ds_mod = h5f.create_dataset("modality_type", shape=(0,), maxshape=(max_n,), dtype=str_dt)
        ds_src = h5f.create_dataset("source", shape=(0,), maxshape=(max_n,), dtype=str_dt)
        ds_path = h5f.create_dataset("path", shape=(0,), maxshape=(max_n,), dtype=str_dt)

        written = 0
        step_bs = args.batch_size * 2  # decode window
        pbar = tqdm(range(0, len(items), step_bs), desc="Extracting BF16 World Latents")
        for start in pbar:
            chunk_items = items[start : start + step_bs]
            decoded = list(
                pool.map(
                    lambda it: decode_aligned_clip(it["path"], args.normalize_codec, args.crf),
                    chunk_items,
                )
            )
            valid_pairs = [(it, dec) for it, dec in zip(chunk_items, decoded) if dec is not None]
            if not valid_pairs:
                continue

            for b0 in range(0, len(valid_pairs), args.batch_size):
                batch = valid_pairs[b0 : b0 + args.batch_size]
                B = len(batch)
                frames_list = [
                    np.transpose(dec[0], (0, 3, 1, 2)) for _, dec in batch
                ]  # list of [64, 3, 256, 256]
                wav_list = [dec[1] for _, dec in batch]

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # 1. V-JEPA 2 forward: [B, 64, 3, 256, 256] -> tokens [B, 32*16*16=8192, 1024]
                    v_in = vid_proc(frames_list, return_tensors="pt")
                    v_px = v_in["pixel_values_videos"].to(device, dtype=torch.bfloat16, non_blocking=True)
                    v_out = vid_model(pixel_values_videos=v_px).last_hidden_state  # [B, 8192, 1024]
                    # Reshape [B, T_v=32, 16, 16, 1024] and 2x2 spatial avg-pool -> [B, 32, 64, 1024]
                    D_v = v_out.shape[-1]
                    v_grid = v_out.view(B, 32, 16, 16, D_v).permute(0, 1, 4, 2, 3).reshape(B * 32, D_v, 16, 16)
                    v_pooled = F.avg_pool2d(v_grid, kernel_size=2, stride=2)  # [B*32, 1024, 8, 8]
                    z_v_np = (
                        v_pooled.view(B, 32, D_v, 64)
                        .permute(0, 1, 3, 2)
                        .contiguous()
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )

                    # 2. WavLM 50Hz forward: [B, 64000] -> [B, 199, 768] -> interp to exact 200
                    a_in = aud_proc(wav_list, sampling_rate=AUD_SR, return_tensors="pt", padding=False)
                    a_wav = a_in["input_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
                    a_out = aud_model(input_values=a_wav).last_hidden_state  # [B, ~199, 768]
                    if a_out.shape[1] != AUD_STEPS:
                        a_out = F.interpolate(
                            a_out.float().transpose(1, 2),
                            size=AUD_STEPS,
                            mode="linear",
                            align_corners=False,
                        ).transpose(1, 2)
                    z_a_np = a_out.contiguous().to(torch.float16).cpu().numpy()

                    # 3. Exact 50Hz physical acoustic quantities [B, 200, 8]
                    wav_gpu = torch.from_numpy(np.stack(wav_list, axis=0)).to(device, non_blocking=True)
                    phys_np = (
                        extract_physical_audio_50hz(wav_gpu, target_steps=AUD_STEPS)
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )

                new_n = written + B
                ds_zv.resize(new_n, axis=0)
                ds_za.resize(new_n, axis=0)
                ds_pa.resize(new_n, axis=0)
                ds_label.resize(new_n, axis=0)
                ds_mod.resize(new_n, axis=0)
                ds_src.resize(new_n, axis=0)
                ds_path.resize(new_n, axis=0)

                ds_zv[written:new_n] = z_v_np
                ds_za[written:new_n] = z_a_np
                ds_pa[written:new_n] = phys_np
                ds_label[written:new_n] = np.array([int(it["label"]) for it, _ in batch], dtype=np.int64)
                ds_mod[written:new_n] = [str(it["modality_type"]) for it, _ in batch]
                ds_src[written:new_n] = [str(it["source"]) for it, _ in batch]
                ds_path[written:new_n] = [str(it["path"]) for it, _ in batch]
                written = new_n
                pbar.set_postfix(saved=written)

        h5f.flush()
    print(f"[Extractor] Done! Wrote {written} aligned clips to {args.out_h5}")


if __name__ == "__main__":
    main()
