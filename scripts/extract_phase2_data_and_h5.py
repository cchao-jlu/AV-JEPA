# -*- coding: utf-8 -*-
"""Phase-2 Selective Data Fetcher & Single-Pass V-JEPA 2 + AST-AudioSet + 50Hz PhysAud Extractor.

Assembles two strictly leak-free HDF5 datasets from `MengxueBoBo/MVAD` (`train/` split ONLY):
  1. Direction A — Pure Authentic Real Expansion (`features/train_real_phase2_mvad.h5`, 100% Zero-Fake):
     - `HarmonySet` (`train/real_real/HarmonySet/HarmonySet.zip`): 1,500 daily AV-synced real clips
     - `TalkVid` (`train/real_real/talkvid/talkvid1.zip` + `talkvid2.zip`): 1,500 human speech/interaction real clips
  2. Direction C — Legacy Source Fake Pool (`features/train_legacy_fake_dirC.h5`, strictly `MVAD train/`):
     - `Kling1.6_Train` (`train/fake_fake/direct/kling1_6/kling1_6(0_324).zip`, 170 clips, `fake_fake`)
     - `Pika_FC_Train` (`train/fake_fake/indirect/pika/pika_foleycrafter.zip`, 170 clips, `fake_fake`)
     - `InternVid_FC_Train` (`train/real_fake/internvid/internvid_FoleyCrafter.zip`, 180 clips, `real_fake`)
     - `Humo_Train` (`train/fake_real/Humo/Humo(0_5000).zip`, 180 clips, `fake_real`)
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple
import zipfile
import zlib

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import ASTFeatureExtractor, ASTModel, AutoModel, AutoVideoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.audio_physics import extract_physical_audio_50hz
from scripts.download_and_prepare_mvp import MS_API, RemoteRangeZipIO, make_session
from scripts.extract_features_h5 import AUD_SR, AUD_STEPS, decode_aligned_clip


def fetch_remote_zip_subset(
    rel_zip_path: str,
    out_dir: str,
    max_files: int,
    seed: int = 3072,
    conns: int = 16,
    max_entry_bytes: int = 32_000_000,
) -> List[str]:
    """Selectively fetch & CRC32-verify sampled MP4 entries from a remote ZIP/ZIP64 archive."""
    os.makedirs(out_dir, exist_ok=True)
    existing = sorted(
        str(p) for p in Path(out_dir).glob("*")
        if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".avi", ".mov") and p.stat().st_size > 20_000
    )
    if len(existing) >= int(max_files * 0.92):
        print(f"[RemoteZip CacheHit] {os.path.basename(out_dir)}: reusing {len(existing[:max_files])} clips", flush=True)
        return existing[:max_files]

    t0 = time.time()
    url = MS_API + rel_zip_path
    sess = make_session(use_turbo=False)
    rio = RemoteRangeZipIO(sess, url, tail_cache_mb=24)
    final_url = rio.final_url
    zf = zipfile.ZipFile(io.BufferedReader(rio, buffer_size=256 * 1024))

    candidates = [
        m for m in zf.infolist()
        if (not m.is_dir())
        and ("__MACOSX" not in m.filename)
        and (not os.path.basename(m.filename).startswith("."))
        and (os.path.splitext(m.filename)[1].lower() in (".mp4", ".mkv", ".webm", ".avi", ".mov"))
        and (25_000 < m.file_size < max_entry_bytes)
        and m.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    ]

    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:max_files]
    print(
        f"[RemoteZip] {rel_zip_path} -> valid_candidates={len(candidates)}, fetching {len(chosen)} clips...",
        flush=True,
    )

    def _fetch_one(idx_m: Tuple[int, zipfile.ZipInfo]) -> Optional[str]:
        idx, m = idx_m
        ext = os.path.splitext(m.filename)[1].lower()
        dst_file = os.path.join(out_dir, f"clip_{idx:05d}{ext}")
        if os.path.exists(dst_file) and os.path.getsize(dst_file) == m.file_size:
            return dst_file

        start_b = m.header_offset
        end_b = min(rio.size - 1, start_b + 30 + len(m.filename.encode("utf-8", "ignore")) + 1024 + m.compress_size)
        for attempt in range(4):
            try:
                with sess.get(final_url, headers={"Range": f"bytes={start_b}-{end_b}"}, timeout=35) as r:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    raw = r.content
                if raw[:4] != b"PK\x03\x04":
                    raise RuntimeError("Bad local zip header magic")
                fn_len, ex_len = struct.unpack("<HH", raw[26:30])
                data_off = 30 + fn_len + ex_len
                comp_payload = raw[data_off : data_off + m.compress_size]
                data = comp_payload if m.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp_payload, -15)
                if (zlib.crc32(data) & 0xFFFFFFFF) != (m.CRC & 0xFFFFFFFF):
                    raise RuntimeError("CRC32 mismatch")
                tmp_f = dst_file + ".tmp"
                with open(tmp_f, "wb") as f:
                    f.write(data)
                os.replace(tmp_f, dst_file)
                return dst_file
            except Exception:
                if attempt == 3:
                    return None
                time.sleep(1.0 * (attempt + 1))
        return None

    with ThreadPoolExecutor(max_workers=conns) as pool:
        out_paths = [p for p in pool.map(_fetch_one, enumerate(chosen)) if p is not None]

    dt = max(time.time() - t0, 1e-3)
    tot_mb = sum(os.path.getsize(p) for p in out_paths) / 1e6
    print(
        f"[RemoteZip Done] {os.path.basename(out_dir)}: {len(out_paths)}/{len(chosen)} clips "
        f"({tot_mb:.1f} MB in {dt:.1f}s @ {tot_mb/dt:.1f} MB/s)",
        flush=True,
    )
    return out_paths


def extract_single_pass_h5(
    items: List[Dict],
    out_h5: str,
    vid_proc,
    vid_model,
    ast_fe,
    ast_model,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 16,
) -> None:
    """Single-pass extraction of V-JEPA 2 [32,64,1024] + AST-AudioSet [32,768] + PhysAud [200,8]."""
    if os.path.exists(out_h5):
        try:
            with h5py.File(out_h5, "r") as f:
                n_done = f["z_v"].shape[0]
                has_ast = "ast32" in f
            if has_ast and n_done >= int(len(items) * 0.85):
                print(f"[H5 CacheHit] {out_h5} already has {n_done} aligned clips.", flush=True)
                return
        except Exception:
            pass

    os.makedirs(os.path.dirname(os.path.abspath(out_h5)), exist_ok=True)
    max_n = len(items)
    str_dt = h5py.string_dtype(encoding="utf-8")
    t0 = time.time()

    with h5py.File(out_h5, "w") as h5f, ThreadPoolExecutor(max_workers=num_workers) as pool:
        ds_zv = h5f.create_dataset(
            "z_v", shape=(0, 32, 64, 1024), maxshape=(max_n, 32, 64, 1024),
            chunks=(1, 32, 64, 1024), dtype="float16",
        )
        ds_ast = h5f.create_dataset(
            "ast32", shape=(0, 32, 768), maxshape=(max_n, 32, 768),
            chunks=(1, 32, 768), dtype="float16",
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
        step_bs = batch_size * 2
        for start in range(0, len(items), step_bs):
            chunk_items = items[start : start + step_bs]
            decoded = list(pool.map(lambda it: decode_aligned_clip(it["path"], False, 23), chunk_items))
            valid_pairs = [(it, dec) for it, dec in zip(chunk_items, decoded) if dec is not None]
            if not valid_pairs:
                continue

            for b0 in range(0, len(valid_pairs), batch_size):
                batch = valid_pairs[b0 : b0 + batch_size]
                B = len(batch)
                frames_list = [np.transpose(dec[0], (0, 3, 1, 2)) for _, dec in batch]
                wav_list = [dec[1] for _, dec in batch]

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # 1. V-JEPA 2 ViT-L -> [B, 32, 64, 1024]
                    v_in = vid_proc(frames_list, return_tensors="pt")
                    v_px = v_in["pixel_values_videos"].to(device, dtype=torch.bfloat16, non_blocking=True)
                    v_out = vid_model(pixel_values_videos=v_px).last_hidden_state
                    D_v = v_out.shape[-1]
                    v_grid = v_out.view(B, 32, 16, 16, D_v).permute(0, 1, 4, 2, 3).reshape(B * 32, D_v, 16, 16)
                    v_pooled = F.avg_pool2d(v_grid, kernel_size=2, stride=2)
                    z_v_np = (
                        v_pooled.view(B, 32, D_v, 64)
                        .permute(0, 1, 3, 2)
                        .contiguous()
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )

                    # 2. AudioSet-AST 527-class physical audio -> active 4.0s [:40] -> [B, 32, 768]
                    a_in = ast_fe(wav_list, sampling_rate=AUD_SR, return_tensors="pt")
                    a_x = a_in["input_values"].to(device, dtype=torch.bfloat16, non_blocking=True)
                    hs = ast_model(input_values=a_x).last_hidden_state
                    patches = hs[:, 2:, :].view(B, 12, 101, 768)[:, :, :40, :]
                    a_seq40 = patches.float().mean(dim=1)
                    a_seq32 = F.interpolate(
                        a_seq40.transpose(1, 2), size=32, mode="linear", align_corners=False
                    ).transpose(1, 2)
                    ast_np = a_seq32.contiguous().to(torch.float16).cpu().numpy()

                    # 3. 50Hz Physical Acoustic Quantities -> [B, 200, 8]
                    wav_gpu = torch.from_numpy(np.stack(wav_list, axis=0)).to(device, non_blocking=True)
                    phys_np = (
                        extract_physical_audio_50hz(wav_gpu, target_steps=AUD_STEPS)
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )

                new_n = written + B
                ds_zv.resize(new_n, axis=0)
                ds_ast.resize(new_n, axis=0)
                ds_pa.resize(new_n, axis=0)
                ds_label.resize(new_n, axis=0)
                ds_mod.resize(new_n, axis=0)
                ds_src.resize(new_n, axis=0)
                ds_path.resize(new_n, axis=0)

                ds_zv[written:new_n] = z_v_np
                ds_ast[written:new_n] = ast_np
                ds_pa[written:new_n] = phys_np
                ds_label[written:new_n] = np.array([int(it["label"]) for it, _ in batch], dtype=np.int64)
                ds_mod[written:new_n] = [str(it["modality_type"]) for it, _ in batch]
                ds_src[written:new_n] = [str(it["source"]) for it, _ in batch]
                ds_path[written:new_n] = [str(it["path"]) for it, _ in batch]
                written = new_n

            if (start // step_bs) % 4 == 0 or start + step_bs >= len(items):
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"  [H5 Progress] {os.path.basename(out_h5)}: processed {min(start+step_bs, len(items))}/{len(items)} "
                    f"-> saved={written} ({written/dt:.1f} clips/s, {dt:.0f}s)",
                    flush=True,
                )

        h5f.flush()
    print(f"[H5 Done] Wrote {written} aligned clips to {out_h5} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="/root/autodl-tmp/causal_av_jepa")
    parser.add_argument("--harmony_count", type=int, default=1500)
    parser.add_argument("--talkvid_count", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    root = args.root_dir
    data_dir = os.path.join(root, "data")
    man_dir = os.path.join(root, "manifests")
    feat_dir = os.path.join(root, "features")
    os.makedirs(man_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    print("================================================================", flush=True)
    print("[Step 1/3] Direction A: Fetching Pure Real MVAD train/real_real", flush=True)
    print("================================================================", flush=True)
    harmony_paths = fetch_remote_zip_subset(
        "train/real_real/HarmonySet/HarmonySet.zip",
        os.path.join(data_dir, "train_real_phase2", "HarmonySet"),
        max_files=args.harmony_count,
        seed=3072,
    )
    tv1_n = args.talkvid_count // 2
    tv2_n = args.talkvid_count - tv1_n
    tv1_paths = fetch_remote_zip_subset(
        "train/real_real/talkvid/talkvid1.zip",
        os.path.join(data_dir, "train_real_phase2", "TalkVid1"),
        max_files=tv1_n,
        seed=3073,
    )
    tv2_paths = fetch_remote_zip_subset(
        "train/real_real/talkvid/talkvid2.zip",
        os.path.join(data_dir, "train_real_phase2", "TalkVid2"),
        max_files=tv2_n,
        seed=3074,
    )

    real_phase2_manifest = (
        [{"path": p, "label": 0, "modality_type": "real_real", "source": "HarmonySet"} for p in harmony_paths]
        + [{"path": p, "label": 0, "modality_type": "real_real", "source": "TalkVid"} for p in (tv1_paths + tv2_paths)]
    )
    real_man_path = os.path.join(man_dir, "train_real_phase2_mvad.json")
    with open(real_man_path, "w", encoding="utf-8") as f:
        json.dump(real_phase2_manifest, f, indent=2)
    print(f"[Manifest A] Saved {len(real_phase2_manifest)} real clips -> {real_man_path}", flush=True)

    print("================================================================", flush=True)
    print("[Step 2/3] Direction C: Fetching Legacy MVAD train/ Fake Sources", flush=True)
    print("================================================================", flush=True)
    legacy_specs = [
        ("train/fake_fake/direct/kling1_6/kling1_6(0_324).zip", "fake_fake", "Kling1.6_Train", 170),
        ("train/fake_fake/indirect/pika/pika_foleycrafter.zip", "fake_fake", "Pika_FC_Train", 170),
        ("train/real_fake/internvid/internvid_FoleyCrafter.zip", "real_fake", "InternVid_FC_Train", 180),
        ("train/fake_real/Humo/Humo(0_5000).zip", "fake_real", "Humo_Train", 180),
    ]
    legacy_manifest = []
    for idx_s, (zp, mtype, src_name, cnt) in enumerate(legacy_specs):
        ps = fetch_remote_zip_subset(
            zp,
            os.path.join(data_dir, "train_legacy_dirC", src_name),
            max_files=cnt,
            seed=4100 + idx_s,
        )
        for p in ps:
            legacy_manifest.append({"path": p, "label": 1, "modality_type": mtype, "source": src_name})

    leg_man_path = os.path.join(man_dir, "train_legacy_fake_dirC.json")
    with open(leg_man_path, "w", encoding="utf-8") as f:
        json.dump(legacy_manifest, f, indent=2)
    print(f"[Manifest C] Saved {len(legacy_manifest)} legacy train fake clips -> {leg_man_path}", flush=True)

    print("================================================================", flush=True)
    print("[Step 3/3] Extracting V-JEPA 2 + AST-AudioSet + 50Hz PhysAud HDF5", flush=True)
    print("================================================================", flush=True)
    device = torch.device("cuda:0")
    vjepa_dir = os.path.join(root, "models", "vjepa2-vitl")
    ast_dir = os.path.join(root, "models", "ast-audioset")

    vid_proc = AutoVideoProcessor.from_pretrained(vjepa_dir)
    vid_model = AutoModel.from_pretrained(
        vjepa_dir, use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    ast_fe = ASTFeatureExtractor.from_pretrained(ast_dir)
    ast_model = ASTModel.from_pretrained(
        ast_dir, use_safetensors=True, torch_dtype=torch.bfloat16
    ).to(device).eval()

    extract_single_pass_h5(
        real_phase2_manifest,
        os.path.join(feat_dir, "train_real_phase2_mvad.h5"),
        vid_proc, vid_model, ast_fe, ast_model, device,
        batch_size=args.batch_size,
    )
    extract_single_pass_h5(
        legacy_manifest,
        os.path.join(feat_dir, "train_legacy_fake_dirC.h5"),
        vid_proc, vid_model, ast_fe, ast_model, device,
        batch_size=args.batch_size,
    )
    print("[Phase-2 Data & Feature Extraction Complete!]", flush=True)


if __name__ == "__main__":
    main()
