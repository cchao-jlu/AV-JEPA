# -*- coding: utf-8 -*-
"""High-Speed Selective HTTP-Range Downloader & Preparer for Causal AV-JEPA MVP.

Key Systems Optimization (Zero Full-Zip Download):
  Instead of downloading 45+ GB of full .zip archives, uses `RemoteRangeZipIO` to read
  the Central Directory (tail 24 MB) of each remote ModelScope archive in ~5s, filters/samples
  the exact target MP4 entries (prioritizing physical-impact/contact classes in VGGSound!),
  and fetches ONLY those byte ranges across 16 parallel HTTP Range threads with CRC32
  integrity verification!

Datasets Assembled:
  1. Real Self-Supervised Training Set (`label=0`, Zero-Fake!):
     - Greatest Hits (`dukesun99/GreatestHits-V2A`): ~1,000 frame-synchronized drumstick
       striking/scratching clips across wood, metal, gravel, water, plastic, cloth, etc.
     - VGGSound Physical-Impact & Open-World Subset (`VGGSound.zip`): 1,600 real clips
       (1,100 physical contact/impact/motion-rich clips + 500 diverse general clips).
  2. MVAD Official Held-Out Test Split (`test_mvad.json` across ALL 4 Quadrants & 11 SOTA Models):
     - Real Test (R-R): `MVAD_Real_UGC` (500 pristine clips)
     - Quadrant 1 (Fake-Fake, Native Joint T2AV):
       `Veo3`, `Sora2`, `Seedance2.0`, `Wan2.6`, `Kling3.0` (120 clips each = 600)
     - Quadrant 2 (Real-Fake, V2A Foley Synthesis):
       `MMAudio`, `HunyuanFoley`, `FoleyCrafter`, `AudioX` (120 clips each = 480)
     - Quadrant 3 (Fake-Real, Audio-Driven Video Synthesis):
       `Wan2.1_A2V`, `KlingAvatar` (120 clips each = 240)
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
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple
import zipfile
import zlib

import pyarrow.parquet as pq
import requests


MS_API = "https://www.modelscope.cn/api/v1/datasets/MengxueBoBo/MVAD/repo?Revision=master&FilePath="
TURBO_PROXY = "http://10.37.1.23:12798"

PHYSICAL_IMPACT_KEYWORDS = (
    "hit", "strik", "chop", "bounc", "hammer", "knock", "tap", "shatter", "smash",
    "break", "clap", "footstep", "walk", "run", "splash", "pour", "drip", "drum",
    "cymbal", "gong", "bell", "door", "slam", "typ", "keyboard", "cut", "saw",
    "drill", "ball", "tennis", "ping_pong", "table_tennis", "golf", "bowl",
    "skate", "ski", "wood", "metal", "glass", "water", "coin", "dice", "scissors",
    "sharpen", "dig", "shovel", "sweep", "scrub", "tear", "rip", "pop", "crack",
    "firework", "applause", "finger_snap", "chew", "crunch", "bark", "speech", "talk",
)

MVAD_TEST_REMOTE_ZIPS: List[Tuple[str, int, str, str, int]] = [
    ("test/real_real/ugc/UGC.zip", 0, "real_real", "MVAD_Real_UGC", 500),
    # Quadrant 1: Fake Video + Fake Audio (2025-2026 Native Joint T2AV)
    ("test/fake_fake/direct/veo3/veo3.zip", 1, "fake_fake", "Veo3", 120),
    ("test/fake_fake/direct/Sora2/Sora2.zip", 1, "fake_fake", "Sora2", 120),
    ("test/fake_fake/direct/seedance2_0/seedance2_0.zip", 1, "fake_fake", "Seedance2.0", 120),
    ("test/fake_fake/direct/wan2_6/wan2_6_1.zip", 1, "fake_fake", "Wan2.6", 120),
    ("test/fake_fake/direct/kling3_0/kling3_0_2.zip", 1, "fake_fake", "Kling3.0", 120),
    # Quadrant 2: Real Video + Fake Audio (V2A Foley Synthesis - INCLUDING MMAudio!)
    ("test/real_fake/MSVD/Audio_MMAudio.zip", 1, "real_fake", "MMAudio", 120),
    ("test/real_fake/MSVD/Audio_HunYuan.zip", 1, "real_fake", "HunyuanFoley", 120),
    ("test/real_fake/MSVD/Audio_FoleyCrafter.zip", 1, "real_fake", "FoleyCrafter", 120),
    ("test/real_fake/MSVD/Audio_AudioX.zip", 1, "real_fake", "AudioX", 120),
    # Quadrant 3: Fake Video + Real Audio (Audio-Driven Video Synthesis)
    ("test/fake_real/wan2_1/Wan2_1.zip", 1, "fake_real", "Wan2.1_A2V", 120),
    ("test/fake_real/kling_avatar/Kling_Avata.zip", 1, "fake_real", "KlingAvatar", 120),
]


def make_session(use_turbo: bool = False) -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    adapter = requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "modelscope/1.20.0"})
    if use_turbo:
        sess.proxies.update({"http": TURBO_PROXY, "https": TURBO_PROXY})
        if os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
            sess.verify = "/etc/ssl/certs/ca-certificates.crt"
    return sess


def parallel_download_file(url: str, dst_path: str, use_turbo: bool = False, conns: int = 16) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 100 and not os.path.exists(dst_path + ".part"):
        print(f"[CacheHit] {dst_path} ({os.path.getsize(dst_path)/1e6:.1f} MB)")
        return

    sess = make_session(use_turbo=use_turbo)
    r0 = sess.get(url, stream=True, timeout=25, allow_redirects=True)
    r0.raise_for_status()
    final_url = r0.url
    total_size = int(r0.headers.get("Content-Length", 0))
    part_path = dst_path + ".part"
    t0 = time.time()

    if total_size < 8 * 1024 * 1024:
        with open(part_path, "wb") as f:
            for chunk in r0.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        r0.close()
        os.replace(part_path, dst_path)
        print(f"[Downloaded] {os.path.basename(dst_path)} ({total_size/1e6:.2f} MB in {time.time()-t0:.1f}s)")
        return

    r0.close()
    print(f"[ParallelDL] {os.path.basename(dst_path)} ({total_size/1e6:.1f} MB, {conns} threads)...")
    fd = os.open(part_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    chunk_bytes = 8 * 1024 * 1024
    ranges = [(s, min(s + chunk_bytes - 1, total_size - 1)) for s in range(0, total_size, chunk_bytes)]
    done_bytes = 0
    lock = threading.Lock()
    last_log = [t0]

    def _fetch_range(se: Tuple[int, int]) -> None:
        nonlocal done_bytes
        s, e = se
        for attempt in range(5):
            try:
                with sess.get(final_url, headers={"Range": f"bytes={s}-{e}"}, stream=True, timeout=30) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    pos = s
                    for buf in resp.iter_content(chunk_size=512 * 1024):
                        if not buf:
                            continue
                        os.pwrite(fd, buf, pos)
                        pos += len(buf)
                        with lock:
                            done_bytes += len(buf)
                            now = time.time()
                            if now - last_log[0] >= 10.0:
                                spd = done_bytes / 1e6 / max(now - t0, 1e-3)
                                print(
                                    f"  -> {os.path.basename(dst_path)}: "
                                    f"{done_bytes/1e6:.1f}/{total_size/1e6:.1f} MB "
                                    f"({100.0*done_bytes/total_size:.1f}%, {spd:.1f} MB/s)"
                                )
                                last_log[0] = now
                return
            except Exception as err:
                if attempt == 4:
                    raise err
                time.sleep(1.5 * (attempt + 1))

    try:
        with ThreadPoolExecutor(max_workers=conns) as pool:
            list(pool.map(_fetch_range, ranges))
    finally:
        os.close(fd)

    os.replace(part_path, dst_path)
    dt = max(time.time() - t0, 1e-3)
    print(f"[Done] {os.path.basename(dst_path)} ({total_size/1e6:.1f} MB in {dt:.1f}s @ {total_size/1e6/dt:.1f} MB/s)")


class RemoteRangeZipIO(io.RawIOBase):
    """Seekable HTTP Range reader caching the tail Central Directory in RAM."""

    def __init__(self, sess: requests.Session, url: str, tail_cache_mb: int = 24):
        r0 = sess.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=25, allow_redirects=True)
        r0.raise_for_status()
        self.final_url = r0.url
        cr = r0.headers.get("Content-Range", "")
        self.size = int(cr.split("/")[-1]) if "/" in cr else int(r0.headers["Content-Length"])
        r0.close()
        self.sess = sess
        self.pos = 0
        self.tail_start = max(0, self.size - tail_cache_mb * 1024 * 1024)
        with sess.get(self.final_url, headers={"Range": f"bytes={self.tail_start}-{self.size - 1}"}, timeout=45) as rt:
            rt.raise_for_status()
            self.tail_buf = rt.content

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        end = self.pos + n - 1
        if self.pos >= self.tail_start:
            off = self.pos - self.tail_start
            data = self.tail_buf[off : off + n]
        else:
            with self.sess.get(self.final_url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=30) as r:
                r.raise_for_status()
                data = r.content
        got = len(data)
        b[:got] = data
        self.pos += got
        return got


def extract_remote_zip_entries(
    url: str,
    out_dir: str,
    max_files: int,
    prioritize_physical: bool = False,
    seed: int = 3072,
    conns: int = 16,
) -> List[str]:
    """Selectively fetch & CRC32-verify sampled MP4 entries from a remote .zip without full download."""
    os.makedirs(out_dir, exist_ok=True)
    existing = sorted(
        str(p) for p in Path(out_dir).glob("*")
        if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".avi", ".mov") and p.stat().st_size > 15_000
    )
    if len(existing) >= int(max_files * 0.9):
        print(f"[RemoteZip] Reusing {len(existing)} cached clips in {out_dir}")
        return existing[:max_files]

    t0 = time.time()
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
        and (20_000 < m.file_size < 18_000_000)  # skip corrupt tiny or huge 60s outliers
        and m.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    ]

    rng = random.Random(seed)
    if prioritize_physical:
        phys_list = [m for m in candidates if any(k in m.filename.lower() for k in PHYSICAL_IMPACT_KEYWORDS)]
        other_list = [m for m in candidates if m not in set(phys_list)]
        rng.shuffle(phys_list)
        rng.shuffle(other_list)
        n_phys = min(len(phys_list), int(max_files * 0.72))
        chosen = phys_list[:n_phys] + other_list[: (max_files - n_phys)]
        print(
            f"[RemoteZip] {os.path.basename(out_dir)}: total={len(candidates)}, "
            f"physical_impact={len(phys_list)} -> selected {n_phys} physical + {len(chosen)-n_phys} general"
        )
    else:
        rng.shuffle(candidates)
        chosen = candidates[:max_files]
        print(f"[RemoteZip] {os.path.basename(out_dir)}: total={len(candidates)} -> selected {len(chosen)}")

    def _fetch_member(idx_m: Tuple[int, zipfile.ZipInfo]) -> Optional[str]:
        idx, m = idx_m
        ext = os.path.splitext(m.filename)[1].lower()
        dst_file = os.path.join(out_dir, f"clip_{idx:05d}{ext}")
        if os.path.exists(dst_file) and os.path.getsize(dst_file) == m.file_size:
            return dst_file

        # Local header (30 bytes) + filename + extra (up to 1024 margin) + compressed payload
        start_b = m.header_offset
        end_b = min(rio.size - 1, start_b + 30 + len(m.filename.encode("utf-8", "ignore")) + 1024 + m.compress_size)
        for attempt in range(4):
            try:
                with sess.get(final_url, headers={"Range": f"bytes={start_b}-{end_b}"}, timeout=30) as r:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    raw = r.content
                if raw[:4] != b"PK\x03\x04":
                    raise RuntimeError("Bad local zip header magic")
                fn_len, ex_len = struct.unpack("<HH", raw[26:30])
                data_off = 30 + fn_len + ex_len
                comp_payload = raw[data_off : data_off + m.compress_size]
                if m.compress_type == zipfile.ZIP_STORED:
                    data = comp_payload
                else:
                    data = zlib.decompress(comp_payload, -15)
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
        out_paths = [p for p in pool.map(_fetch_member, enumerate(chosen)) if p is not None]

    dt = max(time.time() - t0, 1e-3)
    tot_mb = sum(os.path.getsize(p) for p in out_paths) / 1e6
    print(f"[RemoteZip Done] {os.path.basename(out_dir)}: {len(out_paths)}/{len(chosen)} clips ({tot_mb:.1f} MB in {dt:.1f}s)")
    return out_paths


def download_hf_backbones(root_dir: str) -> Tuple[str, str]:
    vjepa_dir = os.path.join(root_dir, "models", "vjepa2-vitl")
    w2v_dir = os.path.join(root_dir, "models", "wav2vec2-base")

    ms_vjepa = "https://www.modelscope.cn/api/v1/models/facebook/vjepa2-vitl-fpc64-256/repo?Revision=master&FilePath="
    for fn in ["config.json", "video_preprocessor_config.json", "model.safetensors"]:
        parallel_download_file(f"{ms_vjepa}{fn}", os.path.join(vjepa_dir, fn), use_turbo=False, conns=16)

    ms_w2v = "https://www.modelscope.cn/api/v1/models/AI-ModelScope/wav2vec2-base-960h/repo?Revision=master&FilePath="
    for fn in ["config.json", "preprocessor_config.json", "feature_extractor_config.json", "model.safetensors"]:
        parallel_download_file(f"{ms_w2v}{fn}", os.path.join(w2v_dir, fn), use_turbo=False, conns=16)

    return vjepa_dir, w2v_dir


def unpack_greatest_hits_synced(data_root: str) -> List[str]:
    """Download GreatestHits-V2A queries (video) + corpus (audio) and mux exact matched pairs."""
    pq_dir = os.path.join(data_root, "_gh_parquet")
    out_dir = os.path.join(data_root, "train_real", "greatest_hits")
    os.makedirs(out_dir, exist_ok=True)

    existing = sorted(str(p) for p in Path(out_dir).glob("*.mp4"))
    if len(existing) >= 800:
        print(f"[GreatestHits] Reusing {len(existing)} synchronized drumstick impact clips.")
        return existing

    q_pq = os.path.join(pq_dir, "queries_test-00000-of-00001.parquet")
    c_pq = os.path.join(pq_dir, "corpus_test-00000-of-00001.parquet")
    parallel_download_file(
        "https://hf-mirror.com/datasets/dukesun99/GreatestHits-V2A/resolve/main/queries/test-00000-of-00001.parquet",
        q_pq, use_turbo=True, conns=8,
    )
    parallel_download_file(
        "https://hf-mirror.com/datasets/dukesun99/GreatestHits-V2A/resolve/main/corpus/test-00000-of-00001.parquet",
        c_pq, use_turbo=True, conns=8,
    )

    q_rows = pq.read_table(q_pq).to_pylist()
    c_rows = pq.read_table(c_pq).to_pylist()
    print(f"[GreatestHits] Loaded queries={len(q_rows)}, corpus={len(c_rows)}.")

    aud_by_stem: Dict[str, bytes] = {}
    for row in c_rows:
        cid = str(row.get("id", ""))
        stem = cid[2:] if cid.startswith("c_") else cid
        for v in row.values():
            if isinstance(v, dict) and "bytes" in v and v["bytes"]:
                aud_by_stem[stem] = v["bytes"]
                break
            elif isinstance(v, (bytes, bytearray)) and len(v) > 500:
                aud_by_stem[stem] = bytes(v)
                break

    def _mux_one(item_idx_row) -> Optional[str]:
        idx, row = item_idx_row
        qid = str(row.get("id", ""))
        stem = qid[2:] if qid.startswith("q_") else qid
        v_bytes = row["video"]["bytes"] if isinstance(row.get("video"), dict) else None
        a_bytes = aud_by_stem.get(stem)
        if not v_bytes or not a_bytes:
            return None

        out_mp4 = os.path.join(out_dir, f"gh_{idx:04d}_{stem}.mp4")
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 5000:
            return out_mp4

        tmp_v = out_mp4 + ".v.mp4"
        tmp_a = out_mp4 + ".a.wav"
        try:
            with open(tmp_v, "wb") as fv:
                fv.write(v_bytes)
            with open(tmp_a, "wb") as fa:
                fa.write(a_bytes)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", tmp_v, "-i", tmp_a,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
                    out_mp4,
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            return out_mp4 if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 5000 else None
        except Exception:
            return None
        finally:
            for tp in (tmp_v, tmp_a):
                if os.path.exists(tp):
                    try:
                        os.remove(tp)
                    except OSError:
                        pass

    with ThreadPoolExecutor(max_workers=12) as pool:
        valid = [p for p in pool.map(_mux_one, enumerate(q_rows)) if p is not None]
    print(f"[GreatestHits] Muxed {len(valid)} synchronized drumstick-impact MP4s!")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="/root/autodl-tmp/causal_av_jepa")
    parser.add_argument("--vgg_train_count", type=int, default=1600)
    args = parser.parse_args()

    data_root = os.path.join(args.root_dir, "data")
    manifest_dir = os.path.join(args.root_dir, "manifests")
    os.makedirs(manifest_dir, exist_ok=True)

    print("=== Step 1: Downloading Frozen Backbones (V-JEPA 2 ViT-L + Wav2Vec2-Base) ===")
    download_hf_backbones(args.root_dir)

    print("=== Step 2: Preparing Real Self-Supervised Training Clips (Greatest Hits + VGGSound Physical) ===")
    train_manifest: List[Dict] = []

    gh_clips = unpack_greatest_hits_synced(data_root)
    for p in gh_clips:
        train_manifest.append({"path": p, "label": 0, "modality_type": "real_real", "source": "GreatestHits"})

    vgg_dir = os.path.join(data_root, "train_real", "vggsound")
    vgg_clips = extract_remote_zip_entries(
        f"{MS_API}train/real_real/VGGSound/VGGSound.zip",
        vgg_dir,
        max_files=args.vgg_train_count,
        prioritize_physical=True,
    )
    for p in vgg_clips:
        train_manifest.append({"path": p, "label": 0, "modality_type": "real_real", "source": "VGGSound"})

    train_json = os.path.join(manifest_dir, "train_real.json")
    with open(train_json, "w", encoding="utf-8") as f:
        json.dump(train_manifest, f, indent=2)
    print(f"[Manifest] Saved {len(train_manifest)} REAL training clips -> {train_json}")

    print("=== Step 3: Preparing MVAD 4-Quadrant Held-Out Test Benchmark (11 Subsets) ===")
    test_manifest: List[Dict] = []
    for rel_url, label, mod_type, src_name, max_k in MVAD_TEST_REMOTE_ZIPS:
        sub_out = os.path.join(data_root, "test_mvad", mod_type, src_name)
        try:
            clips = extract_remote_zip_entries(
                f"{MS_API}{rel_url}",
                sub_out,
                max_files=max_k,
                prioritize_physical=False,
            )
            for p in clips:
                test_manifest.append({"path": p, "label": label, "modality_type": mod_type, "source": src_name})
        except Exception as e:
            print(f"[WARN] Skipping {src_name} due to error: {e}")

    test_json = os.path.join(manifest_dir, "test_mvad.json")
    with open(test_json, "w", encoding="utf-8") as f:
        json.dump(test_manifest, f, indent=2)
    print(f"[Manifest] Saved {len(test_manifest)} MVAD test clips -> {test_json}")


if __name__ == "__main__":
    main()
