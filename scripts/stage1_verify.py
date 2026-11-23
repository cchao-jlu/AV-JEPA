# -*- coding: utf-8 -*-
"""Stage 1 Verification: Download Backbones, Verify Exact Tensor Shapes on GPU, & Mux GreatestHits."""

from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoVideoProcessor, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_and_prepare_mvp import download_hf_backbones, unpack_greatest_hits_synced


def main() -> None:
    root = "/root/autodl-tmp/causal_av_jepa"
    vjepa_dir, w2v_dir = download_hf_backbones(root)
    print("Downloaded backbones:", vjepa_dir, w2v_dir)

    vp = AutoVideoProcessor.from_pretrained(vjepa_dir)
    vm = AutoModel.from_pretrained(
        vjepa_dir, use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    dummy_frames = [np.zeros((64, 3, 256, 256), dtype=np.uint8)]
    vin = vp(dummy_frames, return_tensors="pt")
    print("VJEPA2 processor keys:", list(vin.keys()), {k: v.shape for k, v in vin.items()})
    with torch.no_grad():
        k_name = list(vin.keys())[0]
        vout = vm(**{k_name: vin[k_name].cuda().to(torch.bfloat16)}).last_hidden_state
    print("VJEPA2 last_hidden_state shape:", vout.shape)

    ap = Wav2Vec2FeatureExtractor.from_pretrained(w2v_dir)
    am = AutoModel.from_pretrained(
        w2v_dir, use_safetensors=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    ain = ap([np.zeros(64000, dtype=np.float32)], sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        aout = am(input_values=ain["input_values"].cuda().to(torch.bfloat16)).last_hidden_state
    print("Wav2Vec2 last_hidden_state shape:", aout.shape)

    gh = unpack_greatest_hits_synced(f"{root}/data")
    print("STAGE1_INIT_COMPLETE: GreatestHits clips =", len(gh))


if __name__ == "__main__":
    main()
