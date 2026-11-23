# -*- coding: utf-8 -*-
"""3-Second End-to-End GPU Smoke Test for Causal AV-JEPA."""

from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.audio_physics import extract_physical_audio_50hz
from causal_av_jepa.models import CausalAVJEPA
from scripts.eval_zero_shot import bootstrap_auroc_ci, compute_binary_metrics


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[SmokeTest] Running on device: {device}")

    # 1. Test 50Hz GPU Physical Acoustics Extractor
    wav = torch.randn(4, 64000, device=device)
    phys = extract_physical_audio_50hz(wav, target_steps=200)
    assert phys.shape == (4, 200, 8), f"Unexpected phys shape: {phys.shape}"
    assert torch.isfinite(phys).all(), "Non-finite values in physical audio features!"
    print("[SmokeTest] 50Hz Physical Audio Extractor OK:", phys.shape)

    # 2. Test CausalAVJEPA forward + SIGReg + backward
    model = CausalAVJEPA(vis_dim=1024, aud_dim=768, phys_aud_dim=8, latent_dim=256).to(device)
    zv = torch.randn(8, 32, 64, 1024, device=device)
    za = torch.randn(8, 200, 768, device=device)
    pa = torch.randn(8, 200, 8, device=device)

    out = model(zv, za, pa)
    loss = out["loss"]
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0, f"Bad grad norm: {grad_norm}"
    print(
        f"[SmokeTest] CausalAVJEPA Forward/Backward OK | "
        f"loss={loss.item():.4f}, sigreg={out['loss_sigreg'].item():.3f}, grad_norm={grad_norm:.2f}"
    )

    # 3. Test Pure-NumPy AUROC / AP / Bootstrap CI
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.random.normal(0.0, 1.0, 50), np.random.normal(1.5, 1.0, 50)])
    m = compute_binary_metrics(y, s)
    auc, lo, hi = bootstrap_auroc_ci(y, s, n_boot=200)
    print(f"[SmokeTest] Metrics OK | AUROC={auc:.2f}% [{lo:.1f}, {hi:.1f}], AP={m['ap']:.2f}%")
    print("[SmokeTest] ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
