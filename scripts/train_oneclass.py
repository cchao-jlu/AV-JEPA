# -*- coding: utf-8 -*-
"""Zero-Fake (One-Class) Self-Supervised Training of Causal AV-JEPA.

Trains CausalAVJEPA strictly on REAL audio-visual clips (label == 0), splitting real
training clips into 90% train and 10% held-out real validation.
On the 10% held-out real validation split, computes robust median & IQR (interquartile
range) calibration statistics for every forensic surprise component so that zero-shot
test inference produces standardized z-scores WITHOUT ever seeing a single fake clip!
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_av_jepa.models import CausalAVJEPA


SURPRISE_KEYS = [
    "s_raw_l2",
    "s_v2a",
    "s_a2v",
    "s_v2v",
    "s_curv",
    "s_imp",
    "s_drr",
    "s_acausal",
    "s_desync",
]


class ContiguousLatentH5Dataset(Dataset):
    """Loads pre-extracted FP16 world-model latents into RAM or contiguous H5 reads."""

    def __init__(self, h5_paths: List[str], indices_per_file: List[np.ndarray], preload_ram: bool = True):
        self.z_v_list = []
        self.z_a_list = []
        self.pa_list = []
        for path, idxs in zip(h5_paths, indices_per_file):
            if len(idxs) == 0:
                continue
            idxs_sorted = np.sort(idxs)
            with h5py.File(path, "r") as f:
                # Contiguous slice read when all real clips are stored sequentially, or sorted index read
                if len(idxs_sorted) == f["z_v"].shape[0]:
                    zv = f["z_v"][:]
                    za = f["z_a"][:]
                    pa = f["phys_aud"][:]
                else:
                    zv = f["z_v"][idxs_sorted]
                    za = f["z_a"][idxs_sorted]
                    pa = f["phys_aud"][idxs_sorted]
            self.z_v_list.append(zv)
            self.z_a_list.append(za)
            self.pa_list.append(pa)

        self.z_v = np.concatenate(self.z_v_list, axis=0)
        self.z_a = np.concatenate(self.z_a_list, axis=0)
        self.pa = np.concatenate(self.pa_list, axis=0)

    def __len__(self) -> int:
        return self.z_v.shape[0]

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.z_v[idx].astype(np.float32)),
            torch.from_numpy(self.z_a[idx].astype(np.float32)),
            torch.from_numpy(self.pa[idx].astype(np.float32)),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_real_val(model: CausalAVJEPA, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    losses = []
    comp_vals: Dict[str, List[np.ndarray]] = {k: [] for k in SURPRISE_KEYS}

    for zv, za, pa in loader:
        zv = zv.to(device, non_blocking=True)
        za = za.to(device, non_blocking=True)
        pa = pa.to(device, non_blocking=True)
        out = model(zv, za, pa)
        losses.append(float(out["loss"].item()))
        for k in SURPRISE_KEYS:
            comp_vals[k].append(out[k].float().cpu().numpy())

    stats = {"val_loss": float(np.mean(losses)), "calibration": {}}
    for k in SURPRISE_KEYS:
        arr = np.concatenate(comp_vals[k], axis=0)
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr_std = float(max((q75 - q25) / 1.349, float(np.std(arr)), 1e-5))
        stats["calibration"][k] = {
            "median": med,
            "scale": iqr_std,
            "mean": float(np.mean(arr)),
            "std": float(max(np.std(arr), 1e-5)),
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Causal AV-JEPA strictly on Real Clips (Zero-Fake).")
    parser.add_argument("--train_h5", type=str, nargs="+", required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--sigreg_weight", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_idxs_all, val_idxs_all = [], []
    total_real = 0
    rng = np.random.default_rng(args.seed)
    for path in args.train_h5:
        with h5py.File(path, "r") as f:
            labels = f["label"][:]
        real_idx = np.where(labels == 0)[0]
        perm = rng.permutation(real_idx)
        n_val = max(1, int(round(len(perm) * args.val_ratio)))
        val_idxs_all.append(perm[:n_val])
        train_idxs_all.append(perm[n_val:])
        total_real += len(real_idx)

    train_ds = ContiguousLatentH5Dataset(args.train_h5, train_idxs_all)
    val_ds = ContiguousLatentH5Dataset(args.train_h5, val_idxs_all)
    print(f"[Train One-Class] Total Real Clips={total_real} (Train={len(train_ds)}, Val={len(val_ds)})")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    model = CausalAVJEPA(
        vis_dim=1024,
        aud_dim=768,
        phys_aud_dim=8,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        sigreg_weight=args.sigreg_weight,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train One-Class] CausalAVJEPA trainable parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_losses = []
        ep_sig = []
        for zv, za, pa in train_loader:
            zv = zv.to(device, non_blocking=True)
            za = za.to(device, non_blocking=True)
            pa = pa.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out = model(zv, za, pa)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            ep_losses.append(float(loss.item()))
            ep_sig.append(float(out["loss_sigreg"].item()))

        scheduler.step()
        val_stats = evaluate_real_val(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)),
            "train_sigreg": float(np.mean(ep_sig)),
            "val_loss": val_stats["val_loss"],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={rec['train_loss']:.4f} (sigreg={rec['train_sigreg']:.3f}) | "
            f"val_loss={rec['val_loss']:.4f} | {rec['elapsed_sec']}s"
        )

        if val_stats["val_loss"] < best_val_loss:
            best_val_loss = val_stats["val_loss"]
            ckpt = {
                "args": vars(args),
                "epoch": epoch,
                "model_state": model.state_dict(),
                "calibration": val_stats["calibration"],
                "val_loss": best_val_loss,
            }
            torch.save(ckpt, os.path.join(args.out_dir, "best_oneclass.pt"))

    # Also save final epoch checkpoint (following our strict no-test-peeking protocol!)
    final_val = evaluate_real_val(model, val_loader, device)
    torch.save(
        {
            "args": vars(args),
            "epoch": args.epochs,
            "model_state": model.state_dict(),
            "calibration": final_val["calibration"],
            "val_loss": final_val["val_loss"],
        },
        os.path.join(args.out_dir, "final_oneclass.pt"),
    )
    with open(os.path.join(args.out_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[Train One-Class] Finished in {time.time() - t0:.1f}s. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
