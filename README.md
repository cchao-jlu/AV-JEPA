<div align="center">

# Scale-Pivotal Conditional Typicality Flows<br>for One-Class Audio-Visual Forensics

**AV-JEPA / SP-CTF — 100% Real-Only Self-Supervised Audio-Visual Forgery Detection**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training Paradigm](https://img.shields.io/badge/Training-100%25%20Real--Only%20(0%20Fake%20Clips)-0D9488)](#overview)
[![Conformal Calibration](https://img.shields.io/badge/Threshold-Universal%20%CF%84%E2%82%80.%E2%82%89%E2%82%85%20%3D%201.6449-1F4E79)](#core-mechanisms)
[![Self-Supervised Params](https://img.shields.io/badge/Parameters-1.67M%20Flow%20%2B%20Sync-6A3D9A)](#overview)

[**Overview**](#overview) · [**Core Mechanisms**](#core-mechanisms) · [**Benchmark Results**](#benchmark-results) · [**Robustness & Adaptation**](#robustness--adaptation) · [**Forensic Cases**](#multimodal-forensic-traces) · [**Quick Start**](#quick-start)

</div>

---

## Overview

Supervised deepfake detectors trained on specific synthetic generators rapidly degrade when confronted with unseen diffusion architectures, audio-driven portrait animators, and post-processing codecs. Conversely, existing **one-class (real-only)** audio-visual detectors suffer three structural failure modes in open-world deployment:

1. **Guidance Super-Typicality Inversion**: Classifier-free guided (`CFG`) and reference-locked portrait animators (`EchoMimic`, `MEMO`) damp high-frequency pose/lip variance *below* wild authentic speech, concentrating trajectories near the conditional mode and inverting 1-sided anomaly scores (`4.1%–35.1%` AUROC).
2. **Physical Scale-Motion Confounding**: Small distant faces in handheld vlogs exhibit $6.8\times$ larger mouth-landmark residuals than studio portraits, creating Simpson's paradox under pooled density estimation while collapsing hard camera-pan gates (`79% -> 20.7%`) under benign $\pm 14\text{ px}$ crop-pan edits.
3. **Non-Exchangeable Real-Source Shift**: Standard single-source conformal thresholds incur `60.8%–70.3%` false-positive rates (FPR) on uncalibrated open-web video (`VGGSound`).

**Scale-Pivotal Conditional Typicality Flows (`SP-CTF`)** resolves all three failure modes within a single frozen self-supervised model (**`1.67M` trainable flow/contrastive parameters, `0` synthetic training clips**) built over frozen audio-visual world-model and semantic encoders:

<p align="center">
  <img src="assets/architecture.png" width="98%" alt="SP-CTF Architecture Overview">
</p>

- **Multi-Environment Decoupled Trajectory Subspaces (`8 Hz`)**: Orthogonalizes static scene/identity representations ($\mathrm{Mean}_t$) from multi-horizon velocity and acceleration dynamics ($\Delta_1, \Delta^2, \Delta_2, \Delta_4$) over frozen `V-JEPA 2` (`ViT-L`) and `AST` (`AudioSet`) latents.
- **Decoupled Cross-Modal Semantic-Acoustic Alignment**: Pure $\ell_2$-regularized bidirectional Ridge projections between `(CLIP + DINOv2)` and `CLAP` embeddings capture cross-identity voice cloning (`SV2TTS`, `FreeVC`) and semantic Foley mismatch without kinematic dilution.
- **Monotone RQ-Spline Flow & Asymmetric Dead-Zone Shell (`25 Hz`)**: Self-supervised `SyncLagEncoder25` (dilated temporal InfoNCE over $\pm 280\text{ ms}$ audio-mouth lags) paired with a coordinate-wise order-preserving rational-quadratic spline flow $u = F_\theta(y_{\mathrm{art}} \mid c_{\mathrm{face}})$ ($\partial u_j/\partial y_j > 0$, zero $v_{\mathrm{pan}}$ input) and an asymmetric dead-zone typicality shell $\mathcal{E}_{\mathrm{typ}}(u; \kappa_0)$.
- **Environment-Balanced Weighted Conformal Calibration**: Couples pan-tolerant dominant-portrait stratification $R(x) \in \{0, 1, 2\}$ with non-exchangeable weighted conformal $p$-values at a single universal normal threshold $\tau_{0.95} = \Phi^{-1}(0.95) = 1.6449$.

---

## Core Mechanisms

Extracting latent coordinates directly from frozen `SP-CTF` across held-out authentic and generative test corpora illustrates how each stage transforms raw physical residuals into calibrated universal anomaly scores:

<p align="center">
  <img src="assets/latent_progression.png" width="99%" alt="Empirical Latent-Space Progression">
</p>

- **(a) Pre-Flow Scale Shift & Lower-Tail Contraction**: Standardized raw articulatory residuals $\tilde{y}_{\mathrm{art}}$ shift upward on small handheld faces while `CFG` portrait animators (`EchoMimic`, `MEMO`) concentrate into the lower tail missed by 1-sided upper-tail rejection.
- **(b) Order-Preserving Flow & Dead-Zone Typicality Shell**: Conditioning monotone rational-quadratic splines strictly on $c_{\mathrm{face}} = (\rho_{\mathrm{face}}, \log(\rho_{\mathrm{face}} + 10^{-3}), g_{\mathrm{talk}})$ aligns authentic speech onto the quiet-speech dead-zone $[-\kappa_0, 0]$ while simultaneously flagging lower-tail `CFG` contraction ($\bar{u}_1 = -1.25$) and upper-tail Nyquist mouth jitter ($\bar{u}_1 = +0.65$) via $\mathcal{E}_{\mathrm{typ}}(u; \kappa_0, \gamma) = \psi_\beta(u) + \gamma\,\psi_\beta(-u - \kappa_0)$.
- **(c) Environment-Balanced Conformal Alignment**: Weighting calibration environments across $(\mathrm{HM}, \mathrm{VG})$ in open scenes and $(\mathrm{HM}, \mathrm{TV})$ in talking portraits aligns wild web `VGGSound` reals below $\tau_{0.95} = 1.645$ (`41.5% -> 8.5%` FPR) while separating `EchoMimic` (`93.2%`) and `FakeAV-Joint` (`88.0%`).

---

## Benchmark Results

All methods below are evaluated strictly in the **one-class (real-only, zero synthetic training clips)** regime under a **single frozen model and universal threshold $\tau_{0.95} = 1.6449$**:

| One-Class Detector | `MVAD` (`1,616`) | `CRF=23` (`996`) | `FakeAV-New-960` | `MAVOS-DD` (`1,000`) | `EchoMimic` (`CFG`) | `Unseen` vs. `VGG` | `VGG-400` Real FPR $\downarrow$ | `DFDC-300` Real FPR $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mondrian-`AVAD-25fps` ($2\text{s } \|z\|$) | 60.98 | 59.81 | 40.22 | 64.72 | 87.26 | 46.98 | **0.00%** | 1.00% |
| Mondrian-`SpeechForensics` ($1\text{s}$) | 64.91 | 63.61 | 57.68 | 55.64 | 51.57 | 51.88 | 20.75% | 0.67% |
| Mondrian-`DINOv2` Drift+$k$-NN | 65.53 | 63.49 | 48.89 | 65.00 | 90.69 | 56.98 | 34.00% | 15.00% |
| Mondrian-`CLIP + CLAP` ($1\text{s}$) | 73.54 | 71.55 | 76.05 | 52.24 | 27.17 | 53.07 | 70.25% | 7.67% |
| `3B-SDM-Conformal` (Linear Subspace) | **77.45** | **74.18** | 63.97 | 35.11 | 7.91 | 42.28 | 60.75% | 11.33% |
| `SP-CTF` 3-Backbone ($1$-Sided) | 76.18 | 72.30 | 58.15 | 34.77 | 4.33 | 54.28 | 9.00% | 0.67% |
| `SP-CTF` Full ($1$-Sided Ablation) | 74.05 | 71.00 | **78.33** | 61.63 | 63.88 | **72.81** | 9.75% | **0.33%** |
| **`SP-CTF` Full (Ours, Primary)** | 73.87 | 71.11 | 76.82 | **70.02** | **93.15** | 72.60 | **8.50%** | 0.67% |

<p align="center">
  <img src="assets/cross_benchmark_results.png" width="99%" alt="Cross-Benchmark Detection and Real FPR Control">
</p>

- **Curing Guidance Super-Typicality**: `SP-CTF` lifts multilingual `MAVOS-DD` (`6` languages, `5` unseen generators) from `35.11%` to **`70.02%`**, recovering `EchoMimic` from `7.91%` to **`93.15%`** and `MEMO` from `28.12%` to **`91.43%`** at `2.67%` multilingual real FPR.
- **Open-World False-Positive Control**: Environment-balanced conformal weighting slashes wild YouTube `VGGSound-400` real FPR from `60.75%–70.25%` down to **`8.50%`**, while holding authentic FPR near or below nominal `5%` across `MVAD-UGC` (`3.80%`), `TalkVid` (`2.67%`), `FakeAV-Real` (`5.00%`), `MAVOS-Real` (`2.67%`), and `DFDC-Real` (`0.67%`).
- **Scope-Boundary Negative Control (`DFDC-Blind-600`)**: Cryptographically pre-locked evaluation on wide-room non-generative face swaps (where authentic actor speech and source head-lip kinematics are preserved unaltered) confirms `0.67%` wide-room real FPR while delineating the exact physical boundary between generative audio-visual synthesis/animation and pose-/voice-preserving inner-face identity blending.

---

## Robustness & Adaptation

<p align="center">
  <img src="assets/robustness_and_adaptation.png" width="99%" alt="Pan/DIBR Robustness, ffmpeg Sweep, Generative Families, and Few-Shot Recalibration">
</p>

- **Camera-Pan & 3D Ken Burns DIBR Resistance**: Excluding $v_{\mathrm{pan}}$ from $F_\theta$ and relaxing dominant-portrait stratification ($\rho_{\mathrm{face}} \ge \tau_{\mathrm{med}}$) boosts homologous `KlingAvatar` detection under $\pm 14\text{ px}$ 2D crop-pan warps from `20.67%` to **`52.89%`** (`+32.22 pp`) and 3D DIBR warps from `19.24%` to **`48.09%`** (`+28.85 pp`) at `4.00%` panned real FPR.
- **Real `ffmpeg` Re-Encoding & Telephony Noise (`N = 280`)**: Preserves detection AUROC across `H.264 CRF=28` (`75.89%`, `5.00%` FPR), `CRF=34` (`76.25%`, `6.25%` FPR), $128\times 128$ spatial downscaling (`72.66%`), and `8 kHz + 15 dB` telephony noise (`68.24%`), cutting telephony real FPR from `41.25%` down to **`3.75%`**.
- **Target-Domain $M$-Shot Conformal Recalibration**: Prior-anchored quantile shrinkage ($\tau_M = (1-\lambda_M)\tau_{0.95} + \lambda_M\hat{q}_{0.95}^{(M)}$, $\lambda_M = M/(M+16)$) using $M \in \{8, 16, 32, 64\}$ unlabeled target reals smoothly converges out-of-domain FPRs toward nominal $\alpha = 5\%$ without modifying any neural weights.

---

## Multimodal Forensic Traces

Continuous clip-level latent trajectories ($8\text{ Hz}$ spatiotemporal world residual $z_{\mathrm{traj}}(t)$ and $25\text{ Hz}$ monotone RQ-spline coordinate $u_1(t)$) across four canonical authentic and generative regimes:

<p align="center">
  <img src="assets/forensic_cases.png" width="98%" alt="Multimodal Clip-Level Forensic Traces">
</p>

<details>
<summary><b>Click to expand: Population-Level Scale, Flow & Conformal Calibration Diagnostics</b></summary>
<br>
<p align="center">
  <img src="assets/empirical_diagnostics.png" width="96%" alt="Population-Level Latent and Conformal Diagnostics">
</p>
</details>

---

## Repository Structure

```text
├── assets/                         # Architecture & empirical benchmark visualizations
├── causal_av_jepa/                 # Core one-class model & flow modules
│   ├── rq_spline_ctf.py            # Monotone Rational-Quadratic Spline Flow & Dead-Zone Shell
│   ├── ctf_flows.py                # SyncLagEncoder25 (25 Hz InfoNCE TCN) & context standardizers
│   ├── articulatory25.py           # 25 fps YuNet similarity-aligned mouth kinematics & Mel formants
│   ├── audio_physics.py            # Physical acoustic envelope & spectral-flux descriptors
│   ├── models.py                   # Spatiotemporal world-model & decoupled trajectory subspaces
│   └── sigreg.py                   # Isotropic Gaussian Epps-Pulley regularization
├── scripts/                        # End-to-end feature extraction, fitting, evaluation & plotting
│   ├── extract_features_h5.py      # Multi-rate frozen backbone extraction (V-JEPA 2, AST, CLIP, CLAP, DINOv2)
│   ├── train_oneclass.py           # Self-supervised world-model & physical probe training
│   ├── eval_zero_shot.py           # Zero-shot anomaly scoring & evaluation utilities
│   ├── run_r5_step1g_final_ctf_verify.py     # SP-CTF real-only fitting & calibration verification
│   ├── run_r5_step2b_complete_paper_suite.py # Full bootstrap CI, pan/DIBR, ffmpeg & M-shot suite
│   └── paper_figures/              # Vector plot generation scripts
└── results/                        # Verified JSON evaluation suites & per-generator breakdowns
    └── sp_ctf_benchmark_suite.json
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/cchao-jlu/AV-JEPA.git
cd AV-JEPA
pip install -r requirements.txt
```

Frozen foundation backbones (`facebook/vjepa2-vitl-fpc64-256`, `MIT/ast-finetuned-audioset-10-10-0.4593`, `openai/clip-vit-base-patch16`, `laion/larger_clap_general`, `facebook/dinov2-small`) are fetched automatically from their official repositories. Zero synthetic training checkpoints are used.

### 2. Feature Extraction, `SP-CTF` Fitting & Multi-Benchmark Evaluation

```bash
# Extract aligned multi-rate visual, acoustic, semantic & 25 fps mouth kinematic features
python -u scripts/extract_features_h5.py

# Fit SP-CTF strictly on authentic splits (~28.9 s on 1 GPU) and verify calibration quantiles
python -u scripts/run_r5_step1g_final_ctf_verify.py

# Run complete multi-benchmark suite, camera-pan/DIBR warps, ffmpeg sweep & M-shot recalibration
python -u scripts/run_r5_step2b_complete_paper_suite.py
```
