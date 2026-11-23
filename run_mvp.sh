#!/usr/bin/env bash
set -euo pipefail

# End-to-End Zero-Fake MVP Pipeline for Causal AV-JEPA on RTX PRO 6000
ROOT="/root/autodl-tmp/causal_av_jepa"
PY="/root/autodl-tmp/world_model_repro/envs/lewm/bin/python"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="${ROOT}/hf_cache"
export PYTHONUNBUFFERED=1

cd "${ROOT}"

echo "============================================================"
echo "[1/4] Preparing Real (Greatest Hits + VGGSound) & MVAD Test"
echo "============================================================"
${PY} scripts/download_and_prepare_mvp.py --root_dir "${ROOT}" --vgg_train_count 1600

echo "============================================================"
echo "[2/4] Extracting Contiguous BF16 Latents (V-JEPA 2 + 50Hz Audio)"
echo "============================================================"
${PY} scripts/extract_features_h5.py \
    --manifest_json "${ROOT}/manifests/train_real.json" \
    --out_h5 "${ROOT}/features/train_real.h5" \
    --vjepa_model "${ROOT}/models/vjepa2-vitl" \
    --audio_model "${ROOT}/models/wav2vec2-base" \
    --batch_size 32 \
    --num_workers 12

${PY} scripts/extract_features_h5.py \
    --manifest_json "${ROOT}/manifests/test_mvad.json" \
    --out_h5 "${ROOT}/features/test_mvad.h5" \
    --vjepa_model "${ROOT}/models/vjepa2-vitl" \
    --audio_model "${ROOT}/models/wav2vec2-base" \
    --batch_size 32 \
    --num_workers 12

echo "============================================================"
echo "[3/4] Zero-Fake (One-Class) Self-Supervised World Model Training"
echo "============================================================"
${PY} scripts/train_oneclass.py \
    --train_h5 "${ROOT}/features/train_real.h5" \
    --out_dir "${ROOT}/checkpoints/mvp_oneclass_seed3072" \
    --epochs 30 \
    --batch_size 64 \
    --lr 3e-4 \
    --sigreg_weight 0.1 \
    --seed 3072

echo "============================================================"
echo "[4/4] Zero-Shot Evaluation & Full Ablation Suite on MVAD"
echo "============================================================"
${PY} scripts/eval_zero_shot.py \
    --ckpt "${ROOT}/checkpoints/mvp_oneclass_seed3072/best_oneclass.pt" \
    --test_h5 "${ROOT}/features/test_mvad.h5" \
    --out_json "${ROOT}/checkpoints/mvp_oneclass_seed3072/mvad_eval_report.json"

# Codec-Matched Anti-Shortcut Verification Subset (CRF=23 H.264 + AAC 128k)
echo "============================================================"
echo "[Bonus] Codec-Matched Stress Test (Eliminating Codec Shortcuts)"
echo "============================================================"
${PY} - << 'EOF'
import json, random
rng = random.Random(3072)
items = json.load(open("/root/autodl-tmp/causal_av_jepa/manifests/test_mvad.json"))
by_src = {}
for it in items:
    by_src.setdefault(it["source"], []).append(it)
sub = []
for src, lst in by_src.items():
    rng.shuffle(lst)
    sub.extend(lst[:80 if src != "MVAD_Real_UGC" else 240])
json.dump(sub, open("/root/autodl-tmp/causal_av_jepa/manifests/test_mvad_codec_norm.json", "w"), indent=2)
print("Created codec-normalized subset manifest:", len(sub), "clips")
EOF

${PY} scripts/extract_features_h5.py \
    --manifest_json "${ROOT}/manifests/test_mvad_codec_norm.json" \
    --out_h5 "${ROOT}/features/test_mvad_crf23.h5" \
    --vjepa_model "${ROOT}/models/vjepa2-vitl" \
    --audio_model "${ROOT}/models/wav2vec2-base" \
    --normalize_codec --crf 23 \
    --batch_size 32 \
    --num_workers 12

${PY} scripts/eval_zero_shot.py \
    --ckpt "${ROOT}/checkpoints/mvp_oneclass_seed3072/best_oneclass.pt" \
    --test_h5 "${ROOT}/features/test_mvad_crf23.h5" \
    --out_json "${ROOT}/checkpoints/mvp_oneclass_seed3072/mvad_crf23_eval_report.json"
