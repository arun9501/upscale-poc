#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_VIDEO="${PROJECT_ROOT}/input/sample_720p.mp4"
OUTPUT_DIR="${PROJECT_ROOT}/output"
mkdir -p "${OUTPUT_DIR}"

echo "Running FlashVSR POC demo..."

python -m app.main \
  --input_video "${INPUT_VIDEO}" \
  --output_video "${OUTPUT_DIR}/sample_1080p_two_step.mp4" \
  --model_dir "${PROJECT_ROOT}/models/FlashVSR" \
  --model_variant tiny \
  --device auto \
  --dtype bf16 \
  --target_width 1920 \
  --target_height 1080 \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --tile_size 384 \
  --tile_overlap 24 \
  --preserve_audio \
  --fps_mode source \
  --temp_dir "${PROJECT_ROOT}/temp"

echo "Demo finished. Output saved to ${OUTPUT_DIR}"

