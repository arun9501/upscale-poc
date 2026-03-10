#!/usr/bin/env bash
# Upscale with motion interpolation to 60 FPS.
# Usage: ./scripts/run_upscale_with_fps.sh [input.mp4] [output.mp4]
# Default: input_video.mp4 -> output/test_output.mp4

set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

INPUT="${1:-input_video.mp4}"
OUTPUT="${2:-output/test_output.mp4}"
mkdir -p "$(dirname "$OUTPUT")"

python -m app.main \
  --input_video "$INPUT" \
  --output_video "$OUTPUT" \
  --target_width 1920 \
  --target_height 1080 \
  --model_variant tiny \
  --device auto \
  --flashvsr_scale 2 \
  --resize_strategy two_step \
  --enable_tiling \
  --preserve_audio \
  --enable_interpolation \
  --target_fps 60

echo "Done: $OUTPUT"
