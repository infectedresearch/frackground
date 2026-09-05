#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model_dir="${repo_root}/models"

mkdir -p "${model_dir}"

curl -L \
  --output "${model_dir}/MaskRCNN-12-int8.onnx" \
  "https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/mask-rcnn/model/MaskRCNN-12-int8.onnx"

printf 'Downloaded %s\n' "${model_dir}/MaskRCNN-12-int8.onnx"
