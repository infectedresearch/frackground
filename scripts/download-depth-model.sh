#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model_dir="${repo_root}/models"

mkdir -p "${model_dir}"

curl -L \
  --output "${model_dir}/dav2_small_fp16.onnx" \
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx"

printf 'Downloaded %s\n' "${model_dir}/dav2_small_fp16.onnx"
