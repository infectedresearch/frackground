#!/usr/bin/env bash
set -euo pipefail

version="${1:-v0.1.0-alpha.4}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${repo_root}/build-release"
dist_dir="${repo_root}/dist"
package_name="frackground-${version}-linux-x86_64"
stage_dir="${dist_dir}/${package_name}"
package_root="${stage_dir}/frackground"
model_path="${repo_root}/models/rvm_mobilenetv3_fp16.onnx"
resnet50_model_path="${repo_root}/models/rvm_resnet50_fp16.onnx"
depth_model_path="${repo_root}/models/dav2_small_fp16.onnx"
maskrcnn_model_path="${repo_root}/models/MaskRCNN-12-int8.onnx"

if [[ ! -f "${model_path}" || ! -f "${resnet50_model_path}" ]]; then
  bash "${repo_root}/scripts/download-rvm-models.sh"
fi

if [[ ! -f "${depth_model_path}" ]]; then
  bash "${repo_root}/scripts/download-depth-model.sh"
fi

if [[ ! -f "${maskrcnn_model_path}" ]]; then
  bash "${repo_root}/scripts/download-maskrcnn-models.sh"
fi

cmake -S "${repo_root}" -B "${build_dir}" -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "${build_dir}"

rm -rf "${stage_dir}"
mkdir -p "${package_root}"

cmake --install "${build_dir}" --prefix "${package_root}"

mkdir -p "${package_root}/share/doc/frackground"
install -m 0644 \
  "${repo_root}/README.md" \
  "${repo_root}/RELEASE.md" \
  "${repo_root}/LICENSE" \
  "${repo_root}/THIRD_PARTY_NOTICES.md" \
  "${package_root}/share/doc/frackground/"

tar -C "${stage_dir}" -czf "${dist_dir}/${package_name}.tar.gz" "frackground"

printf 'Created %s\n' "${dist_dir}/${package_name}.tar.gz"
