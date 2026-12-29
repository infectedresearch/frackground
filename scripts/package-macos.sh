#!/usr/bin/env bash
set -euo pipefail

version="${1:?Usage: package-macos.sh <version> <build_dir> <ort_lib_dir>}"
build_dir="${2:?Missing build_dir}"
ort_lib_dir="${3:?Missing ort_lib_dir}"

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dist_dir="${repo_root}/dist"
stage_root="${dist_dir}/macos-stage-${version}"
plugin_bundle="${stage_root}/frackground.plugin"
short_ver="${version#v}"

rm -rf "${stage_root}"
mkdir -p "${stage_root}" "${dist_dir}"

cmake --install "${build_dir}" --prefix "${stage_root}"

# Write bundle Info.plist
sed \
  -e "s/@FRACKGROUND_SHORT_VERSION@/${short_ver}/g" \
  -e "s/@FRACKGROUND_BUNDLE_VERSION@/0.1.0/g" \
  "${repo_root}/packaging/macos/Info.plist.in" \
  > "${plugin_bundle}/Contents/Info.plist"

# Bundle only the versioned ONNX Runtime dylib + SONAME symlink (avoid duplicating 47MB unversioned copy)
mkdir -p "${plugin_bundle}/Contents/Frameworks"
for f in "${ort_lib_dir}"/libonnxruntime.*.dylib; do
  cp -a "${f}" "${plugin_bundle}/Contents/Frameworks/"
done

# Bundle docs inside Resources
install -m 0644 \
  "${repo_root}/README.md" \
  "${repo_root}/RELEASE.md" \
  "${repo_root}/LICENSE" \
  "${repo_root}/THIRD_PARTY_NOTICES.md" \
  "${plugin_bundle}/Contents/Resources/"

plugin_bin="${plugin_bundle}/Contents/MacOS/frackground"

# Rewrite libonnxruntime load path to @loader_path/../Frameworks/
while IFS= read -r dep; do
  case "${dep}" in
    *libonnxruntime*.dylib)
      base="$(basename "${dep}")"
      install_name_tool -change "${dep}" "@loader_path/../Frameworks/${base}" "${plugin_bin}"
      ;;
  esac
done < <(otool -L "${plugin_bin}" | tail -n +2 | awk '{print $1}')

# Ensure bundled dylibs have clean @loader_path IDs
for dylib in "${plugin_bundle}/Contents/Frameworks"/libonnxruntime*.dylib; do
  if [[ ! -L "${dylib}" ]]; then
    base="$(basename "${dylib}")"
    install_name_tool -id "@loader_path/../Frameworks/${base}" "${dylib}"
  fi
done

echo "=== Linked libraries in frackground.plugin ==="
otool -L "${plugin_bin}"

# Fail build if any absolute runner/homebrew paths leaked in
if otool -L "${plugin_bin}" | tail -n +2 | awk '{print $1}' | grep -E '^/(Users|opt/homebrew|usr/local)/'; then
  echo "ERROR: Non-portable absolute library path found in ${plugin_bin}" >&2
  exit 1
fi

# Mandatory ad-hoc code signature for Apple Silicon arm64
codesign --force --deep --sign - "${plugin_bundle}"
codesign --verify --deep --strict "${plugin_bundle}"

# Build native macOS .pkg installer (installs into OBS Studio system plugins dir)
pkg_work="${dist_dir}/macos-pkg-${version}"
rm -rf "${pkg_work}"
mkdir -p "${pkg_work}"
cp "${repo_root}/LICENSE" "${pkg_work}/LICENSE"

pkgbuild \
  --root "${stage_root}" \
  --identifier "com.infectedresearch.frackground" \
  --version "${short_ver}" \
  --install-location "/Library/Application Support/obs-studio/plugins" \
  "${pkg_work}/frackground-component.pkg"

sed "s/@VERSION@/${version}/g" \
  "${repo_root}/packaging/macos/distribution.xml.in" \
  > "${pkg_work}/distribution.xml"

out_pkg="${dist_dir}/frackground-${version}-macos-arm64.pkg"
productbuild \
  --distribution "${pkg_work}/distribution.xml" \
  --resources "${pkg_work}" \
  --package-path "${pkg_work}" \
  "${out_pkg}"

printf 'Created %s\n' "${out_pkg}"
