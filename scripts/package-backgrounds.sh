#!/usr/bin/env bash
set -euo pipefail

version="${1:-v0.1.0-alpha.5}"
src_dir="${2:-${HOME}/Pictures/frackground-backgrounds}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dist_dir="${repo_root}/dist"
pack_name="frackground-backgrounds-${version}"
stage_dir="${dist_dir}/${pack_name}"
pack_root="${stage_dir}/frackground-backgrounds"

if [[ ! -d "${src_dir}" ]]; then
  printf 'Background directory not found: %s\n' "${src_dir}" >&2
  exit 1
fi

rm -rf "${stage_dir}"
mkdir -p "${pack_root}/animated" "${pack_root}/static"

# Curated animated loops (skip duplicate demo_split_light_lounge_f18.mp4 alias)
animated_files=(
  winter_night_train.mp4
  hotel_room_rainy_skyline.mp4
  pnw_sunroom_overcast.mp4
  late_night_diner_corner.mp4
  cabin_snowstorm_oil_lamp.mp4
  cozy_apartment_dusk_real.mp4
  fireside_jazz_study.mp4
  rainy_cafe_booth.mp4
  demo_split_light_lounge.mp4
)

static_files=(
  hotel_room_rainy_skyline.png
  pnw_sunroom_overcast.png
  late_night_diner_corner.png
  cozy_apartment_dusk_real.png
  demo_split_light_lounge.png
  alpine_cabin_dusk.png
  lofi_loft_studio.png
  mountain_golden_hour.png
  tokyo_rainy_night.png
)

for f in "${animated_files[@]}"; do
  if [[ ! -f "${src_dir}/${f}" ]]; then
    printf 'Missing animated background: %s\n' "${src_dir}/${f}" >&2
    exit 1
  fi
  install -m 0644 "${src_dir}/${f}" "${pack_root}/animated/${f}"
done

for f in "${static_files[@]}"; do
  if [[ ! -f "${src_dir}/${f}" ]]; then
    printf 'Missing static background: %s\n' "${src_dir}/${f}" >&2
    exit 1
  fi
  install -m 0644 "${src_dir}/${f}" "${pack_root}/static/${f}"
done

cat > "${pack_root}/README.txt" << 'EOF'
Frackground Optical f/1.8 Background Pack
=========================================

All scenes in this pack are graded with true Z-depth optical f/1.8 bokeh,
highlight halation, subtle lateral chromatic aberration, natural vignette,
and camera sensor grain to match real wide-aperture lenses in OBS Studio.

Animated loops (animated/*.mp4, 1080p @ 30fps, seamless 12s loops):
- winter_night_train.mp4      : Moving sleeper train cabin with scrolling twilight winter forest
- hotel_room_rainy_skyline.mp4: Late-night high-rise hotel room with refractive rain on glass
- pnw_sunroom_overcast.mp4    : Overcast Pacific Northwest home office with swaying firs
- late_night_diner_corner.mp4 : Quiet neighborhood diner/coffee bar booth with rainy wet street
- cabin_snowstorm_oil_lamp.mp4: Alpine log cabin with warm oil lamp bounce & snowy pines
- cozy_apartment_dusk_real.mp4: Candid dusk apartment room with swaying pines & soft snow
- fireside_jazz_study.mp4     : Rainy-night study with flickering hearth fire & glass raindrops
- rainy_cafe_booth.mp4        : Warm wood cafe booth overlooking a rainy city street
- demo_split_light_lounge.mp4 : Warm lamp + cool twilight window split-lighting showcase

Static stills (static/*.png, 1080p Z-depth f/1.8):
- Matching high-resolution stills + alpine_cabin_dusk, lofi_loft_studio,
  mountain_golden_hour, and tokyo_rainy_night.

How to use with Frackground in OBS Studio:
1. Add any file from animated/ as an OBS Media Source (enable "Loop"),
   or any file from static/ as an OBS Image source.
2. Place it directly below your camera source in the same OBS scene.
3. On your camera source's Frackground filter, keep "Match background lighting"
   enabled (~0.50-0.80) so Frackground automatically matches 3D directional
   light, cast shadows, and black-point contrast to the scene.
EOF

tar -C "${stage_dir}" -czf "${dist_dir}/${pack_name}.tar.gz" "frackground-backgrounds"
(cd "${stage_dir}" && zip -qr "${dist_dir}/${pack_name}.zip" "frackground-backgrounds")

printf 'Created %s\n' "${dist_dir}/${pack_name}.tar.gz"
printf 'Created %s\n' "${dist_dir}/${pack_name}.zip"
