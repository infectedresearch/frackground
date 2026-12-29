# Frackground

Frackground is a Linux-first OBS Studio filter plugin for high-quality background removal, auto greenscreen, and transparent background output.

It uses ONNX Runtime with an RVM-style video matting model for human matting. Realtime use needs NVIDIA CUDA. CPU still loads for testing but will not keep up with a live camera.

## Demo

![Frackground background removal demo](docs/media/demo.gif)

Frackground tracks head movement while preserving hair and face detail. A higher-quality MP4 version is available at [`docs/media/demo.mp4`](docs/media/demo.mp4).

## Features

- OBS video filter for person/background separation with RVM ResNet50 / MobileNetV3 matting.
- Real-time 3D PBR spatial relighting (`Depth-Anything-V2-Small`) with ray-marched self-shadowing, cast background wall shadows, black-point/contrast matching, and automatic OBS scene background detection.
- Zero-NN GPU auto-learned wall-plate hair edge solver (`C = αF + (1−α)B`) that removes white/bright wall fringe around fine hair while preserving specular highlights on skin and glasses.
- Dog mode using bundled Mask R-CNN instance segmentation.
- Transparent output for compositing over any OBS scene.
- Auto greenscreen-style background removal without a physical green screen.
- ONNX Runtime backend with non-blocking CUDA streams and automatic resolution step-down under sustained load.
- Async worker threads with pre-allocated buffer pools so model loading and inference do not stall OBS rendering.
- Raw frame path for common camera/media formats.
- Debug mask preview for tuning.

## Community

- Fracktron: https://fracktron.com/about/
- Phone as an OBS camera: https://fracktron.com/camera/
- Setup guide: https://fracktron.com/guides/phone-camera-for-obs/
- Developers: https://fracktron.com/developers/
- Discord: https://discord.gg/VgyvqkQntp
- Twitch: https://twitch.tv/infectedresearch

## Status

This project is alpha-quality but usable for testing. Linux is the primary target. The binary artifact is expected to be compatible only with similar OBS/libobs and ONNX Runtime versions to the build host.

## Platform Support

- **Linux x86_64**: alpha, actively tested (NVIDIA CUDA).
- **Windows x64**: alpha installer (`DirectML` — NVIDIA, AMD, and Intel GPUs).
- **macOS Apple Silicon (`arm64`)**: alpha `.pkg` installer (`CoreML`).

## Install

### Windows (x64 Installer)
1. Download `frackground-<version>-windows-x64-installer.exe` from the [Releases](https://github.com/infectedresearch/obs-frackground/releases) page and run it. *(For unsigned alpha builds, click **More info → Run anyway** on Windows SmartScreen.)*
2. Restart OBS Studio, right-click your camera source → **Filters** → **`+`** → **`Frackground Background Removal`**.
3. GPU acceleration uses **DirectML** automatically on NVIDIA, AMD, and Intel GPUs.

### macOS (Apple Silicon `.pkg` Installer)
1. Download `frackground-<version>-macos-arm64.pkg` from the [Releases](https://github.com/infectedresearch/obs-frackground/releases) page.
2. Right-click the `.pkg` → **Open** (or allow via **System Settings → Privacy & Security → Open Anyway** for unsigned alpha builds) and complete the installer.
3. Restart OBS Studio, right-click your camera source → **Filters** → **`+`** → **`Frackground Background Removal`**.
4. GPU / Neural Engine acceleration uses **CoreML** automatically on Apple Silicon.

## Requirements

- Linux x86_64.
- OBS Studio with development headers for building.
- ONNX Runtime C/C++ library and headers.
- Optional: ONNX Runtime CUDA execution provider and a working NVIDIA CUDA stack.
- CMake 3.28 or newer.
- C++20 compiler.

On Arch-style systems the runtime dependency currently resolves as `libonnxruntime.so.1`. Other distributions may package ONNX Runtime differently.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

## Download Model

```sh
bash scripts/download-rvm-models.sh
bash scripts/download-depth-model.sh
bash scripts/download-maskrcnn-models.sh
```

This downloads the RobustVideoMatting FP16 ONNX models (`rvm_resnet50_fp16.onnx` for High quality and `rvm_mobilenetv3_fp16.onnx` for Fast), the Depth-Anything-V2-Small FP16 ONNX model (`dav2_small_fp16.onnx` for 3D PBR relighting and shadows), and the Mask R-CNN INT8 ONNX model into `models/`. If present, the models are installed beside the plugin and selected internally by the Human/Dog subject and Quality settings. Release packaging downloads all models before staging the artifact so they are bundled with the installed plugin.

## Local Install

### Arch Linux / AUR

Install an ONNX Runtime provider, then install Frackground from AUR:

```sh
sudo pacman -S obs-studio onnxruntime-cuda
yay -S frackground
```

Realtime matting needs `onnxruntime-cuda` (or another ONNX Runtime build with the CUDA execution provider). `onnxruntime-cpu` is only for smoke tests; the filter will warn and drop to a tiny matte if CUDA is not active.

After an `onnxruntime` upgrade, rebuild this plugin. Some distro CUDA builds also need cuDNN visible at load time; the plugin preloads it when it can.

AUR package: https://aur.archlinux.org/packages/frackground

### Manual Build

```sh
cmake --install build --prefix ~/.local
```

Restart OBS, add the `Frackground Background Removal` filter to a video source, and select or confirm the `Matting model (.onnx)` path.

## Ready-To-Test Defaults

- Models: `rvm_resnet50_fp16.onnx` (`High`), `rvm_mobilenetv3_fp16.onnx` (`Fast`), and `dav2_small_fp16.onnx` (3D PBR relighting & shadows) installed beside the plugin.
- Dog segmentation model: `MaskRCNN-12-int8.onnx` installed beside the plugin.
- Subject: `Human` by default; switch to `Dog` for dog masks.
- Quality: `High (ResNet50)` by default (switch to `Fast (MobileNetV3)` on mid-range GPUs).
- Backend: prefer CUDA, fall back to CPU if CUDA is unavailable.
- Edge softness: `0.08`.
- Match background lighting: `0.50` (auto-detects the visible background behind your camera; set to `0.0` to disable).
- Debug view: off.

Dog mode is instance-segmentation based rather than true video matting. It should preserve dog-shaped foregrounds better than coarse semantic segmentation, but fur/edge quality is still expected to be harder than RVM human hair/face matting.

## Supported Frame Paths

The raw frame path supports these OBS video formats:

- `RGBA`
- `BGRA`
- `BGRX`
- `BGR3`
- `NV12`
- `I420`
- `I40A`
- `I422`
- `YUY2`
- `UYVY`
- `YVYU`

GPU-rendered sources that do not provide raw frames need additional testing and render-path wiring before they are considered supported in release artifacts.

## Packaging

Create a local Linux release artifact with:

```sh
bash scripts/package-linux.sh
```

The artifact is written to `dist/` and uses OBS's expected user install layout.

## Curated Optical f/1.8 Background Pack

Releases also ship a companion background pack (`frackground-backgrounds-<version>.tar.gz` / `.zip`) containing 9 seamless 1080p30 animated loops and 9 matching static stills graded with true Z-depth optical f/1.8 bokeh and real physical motion (moving sleeper train, refractive glass raindrops, warm fire/oil-lamp bounce, and exterior tree wind-sway).

To use in OBS:
1. Extract the background pack to a folder (e.g. `~/Pictures/frackground-backgrounds/`).
2. Add any `.mp4` as an OBS **Media Source** (check **Loop**) or any `.png` as an **Image** source directly below your camera source in the scene.
3. Keep **`Match background lighting`** enabled on your Frackground filter — Frackground automatically detects the visible background source behind your camera and matches 3D directional lighting, shadows, and contrast.

## Troubleshooting

- If OBS does not show the filter, confirm `frackground.so` is in `~/.local/lib/obs-plugins/` and restart OBS.
- If the filter loads but no matte appears, check the `Runtime status` field and OBS logs for model load or inference errors.
- If CUDA is unavailable, the plugin should fall back to CPU. CPU inference may be too slow for real-time use.
- If the model path is empty, install or download the selected model and select it in the filter settings.
- If you upgraded from a pre-release `obs-frackround` build, remove and re-add the filter because the OBS filter ID changed to `obs_frackground_filter`.

## License

GPL-3.0-or-later. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
