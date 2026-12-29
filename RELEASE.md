# Release Notes

## v0.1.0-alpha.6

Cross-platform alpha installers for **Windows x64 (DirectML)** and **macOS Apple Silicon (CoreML)** alongside **Linux x86_64 (CUDA)** and the **Optical f/1.8 Background Pack**.

### Windows x64 Installer (`frackground-v0.1.0-alpha.6-windows-x64-installer.exe`)
- Native Inno Setup `.exe` installer targeting OBS Studio's official `%ProgramData%\obs-studio\plugins\frackground\` directory (with built-in uninstaller and automatic OBS-running check).
- Bundles `Microsoft.ML.OnnxRuntime.DirectML` (`onnxruntime.dll` + `DirectML.dll`) so GPU acceleration works automatically on **NVIDIA, AMD, and Intel GPUs** with no CUDA install required.
- Full 3D PBR relighting, live 3D shadows, and GPU wall-plate hair solver verified end-to-end against Microsoft's `fxc.exe` D3D11 HLSL compiler and real `libobs-d3d11`.

### macOS Apple Silicon Installer (`frackground-v0.1.0-alpha.6-macos-arm64.pkg`)
- Native macOS `.pkg` installer deploying `frackground.plugin` into `/Library/Application Support/obs-studio/plugins/` with bundled `libonnxruntime` (`@loader_path/../Frameworks`) and ad-hoc Apple Silicon code signature.
- Uses **CoreML (`MLProgram`)** for both RVM human matting and Depth-Anything-V2 3D relighting, verified end-to-end inside real `OBS.app` (`libobs`) on Apple Silicon.
- *Alpha unsigned note*: Because the `.pkg` is not yet Apple-notarized, macOS users can right-click → **Open** (or **System Settings → Privacy & Security → Open Anyway**) to run the installer.

### Cross-Platform & CI Verification
- Direct FP16 tensor path on DirectML/CoreML avoiding unnecessary `f16 → f32 → f16` round-trips.
- UTF-8 → UTF-16 Windows path handling for ONNX model loading and Windows `nvml.dll` GPU load reporting.
- Automated GitHub Actions CI building, running the actual `.exe`/`.pkg` installers, and passing live `libobs` E2E tests on every release.

## v0.1.0-alpha.5

Real-time 3D PBR spatial relighting, live 3D shadows, zero-NN GPU wall-plate hair solver, 0-skip frame pacing, and companion f/1.8 background pack.

### 3D PBR Relighting & Shadows
- Bundle `dav2_small_fp16.onnx` (`Depth-Anything-V2-Small`, 20 Hz CUDA depth & surface normals) for per-pixel 3D spatial relighting under the **`Match background lighting`** slider.
- Per-pixel 3D spatial light vectors with steep inverse-square falloff, perceptual exponential shadow-side contrast, spherical-harmonic de-lighting, backlit hair rim glow, and GPU temporal EMA stabilization.
- Real-time 3D ray-marched self-shadowing across face/shoulders plus live soft cast shadow projected onto the background wall away from dominant room lights.
- Automatic black-point and dynamic contrast matching so dark clothing aligns with the background scene's contrast floor without lifting blacks.

### Hair Edge Solver & Motion Quality
- Zero-NN GPU Auto-Learned Wall-Plate Hair Solver (`UpdatePlate` at 640×360 with 4-neighbor inward wall diffusion) solving `C = αF + (1−α)B` strictly on semi-transparent hair fringe (`α < 0.965`) so specular highlights on skin and glasses remain untouched.
- RVM neural foreground (`fgr`) decontamination paired with inward-only `Edge softness` and zero-blocking frame-sync ring buffer to eliminate motion trails and white hair outlines.

### Performance & Reliability
- Pre-allocated frame/inference buffer pools to eliminate per-frame `mmap`/`munmap` page-fault storms.
- 20× fewer `PSDraw` texture fetches via pre-diffused wall plate plus non-blocking CUDA streams (`do_copy_in_default_stream = 0`), maintaining smooth 30/60 fps OBS render pacing with zero ongoing skipped frames.
- Hook OBS `"enable"` signal so disabled Frackground filters skip CUDA model loads completely.

### Companion Release Asset: Optical f/1.8 Background Pack
Shipped separately as `frackground-backgrounds-v0.1.0-alpha.5.tar.gz` (and `.zip`) to keep the source repository lightweight:
- **9 seamless 1080p30 animated loops** + **9 matching static PNGs** graded with true Depth-Anything-V2 Z-depth optical f/1.8 bokeh, highlight halation, subtle lateral CA, natural vignette, and camera sensor grain.
- Real physical motion only: perspective-mapped moving sleeper train (`winter_night_train.mp4`), refractive glass raindrops & wet-street reflection shimmer (`hotel_room_rainy_skyline.mp4`, `late_night_diner_corner.mp4`, `rainy_cafe_booth.mp4`, `fireside_jazz_study.mp4`), turbulent fireplace/oil-lamp displacement & multiplicative room bounce (`cabin_snowstorm_oil_lamp.mp4`, `fireside_jazz_study.mp4`), and organic exterior tree wind-sway (`pnw_sunroom_overcast.mp4`, `cozy_apartment_dusk_real.mp4`, `cabin_snowstorm_oil_lamp.mp4`).
- Add any `.mp4` as an OBS **Media Source** (enable **Loop**) directly behind your Frackground camera source and Frackground's 3D relighting locks on automatically.

## v0.1.0-alpha.4

Fix 60fps OBS render lag and add automatic background lighting matching.

- Fix `filter_video` holding `libobs`'s `filter_mutex` during inference, eliminating render-thread stalls and skipped frames at 60 fps.
- Add automatic background detection in the active OBS scene (`video_tick` scene scan) with a single **`Match background lighting`** slider (`0.00–1.00`) applying filmic exposure harmony, smooth directional ambient color tint, shadow black-floor matching, and bright-only optical light wrap.

## v0.1.0-alpha.3

Realtime NVIDIA path for human matting, with upright video fix, clean hair/fur edges, zero-lag motion tracking, honest GPU status, and automatic resolution step-down.

- Fix upside-down video output in `frackground.effect` and honor `obs_source_frame::flip` for raw camera sources.
- Remove the `hold_foreground` + `dilate_separable` feedback loop that created a smoky aura around subjects and slow background trails when moving.
- Bundle `rvm_resnet50_fp16.onnx` (`High (ResNet50)` quality option alongside `Fast (MobileNetV3)`) for dramatically cleaner hats, glasses, and bright-background subjects, paired with GPU-side edge spill suppression and clean alpha floor/ceiling suppression.
- Fast multithreaded NV12 and BGR3 -> FP16 paths off the OBS video thread, CUDA IoBinding (4x lighter R8 matte readback), and 1:1 frame-matte sync on fast CUDA GPUs so fast head/hand movement stays locked to the mask.
- Default 720p matte; drops toward 540p/360p/288p only under sustained load and automatically steps back up to 720p when GPU headroom returns.
- Filter status shows GPU/CPU, quality tier, and GPU load. CPU is not realtime.
- Work around Arch onnxruntime-cuda missing cuDNN `NEEDED` so CUDA does not silently fall back.
- Rebuild after onnxruntime upgrades (`VERS_*` symbol nodes).

Realtime use needs `onnxruntime-cuda`. CPU still loads for testing.

## v0.1.0-alpha.2

Rename primary resource identity to Frackground for OBS Forum policy compliance.

### Scope

- Linux x86_64 OBS Studio filter plugin.
- Background removal / auto greenscreen with transparent output.
- ONNX Runtime inference using the bundled RobustVideoMatting MobileNetV3 FP16 model.
- Optional ONNX Runtime Mask R-CNN instance segmentation using the bundled Mask R-CNN INT8 model for dog mode.
- CUDA preference with CPU fallback.
- Windows and macOS support are WIP.

### Artifact Install

Extract the release archive into your home directory:

```sh
tar -xzf frackground-v0.1.0-alpha.6-linux-x86_64.tar.gz -C ~/.local --strip-components=1
```

Then restart OBS and add `Frackground Background Removal` as a filter on a video source.

### Expected Archive Layout

```text
frackground/
├── lib/obs-plugins/frackground.so
└── share/obs/obs-plugins/frackground/
    ├── frackground.effect
    ├── locale/en-US.ini
    ├── dav2_small_fp16.onnx
    ├── MaskRCNN-12-int8.onnx
    ├── rvm_mobilenetv3_fp16.onnx
    └── rvm_resnet50_fp16.onnx
```

### Test Checklist

- Clean configure and build with CMake.
- Run `frackground-probe models/rvm_mobilenetv3_fp16.onnx`.
- Run `frackground-probe models/MaskRCNN-12-int8.onnx maskrcnn cpu`.
- Install locally and verify OBS lists `Frackground Background Removal`.
- Test with a V4L2 camera source.
- Test with a media source that provides raw frames.
- Toggle debug mask preview.
- Verify CUDA path when available and CPU fallback when CUDA is unavailable.

### Known Limitations

- Alpha release; OBS/libobs and ONNX Runtime ABI compatibility are distro-sensitive.
- The Linux binary artifact is not a universal package.
- CPU inference is expected to be slow for real-time use.
- RVM human matting and Mask R-CNN dog instance segmentation ONNX models are supported; arbitrary ONNX segmentation models still need dedicated adapters.
- Dog mode produces instance masks rather than high-detail alpha mattes, so fur/edge quality can be harder than RVM human matting.
- GPU-rendered sources that do not provide raw frames are not considered supported in this alpha.
- Users upgrading from pre-release `obs-frackround` builds must re-add the OBS filter because the filter ID changed.
