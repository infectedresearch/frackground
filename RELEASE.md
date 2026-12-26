# Release Notes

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
tar -xzf frackground-v0.1.0-alpha.4-linux-x86_64.tar.gz -C ~/.local --strip-components=1
```

Then restart OBS and add `Frackground Background Removal` as a filter on a video source.

### Expected Archive Layout

```text
frackground/
├── lib/obs-plugins/frackground.so
└── share/obs/obs-plugins/frackground/
    ├── frackground.effect
    ├── locale/en-US.ini
    ├── MaskRCNN-12-int8.onnx
    └── rvm_mobilenetv3_fp16.onnx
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
