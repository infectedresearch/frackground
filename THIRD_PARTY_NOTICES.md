# Third-Party Notices

## RobustVideoMatting Models

This project can bundle `rvm_mobilenetv3_fp16.onnx` and `rvm_resnet50_fp16.onnx`, the MobileNetV3 and ResNet50 FP16 ONNX models from RobustVideoMatting.

- Project: RobustVideoMatting
- Author: Peter Lin and contributors
- Source: https://github.com/PeterL1n/RobustVideoMatting
- Model release: https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0
- License: GPL-3.0

The model license is compatible with this project's GPL-3.0-or-later licensing. When distributing a binary artifact with the model, provide this notice and source links.

## Depth Anything V2 Small Model

This project can bundle `dav2_small_fp16.onnx`, the Depth-Anything-V2-Small FP16 ONNX model used for real-time 3D depth/normal estimation and PBR scene relighting.

- Project: Depth Anything V2
- Source: https://github.com/DepthAnything/Depth-Anything-V2
- ONNX export: https://huggingface.co/onnx-community/depth-anything-v2-small
- License: Apache-2.0

The Apache-2.0 license is compatible with GPL-3.0-or-later.

## ONNX Model Zoo Mask R-CNN Model

This project can bundle `MaskRCNN-12-int8.onnx`, the Mask R-CNN R-50-FPN INT8 instance segmentation model from the ONNX Model Zoo.

- Project: ONNX Model Zoo
- Source: https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/mask-rcnn
- Model: https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/mask-rcnn/model/MaskRCNN-12-int8.onnx
- License: MIT

The model provides COCO-style instance segmentation classes, including `dog`, `cat`, and `person`.

## ONNX Runtime

This project links against ONNX Runtime at build/runtime.

- Project: ONNX Runtime
- Source: https://github.com/microsoft/onnxruntime
- License: MIT

The release artifact currently does not bundle ONNX Runtime libraries. Users need a compatible ONNX Runtime installation on their system.

## OBS Studio

This project is an OBS Studio plugin and links against libobs.

- Project: OBS Studio
- Source: https://github.com/obsproject/obs-studio
- License: GPL-2.0-or-later
