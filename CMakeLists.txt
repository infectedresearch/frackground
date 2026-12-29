cmake_minimum_required(VERSION 3.28)

project(frackground VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# An empty build type silently produces an -O0 build; per-frame CPU work in this
# plugin is far too hot for that.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

include(GNUInstallDirs)
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)

pkg_check_modules(LIBOBS REQUIRED libobs)
find_library(ONNXRUNTIME_LIBRARY REQUIRED NAMES onnxruntime)

add_library(frackground MODULE
  src/depth_worker.cpp
  src/fp16_convert.cpp
  src/inference_worker.cpp
  src/model_adapter.cpp
  src/onnx_backend.cpp
  src/plugin.cpp
)

target_compile_options(frackground PRIVATE -Wall -Wextra)
target_include_directories(frackground PRIVATE
  /usr/include/obs
  /usr/include/onnxruntime
  ${LIBOBS_INCLUDE_DIRS}
)
target_link_directories(frackground PRIVATE ${LIBOBS_LIBRARY_DIRS})
target_link_libraries(frackground PRIVATE ${LIBOBS_LIBRARIES} ${ONNXRUNTIME_LIBRARY} Threads::Threads)

set_target_properties(frackground PROPERTIES
  PREFIX ""
  OUTPUT_NAME "frackground"
)

install(TARGETS frackground
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/obs-plugins"
)

install(DIRECTORY data/
  DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
)

install(FILES models/rvm_mobilenetv3_fp16.onnx
  OPTIONAL
  DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
)

install(FILES models/rvm_resnet50_fp16.onnx
  OPTIONAL
  DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
)

install(FILES models/dav2_small_fp16.onnx
  OPTIONAL
  DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
)

install(FILES models/MaskRCNN-12-int8.onnx
  OPTIONAL
  DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
)

add_executable(frackground-probe
  tools/probe_model.cpp
  src/fp16_convert.cpp
  src/model_adapter.cpp
  src/onnx_backend.cpp
)

target_compile_options(frackground-probe PRIVATE -Wall -Wextra)
target_include_directories(frackground-probe PRIVATE
  /usr/include/onnxruntime
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(frackground-probe PRIVATE ${ONNXRUNTIME_LIBRARY} Threads::Threads)
