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
find_package(Threads REQUIRED)

# Optional explicit SDK paths for cross-platform CI builds (Windows / macOS)
set(FRACKGROUND_OBS_INCLUDE_DIR "" CACHE PATH "Path to libobs headers")
set(FRACKGROUND_OBS_LIB "" CACHE FILEPATH "Path to libobs import lib or framework binary")
set(FRACKGROUND_ORT_INCLUDE_DIR "" CACHE PATH "Path to ONNX Runtime headers")
set(FRACKGROUND_ORT_LIB "" CACHE FILEPATH "Path to ONNX Runtime library")

if(FRACKGROUND_OBS_INCLUDE_DIR AND FRACKGROUND_OBS_LIB)
  set(OBS_INCLUDE_DIRS "${FRACKGROUND_OBS_INCLUDE_DIR}")
  set(OBS_LINK_LIBS "${FRACKGROUND_OBS_LIB}")
  set(OBS_LINK_DIRS "")
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(LIBOBS REQUIRED libobs)
  set(OBS_INCLUDE_DIRS /usr/include/obs ${LIBOBS_INCLUDE_DIRS})
  set(OBS_LINK_LIBS ${LIBOBS_LIBRARIES})
  set(OBS_LINK_DIRS ${LIBOBS_LIBRARY_DIRS})
endif()

if(FRACKGROUND_ORT_INCLUDE_DIR AND FRACKGROUND_ORT_LIB)
  set(ORT_INCLUDE_DIRS "${FRACKGROUND_ORT_INCLUDE_DIR}")
  set(ORT_LINK_LIB "${FRACKGROUND_ORT_LIB}")
else()
  find_library(ONNXRUNTIME_LIBRARY REQUIRED NAMES onnxruntime)
  set(ORT_INCLUDE_DIRS /usr/include/onnxruntime)
  set(ORT_LINK_LIB ${ONNXRUNTIME_LIBRARY})
endif()

set(FRACKGROUND_HAVE_DML OFF)
if(WIN32)
  foreach(_dir IN LISTS ORT_INCLUDE_DIRS)
    if(EXISTS "${_dir}/dml_provider_factory.h")
      set(FRACKGROUND_HAVE_DML ON)
    endif()
  endforeach()
endif()

add_library(frackground MODULE
  src/depth_worker.cpp
  src/fp16_convert.cpp
  src/inference_worker.cpp
  src/model_adapter.cpp
  src/onnx_backend.cpp
  src/plugin.cpp
)

if(MSVC)
  target_compile_options(frackground PRIVATE /W3 /EHsc /utf-8 /bigobj)
else()
  target_compile_options(frackground PRIVATE -Wall -Wextra)
endif()

if(FRACKGROUND_HAVE_DML)
  target_compile_definitions(frackground PRIVATE FRACKGROUND_HAVE_DML=1)
endif()

target_include_directories(frackground PRIVATE
  ${OBS_INCLUDE_DIRS}
  ${ORT_INCLUDE_DIRS}
)
if(OBS_LINK_DIRS)
  target_link_directories(frackground PRIVATE ${OBS_LINK_DIRS})
endif()
target_link_libraries(frackground PRIVATE ${OBS_LINK_LIBS} ${ORT_LINK_LIB} Threads::Threads)

set_target_properties(frackground PROPERTIES
  PREFIX ""
  OUTPUT_NAME "frackground"
)

if(APPLE)
  set_target_properties(frackground PROPERTIES
    SUFFIX ""
    BUILD_RPATH "@loader_path/../Frameworks;@executable_path/../Frameworks"
    INSTALL_RPATH "@loader_path/../Frameworks;@executable_path/../Frameworks"
  )
endif()

if(WIN32)
  install(TARGETS frackground
    RUNTIME DESTINATION "bin/64bit"
    LIBRARY DESTINATION "bin/64bit"
  )
  install(DIRECTORY data/
    DESTINATION "data"
  )
  foreach(_model rvm_mobilenetv3_fp16.onnx rvm_resnet50_fp16.onnx dav2_small_fp16.onnx MaskRCNN-12-int8.onnx)
    install(FILES "models/${_model}"
      OPTIONAL
      DESTINATION "data"
    )
  endforeach()
elseif(APPLE)
  install(TARGETS frackground
    LIBRARY DESTINATION "frackground.plugin/Contents/MacOS"
  )
  install(DIRECTORY data/
    DESTINATION "frackground.plugin/Contents/Resources"
  )
  foreach(_model rvm_mobilenetv3_fp16.onnx rvm_resnet50_fp16.onnx dav2_small_fp16.onnx MaskRCNN-12-int8.onnx)
    install(FILES "models/${_model}"
      OPTIONAL
      DESTINATION "frackground.plugin/Contents/Resources"
    )
  endforeach()
else()
  install(TARGETS frackground
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/obs-plugins"
  )
  install(DIRECTORY data/
    DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
  )
  foreach(_model rvm_mobilenetv3_fp16.onnx rvm_resnet50_fp16.onnx dav2_small_fp16.onnx MaskRCNN-12-int8.onnx)
    install(FILES "models/${_model}"
      OPTIONAL
      DESTINATION "${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/frackground"
    )
  endforeach()
endif()

add_executable(frackground-probe
  tools/probe_model.cpp
  src/fp16_convert.cpp
  src/model_adapter.cpp
  src/onnx_backend.cpp
)

if(MSVC)
  target_compile_options(frackground-probe PRIVATE /W3 /EHsc /utf-8)
else()
  target_compile_options(frackground-probe PRIVATE -Wall -Wextra)
endif()

if(FRACKGROUND_HAVE_DML)
  target_compile_definitions(frackground-probe PRIVATE FRACKGROUND_HAVE_DML=1)
endif()

target_include_directories(frackground-probe PRIVATE
  ${ORT_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(frackground-probe PRIVATE ${ORT_LINK_LIB} Threads::Threads)

option(FRACKGROUND_BUILD_E2E "Build real libobs end-to-end integration test" OFF)
if(FRACKGROUND_BUILD_E2E)
  add_executable(frackground-e2e tools/test_obs_e2e.cpp)
  if(MSVC)
    target_compile_options(frackground-e2e PRIVATE /W3 /EHsc /utf-8)
  else()
    target_compile_options(frackground-e2e PRIVATE -Wall -Wextra)
  endif()
  target_include_directories(frackground-e2e PRIVATE ${OBS_INCLUDE_DIRS})
  if(OBS_LINK_DIRS)
    target_link_directories(frackground-e2e PRIVATE ${OBS_LINK_DIRS})
  endif()
  target_link_libraries(frackground-e2e PRIVATE ${OBS_LINK_LIBS} Threads::Threads)
  if(APPLE)
    set_target_properties(frackground-e2e PROPERTIES
      BUILD_RPATH "@executable_path;@executable_path/../Frameworks"
    )
  endif()

  add_executable(frackground-webcam-qa tools/webcam_qa_matrix.cpp)
  if(MSVC)
    target_compile_options(frackground-webcam-qa PRIVATE /W3 /EHsc /utf-8)
  else()
    target_compile_options(frackground-webcam-qa PRIVATE -Wall -Wextra)
  endif()
  target_include_directories(frackground-webcam-qa PRIVATE ${OBS_INCLUDE_DIRS})
  if(OBS_LINK_DIRS)
    target_link_directories(frackground-webcam-qa PRIVATE ${OBS_LINK_DIRS})
  endif()
  target_link_libraries(frackground-webcam-qa PRIVATE ${OBS_LINK_LIBS} Threads::Threads)
  if(APPLE)
    set_target_properties(frackground-webcam-qa PROPERTIES
      BUILD_RPATH "@executable_path;@executable_path/../Frameworks"
    )
  endif()
endif()
