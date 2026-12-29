/*
 * SPDX-FileCopyrightText: 2026 frackground contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "onnx_backend.hpp"
#include "fp16_convert.hpp"

#include <onnxruntime_cxx_api.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(FRACKGROUND_HAVE_DML)
#include <dml_provider_factory.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace {

#if defined(_WIN32)
std::wstring to_ort_path(const std::string &utf8)
{
    if (utf8.empty())
        return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0)
        return std::wstring(utf8.begin(), utf8.end());
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), needed);
    return wide;
}

std::filesystem::path fs_path_from_utf8(const std::string &utf8)
{
    return std::filesystem::path(to_ort_path(utf8));
}
#else
const std::string &to_ort_path(const std::string &utf8)
{
    return utf8;
}

std::filesystem::path fs_path_from_utf8(const std::string &utf8)
{
    return std::filesystem::path(utf8);
}
#endif

std::string shape_to_string(const std::vector<int64_t> &shape)
{
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0)
            out << "x";
        out << (shape[i] < 0 ? "?" : std::to_string(shape[i]));
    }
    out << "]";
    return out.str();
}

std::string describe_session(const Ort::Session &session)
{
    Ort::AllocatorWithDefaultOptions allocator;
    std::ostringstream out;

    out << " inputs=";
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        if (i > 0)
            out << ",";
        auto name = session.GetInputNameAllocated(i, allocator);
        auto type_info = session.GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        out << name.get() << shape_to_string(tensor_info.GetShape());
    }

    out << " outputs=";
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        if (i > 0)
            out << ",";
        auto name = session.GetOutputNameAllocated(i, allocator);
        auto type_info = session.GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        out << name.get() << shape_to_string(tensor_info.GetShape());
    }

    return out.str();
}

OnnxModelMetadata collect_metadata(const Ort::Session &session)
{
    Ort::AllocatorWithDefaultOptions allocator;
    OnnxModelMetadata metadata;

    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        auto type_info = session.GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        metadata.inputs.push_back({name.get(), tensor_info.GetShape(), static_cast<int>(tensor_info.GetElementType())});
    }

    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        auto type_info = session.GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        metadata.outputs.push_back({name.get(), tensor_info.GetShape(), static_cast<int>(tensor_info.GetElementType())});
    }

    return metadata;
}

// Some distro builds of onnxruntime's CUDA provider (e.g. Arch onnxruntime-cuda)
// do not record a NEEDED entry for cuDNN, so the provider fails to dlopen with an
// undefined cuDNN symbol and onnxruntime silently falls back to CPU. Loading cuDNN
// into the global symbol scope first lets those symbols resolve.
void preload_cudnn_symbols()
{
#if defined(__linux__)
    static const bool loaded = [] {
        const char *candidates[] = {"libcudnn.so.9", "libcudnn.so", "libcudnn.so.8"};
        for (const char *name : candidates) {
            if (dlopen(name, RTLD_NOW | RTLD_GLOBAL))
                return true;
        }
        return false;
    }();
    (void)loaded;
#endif
}

const OnnxTensorInfo *find_tensor(const std::vector<OnnxTensorInfo> &tensors, const std::string &name)
{
    const auto it = std::ranges::find_if(tensors, [&name](const OnnxTensorInfo &tensor) { return tensor.name == name; });
    return it == tensors.end() ? nullptr : &*it;
}

const OnnxTensorInfo *find_rank4_rgb_tensor(const std::vector<OnnxTensorInfo> &tensors)
{
    const auto it = std::ranges::find_if(tensors, [](const OnnxTensorInfo &tensor) {
        return tensor.shape.size() == 4 && (tensor.shape[1] == 3 || tensor.shape[1] == -1);
    });
    return it == tensors.end() ? nullptr : &*it;
}

const OnnxTensorInfo *find_rank3_chw_tensor(const std::vector<OnnxTensorInfo> &tensors)
{
    const auto it = std::ranges::find_if(tensors, [](const OnnxTensorInfo &tensor) {
        return tensor.shape.size() == 3 && (tensor.shape[0] == 3 || tensor.shape[0] == -1);
    });
    return it == tensors.end() ? nullptr : &*it;
}

const OnnxTensorInfo *find_fcn_output_tensor(const std::vector<OnnxTensorInfo> &tensors)
{
    if (const auto *output = find_tensor(tensors, "out"))
        return output;

    const auto it = std::ranges::find_if(tensors, [](const OnnxTensorInfo &tensor) {
        return tensor.shape.size() == 4 && (tensor.shape[1] == 21 || tensor.shape[1] == -1);
    });
    return it == tensors.end() ? nullptr : &*it;
}

int round_up_to_multiple(int value, int multiple)
{
    return ((value + multiple - 1) / multiple) * multiple;
}

float sample_bilinear_28(const std::vector<float> &mask, size_t mask_offset, float x, float y)
{
    x = std::clamp(x, 0.0f, 27.0f);
    y = std::clamp(y, 0.0f, 27.0f);

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, 27);
    const int y1 = std::min(y0 + 1, 27);
    const float wx = x - static_cast<float>(x0);
    const float wy = y - static_cast<float>(y0);

    const float top = mask[mask_offset + static_cast<size_t>(y0 * 28 + x0)] * (1.0f - wx) +
                      mask[mask_offset + static_cast<size_t>(y0 * 28 + x1)] * wx;
    const float bottom = mask[mask_offset + static_cast<size_t>(y1 * 28 + x0)] * (1.0f - wx) +
                         mask[mask_offset + static_cast<size_t>(y1 * 28 + x1)] * wx;
    return top * (1.0f - wy) + bottom * wy;
}

void expand_and_feather_mask(std::vector<float> &alpha, int width, int height, int expand_pixels)
{
    if (alpha.empty() || width <= 0 || height <= 0)
        return;

    const int radius = std::clamp(expand_pixels, 0, 8);
    if (radius > 0) {
        std::vector<float> expanded(alpha.size(), 0.0f);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float value = 0.0f;
                for (int yy = std::max(0, y - radius); yy <= std::min(height - 1, y + radius); ++yy) {
                    for (int xx = std::max(0, x - radius); xx <= std::min(width - 1, x + radius); ++xx) {
                        value = std::max(value, alpha[static_cast<size_t>(yy * width + xx)]);
                    }
                }
                expanded[static_cast<size_t>(y * width + x)] = value;
            }
        }
        alpha = std::move(expanded);
    }

    std::vector<float> blurred(alpha.size(), 0.0f);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            int count = 0;
            for (int yy = std::max(0, y - 1); yy <= std::min(height - 1, y + 1); ++yy) {
                for (int xx = std::max(0, x - 1); xx <= std::min(width - 1, x + 1); ++xx) {
                    sum += alpha[static_cast<size_t>(yy * width + xx)];
                    ++count;
                }
            }
            blurred[static_cast<size_t>(y * width + x)] = count > 0 ? sum / static_cast<float>(count) : 0.0f;
        }
    }
    alpha = std::move(blurred);
}

bool copy_float_tensor(const Ort::Value &value, std::vector<float> &output, std::string &error)
{
    auto info = value.GetTensorTypeAndShapeInfo();
    const size_t count = info.GetElementCount();
    output.resize(count);

    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const auto *data = value.GetTensorData<float>();
        std::copy(data, data + count, output.begin());
        return true;
    }

    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto *data = value.GetTensorData<Ort::Float16_t>();
        for (size_t i = 0; i < count; ++i)
            output[i] = static_cast<float>(data[i]);
        return true;
    }

    error = "Expected FP16/FP32 tensor";
    return false;
}

bool copy_integer_tensor(const Ort::Value &value, std::vector<int64_t> &output, std::string &error)
{
    auto info = value.GetTensorTypeAndShapeInfo();
    const size_t count = info.GetElementCount();
    output.resize(count);

    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        const auto *data = value.GetTensorData<int64_t>();
        std::copy(data, data + count, output.begin());
        return true;
    }

    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        const auto *data = value.GetTensorData<int32_t>();
        for (size_t i = 0; i < count; ++i)
            output[i] = data[i];
        return true;
    }

    error = "Expected INT32/INT64 tensor";
    return false;
}

} // namespace

class OnnxBackend::Impl {
public:
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "frackground"};
    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::IoBinding> binding;
    std::vector<Ort::Value> bound_outputs;
    int bound_pha_index = -1;
    std::array<int, 4> bound_rec_indices{-1, -1, -1, -1};
    std::vector<uint16_t> src_fp16_bits;
    uint16_t rec_zero[4] = {0, 0, 0, 0};
    bool use_cuda = false;
    bool use_gpu = false;
    std::string active_provider = "CPU";
    std::array<std::vector<float>, 4> rec_fp32;
    std::array<std::vector<Ort::Float16_t>, 4> rec_fp16;
    std::array<std::vector<int64_t>, 4> rec_shapes;

    bool run_rvm_bound(const uint16_t *src_fp16, size_t count, int width, int height, float downsample_ratio,
                       MatteFrameResult &result, std::string &error);
};

// FP16 RVM on CUDA: recurrent state tensors stay resident on the GPU between
// frames via IoBinding; only src is uploaded and pha downloaded each frame.
bool OnnxBackend::Impl::run_rvm_bound(const uint16_t *src_fp16, size_t count, int width, int height,
                                      float downsample_ratio, MatteFrameResult &result, std::string &error)
{
    try {
        Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::MemoryInfo cpu_out_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        Ort::MemoryInfo cuda_info{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};

        const std::array<int64_t, 4> src_shape{1, 3, height, width};
        const std::array<int64_t, 4> rec_shape{1, 1, 1, 1};
        const std::array<int64_t, 1> ratio_shape{1};
        float ratio = downsample_ratio;

        Ort::Value src_value = Ort::Value::CreateTensor(cpu_info, const_cast<uint16_t *>(src_fp16),
                                                        count * sizeof(uint16_t), src_shape.data(), src_shape.size(),
                                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        Ort::Value ratio_value = Ort::Value::CreateTensor<float>(cpu_info, &ratio, 1, ratio_shape.data(), 1);

        if (!binding)
            binding = std::make_unique<Ort::IoBinding>(*session);
        binding->ClearBoundInputs();
        binding->ClearBoundOutputs();

        binding->BindInput("src", src_value);

        std::vector<Ort::Value> initial_recs;
        static const char *rec_input_names[4] = {"r1i", "r2i", "r3i", "r4i"};
        const bool first_frame = bound_outputs.empty() || bound_pha_index < 0;
        if (first_frame) {
            initial_recs.reserve(4);
            for (int i = 0; i < 4; ++i) {
                initial_recs.push_back(Ort::Value::CreateTensor(cpu_info, &rec_zero[i], sizeof(uint16_t),
                                                                rec_shape.data(), rec_shape.size(),
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
                binding->BindInput(rec_input_names[i], initial_recs.back());
            }
        } else {
            for (int i = 0; i < 4; ++i)
                binding->BindInput(rec_input_names[i], bound_outputs[static_cast<size_t>(bound_rec_indices[i])]);
        }

        binding->BindInput("downsample_ratio", ratio_value);
        binding->BindOutput("fgr", cuda_info);
        binding->BindOutput("pha", cpu_out_info);
        binding->BindOutput("r1o", cuda_info);
        binding->BindOutput("r2o", cuda_info);
        binding->BindOutput("r3o", cuda_info);
        binding->BindOutput("r4o", cuda_info);

        session->Run(Ort::RunOptions{nullptr}, *binding);

        std::vector<std::string> names = binding->GetOutputNames();
        std::vector<Ort::Value> outputs = binding->GetOutputValues();
        int pha_index = -1;
        std::array<int, 4> rec_indices{-1, -1, -1, -1};
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "pha")
                pha_index = static_cast<int>(i);
            else if (names[i] == "r1o")
                rec_indices[0] = static_cast<int>(i);
            else if (names[i] == "r2o")
                rec_indices[1] = static_cast<int>(i);
            else if (names[i] == "r3o")
                rec_indices[2] = static_cast<int>(i);
            else if (names[i] == "r4o")
                rec_indices[3] = static_cast<int>(i);
        }
        if (pha_index < 0 || rec_indices[0] < 0 || rec_indices[1] < 0 || rec_indices[2] < 0 || rec_indices[3] < 0) {
            error = "RVM bound outputs missing expected names";
            bound_outputs.clear();
            bound_pha_index = -1;
            return false;
        }

        auto alpha_info = outputs[static_cast<size_t>(pha_index)].GetTensorTypeAndShapeInfo();
        const auto alpha_shape = alpha_info.GetShape();
        if (alpha_shape.size() != 4 || alpha_shape[2] <= 0 || alpha_shape[3] <= 0) {
            error = "RVM alpha output has unexpected shape";
            bound_outputs.clear();
            bound_pha_index = -1;
            return false;
        }

        result.width = static_cast<int>(alpha_shape[3]);
        result.height = static_cast<int>(alpha_shape[2]);
        const size_t alpha_values = static_cast<size_t>(result.width) * static_cast<size_t>(result.height);
        result.alpha_u8.resize(alpha_values);
        result.is_rgba = false;
        pack_pha_f16_to_u8(outputs[static_cast<size_t>(pha_index)].GetTensorData<uint16_t>(), result.width,
                           result.height, result.alpha_u8.data());

        bound_outputs = std::move(outputs);
        bound_pha_index = pha_index;
        bound_rec_indices = rec_indices;
        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        bound_outputs.clear();
        bound_pha_index = -1;
        return false;
    }
}

OnnxBackend::OnnxBackend()
    : impl_(std::make_unique<Impl>())
{
    providers_ = Ort::GetAvailableProviders();
    cuda_available_ = std::find(providers_.begin(), providers_.end(), "CUDAExecutionProvider") != providers_.end();
    dml_available_ = std::find(providers_.begin(), providers_.end(), "DmlExecutionProvider") != providers_.end();
    coreml_available_ = std::find(providers_.begin(), providers_.end(), "CoreMLExecutionProvider") != providers_.end();
    migraphx_available_ = std::find(providers_.begin(), providers_.end(), "MIGraphXExecutionProvider") != providers_.end();
    if (cuda_available_)
        status_ = "ONNX Runtime ready; CUDA provider available";
    else if (dml_available_)
        status_ = "ONNX Runtime ready; DirectML provider available";
    else if (coreml_available_)
        status_ = "ONNX Runtime ready; CoreML provider available";
    else if (migraphx_available_)
        status_ = "ONNX Runtime ready; MIGraphX provider available";
    else
        status_ = "ONNX Runtime ready; GPU provider unavailable";
}

OnnxBackend::~OnnxBackend() = default;

bool OnnxBackend::using_cuda() const noexcept
{
    return impl_ && impl_->use_cuda;
}

bool OnnxBackend::using_gpu() const noexcept
{
    return impl_ && impl_->use_gpu;
}

const std::string &OnnxBackend::active_provider() const noexcept
{
    static const std::string kCpu = "CPU";
    return impl_ ? impl_->active_provider : kCpu;
}

bool OnnxBackend::load_model(const std::string &model_path, bool prefer_cuda)
{
    unload_model();

    if (model_path.empty()) {
        status_ = "No model selected";
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(fs_path_from_utf8(model_path), ec)) {
        status_ = "Model file does not exist: " + model_path;
        return false;
    }

    try {
        const auto create_options = [this](const std::string &provider) {
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(1);
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            if (provider == "CUDA") {
                preload_cudnn_symbols();
                Ort::CUDAProviderOptions cuda_options;
                cuda_options.Update({
                    {"device_id", "0"},
                    {"cudnn_conv_algo_search", "HEURISTIC"},
                    {"do_copy_in_default_stream", "0"},
                });
                options.AppendExecutionProvider_CUDA_V2(*cuda_options);
            }
#if defined(_WIN32) && defined(FRACKGROUND_HAVE_DML)
            else if (provider == "DirectML") {
                options.DisableMemPattern();
                options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, 0));
            }
#endif
#if defined(__APPLE__)
            else if (provider == "CoreML") {
                std::unordered_map<std::string, std::string> coreml_options{
                    {"ModelFormat", "MLProgram"},
                    {"MLComputeUnits", "ALL"},
                    {"RequireStaticInputShapes", "0"},
                };
                options.AppendExecutionProvider("CoreML", coreml_options);
            }
#endif
#if defined(__linux__)
            else if (provider == "MIGraphX") {
                OrtMIGraphXProviderOptions migraphx_options = {};
                migraphx_options.device_id = 0;
                migraphx_options.migraphx_fp16_enable = 1;
                migraphx_options.migraphx_mem_limit = std::numeric_limits<size_t>::max();
                options.AppendExecutionProvider_MIGraphX(migraphx_options);
            }
#endif

            return options;
        };

        std::vector<std::string> provider_attempts;
        if (prefer_cuda) {
            if (cuda_available_)
                provider_attempts.push_back("CUDA");
#if defined(_WIN32) && defined(FRACKGROUND_HAVE_DML)
            if (dml_available_)
                provider_attempts.push_back("DirectML");
#endif
#if defined(__APPLE__)
            if (coreml_available_)
                provider_attempts.push_back("CoreML");
#endif
            if (provider_attempts.empty()) {
                status_ = "GPU acceleration requested but no GPU execution provider is available; falling back to CPU";
            }
        }
        provider_attempts.push_back("CPU");

        const auto ort_model_path = to_ort_path(model_path);
        std::string provider_used;
        std::string provider_error;
        for (const auto &provider : provider_attempts) {
            try {
                Ort::SessionOptions options = create_options(provider == "CPU" ? "" : provider);
                impl_->session = std::make_unique<Ort::Session>(impl_->env, ort_model_path.c_str(), options);
                provider_used = provider;
                break;
            } catch (const std::exception &error) {
                impl_->session.reset();
                provider_error = error.what();
            }
        }

        if (!impl_->session) {
            status_ = "Failed to load model: " + provider_error;
            return false;
        }

        impl_->use_cuda = provider_used == "CUDA";
        impl_->use_gpu = provider_used == "CUDA" || provider_used == "DirectML" || provider_used == "CoreML";
        impl_->active_provider = provider_used;
        impl_->binding.reset();
        impl_->bound_outputs.clear();
        impl_->bound_pha_index = -1;

        metadata_ = collect_metadata(*impl_->session);
        model_loaded_ = true;
        status_ = "Model loaded with ONNX Runtime " + provider_used;
        if (!provider_error.empty() && provider_used == "CPU")
            status_ += " (GPU provider failed; using CPU: " + provider_error + ")";
        status_ += describe_session(*impl_->session);
        return true;
    } catch (const std::exception &error) {
        unload_model();
        status_ = std::string("Failed to load model: ") + error.what();
        return false;
    }
}

void OnnxBackend::unload_model()
{
    impl_->bound_outputs.clear();
    impl_->bound_pha_index = -1;
    impl_->binding.reset();
    impl_->session.reset();
    metadata_ = {};
    model_loaded_ = false;
}

bool OnnxBackend::run_rvm_smoke_test(int width, int height, float downsample_ratio, std::string &error)
{
    std::vector<float> rgb(static_cast<size_t>(3 * width * height));
    MatteFrameResult result;
    reset_rvm_state();
    return run_rvm_frame(rgb, width, height, downsample_ratio, result, error);
}

bool OnnxBackend::run_fcn_smoke_test(int width, int height, int target_class, float confidence_threshold,
                                     std::string &error)
{
    std::vector<float> rgb(static_cast<size_t>(3 * width * height));
    MatteFrameResult result;
    return run_fcn_frame(rgb, width, height, target_class, confidence_threshold, result, error);
}

bool OnnxBackend::run_maskrcnn_smoke_test(int width, int height, int target_class, float score_threshold,
                                          float mask_threshold, int expand_pixels, std::string &error)
{
    std::vector<float> rgb(static_cast<size_t>(3 * width * height));
    MatteFrameResult result;
    return run_maskrcnn_frame(rgb, width, height, target_class, score_threshold, mask_threshold, expand_pixels, result,
                              error);
}

bool OnnxBackend::run_depth_smoke_test(int width, int height, std::string &error)
{
    error.clear();
    if (!impl_->session || !model_loaded_ || metadata_.inputs.empty() || metadata_.outputs.empty()) {
        error = "No depth model loaded";
        return false;
    }
    try {
        Ort::MemoryInfo cpu_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 4> shape{1, 3, height, width};
        std::vector<float> chw(static_cast<size_t>(3) * static_cast<size_t>(width) * static_cast<size_t>(height), 0.1f);
        Ort::Value input_val = Ort::Value::CreateTensor<float>(
            cpu_info, chw.data(), chw.size(), shape.data(), shape.size());
        const char *in_names[] = {metadata_.inputs[0].name.c_str()};
        const char *out_names[] = {metadata_.outputs[0].name.c_str()};
        auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, in_names, &input_val, 1, out_names, 1);
        if (outputs.empty()) {
            error = "Depth model returned no outputs";
            return false;
        }
        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (info.GetElementCount() != expected) {
            error = "Depth output element count mismatch";
            return false;
        }
        return true;
    } catch (const std::exception &ex) {
        error = ex.what();
        return false;
    }
}

void OnnxBackend::reset_rvm_state()
{
    for (auto &state : impl_->rec_fp32)
        state.clear();
    for (auto &state : impl_->rec_fp16)
        state.clear();
    for (auto &shape : impl_->rec_shapes)
        shape = {1, 1, 1, 1};
    impl_->bound_outputs.clear();
    impl_->bound_pha_index = -1;
}

bool OnnxBackend::run_rvm_frame(const std::vector<float> &rgb_chw, int width, int height, float downsample_ratio,
                                MatteFrameResult &result, std::string &error)
{
    error.clear();
    result = {};

    if (!impl_->session || !model_loaded_) {
        error = "No model loaded";
        return false;
    }

    const OnnxTensorInfo *src_info = find_tensor(metadata_.inputs, "src");
    if (!src_info) {
        error = "RVM inference requires input named src";
        return false;
    }

    const bool fp16 = src_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const bool fp32 = src_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (!fp16 && !fp32) {
        error = "RVM inference supports only FP16/FP32 source tensors";
        return false;
    }

    const size_t expected_values = static_cast<size_t>(3 * width * height);
    if (rgb_chw.size() != expected_values) {
        error = "RVM input frame has wrong size";
        return false;
    }

    if (fp16 && impl_->use_cuda) {
        impl_->src_fp16_bits.resize(expected_values);
        convert_f32_to_f16(rgb_chw.data(), impl_->src_fp16_bits.data(), expected_values);
        return impl_->run_rvm_bound(impl_->src_fp16_bits.data(), expected_values, width, height, downsample_ratio,
                                    result, error);
    }

    try {
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 4> src_shape{1, 3, height, width};
        const std::array<int64_t, 4> initial_rec_shape{1, 1, 1, 1};
        const std::array<int64_t, 1> ratio_shape{1};
        std::vector<float> downsample{downsample_ratio};

        std::vector<const char *> input_names{"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
        std::vector<const char *> output_names;
        output_names.reserve(metadata_.outputs.size());
        for (const auto &output : metadata_.outputs)
            output_names.push_back(output.name.c_str());

        std::vector<Ort::Value> inputs;
        inputs.reserve(input_names.size());

        std::vector<float> src_fp32;
        std::vector<Ort::Float16_t> src_fp16;
        if (fp16) {
            src_fp16.resize(rgb_chw.size());
            convert_f32_to_f16(rgb_chw.data(), reinterpret_cast<uint16_t *>(src_fp16.data()), rgb_chw.size());

            inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(memory_info, src_fp16.data(), src_fp16.size(),
                                                                      src_shape.data(), src_shape.size()));
            for (size_t i = 0; i < impl_->rec_fp16.size(); ++i) {
                if (impl_->rec_fp16[i].empty()) {
                    impl_->rec_fp16[i] = {Ort::Float16_t{0.0f}};
                    impl_->rec_shapes[i] = {initial_rec_shape.begin(), initial_rec_shape.end()};
                }
                inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                    memory_info, impl_->rec_fp16[i].data(), impl_->rec_fp16[i].size(), impl_->rec_shapes[i].data(),
                    impl_->rec_shapes[i].size()));
            }
        } else {
            src_fp32 = rgb_chw;
            inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, src_fp32.data(), src_fp32.size(),
                                                             src_shape.data(), src_shape.size()));
            for (size_t i = 0; i < impl_->rec_fp32.size(); ++i) {
                if (impl_->rec_fp32[i].empty()) {
                    impl_->rec_fp32[i] = {0.0f};
                    impl_->rec_shapes[i] = {initial_rec_shape.begin(), initial_rec_shape.end()};
                }
                inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, impl_->rec_fp32[i].data(),
                                                                 impl_->rec_fp32[i].size(), impl_->rec_shapes[i].data(),
                                                                 impl_->rec_shapes[i].size()));
            }
        }

        inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, downsample.data(), downsample.size(),
                                                         ratio_shape.data(), ratio_shape.size()));

        std::vector<Ort::Value> outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names.data(),
                                                              inputs.data(), inputs.size(), output_names.data(),
                                                              output_names.size());

        if (outputs.size() < 6) {
            error = "RVM inference returned fewer outputs than expected";
            return false;
        }

        auto alpha_info = outputs[1].GetTensorTypeAndShapeInfo();
        const auto alpha_shape = alpha_info.GetShape();
        if (alpha_shape.size() != 4 || alpha_shape[2] <= 0 || alpha_shape[3] <= 0) {
            error = "RVM alpha output has unexpected shape";
            return false;
        }

        result.width = static_cast<int>(alpha_shape[3]);
        result.height = static_cast<int>(alpha_shape[2]);
        const size_t alpha_values = static_cast<size_t>(result.width) * static_cast<size_t>(result.height);
        result.alpha_u8.resize(alpha_values);

        if (fp16) {
            const auto *alpha = outputs[1].GetTensorData<Ort::Float16_t>();
            pack_pha_f16_to_u8(reinterpret_cast<const uint16_t *>(alpha), result.width, result.height,
                               result.alpha_u8.data());

            for (size_t i = 0; i < impl_->rec_fp16.size(); ++i) {
                auto rec_info = outputs[i + 2].GetTensorTypeAndShapeInfo();
                impl_->rec_shapes[i] = rec_info.GetShape();
                const size_t value_count = rec_info.GetElementCount();
                const auto *rec = outputs[i + 2].GetTensorData<Ort::Float16_t>();
                impl_->rec_fp16[i].assign(rec, rec + value_count);
            }
        } else {
            const auto *alpha = outputs[1].GetTensorData<float>();
            pack_pha_f32_to_u8(alpha, result.width, result.height, result.alpha_u8.data());

            for (size_t i = 0; i < impl_->rec_fp32.size(); ++i) {
                auto rec_info = outputs[i + 2].GetTensorTypeAndShapeInfo();
                impl_->rec_shapes[i] = rec_info.GetShape();
                const size_t value_count = rec_info.GetElementCount();
                const auto *rec = outputs[i + 2].GetTensorData<float>();
                impl_->rec_fp32[i].assign(rec, rec + value_count);
            }
        }

        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}

bool OnnxBackend::run_rvm_frame_fp16(const std::vector<uint16_t> &rgb_chw_fp16, int width, int height,
                                     float downsample_ratio, MatteFrameResult &result, std::string &error)
{
    error.clear();
    result = {};

    if (!impl_->session || !model_loaded_) {
        error = "No model loaded";
        return false;
    }

    const size_t expected_values = static_cast<size_t>(3 * width * height);
    if (rgb_chw_fp16.size() != expected_values) {
        error = "RVM input frame has wrong size";
        return false;
    }

    if (impl_->use_cuda)
        return impl_->run_rvm_bound(rgb_chw_fp16.data(), expected_values, width, height, downsample_ratio, result, error);

    const OnnxTensorInfo *src_info = find_tensor(metadata_.inputs, "src");
    if (src_info && src_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        try {
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            const std::array<int64_t, 4> src_shape{1, 3, height, width};
            const std::array<int64_t, 4> initial_rec_shape{1, 1, 1, 1};
            const std::array<int64_t, 1> ratio_shape{1};
            float downsample = downsample_ratio;

            std::vector<const char *> input_names{"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
            std::vector<const char *> output_names;
            output_names.reserve(metadata_.outputs.size());
            for (const auto &output : metadata_.outputs)
                output_names.push_back(output.name.c_str());

            std::vector<Ort::Value> inputs;
            inputs.reserve(input_names.size());
            inputs.push_back(Ort::Value::CreateTensor(memory_info, const_cast<uint16_t *>(rgb_chw_fp16.data()),
                                                      expected_values * sizeof(uint16_t), src_shape.data(),
                                                      src_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
            for (size_t i = 0; i < impl_->rec_fp16.size(); ++i) {
                if (impl_->rec_fp16[i].empty()) {
                    impl_->rec_fp16[i] = {Ort::Float16_t{0.0f}};
                    impl_->rec_shapes[i] = {initial_rec_shape.begin(), initial_rec_shape.end()};
                }
                inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                    memory_info, impl_->rec_fp16[i].data(), impl_->rec_fp16[i].size(), impl_->rec_shapes[i].data(),
                    impl_->rec_shapes[i].size()));
            }
            inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, &downsample, 1, ratio_shape.data(), 1));

            std::vector<Ort::Value> outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names.data(),
                                                                  inputs.data(), inputs.size(), output_names.data(),
                                                                  output_names.size());
            if (outputs.size() < 6) {
                error = "RVM inference returned fewer outputs than expected";
                return false;
            }
            auto alpha_info = outputs[1].GetTensorTypeAndShapeInfo();
            const auto alpha_shape = alpha_info.GetShape();
            if (alpha_shape.size() != 4 || alpha_shape[2] <= 0 || alpha_shape[3] <= 0) {
                error = "RVM alpha output has unexpected shape";
                return false;
            }
            result.width = static_cast<int>(alpha_shape[3]);
            result.height = static_cast<int>(alpha_shape[2]);
            result.alpha_u8.resize(static_cast<size_t>(result.width) * static_cast<size_t>(result.height));
            result.is_rgba = false;
            const auto *alpha = outputs[1].GetTensorData<Ort::Float16_t>();
            pack_pha_f16_to_u8(reinterpret_cast<const uint16_t *>(alpha), result.width, result.height,
                               result.alpha_u8.data());
            for (size_t i = 0; i < impl_->rec_fp16.size(); ++i) {
                auto rec_info = outputs[i + 2].GetTensorTypeAndShapeInfo();
                impl_->rec_shapes[i] = rec_info.GetShape();
                const auto *rec = outputs[i + 2].GetTensorData<Ort::Float16_t>();
                impl_->rec_fp16[i].assign(rec, rec + rec_info.GetElementCount());
            }
            return true;
        } catch (const std::exception &exception) {
            error = exception.what();
            return false;
        }
    }

    std::vector<float> rgb(expected_values);
    convert_f16_to_f32(rgb_chw_fp16.data(), rgb.data(), expected_values);
    return run_rvm_frame(rgb, width, height, downsample_ratio, result, error);
}

bool OnnxBackend::run_fcn_frame(const std::vector<float> &rgb_chw, int width, int height, int target_class,
                                float confidence_threshold, MatteFrameResult &result, std::string &error)
{
    error.clear();
    result = {};

    if (!impl_->session || !model_loaded_) {
        error = "No model loaded";
        return false;
    }

    const OnnxTensorInfo *input_info = find_rank4_rgb_tensor(metadata_.inputs);
    if (!input_info) {
        error = "FCN inference requires a rank-4 RGB input";
        return false;
    }

    const OnnxTensorInfo *output_info = find_fcn_output_tensor(metadata_.outputs);
    if (!output_info) {
        error = "FCN inference requires a rank-4 class-score output";
        return false;
    }

    const bool input_fp16 = input_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const bool input_fp32 = input_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (!input_fp16 && !input_fp32) {
        error = "FCN inference supports only FP16/FP32 source tensors";
        return false;
    }

    if (target_class < 0) {
        error = "FCN target class must be non-negative";
        return false;
    }

    const size_t expected_values = static_cast<size_t>(3 * width * height);
    if (rgb_chw.size() != expected_values) {
        error = "FCN input frame has wrong size";
        return false;
    }

    try {
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 4> input_shape{1, 3, height, width};
        const size_t plane_size = static_cast<size_t>(width * height);

        std::vector<float> normalized(rgb_chw.size());
        constexpr std::array<float, 3> mean{0.485f, 0.456f, 0.406f};
        constexpr std::array<float, 3> stddev{0.229f, 0.224f, 0.225f};
        for (size_t channel = 0; channel < 3; ++channel) {
            const size_t channel_offset = channel * plane_size;
            for (size_t i = 0; i < plane_size; ++i)
                normalized[channel_offset + i] = (rgb_chw[channel_offset + i] - mean[channel]) / stddev[channel];
        }

        std::vector<const char *> input_names{input_info->name.c_str()};
        std::vector<const char *> output_names{output_info->name.c_str()};
        std::vector<Ort::Value> inputs;
        inputs.reserve(1);

        std::vector<Ort::Float16_t> input_fp16_data;
        if (input_fp16) {
            input_fp16_data.reserve(normalized.size());
            for (float value : normalized)
                input_fp16_data.emplace_back(value);
            inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(memory_info, input_fp16_data.data(),
                                                                      input_fp16_data.size(), input_shape.data(),
                                                                      input_shape.size()));
        } else {
            inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, normalized.data(), normalized.size(),
                                                             input_shape.data(), input_shape.size()));
        }

        std::vector<Ort::Value> outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names.data(),
                                                              inputs.data(), inputs.size(), output_names.data(),
                                                              output_names.size());
        if (outputs.empty()) {
            error = "FCN inference returned no outputs";
            return false;
        }

        auto scores_info = outputs[0].GetTensorTypeAndShapeInfo();
        const auto scores_shape = scores_info.GetShape();
        if (scores_shape.size() != 4 || scores_shape[1] <= 0 || scores_shape[2] <= 0 || scores_shape[3] <= 0) {
            error = "FCN class-score output has unexpected shape";
            return false;
        }

        const int class_count = static_cast<int>(scores_shape[1]);
        if (target_class >= class_count) {
            error = "FCN target class is outside output class range";
            return false;
        }

        result.width = static_cast<int>(scores_shape[3]);
        result.height = static_cast<int>(scores_shape[2]);
        const size_t output_plane_size = static_cast<size_t>(result.width * result.height);
        result.alpha.assign(output_plane_size, 0.0f);

        const float threshold = std::clamp(confidence_threshold, 0.0f, 1.0f);
        const auto fill_alpha = [&](const auto *scores) {
            for (size_t pixel = 0; pixel < output_plane_size; ++pixel) {
                int best_class = 0;
                float best_score = static_cast<float>(scores[pixel]);
                for (int class_index = 1; class_index < class_count; ++class_index) {
                    const float score = static_cast<float>(scores[static_cast<size_t>(class_index) * output_plane_size + pixel]);
                    if (score > best_score) {
                        best_score = score;
                        best_class = class_index;
                    }
                }

                if (best_class != target_class)
                    continue;

                if (threshold <= 0.0f) {
                    result.alpha[pixel] = 1.0f;
                    continue;
                }

                float denominator = 0.0f;
                for (int class_index = 0; class_index < class_count; ++class_index) {
                    const float score = static_cast<float>(scores[static_cast<size_t>(class_index) * output_plane_size + pixel]);
                    denominator += std::exp(score - best_score);
                }

                const float confidence = denominator > 0.0f ? 1.0f / denominator : 0.0f;
                result.alpha[pixel] = confidence >= threshold ? confidence : 0.0f;
            }
        };

        const auto output_type = scores_info.GetElementType();
        if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            fill_alpha(outputs[0].GetTensorData<Ort::Float16_t>());
        } else if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            fill_alpha(outputs[0].GetTensorData<float>());
        } else {
            error = "FCN inference supports only FP16/FP32 output tensors";
            return false;
        }

        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}

bool OnnxBackend::run_maskrcnn_frame(const std::vector<float> &rgb_chw, int width, int height, int target_class,
                                     float score_threshold, float mask_threshold, int expand_pixels,
                                     MatteFrameResult &result, std::string &error)
{
    error.clear();
    result = {};

    if (!impl_->session || !model_loaded_) {
        error = "No model loaded";
        return false;
    }

    const OnnxTensorInfo *input_info = find_rank3_chw_tensor(metadata_.inputs);
    if (!input_info) {
        error = "Mask R-CNN inference requires a rank-3 CHW image input";
        return false;
    }

    const bool input_fp16 = input_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const bool input_fp32 = input_info->element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (!input_fp16 && !input_fp32) {
        error = "Mask R-CNN inference supports only FP16/FP32 source tensors";
        return false;
    }

    if (target_class < 0) {
        error = "Mask R-CNN target class must be non-negative";
        return false;
    }

    const size_t expected_values = static_cast<size_t>(3 * width * height);
    if (rgb_chw.size() != expected_values) {
        error = "Mask R-CNN input frame has wrong size";
        return false;
    }

    try {
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int padded_width = round_up_to_multiple(width, 32);
        const int padded_height = round_up_to_multiple(height, 32);
        const std::array<int64_t, 3> input_shape{3, padded_height, padded_width};
        const size_t plane_size = static_cast<size_t>(width * height);
        const size_t padded_plane_size = static_cast<size_t>(padded_width * padded_height);

        std::vector<float> normalized(static_cast<size_t>(3) * padded_plane_size, 0.0f);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t src = static_cast<size_t>(y * width + x);
                const size_t dst = static_cast<size_t>(y * padded_width + x);
                const float r = rgb_chw[src] * 255.0f;
                const float g = rgb_chw[plane_size + src] * 255.0f;
                const float b = rgb_chw[plane_size * 2 + src] * 255.0f;
                normalized[dst] = b - 102.9801f;
                normalized[padded_plane_size + dst] = g - 115.9465f;
                normalized[padded_plane_size * 2 + dst] = r - 122.7717f;
            }
        }

        std::vector<const char *> input_names{input_info->name.c_str()};
        std::vector<const char *> output_names;
        output_names.reserve(metadata_.outputs.size());
        for (const auto &output : metadata_.outputs)
            output_names.push_back(output.name.c_str());

        std::vector<Ort::Value> inputs;
        inputs.reserve(1);
        std::vector<Ort::Float16_t> input_fp16_data;
        if (input_fp16) {
            input_fp16_data.reserve(normalized.size());
            for (float value : normalized)
                input_fp16_data.emplace_back(value);
            inputs.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(memory_info, input_fp16_data.data(),
                                                                      input_fp16_data.size(), input_shape.data(),
                                                                      input_shape.size()));
        } else {
            inputs.push_back(Ort::Value::CreateTensor<float>(memory_info, normalized.data(), normalized.size(),
                                                             input_shape.data(), input_shape.size()));
        }

        std::vector<Ort::Value> outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names.data(),
                                                              inputs.data(), inputs.size(), output_names.data(),
                                                              output_names.size());

        int boxes_index = -1;
        int labels_index = -1;
        int scores_index = -1;
        int masks_index = -1;
        for (size_t i = 0; i < outputs.size(); ++i) {
            auto info = outputs[i].GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            const auto type = info.GetElementType();
            if (shape.size() == 2 && shape[1] == 4) {
                boxes_index = static_cast<int>(i);
            } else if (shape.size() == 4 && shape[1] == 1 && shape[2] == 28 && shape[3] == 28) {
                masks_index = static_cast<int>(i);
            } else if (shape.size() == 1 && (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                                             type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)) {
                scores_index = static_cast<int>(i);
            } else if (shape.size() == 1 && (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
                                             type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)) {
                labels_index = static_cast<int>(i);
            }
        }

        if (boxes_index < 0 || labels_index < 0 || scores_index < 0 || masks_index < 0) {
            error = "Mask R-CNN inference returned unexpected outputs";
            return false;
        }

        std::vector<float> boxes;
        std::vector<float> scores;
        std::vector<float> masks;
        std::vector<int64_t> labels;
        if (!copy_float_tensor(outputs[static_cast<size_t>(boxes_index)], boxes, error) ||
            !copy_float_tensor(outputs[static_cast<size_t>(scores_index)], scores, error) ||
            !copy_float_tensor(outputs[static_cast<size_t>(masks_index)], masks, error) ||
            !copy_integer_tensor(outputs[static_cast<size_t>(labels_index)], labels, error)) {
            error = "Mask R-CNN output decode failed: " + error;
            return false;
        }

        const size_t detection_count = std::min({scores.size(), labels.size(), boxes.size() / 4, masks.size() / (28 * 28)});
        result.width = width;
        result.height = height;
        result.alpha.assign(static_cast<size_t>(width * height), 0.0f);

        const float score_cutoff = std::clamp(score_threshold, 0.0f, 1.0f);
        const float mask_cutoff = std::clamp(mask_threshold, 0.0f, 1.0f);
        for (size_t detection = 0; detection < detection_count; ++detection) {
            if (labels[detection] != target_class || scores[detection] < score_cutoff)
                continue;

            const float box_x0 = boxes[detection * 4];
            const float box_y0 = boxes[detection * 4 + 1];
            const float box_x1 = boxes[detection * 4 + 2];
            const float box_y1 = boxes[detection * 4 + 3];
            const float box_width = std::max(1.0f, box_x1 - box_x0);
            const float box_height = std::max(1.0f, box_y1 - box_y0);

            const int x0 = std::clamp(static_cast<int>(std::floor(box_x0)), 0, width);
            const int y0 = std::clamp(static_cast<int>(std::floor(box_y0)), 0, height);
            const int x1 = std::clamp(static_cast<int>(std::ceil(box_x1)), 0, width);
            const int y1 = std::clamp(static_cast<int>(std::ceil(box_y1)), 0, height);
            const size_t mask_offset = detection * 28 * 28;

            for (int y = y0; y < y1; ++y) {
                const float mask_y = ((static_cast<float>(y) + 0.5f - box_y0) / box_height) * 27.0f;
                for (int x = x0; x < x1; ++x) {
                    const float mask_x = ((static_cast<float>(x) + 0.5f - box_x0) / box_width) * 27.0f;
                    const float value = std::clamp(sample_bilinear_28(masks, mask_offset, mask_x, mask_y), 0.0f, 1.0f);
                    if (value >= mask_cutoff) {
                        const size_t pixel = static_cast<size_t>(y * width + x);
                        result.alpha[pixel] = std::max(result.alpha[pixel], value);
                    }
                }
            }
        }

        expand_and_feather_mask(result.alpha, width, height, expand_pixels);
        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}
