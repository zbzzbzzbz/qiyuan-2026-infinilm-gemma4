#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include <base/cast.h>
#include <base/clamp.h>
#include <base/conv1d.h>
#include <base/conv2d.h>
#include <base/div.h>
#include <base/gelu.h>
#include <base/gemm.h>
#include <base/layer_norm.h>
#include <base/matmul.h>
#include <base/relu.h>
#include <base/rms_norm.h>
#include <base/sigmoid.h>
#include <base/silu.h>
#include <base/softplus.h>
#include <base/tanh.h>
#include <base/topk.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infinilm::runtime;
namespace execution = infinilm::execution;

constexpr std::array<float, 8> samples{-6.f, -1.5f, -.5f, 0.f, .125f, .5f, 1.5f, 6.f};

uint16_t to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float from_bf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

template <class Operator, class Reference, class... Args>
void check(Runtime &runtime, const char *name, bool inplace, Reference reference, const Args &...args) {
    const size_t rows = inplace ? 3 : 1;
    const size_t stride = samples.size() + (inplace ? 2 : 0);
    const auto padding = to_bf16(7.f);
    std::vector<uint16_t> host(rows * stride, padding);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < samples.size(); ++col) {
            host[row * stride + col] = to_bf16(samples[(row + col) % samples.size()]);
        }
    }
    auto storage = Tensor::empty(runtime, {1, rows, stride}, DataType::kBFloat16);
    auto destination = inplace ? storage : Tensor::empty(runtime, storage->shape(), storage->dtype());
    runtime.memcpyH2D(storage->data(), host.data(), storage->nbytes(), false);
    auto input = storage->narrow({{2, 0, samples.size()}});
    auto output = destination->narrow({{2, 0, samples.size()}});
    if (input->device() != runtime.device() || output->device() != runtime.device()) {
        throw std::runtime_error("Expected BF16 tensors on the active device");
    }
    const auto config = infini::ops::Config::Automatic();
    if (!Operator::CanMake(config, execution::detail::view(input), args...,
                           execution::detail::view(output))) {
        throw std::runtime_error(std::string(name) + " is unavailable on the selected device");
    }
    execution::submit<Operator>(runtime, execution::RecordingPolicy::DeviceOnly,
                                config, input, args..., output);
    std::vector<uint16_t> actual(host.size());
    runtime.memcpyD2H(actual.data(), destination->data(), destination->nbytes());
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < stride; ++col) {
            const auto offset = row * stride + col;
            if (col >= samples.size()) {
                if (actual[offset] != padding) {
                    throw std::runtime_error(std::string(name) + " wrote into stride padding");
                }
                continue;
            }
            const float expected = from_bf16(to_bf16(reference(from_bf16(host[offset]))));
            const float observed = from_bf16(actual[offset]);
            if (!(std::abs(observed - expected) <= .0005f + .01f * std::abs(expected))) {
                throw std::runtime_error(std::string(name) + " BF16 result differs from the reference");
            }
        }
    }
    std::printf("%s BF16 (%s): PASS\n", name, inplace ? "in-place tied storage with padding" : "contiguous");
}

void check_topk(Runtime &runtime, int64_t dim, int64_t k, bool largest,
                const Shape &output_shape, const std::array<float, 4> &expected_values,
                const std::array<int64_t, 4> &expected_indices) {
    using infini::ops::Topk;
    const std::array<float, 8> input_values{.6f, .1f, .7f, .4f, -.2f, 1.f, .3f, -.5f};
    auto input = Tensor::empty(runtime, {2, 4}, DataType::kFloat32);
    auto values = Tensor::empty(runtime, output_shape, DataType::kFloat32);
    auto indices = Tensor::empty(runtime, output_shape, DataType::kInt64);
    runtime.memcpyH2D(input->data(), input_values.data(), input->nbytes(), false);
    const auto config = infini::ops::Config::Automatic();
    using execution::detail::view;
    if (!Topk::CanMake(config, view(input), k, dim, largest, true,
                       view(values), view(indices))) {
        throw std::runtime_error("Topk is unavailable on Ascend");
    }
    execution::submit<Topk>(runtime, execution::RecordingPolicy::DeviceOnly,
                            config, input, k, dim, largest, true, values, indices);
    std::array<float, 4> observed_values{};
    std::array<int64_t, 4> observed_indices{};
    runtime.memcpyD2H(observed_values.data(), values->data(), values->nbytes());
    runtime.memcpyD2H(observed_indices.data(), indices->data(), indices->nbytes());
    if (observed_values != expected_values || observed_indices != expected_indices) {
        throw std::runtime_error("Ascend Topk values or indices differ from the reference");
    }
    std::printf("Topk on Ascend (axis %lld, k=%lld, largest=%d): PASS\n",
                static_cast<long long>(dim), static_cast<long long>(k), static_cast<int>(largest));
}

void check_rms_norm(Runtime &runtime, const Shape &shape) {
    using infini::ops::RmsNorm;
    constexpr float eps = 1e-6f;
    const auto width = shape.back();
    auto input = Tensor::empty(runtime, shape, DataType::kBFloat16);
    auto weight = Tensor::empty(runtime, {width}, DataType::kBFloat16);
    auto output = Tensor::empty(runtime, shape, DataType::kBFloat16);
    std::vector<uint16_t> values(input->numel()), weights(width), actual(output->numel());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = to_bf16(samples[(i + i / width) % samples.size()]);
    }
    for (size_t i = 0; i < width; ++i) {
        weights[i] = to_bf16(i % 2 ? .5f : 1.25f);
    }
    runtime.memcpyH2D(input->data(), values.data(), input->nbytes(), false);
    runtime.memcpyH2D(weight->data(), weights.data(), weight->nbytes(), false);
    execution::submit<RmsNorm>(runtime, execution::RecordingPolicy::DeviceOnly,
                               RmsNorm::DefaultConfig(runtime.device().type()), input, weight, eps, output);
    runtime.memcpyD2H(actual.data(), output->data(), output->nbytes());
    for (size_t row = 0; row < values.size(); row += width) {
        float squares = 0.f;
        for (size_t col = 0; col < width; ++col) {
            const auto value = from_bf16(values[row + col]);
            squares += value * value;
        }
        const auto denom = std::sqrt(squares / width + eps);
        for (size_t col = 0; col < width; ++col) {
            const auto expected = from_bf16(to_bf16(from_bf16(values[row + col]) / denom * from_bf16(weights[col])));
            const auto observed = from_bf16(actual[row + col]);
            if (!(std::abs(observed - expected) <= .0005f + .01f * std::abs(expected))) {
                throw std::runtime_error("RmsNorm BF16 result differs from the reference");
            }
        }
    }
    std::printf("RmsNorm BF16 (rank %zu, width %zu): PASS\n", shape.size(), width);
}

void check_clamp(Runtime &runtime) {
    using infini::ops::Clamp;
    const float low = -.5f, high = 1.5f;
    auto lower = Tensor::empty(runtime, {}, DataType::kBFloat16);
    auto upper = Tensor::empty(runtime, {}, DataType::kBFloat16);
    const auto lower_bf16 = to_bf16(low), upper_bf16 = to_bf16(high);
    runtime.memcpyH2D(lower->data(), &lower_bf16, sizeof(lower_bf16), false);
    runtime.memcpyH2D(upper->data(), &upper_bf16, sizeof(upper_bf16), false);
    check<Clamp>(runtime, "Clamp with rank-zero device bounds", false, [&](float x) { return std::clamp(x, low, high); }, std::optional<Tensor>{lower}, std::optional<Tensor>{upper});
}

void check_metax_pointwise(Runtime &runtime) {
    using infini::ops::Cast;
    constexpr auto policy = execution::RecordingPolicy::DeviceOnly;
    const auto config = infini::ops::Config::Automatic();

    const std::array<float, 8> values{-6.f, -1.003f, -.51f, -0.f, .1254f, .5009f, 1.507f, 6.f};
    auto input = Tensor::empty(runtime, {2, 4}, DataType::kFloat32);
    auto bf16 = Tensor::empty(runtime, {2, 4}, DataType::kBFloat16);
    auto restored = Tensor::empty(runtime, {2, 4}, DataType::kFloat32);
    runtime.memcpyH2D(input->data(), values.data(), input->nbytes(), false);
    execution::submit<Cast>(runtime, policy, config, input, bf16);
    execution::submit<Cast>(runtime, policy, config, bf16, restored);
    std::array<float, 8> observed{};
    runtime.memcpyD2H(observed.data(), restored->data(), restored->nbytes());
    for (size_t i = 0; i < values.size(); ++i) {
        const auto expected = from_bf16(to_bf16(values[i]));
        if (observed[i] != expected) {
            throw std::runtime_error("MetaX FP32/BF16 Cast differs from the reference");
        }
    }
    std::puts("FP32 to BF16 to FP32 Cast: PASS");

    check_clamp(runtime);
    check<infini::ops::Tanh>(runtime, "Tanh", false,
                             [](float x) { return std::tanh(x); });
    check<infini::ops::Div>(runtime, "Scalar Div", false, [](float x) { return x / 50.f; }, 50.);

    auto scaled = Tensor::empty(runtime, input->shape(), input->dtype());
    auto activated = Tensor::empty(runtime, input->shape(), input->dtype());
    execution::submit<infini::ops::Div>(runtime, policy, config, input, 50., scaled);
    execution::submit<infini::ops::Tanh>(runtime, policy, config, scaled, activated);
    runtime.memcpyD2H(observed.data(), activated->data(), activated->nbytes());
    for (size_t i = 0; i < values.size(); ++i) {
        const auto expected = std::tanh(values[i] / 50.f);
        if (!(std::abs(observed[i] - expected) <= 2e-6f)) {
            throw std::runtime_error("MetaX FP32 Div followed by Tanh differs from the reference");
        }
    }
    std::puts("FP32 Scalar Div followed by Tanh: PASS");

    check_rms_norm(runtime, {16, 1152});
}

void check_vision_ops(Runtime &runtime) {
    using infini::ops::Gemm;
    using infini::ops::GemmConfig;
    check_clamp(runtime);

    constexpr auto policy = execution::RecordingPolicy::DeviceOnly;
    constexpr size_t rows = 3, depth = 128, columns = 5;
    const auto config = GemmConfig(GemmConfig::Fp32Precision::FullFp32);
    for (size_t batch : {size_t{1}, size_t{2}}) {
        auto a = Tensor::empty(runtime, {batch, rows, depth}, DataType::kFloat32);
        auto b = Tensor::empty(runtime, {batch, depth, columns}, DataType::kFloat32);
        auto out = Tensor::empty(runtime, {batch, rows, columns}, DataType::kFloat32);
        std::vector<float> lhs(a->numel()), rhs(b->numel()), actual(out->numel());
        // These perturbations would vanish if the vendor path rounded to HF32.
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] = 1.f + float(i % 3 + 1) / 8192;
        }
        for (size_t i = 0; i < rhs.size(); ++i) {
            rhs[i] = .5f + float(i % 5 + 1) / 32768;
        }
        runtime.memcpyH2D(a->data(), lhs.data(), a->nbytes(), false);
        runtime.memcpyH2D(b->data(), rhs.data(), b->nbytes(), false);
        execution::submit<Gemm>(runtime, policy, config, a, b, std::optional<Tensor>{},
                                std::optional<float>{1}, std::optional<float>{0},
                                std::optional<int>{}, std::optional<int>{}, out);
        runtime.memcpyD2H(actual.data(), out->data(), out->nbytes());
        for (size_t item = 0; item < batch; ++item) {
            for (size_t row = 0; row < rows; ++row) {
                for (size_t col = 0; col < columns; ++col) {
                    double expected = 0.;
                    for (size_t k = 0; k < depth; ++k) {
                        expected += double(lhs[(item * rows + row) * depth + k])
                                  * rhs[(item * depth + k) * columns + col];
                    }
                    if (!(std::abs(actual[(item * rows + row) * columns + col] - expected) < 1e-4)) {
                        throw std::runtime_error("Ascend batched Gemm failed the full FP32 check");
                    }
                }
            }
        }
        std::printf("Gemm on Ascend FullFp32 (batch %zu): PASS\n", batch);
    }
}

Tensor bf16_from_host(Runtime &runtime, const Shape &shape, const std::vector<uint16_t> &values) {
    auto tensor = Tensor::empty(runtime, shape, DataType::kBFloat16);
    if (tensor->numel() != values.size()) {
        throw std::invalid_argument("BF16 fixture shape and value count differ");
    }
    runtime.memcpyH2D(tensor->data(), values.data(), tensor->nbytes(), false);
    return tensor;
}

void require_bf16(Runtime &runtime, const Tensor &output,
                  const std::vector<uint16_t> &expected, const char *operation) {
    std::vector<uint16_t> actual(output->numel());
    runtime.memcpyD2H(actual.data(), output->data(), output->nbytes());
    if (actual != expected) {
        throw std::runtime_error(std::string(operation) + " BF16 result differs from the reference");
    }
    std::printf("%s on Ascend BF16: PASS\n", operation);
}

void check_batched_matmul(Runtime &runtime) {
    using infini::ops::Gemm;
    using infini::ops::Matmul;
    constexpr auto policy = execution::RecordingPolicy::DeviceOnly;
    constexpr auto device = Device::Type::kAscend;
    const auto matmul_config = infini::ops::Config::Automatic();
    constexpr size_t batches = 2, rows = 3, width = 72;
    const Shape input_shape{batches, rows, width}, output_shape{batches, rows, rows};
    std::vector<uint16_t> keys(batches * rows * width), expected(batches * rows * rows);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = to_bf16(float(i / width + 1));
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        const size_t batch = i / (rows * rows), column = i % rows;
        expected[i] = to_bf16(float(width * (batch * rows + column + 1)));
    }
    auto key = bf16_from_host(runtime, input_shape, keys)->permute({0, 2, 1});
    auto query = bf16_from_host(runtime, input_shape, std::vector<uint16_t>(keys.size(), to_bf16(1.f)));
    auto legacy = Tensor::empty(runtime, output_shape, DataType::kBFloat16);
    auto fast = Tensor::empty(runtime, output_shape, DataType::kBFloat16);
    execution::submit<Gemm>(runtime, policy, Gemm::DefaultConfig(device), query, key, legacy);
    execution::submit<Matmul>(runtime, policy, matmul_config, query, key, fast);
    require_bf16(runtime, legacy, expected, "Default batched Gemm");
    require_bf16(runtime, fast, expected, "Pure batched Matmul");

    auto query_twice = bf16_from_host(runtime, input_shape, std::vector<uint16_t>(keys.size(), to_bf16(2.f)));
    auto fast_again = Tensor::empty(runtime, output_shape, DataType::kBFloat16);
    for (auto &score : expected) {
        score = to_bf16(2.f * from_bf16(score));
    }
    execution::submit<Matmul>(runtime, policy, matmul_config, query_twice, key, fast_again);
    require_bf16(runtime, fast_again, expected, "Pure batched Matmul with updated tensor addresses");
}

void check_audio_ops(Runtime &runtime) {
    using infini::ops::Conv1d;
    using infini::ops::Conv2d;
    using infini::ops::LayerNorm;
    using Parameters = std::vector<int64_t>;
    constexpr auto device = Device::Type::kAscend;
    constexpr auto submit = execution::RecordingPolicy::DeviceOnly;
    const auto no_bias = std::optional<Tensor>{};

    constexpr size_t channels = 1024, frames = 11, taps = 5;
    constexpr size_t output_frames = frames - taps + 1;
    std::vector<uint16_t> samples(channels * frames);
    std::vector<uint16_t> expected(channels * output_frames);
    for (size_t channel = 0; channel < channels; ++channel) {
        for (size_t frame = 0; frame < frames; ++frame) {
            samples[channel * frames + frame] = to_bf16(float(channel % 7 + frame));
        }
        for (size_t frame = 0; frame < output_frames; ++frame) {
            expected[channel * output_frames + frame] = to_bf16(float(5 * (channel % 7 + frame) + 10));
        }
    }
    auto x = bf16_from_host(runtime, {1, channels, frames}, samples);
    auto w = bf16_from_host(runtime, {channels, 1, taps},
                            std::vector<uint16_t>(channels * taps, to_bf16(1.f)));
    auto out = Tensor::empty(runtime, {1, channels, output_frames}, DataType::kBFloat16);
    execution::submit<Conv1d>(runtime, submit, Conv1d::DefaultConfig(device), x, w, no_bias,
                              Parameters{1}, Parameters{0}, Parameters{1}, int64_t(channels), out);
    require_bf16(runtime, out, expected, "Depthwise Conv1d with 1024 groups");

    auto pixels = bf16_from_host(runtime, {1, 1, 5, 5},
                                 std::vector<uint16_t>(25, to_bf16(1.f)));
    auto filters = bf16_from_host(runtime, {128, 1, 3, 3},
                                  std::vector<uint16_t>(128 * 9, to_bf16(1.f)));
    auto conv = Tensor::empty(runtime, {1, 128, 3, 3}, DataType::kBFloat16);
    execution::submit<Conv2d>(runtime, submit, Conv2d::DefaultConfig(device), pixels,
                              filters, no_bias, Parameters{2, 2}, Parameters{1, 1},
                              Parameters{1, 1}, int64_t{1}, conv);
    std::vector<uint16_t> conv_expected(conv->numel());
    for (size_t i = 0; i < conv_expected.size(); ++i) {
        const size_t row = i % 9 / 3, col = i % 3;
        conv_expected[i] = to_bf16(float((row == 1 ? 3 : 2) * (col == 1 ? 3 : 2)));
    }
    require_bf16(runtime, conv, conv_expected, "Conv2d with stride two and padding");

    constexpr size_t width = 128;
    std::vector<uint16_t> norm_input(2 * width), norm_expected(2 * width);
    for (size_t i = 0; i < norm_input.size(); ++i) {
        norm_input[i] = to_bf16(i % 2 ? 3.f : -1.f);
        norm_expected[i] = to_bf16(i % 2 ? 1.f : -1.f);
    }
    auto norm_x = bf16_from_host(runtime, {2, width}, norm_input);
    auto norm_w = bf16_from_host(runtime, {width}, std::vector<uint16_t>(width, to_bf16(1.f)));
    auto norm_y = Tensor::empty(runtime, {2, width}, DataType::kBFloat16);
    execution::submit<LayerNorm>(runtime, submit, LayerNorm::DefaultConfig(device),
                                 norm_x, norm_w, no_bias, 1e-6f, norm_y);
    require_bf16(runtime, norm_y, norm_expected, "LayerNorm without bias");

    const auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
    check<infini::ops::Relu>(runtime, "ReLU", false, [](float x) { return std::max(0.f, x); });
    check<infini::ops::Silu>(runtime, "SiLU", false, [&](float x) { return x * sigmoid(x); });
    check<infini::ops::Sigmoid>(runtime, "Sigmoid", false, sigmoid);
    check<infini::ops::Softplus>(runtime, "Softplus", false, [](float x) { return std::log1p(std::exp(x)); }, 1., 20.);
    check<infini::ops::Div>(runtime, "Scalar Div", false, [](float x) { return x / 50.f; }, 50.);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view mode = argc >= 2 ? argv[1] : "";
        if (mode == "--metax-pointwise" && argc <= 3) {
            const auto index = argc == 3 ? std::stoi(argv[2]) : 0;
            auto runtime = Runtime::create({Device::Type::kMetax, index});
            check_metax_pointwise(*runtime);
            return 0;
        }
        const bool ascend_mode = mode == "--vision" || mode == "--audio" || mode == "--31b" || mode == "--topk";
        if (argc != 1 && !(argc == 2 && ascend_mode)) {
            throw std::invalid_argument("Usage: test_gemma4_ascend_ops [--vision|--audio|--31b|--topk|--metax-pointwise [device]]");
        }
        auto runtime = Runtime::create({Device::Type::kAscend, 0});
        if (mode == "--topk") {
            check_topk(*runtime, -1, 2, true, {2, 2}, {.7f, .6f, 1.f, .3f}, {2, 0, 1, 2});
            check_topk(*runtime, 0, 1, false, {1, 4}, {-.2f, .1f, .3f, -.5f}, {1, 0, 1, 1});
            return 0;
        }
        if (mode == "--31b") {
            check_rms_norm(*runtime, {16, 72});
            check_rms_norm(*runtime, {16, 1152});
            check_rms_norm(*runtime, {16, 5376});
            return 0;
        }
        if (mode == "--vision") {
            check_vision_ops(*runtime);
            check_batched_matmul(*runtime);
            return 0;
        }
        if (mode == "--audio") {
            check_audio_ops(*runtime);
            return 0;
        }
        const auto tanh_reference = [](float x) { return std::tanh(x); };
        const auto gelu_tanh = [](float x) {
            return .5f * x * (1.f + std::tanh(.7978845608f * (x + .044715f * x * x * x)));
        };
        for (bool inplace : {false, true}) {
            check<infini::ops::Gelu>(*runtime, "Gelu(tanh)", inplace, gelu_tanh, std::string{"tanh"});
            check<infini::ops::Tanh>(*runtime, "Tanh", inplace, tanh_reference);
        }
        check<infini::ops::Gelu>(*runtime, "Gelu(none)", false, [](float x) { return .5f * x * (1.f + std::erf(x / std::sqrt(2.f))); }, std::string{"none"});
        check_rms_norm(*runtime, {3, 256});
        check_rms_norm(*runtime, {2, 3, 512});
    } catch (const std::exception &error) {
        std::fprintf(stderr, "test_gemma4_ascend_ops: %s\n", error.what());
        return 1;
    }
    return 0;
}
