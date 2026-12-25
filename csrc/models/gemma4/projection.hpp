#pragma once
#include "execution/submit.hpp"
#include <base/gemm.h>
namespace infinilm::models::gemma4 {
inline runtime::Tensor projection(runtime::Runtime &rt, const runtime::Tensor &x, const runtime::Tensor &w) {
    using T = runtime::Tensor;
    using namespace infini::ops;
    if (!x->ndim() || w->ndim() != 2 || x->shape().back() != w->size(1) || x->dtype() != runtime::DataType::kBFloat16 || w->dtype() != x->dtype()) {
        throw std::invalid_argument("Gemma BF16 projection expects matching input and weight dimensions");
    }
    const size_t rows = x->numel() / w->size(1);
    auto output = T::empty(rt, {rows, w->size(0)}, x->dtype());
    auto input = x->ndim() == 2 ? x : x->view({rows, w->size(1)});
    // A single row narrowed from a longer sequence can retain its parent's
    // outer stride. Its elements are contiguous along the feature dimension.
    if (rows == 1 && input->stride(1) == 1) {
        input = input->as_strided(input->shape(), {runtime::Stride(w->size(1)), 1});
    }
    const auto transposed_weight = w->permute({1, 0});
    const std::optional<float> alpha{1}, beta{0};
    execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly, Config::Automatic(),
                            input, transposed_weight, std::optional<T>{}, alpha, beta,
                            std::optional<int>{}, std::optional<int>{}, output);
    auto shape = x->shape();
    shape.back() = w->size(0);
    return output->view(shape);
}
} // namespace infinilm::models::gemma4
