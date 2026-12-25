#pragma once
#include "execution/submit.hpp"
#include "media.hpp"
#include "projection.hpp"
#include <base/cast.h>
#include <base/clamp.h>
#include <base/div.h>
#include <base/softplus.h>
#include <base/tanh.h>

namespace infinilm::models::gemma4::media {
using namespace infini::ops;
using T = runtime::Tensor;
using Shape = runtime::Shape;
using D = runtime::DataType;
using Json = nlohmann::json;

struct Ops {
    runtime::Runtime &rt;
    const MediaWeights &weights;
    float eps;
    T weight(const std::string &name) const { return weights.at(name).tensor(); }
    T alloc(const Shape &shape, D dtype = D::kBFloat16) const { return T::empty(rt, shape, dtype); }
    template <class Op, class... Args>
    void run(const Args &...args) const {
        try {
            execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Config::Automatic(), args...);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("Gemma media ") + typeid(Op).name() + ": " + e.what());
        }
    }
    T layout(const T &x) const {
        if (x->is_contiguous()) {
            return x;
        }
        auto out = alloc(x->shape(), x->dtype());
        run<Copy>(x, false, out);
        return out;
    }
    T cast(const T &x, D dtype) const {
        if (x->dtype() == dtype) {
            return x;
        }
        auto out = alloc(x->shape(), dtype);
        run<Cast>(layout(x), out);
        return out;
    }
    T fill(const Shape &shape, double value, D dtype) const {
        auto out = alloc(shape, dtype);
        run<Fill>(out, value, out);
        return out;
    }
    T constant(const Shape &shape, const std::vector<float> &v, D dtype) const {
        auto f = alloc(shape, D::kFloat32);
        if (v.size() != f->numel()) {
            throw std::invalid_argument("Gemma constant shape mismatch");
        }
        rt.memcpyH2D(f->data(), v.data(), f->nbytes(), false);
        return cast(f, dtype);
    }
    T indices(const std::vector<int64_t> &v) const {
        auto t = alloc({v.size()}, D::kInt64);
        if (!v.empty()) {
            rt.memcpyH2D(t->data(), v.data(), t->nbytes(), false);
        }
        return t;
    }
    template <class Op>
    T binary(const T &x, const T &y) const {
        auto out = alloc(x->shape(), x->dtype());
        run<Op>(x, y, out);
        return out;
    }
    T scale(const T &x, double v) const { return binary<Mul>(x, fill({1}, v, x->dtype())); }
    template <class Op, class... Args>
    T unary(const T &x, const Args &...args) const {
        auto out = alloc(x->shape(), x->dtype());
        run<Op>(x, args..., out);
        return out;
    }
    T linear(const T &x, const std::string &name, bool bias = false, bool channels_first = false) const {
        auto w = weight(name + ".weight");
        T output;
        if (channels_first) {
            // The causal depthwise convolution emits [batch, channels, frames].
            // Preserve this physical layout in each recording's output projection.
            size_t batch = x->size(0), frames = x->size(1), channels = x->size(2);
            auto storage = layout(x->permute({0, 2, 1}));
            output = alloc({batch, frames, w->size(0)});
            for (size_t item = 0; item < batch; ++item) {
                auto matrix = storage->narrow({{0, item, 1}})->view({channels, frames})->permute({1, 0});
                auto rows = projection(rt, matrix, w);
                run<Copy>(rows, false, output->narrow({{0, item, 1}})->view(rows->shape()));
            }
        } else {
            output = projection(rt, layout(x), w);
        }
        if (bias) {
            output = binary<Add>(output, weight(name + ".bias"));
        }
        return output;
    }
    T norm(const T &x, const std::string &name = "") const {
        auto dim = x->shape().back();
        auto flat = layout(x)->view({x->numel() / dim, dim});
        auto w = name.empty() ? fill({dim}, 1, x->dtype()) : weight(name + ".weight");
        return unary<RmsNorm>(flat, w, eps)->view(x->shape());
    }
    T bounded(const T &x, const T &lo, const T &hi) const {
        return unary<Clamp>(layout(x), std::optional<T>{lo}, std::optional<T>{hi});
    }
    T softplus(const T &x) const {
        return unary<Softplus>(layout(x), 1., 20.);
    }
    T capped_tanh(const T &x, float cap) const {
        return scale(unary<Tanh>(unary<Div>(layout(x), double(cap))), cap);
    }
    void pad_last(const T &x, size_t left, size_t right, const T &out) const {
        const auto axis = x->ndim() - 1;
        if (out->size(axis) != left + x->size(axis) + right) {
            throw std::invalid_argument("Invalid Gemma audio padding shape");
        }
        run<Fill>(out, 0., out);
        auto inner = out->narrow({{axis, left, x->size(axis)}});
        run<Copy>(x, false, inner);
    }
    T clipped(const T &x, const std::string &name, bool clip, bool channels_first = false) const {
        if (!clip) {
            return linear(x, name + ".linear", false, channels_first);
        }
        auto y = bounded(x, weight(name + ".input_min"), weight(name + ".input_max"));
        return bounded(linear(y, name + ".linear", false, channels_first), weight(name + ".output_min"), weight(name + ".output_max"));
    }
    T mm(const T &a, const T &b) const {
        Shape shape = a->shape();
        shape.back() = b->shape().back();
        auto out = alloc(shape, a->dtype());
        const bool full_fp32 = a->dtype() == D::kFloat32;
        GemmConfig cfg(full_fp32 ? GemmConfig::Fp32Precision::FullFp32 : GemmConfig::Fp32Precision::DefaultFast);
        cfg.set_implementation_index(Config::Automatic().implementation_index());
        execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly, cfg,
                                full_fp32 ? layout(a) : a, full_fp32 ? layout(b) : b,
                                std::optional<T>{}, std::optional<float>{1}, std::optional<float>{0},
                                std::optional<int>{}, std::optional<int>{}, out);
        return out;
    }
    T softmax(const T &x) const {
        return unary<Softmax>(x, int64_t(x->ndim() - 1), std::optional<D>{});
    }
    T rows(const T &table, const T &ids) const {
        auto out = alloc({ids->numel(), table->size(1)}, table->dtype());
        run<Embedding>(ids, table, std::optional<int64_t>{}, std::optional<double>{}, 2., false, false, out);
        return out;
    }
};
inline std::vector<int64_t> host_ids(runtime::Runtime &rt, const T &x) {
    if (!x || x->dtype() != D::kInt64 || !x->is_contiguous() || x->device() != rt.device()) {
        throw std::invalid_argument("Expected contiguous int64 Gemma metadata on worker device");
    }
    std::vector<int64_t> result(x->numel());
    rt.memcpyD2H(result.data(), x->data(), x->nbytes());
    return result;
}
T vision(const T &, const T &, const Json &, const Ops &, size_t tp_size, infinicclComm_t tp_comm);
T audio(const T &, const T &, const Json &, const Ops &);
} // namespace infinilm::models::gemma4::media
