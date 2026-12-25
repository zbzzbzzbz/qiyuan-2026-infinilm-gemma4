#include "native_media.hpp"
#include <cmath>
#include <cstring>

namespace infinilm::models::gemma4::media {
// The checkpoint loader casts the relative-position buffer to BF16. The
// position product also rounds to BF16 before sin/cos (including on padding).
static float bf16_value(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&value, &bits, sizeof(bits));
    return value;
}
T audio(const T &features, const T &metadata, const Json &cfg, const Ops &op) {
    const std::string root = "model.audio_tower.", sub = root + "subsample_conv_projection.";
    const size_t b = features->size(0);
    auto valid = host_ids(op.rt, metadata);
    for (auto &frame : valid) {
        frame = frame != 0;
    }
    auto x = features->unsqueeze(1);
    for (size_t i = 0; i < 2; ++i) {
        const auto path = sub + "layer" + std::to_string(i) + ".";
        auto w = op.weight(path + "conv.weight");
        size_t frames = x->size(2), n = (frames + 1) / 2, f = (x->size(3) + 1) / 2, c = w->size(0);
        auto mask = op.constant({b, 1, frames, 1}, std::vector<float>(valid.begin(), valid.end()), D::kBFloat16);
        auto conv = op.alloc({b, c, n, f});
        using V = std::vector<int64_t>;
        op.run<Conv2d>(op.binary<Mul>(x, mask), w, std::optional<T>{}, V{2, 2}, V{1, 1}, V{1, 1}, int64_t(1), conv);
        auto order = op.layout(conv->permute({0, 2, 3, 1}))->view({b * n * f, c});
        auto normalized = op.unary<LayerNorm>(order, op.weight(path + "norm.weight"), std::optional<T>{}, op.eps);
        x = op.layout(op.unary<Relu>(normalized)->view({b, n, f, c})->permute({0, 3, 1, 2}));
        std::vector<int64_t> down(b * n);
        for (size_t j = 0; j < b * n; ++j) {
            down[j] = valid[j / n * frames + j % n * 2];
        }
        valid.swap(down);
    }
    size_t n = x->size(2);
    x = op.linear(op.layout(x->permute({0, 2, 3, 1}))->view({b, n, x->size(3) * x->size(1)}), sub + "input_proj_linear");
    size_t h = x->size(2), heads = cfg.at("num_attention_heads"), dim = h / heads, chunk = cfg.at("attention_chunk_size");
    size_t left = cfg.at("attention_context_left").get<size_t>() - 1, right = cfg.at("attention_context_right");
    size_t ctx = chunk + left + right, blocks = (n + chunk - 1) / chunk, group = b * blocks, half = ctx / 2 + 1;
    float cap = cfg.at("attention_logit_cap"), invalid = cfg.at("attention_invalid_logits_value");
    std::vector<int64_t> qids(group * chunk), kids(group * ctx);
    std::vector<float> keep_k(group * ctx), keep_q(group * chunk), mask(group * chunk * ctx), phase(half * h);
    for (size_t i = 0; i < group; ++i) {
        auto batch = i / blocks, start = i % blocks * chunk;
        for (size_t j = 0; j < ctx; ++j) {
            int64_t k = int64_t(start + j) - int64_t(left);
            bool inside = k >= 0 && size_t(k) < n;
            kids[i * ctx + j] = batch * n + (inside ? k : 0);
            keep_k[i * ctx + j] = inside;
            for (size_t r = 0; r < chunk; ++r) {
                size_t q = start + r;
                int64_t delta = int64_t(q) - k;
                bool ok = q < n && inside && valid[kids[i * ctx + j]] && (delta >= 0 ? size_t(delta) < left : size_t(-delta) < right);
                mask[(i * chunk + r) * ctx + j] = ok ? 0 : invalid;
            }
        }
        for (size_t r = 0; r < chunk; ++r) {
            qids[i * chunk + r] = batch * n + (start + r < n ? start + r : 0);
            keep_q[i * chunk + r] = start + r < n;
        }
    }
    for (size_t i = 0; i < half; ++i) {
        for (size_t j = 0; j < h / 2; ++j) {
            float inverse = bf16_value(std::exp(float(j) * float(-std::log(10000.) / (h / 2 - 1))));
            float a = bf16_value(float(half - 1 - i) * inverse);
            phase[i * h + j] = std::sin(a);
            phase[i * h + j + h / 2] = std::cos(a);
        }
    }
    auto positions = op.constant({half, h}, phase, D::kBFloat16);
    auto qi = op.indices(qids), ki = op.indices(kids);
    auto qmask = op.constant({group * chunk, 1}, keep_q, D::kFloat32), kmask = op.constant({group * ctx, 1}, keep_k, D::kFloat32);
    auto invalid_mask = op.constant({group, 1, chunk, ctx}, mask, D::kFloat32);
    std::vector<float> allowed(mask.size());
    std::transform(mask.begin(), mask.end(), allowed.begin(), [](float v) { return v == 0 ? 1.f : 0.f; });
    auto allowed_mask = op.constant({group, 1, chunk, ctx}, allowed, D::kFloat32);
    const float bound = cfg.at("gradient_clipping"), residual = cfg.at("residual_weight");
    auto lo = op.fill({1}, -bound, D::kBFloat16), hi = op.fill({1}, bound, D::kBFloat16);
    auto clamp = [&](const T &t) { return op.bounded(t, lo, hi); };
    const bool clip = cfg.at("use_clipped_linears");
    auto ff = [&](const T &t, const std::string &p) {
        auto f = op.norm(clamp(t), p + "pre_layer_norm");
        f = op.unary<Silu>(op.clipped(f, p + "ffw_layer_1", clip));
        f = op.norm(clamp(op.clipped(f, p + "ffw_layer_2", clip)), p + "post_layer_norm");
        return op.binary<Add>(t, op.scale(f, residual));
    };
    auto attend = [&](const T &input, const std::string &p) {
        auto project = [&](const std::string &k) {
            return op.cast(op.clipped(input, p + k + "_proj", clip), D::kFloat32)->view({b * n, h});
        };
        auto window = [&](const T &t, bool query) {
            size_t len = query ? chunk : ctx;
            auto gathered = op.binary<Mul>(op.rows(t, query ? qi : ki), query ? qmask : kmask);
            return op.layout(gathered->view({group, len, heads, dim})->permute({0, 2, 1, 3}))->view({group * heads, len, dim});
        };
        auto scale = op.softplus(op.weight(p + "per_dim_scale"));
        auto qs = op.scale(project("q"), 1. / (std::sqrt(dim) * std::log(2.)))->view({b * n, heads, dim});
        auto q = window(op.binary<Mul>(qs, op.cast(scale, D::kFloat32))->view({b * n, h}), true);
        auto k = window(op.scale(project("k"), std::log1p(std::exp(1.)) / std::log(2.)), false);
        auto v = window(project("v"), false);
        auto ac = op.mm(q, op.layout(k->permute({0, 2, 1})));
        auto rel = op.cast(op.linear(positions, p + "relative_k_proj"), D::kFloat32)->view({half, heads, dim});
        // Relative keys are shared across all chunks of one recording. Keep
        // sequence rows together in this GEMM, just like the checkpoint model.
        auto q_tokens = op.layout(q->view({b, blocks, heads, chunk, dim})->permute({0, 1, 3, 2, 4}))->view({b, blocks * chunk, heads, dim});
        auto rel_t = rel->permute({1, 2, 0});
        auto relative_scores = op.alloc({b, heads, blocks * chunk, half}, D::kFloat32);
        for (size_t item = 0; item < b; ++item) {
            auto query = q_tokens->narrow({{0, item, 1}})->view({blocks * chunk, heads, dim})->permute({1, 0, 2});
            auto block_scores = op.mm(query, rel_t);
            auto dest = relative_scores->narrow({{0, item, 1}})->view(block_scores->shape());
            op.run<Copy>(block_scores, false, dest);
        }
        auto bd = op.layout(relative_scores->view({b, heads, blocks, chunk, half})->permute({0, 2, 1, 3, 4}))->view({group * heads, chunk, half});
        auto pad = op.alloc({group * heads, chunk, ctx + 1}, D::kFloat32);
        op.pad_last(bd, 0, ctx + 1 - half, pad);
        // Each relative-position row has one extra column before the blockwise shift.
        auto shifted = op.layout(pad->view({group * heads, chunk * (ctx + 1)})->narrow({{1, 0, chunk * ctx}}))->view(ac->shape());
        auto sum = op.binary<Add>(ac, shifted);
        // Round the quotient to FP32, as in a tensor-by-scalar division.
        auto capped = op.capped_tanh(sum, cap);
        auto scores = op.binary<Add>(op.binary<Mul>(capped->view({group, heads, chunk, ctx}), allowed_mask), invalid_mask);
        auto out = op.mm(op.softmax(scores)->view(ac->shape()), v)->view({group, heads, chunk, dim});
        auto merged = op.layout(out->permute({0, 2, 1, 3}))->view({b, blocks * chunk, h});
        return op.clipped(op.cast(op.layout(merged->narrow({{1, 0, n}})), D::kBFloat16), p + "post", clip);
    };
    for (int i = 0; i < cfg.at("num_hidden_layers").get<int>(); ++i) {
        auto l = root + "layers." + std::to_string(i) + ".", conv = l + "lconv1d.";
        x = ff(x, l + "feed_forward1.");
        auto y = attend(op.norm(clamp(x), l + "norm_pre_attn"), l + "self_attn.");
        x = op.binary<Add>(x, op.norm(clamp(y), l + "norm_post_attn"));
        y = op.clipped(op.norm(x, conv + "pre_layer_norm"), conv + "linear_start", clip);
        // GLU has one BF16 output. Keep sigmoid and multiplication in float
        // so the split implementation rounds only after both operations.
        auto gate = op.unary<Sigmoid>(op.cast(op.layout(y->narrow({{2, h, h}})), D::kFloat32));
        auto value = op.cast(op.layout(y->narrow({{2, 0, h}})), D::kFloat32);
        y = op.layout(op.cast(op.binary<Mul>(value, gate), D::kBFloat16)->permute({0, 2, 1}));
        auto filter = op.weight(conv + "depthwise_conv1d.weight");
        size_t extra = filter->size(2) - 1;
        auto padded = op.alloc({b, h, n + extra}), c = op.alloc({b, h, n});
        using V = std::vector<int64_t>;
        op.pad_last(y, extra, 0, padded);
        op.run<Conv1d>(padded, filter, std::optional<T>{}, V{1}, V{0}, V{1}, int64_t(h), c);
        auto bounded_channels = clamp(c);
        auto normalized = op.alloc({b, n, h});
        for (size_t item = 0; item < b; ++item) {
            auto frames = bounded_channels->narrow({{0, item, 1}})->view({h, n})->permute({1, 0});
            auto dest = normalized->narrow({{0, item, 1}})->view({n, h});
            auto rows = op.norm(frames, conv + "conv_norm");
            op.run<Copy>(rows, false, dest);
        }
        y = op.unary<Silu>(normalized);
        x = op.binary<Add>(x, op.clipped(y, conv + "linear_end", clip, true));
        x = op.norm(clamp(ff(x, l + "feed_forward2.")), l + "norm_out");
    }
    auto out = op.linear(x, root + "output_proj", true);
    std::vector<int64_t> keep;
    for (size_t i = 0; i < valid.size(); ++i) {
        if (valid[i]) {
            keep.push_back(i);
        }
    }
    return op.rows(out->view({b * n, out->size(2)}), op.indices(keep));
}
} // namespace infinilm::models::gemma4::media
