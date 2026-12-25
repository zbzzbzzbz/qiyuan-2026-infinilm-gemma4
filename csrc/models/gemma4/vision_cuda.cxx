#include "../../engine/distributed/communication_group.hpp"
#include "native_media.hpp"
#include <cmath>

namespace infinilm::models::gemma4::media {
T vision(const T &pixels, const T &positions, const Json &cfg, const Ops &op,
         size_t tp_size, infinicclComm_t tp_comm) {
    const std::string root = "model.vision_tower.";
    const size_t batch = pixels->size(0), n = pixels->size(1), dim = cfg.at("head_dim"),
                 heads = cfg.at("num_attention_heads").get<size_t>() / tp_size,
                 kv = cfg.at("num_key_value_heads").get<size_t>() / tp_size,
                 width = cfg.at("hidden_size"), kernel = cfg.at("pooling_kernel_size"), area = kernel * kernel;
    if (!kernel || n % area || dim % 4 || !kv || heads % kv) {
        throw std::invalid_argument("Invalid Gemma vision geometry");
    }
    const auto bins = n / area;
    const bool clip = cfg.at("use_clipped_linears");
    const bool shard_mlp = shard_vision_mlp(cfg, tp_size);
    const double theta = cfg.at("rope_parameters").at("rope_theta");
    auto xy = host_ids(op.rt, positions);
    auto table = op.weight(root + "patch_embedder.position_embedding_table");
    auto table_size = table->size(1);
    std::vector<int64_t> xs(batch * n), ys(batch * n), retained;
    std::vector<float> present(batch * n), mask(batch * n), cosines(batch * n * dim), sines(batch * n * dim);
    std::vector<float> pooling(batch * bins * n);
    for (size_t b = 0; b < batch; ++b) {
        int64_t max_x = 0;
        for (size_t p = 0; p < n; ++p) {
            max_x = std::max(max_x, xy[2 * (b * n + p)]);
        }
        auto cols = (max_x + 1) / kernel;
        std::vector<bool> occupied(bins);
        for (size_t p = 0; p < n; ++p) {
            auto i = b * n + p;
            auto x = xy[2 * i], y = xy[2 * i + 1];
            bool pad = x == -1 && y == -1;
            if (!pad && (x < 0 || y < 0 || size_t(x) >= table_size || size_t(y) >= table_size)) {
                throw std::invalid_argument("Patch coordinate exceeds Gemma position table");
            }
            xs[i] = std::max<int64_t>(0, x);
            ys[i] = std::max<int64_t>(0, y) + table_size;
            auto bin = xs[i] / kernel + cols * (std::max<int64_t>(0, y) / kernel);
            if (bin >= bins) {
                throw std::invalid_argument("Patch coordinate exceeds Gemma pooling grid");
            }
            occupied[bin] = true;
            if (!pad) {
                pooling[(b * bins + bin) * n + p] = 1.f / area;
            }
            present[i] = pad ? 0.f : 1.f;
            mask[i] = pad ? -INFINITY : 0.f;
            for (size_t j = 0; j < dim; ++j) {
                const auto quarter = dim / 4;
                float angle = (j < dim / 2 ? x : y) * float(1.0 / std::pow(theta, double(j % quarter) / quarter));
                cosines[i * dim + j] = std::cos(angle);
                sines[i * dim + j] = (j / quarter % 2 ? 1.f : -1.f) * std::sin(angle);
            }
        }
        for (size_t bin = 0; bin < bins; ++bin) {
            if (occupied[bin]) {
                retained.push_back(b * bins + bin);
            }
        }
    }
    auto flat_table = table->view({2 * table_size, width});
    auto learned = op.binary<Add>(op.rows(flat_table, op.indices(xs)), op.rows(flat_table, op.indices(ys)))->view({batch, n, width});
    auto centered = op.binary<Add>(pixels, op.fill({1}, -.5, D::kBFloat16));
    auto x = op.binary<Add>(op.linear(op.scale(centered, 2), root + "patch_embedder.input_proj"),
                            op.binary<Mul>(learned, op.constant({batch, n, 1}, present, D::kBFloat16)));
    auto cos = op.constant({batch, n, 1, dim}, cosines, D::kBFloat16);
    auto sin = op.constant({batch, n, 1, dim}, sines, D::kBFloat16);
    auto padding = op.constant({batch, 1, 1, n}, mask, D::kBFloat16);
    auto rotary = [&](const T &t) {
        std::vector<T> parts;
        for (size_t j : {1, 0, 3, 2}) {
            parts.push_back(t->narrow({{3, j * dim / 4, dim / 4}}));
        }
        auto swapped = op.alloc(t->shape());
        for (size_t j = 0; j < parts.size(); ++j) {
            op.run<Copy>(parts[j], false, swapped->narrow({{3, j * dim / 4, dim / 4}}));
        }
        return op.binary<Add>(op.binary<Mul>(t, cos), op.binary<Mul>(swapped, sin));
    };
    auto head_layout = [&](const T &t, size_t count) {
        auto h = op.layout(t->permute({0, 2, 1, 3}))->view({batch * count, n * dim});
        if (heads != count) {
            std::vector<int64_t> ids(batch * heads);
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = i / (heads / count);
            }
            h = op.rows(h, op.indices(ids));
        }
        return h->view({batch * heads, n, dim});
    };
    auto project_output = [&](const T &input, const std::string &name, bool sharded) {
        auto projected = op.clipped(input, name, clip);
        if (sharded) {
            engine::distributed::allreduce_(op.rt, projected, projected, infinicclSum, tp_comm);
        }
        return projected;
    };
    for (int i = 0; i < cfg.at("num_hidden_layers").get<int>(); ++i) {
        auto layer = root + "encoder.layers." + std::to_string(i) + ".", att = layer + "self_attn.";
        auto z = op.norm(x, layer + "input_layernorm");
        auto project = [&](std::string kind, size_t count) {
            auto t = op.clipped(z, att + kind + "_proj", clip)->view({batch, n, count, dim});
            return op.norm(t, kind == "v" ? "" : att + kind + "_norm");
        };
        auto q = head_layout(rotary(project("q", heads)), heads);
        auto k = head_layout(rotary(project("k", kv)), kv);
        auto v = head_layout(project("v", kv), kv);
        // Flattening batch and head requires packed transposed keys for multiple images.
        auto keys = k->permute({0, 2, 1});
        if (batch > 1) {
            keys = op.layout(keys);
        }
        auto scores = op.mm(q, keys)->view({batch, heads, n, n});
        auto logits = op.cast(op.binary<Add>(scores, padding), D::kFloat32)->view({batch * heads, n, n});
        auto probs = op.cast(op.softmax(logits), D::kBFloat16);
        auto values = op.mm(probs, v)->view({batch, heads, n, dim});
        auto output = op.layout(values->permute({0, 2, 1, 3}))->view({batch, n, heads * dim});
        auto projected = project_output(output, att + "o_proj", tp_size > 1);
        x = op.binary<Add>(x, op.norm(projected, layer + "post_attention_layernorm"));
        auto f = op.norm(x, layer + "pre_feedforward_layernorm");
        auto gate = op.unary<Gelu>(op.clipped(f, layer + "mlp.gate_proj", clip), std::string("tanh"));
        auto product = op.binary<Mul>(gate, op.clipped(f, layer + "mlp.up_proj", clip));
        auto down = project_output(product, layer + "mlp.down_proj", shard_mlp);
        x = op.binary<Add>(x, op.norm(down, layer + "post_feedforward_layernorm"));
    }
    auto pool = op.mm(op.constant({batch, bins, n}, pooling, D::kFloat32), op.cast(x, D::kFloat32));
    auto selected = op.rows(op.cast(pool, D::kBFloat16)->view({batch * bins, width}), op.indices(retained));
    auto result = op.scale(op.cast(selected, D::kFloat32), std::sqrt(width));
    if (cfg.at("standardize").get<bool>()) {
        auto bias = op.scale(op.cast(op.weight(root + "std_bias"), D::kFloat32), -1);
        result = op.binary<Mul>(op.binary<Add>(result, bias), op.cast(op.weight(root + "std_scale"), D::kFloat32));
    }
    return op.cast(result, D::kBFloat16);
}
} // namespace infinilm::models::gemma4::media
