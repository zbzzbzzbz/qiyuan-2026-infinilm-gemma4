#include "../../global_state/forward_context.hpp"
#include "../model_factory.hpp"
#include "checkpoint.hpp"
#include "expert_routing.hpp"
#include "media.hpp"
#include "projection.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/cast.h>
#include <base/copy.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/softmax.h>
#include <base/tanh.h>
#include <base/topk.h>
#include <base/topk_softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <tuple>

namespace infinilm::models::gemma4 {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
using ModelConfigPtr = std::shared_ptr<config::ModelConfig>;
using Rank = engine::distributed::RankInfo;
using Context = global_state::ForwardContext;
using Backend = backends::AttentionBackend;
enum class Op { Add,
                Multiply,
                GeluMultiply,
                Scale,
                Softcap };

static ModelConfigPtr configure(ModelConfigPtr config) {
    auto &root = config->get_config_json();
    TextConfig parsed(root);
    const auto text = root.at("text_config");
    if (text.value("attention_bias", false) || !text.at("tie_word_embeddings").get<bool>()
        || text.at("hidden_activation") != "gelu_pytorch_tanh") {
        throw std::invalid_argument("Gemma 4 text requires tied embeddings, bias-free attention and tanh GELU");
    }
    for (auto it = text.begin(); it != text.end(); ++it) {
        if (!root.contains(it.key())) {
            root[it.key()] = it.value();
        }
    }
    return config;
}

// Device operations on the InfiniLM worker stream.
struct Ops {
    static constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;
    Runtime &rt;
    float eps;
    // A forward shares the same query positions and window size across layers.
    Tensor causal_mask;
    Tensor sliding_mask;
    Tensor alloc(const runtime::Shape &shape) { return Tensor::empty(rt, shape, DataType::kBFloat16); }
    static uint16_t bf16_bits(float x) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(bits));
        return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
    static float round_bf16(float x) {
        const uint32_t bits = uint32_t(bf16_bits(x)) << 16;
        std::memcpy(&x, &bits, sizeof(x));
        return x;
    }
    Tensor linear(const Tensor &x, const Tensor &w) {
        return projection(rt, x, w);
    }
    const Tensor &attention_mask(size_t tokens, size_t keys, size_t past, size_t window) {
        using namespace infini::ops;
        const bool sliding = window && keys > window;
        auto &cached = sliding ? sliding_mask : causal_mask;
        if (cached) {
            return cached;
        }
        const auto device = rt.device().type();
        const auto diagonal = static_cast<int64_t>(past);
        auto blocked = alloc({tokens, keys});
        auto mask = alloc(blocked->shape());
        execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(device),
                                blocked, -std::numeric_limits<double>::infinity(), blocked);
        execution::submit<Triu>(rt, device_only, Triu::DefaultConfig(device), blocked, diagonal + 1, mask);
        if (sliding) {
            auto outside_window = alloc(blocked->shape());
            execution::submit<Tril>(rt, device_only, Tril::DefaultConfig(device),
                                    blocked, diagonal - static_cast<int64_t>(window), outside_window);
            execution::submit<Add>(rt, device_only, Add::DefaultConfig(device), mask, outside_window, blocked);
            mask = std::move(blocked);
        }
        cached = std::move(mask);
        return cached;
    }
    Tensor attention(const Tensor &q, const Tensor &k, const Tensor &v, size_t past,
                     size_t heads, size_t kv_heads, size_t dim, size_t window,
                     const Tensor &vision_mask) {
        using namespace infini::ops;
        const auto device = rt.device().type();
        const size_t tokens = q->numel() / (heads * dim), group = heads / kv_heads;
        const size_t total_keys = past + tokens;
        const bool single_token_decode = past > 0 && tokens == 1 && !vision_mask;
        const bool windowed_decode = single_token_decode && window > 0;
        // The window includes the current token, already written to the cache.
        const size_t keys = windowed_decode ? std::min(total_keys, window) : total_keys;
        const size_t first_key = total_keys - keys;
        auto query = q->view({tokens, heads, dim})->permute({1, 0, 2});
        auto scores = alloc({heads, tokens, keys}), result = alloc({heads, tokens, dim});
        const auto config = Config::Automatic();
        auto mm = [&](const Tensor &a, const Tensor &b, const Tensor &out) {
            execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly, config, a, b,
                                    std::optional<Tensor>{}, std::optional<float>{1}, std::optional<float>{0},
                                    std::optional<int>{}, std::optional<int>{}, out);
        };
        const auto rows = group * tokens;
        const auto multiply_cache = [&](const Tensor &input, const Tensor &cache, const Tensor &out, bool transpose) {
            if (single_token_decode && kv_heads > 1) {
                // Batch over KV heads with the corresponding query heads as matrix rows.
                auto a = input->contiguous(rt)->view({kv_heads, rows, input->size(2)});
                auto b = cache->narrow({{0, first_key, keys}})->view({keys, kv_heads, dim})->permute({1, 0, 2})->contiguous(rt);
                auto c = out->view({kv_heads, rows, out->size(2)});
                auto rhs = transpose ? b->permute({0, 2, 1}) : b;
                mm(a, rhs, c);
                return;
            }
            // Fold query heads sharing a KV head into the rows of the same matrix.
            auto a = input->contiguous(rt)->view({heads * tokens, input->size(2)});
            auto c = out->view({heads * tokens, out->size(2)});
            for (size_t head = 0; head < kv_heads; ++head) {
                auto b = cache->narrow({{0, first_key, keys}, {1, head * dim, dim}});
                mm(a->narrow({{0, head * rows, rows}}), transpose ? b->permute({1, 0}) : b,
                   c->narrow({{0, head * rows, rows}}));
            }
        };
        multiply_cache(query, k, scores, true);
        if (!windowed_decode && (tokens > 1 || window > 0)) {
            const bool use_vision_mask = window && vision_mask;
            const auto &mask = use_vision_mask ? vision_mask : attention_mask(tokens, keys, past, window);
            if (!use_vision_mask) {
                const auto causal_diagonal = static_cast<int64_t>(past);
                // Clear excluded scores before adding -inf, including overflowed scores.
                execution::submit<Tril>(rt, device_only, Tril::DefaultConfig(device),
                                        scores, causal_diagonal, scores);
                if (window && keys > window) {
                    const auto sliding_diagonal = causal_diagonal - static_cast<int64_t>(window);
                    execution::submit<Triu>(rt, device_only, Triu::DefaultConfig(device),
                                            scores, sliding_diagonal + 1, scores);
                }
            }
            auto masked_scores = alloc(scores->shape());
            execution::submit<Add>(rt, device_only, Add::DefaultConfig(device), scores, mask, masked_scores);
            scores = std::move(masked_scores);
        }
        auto probs = alloc(scores->shape());
        execution::submit<Softmax>(rt, device_only, Softmax::DefaultConfig(device),
                                   scores, int64_t{-1}, std::optional<DataType>{}, probs);
        multiply_cache(probs, v, result, false);
        return result->permute({1, 0, 2})->contiguous(rt)->view(q->shape());
    }
    Tensor point(Op op, const Tensor &x, const Tensor &other = {}, float scale = 1.f) {
        using namespace infini::ops;
        auto out = alloc(x->shape());
        const auto device = rt.device().type();
        const auto automatic = Config::Automatic();
        if (op == Op::Add) {
            execution::submit<Add>(rt, device_only, Add::DefaultConfig(device), x, other, out);
            return out;
        }
        if (op == Op::Multiply || (op == Op::Scale && other)) {
            execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device), x, other, out);
            return out;
        }
        if (op == Op::Scale) {
            if (round_bf16(scale) == scale) {
                auto scalar = alloc({1});
                execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(device), scalar, double(scale), scalar);
                execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device), x, scalar, out);
                return out;
            }
            // Round the product once even when the scalar is not exactly BF16.
            auto input = Tensor::empty(rt, x->shape(), DataType::kFloat32);
            auto scaled = Tensor::empty(rt, x->shape(), DataType::kFloat32);
            auto scalar = Tensor::empty(rt, {1}, DataType::kFloat32);
            execution::submit<Cast>(rt, device_only, automatic, x, input);
            execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(device), scalar, double(scale), scalar);
            execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device), input, scalar, scaled);
            execution::submit<Cast>(rt, device_only, automatic, scaled, out);
            return out;
        }
        if (op == Op::Softcap) {
            auto scaled = point(Op::Scale, x, {}, 1.f / scale);
            execution::submit<Tanh>(rt, device_only, automatic, scaled, out);
            return point(Op::Scale, out, {}, scale);
        }
        if (op == Op::GeluMultiply) {
            auto activated = alloc(x->shape());
            execution::submit<Gelu>(rt, device_only, automatic, x, std::string("tanh"), activated);
            execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device), activated, other, out);
            return out;
        }
        throw std::invalid_argument("Unsupported Gemma 4 pointwise operation");
    }
    Tensor norm(const Tensor &x, size_t dim, const Tensor &weight = {}) {
        auto out = alloc(x->shape());
        using namespace infini::ops;
        const auto device = rt.device().type();
        auto w = weight;
        if (!w) {
            w = alloc({dim});
            execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(device), w, 1.0, w);
        }
        const auto rows = x->numel() / dim;
        execution::submit<RmsNorm>(rt, device_only, RmsNorm::DefaultConfig(device),
                                   x->view({rows, dim}), w, eps, out->view({rows, dim}));
        return out;
    }
    Tensor residual_norm(const Tensor &residual, const Tensor &input, size_t dim, const Tensor &weight,
                         const Tensor &scale = {}) {
        auto added = point(Op::Add, residual, norm(input, dim, weight));
        return scale ? point(Op::Scale, added, scale) : added;
    }
    Tensor embed(const Tensor &ids, const Tensor &weight, float scale) {
        const auto n = ids->numel(), width = weight->size(1);
        auto out = alloc({1, n, width});
        using infini::ops::Embedding;
        execution::submit<Embedding>(rt, device_only, Embedding::DefaultConfig(rt.device().type()),
                                     ids->view({1, n}), weight, out);
        // Transformers casts the scale buffer to the BF16 weight dtype.
        scale = round_bf16(scale);
        return scale == 1.f ? out : point(Op::Scale, out, {}, scale);
    }
    Tensor rotary(const Tensor &input, size_t heads, const Tensor &coefficients) {
        if (!coefficients) {
            return input;
        }
        const auto tokens = coefficients->size(0);
        const auto dim = input->shape().back() / heads;
        const auto half = dim / 2, pairs = coefficients->size(2) / 3;
        const auto head_rows = input->view({tokens, heads, dim});
        const auto slice = [&](const Tensor &x, size_t start, size_t count) {
            return x->narrow({{2, start, count}})->contiguous(rt);
        };
        auto left = slice(head_rows, 0, pairs);
        auto right = slice(head_rows, half, pairs);
        auto cosine = slice(coefficients, 0, pairs);
        auto sine = slice(coefficients, pairs, pairs);
        auto negative_sine = slice(coefficients, pairs * 2, pairs);

        // Each product is stored as BF16 before the final add or subtract.
        auto left_cos = point(Op::Multiply, left, cosine);
        auto right_sin = point(Op::Multiply, right, negative_sine);
        auto right_cos = point(Op::Multiply, right, cosine);
        auto left_sin = point(Op::Multiply, left, sine);
        auto out = alloc(head_rows->shape());
        using infini::ops::Copy;
        const auto config = Copy::DefaultConfig(rt.device().type());
        const auto write_slice = [&](size_t start, const Tensor &part) {
            execution::submit<Copy>(rt, device_only, config, part, false,
                                    out->narrow({{2, start, part->size(2)}}));
        };
        write_slice(0, point(Op::Add, left_cos, right_sin));
        if (pairs < half) {
            write_slice(pairs, head_rows->narrow({{2, pairs, half - pairs}}));
        }
        write_slice(half, point(Op::Add, right_cos, left_sin));
        if (half + pairs < dim) {
            write_slice(half + pairs, head_rows->narrow({{2, half + pairs, dim - half - pairs}}));
        }
        return out->view(input->shape());
    }
    std::vector<int64_t> route(const Tensor &x, const Tensor &scale, const Tensor &projection,
                               const Tensor &expert_scale, Tensor &ids, const Tensor &probabilities) {
        using namespace infini::ops;
        const auto device = rt.device().type();
        const auto hidden = x->shape().back();
        const auto normalized = norm(x, hidden);
        const auto scaled = point(Op::Multiply, normalized, scale);
        const auto input = point(Op::Scale, scaled, {}, static_cast<float>(1.0 / std::sqrt(double(hidden))));
        const auto logits = linear(input, projection)->view({ids->size(0), expert_scale->numel()});
        auto topk_weights = Tensor::empty(rt, ids->shape(), DataType::kFloat32);
        auto slot_indices = Tensor::empty(rt, ids->shape(), DataType::kInt32);
        const auto top = static_cast<int64_t>(ids->size(1));
        const auto config = Config::Automatic();
        using execution::detail::view;
        const std::optional<Tensor> none;
        if (TopkSoftmax::CanMake(
                config, view(logits), view(none), view(none), true,
                view(topk_weights), view(ids), view(slot_indices))) {
            execution::submit<TopkSoftmax>(rt, device_only, config,
                                           logits, none, none, true, topk_weights, ids, slot_indices);
        } else {
            // Softmax over the selected logits gives the renormalized probabilities.
            auto fp32_logits = Tensor::empty(rt, logits->shape(), DataType::kFloat32);
            auto selected_logits = Tensor::empty(rt, ids->shape(), DataType::kFloat32);
            execution::submit<Cast>(rt, device_only, config, logits, fp32_logits);
            execution::submit<Topk>(rt, device_only, config, fp32_logits,
                                    top, int64_t{-1}, true, true, selected_logits, ids);
            execution::submit<Softmax>(rt, device_only, config, selected_logits,
                                       int64_t{-1}, std::optional<DataType>{}, topk_weights);
        }

        auto selected = embed(ids, expert_scale->view({expert_scale->numel(), 1}), 1.f)->view(ids->shape());
        auto selected_fp32 = Tensor::empty(rt, ids->shape(), DataType::kFloat32);
        execution::submit<Cast>(rt, device_only, Config::Automatic(), selected, selected_fp32);
        execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device),
                               topk_weights, selected_fp32, probabilities);
        // Only expert IDs are needed by the host scheduler.
        std::vector<int64_t> host_ids(ids->numel());
        rt.memcpyD2H(host_ids.data(), ids->data(), ids->nbytes());
        return host_ids;
    }

    Tensor combine_experts(const Tensor &slots) {
        const auto tokens = slots->size(0), top = slots->size(1), width = slots->size(2);
        auto sum = alloc({1, tokens, width});
        using infini::ops::Fill;
        execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(rt.device().type()), sum, 0., sum);
        auto by_slot = slots->permute({1, 0, 2})->contiguous(rt);
        for (size_t slot = 0; slot < top; ++slot) {
            sum = point(Op::Add, sum, by_slot->narrow({{0, slot, 1}}));
        }
        return sum;
    }
    Tensor expert_slots(const Tensor &input, const Tensor &gate_up, const Tensor &down,
                        const Tensor &probabilities, const std::vector<int64_t> &ids, size_t first) {
        using namespace infini::ops;
        const auto device = rt.device().type();
        const auto tokens = probabilities->size(0), top = probabilities->size(1);
        const auto hidden = input->shape().back(), width = down->size(2);
        const auto groups = group_expert_routes(ids, top, first, gate_up->size(0));
        const auto count = groups.tokens.size();
        const auto zero = [&](const Tensor &out) {
            execution::submit<Fill>(rt, device_only, Fill::DefaultConfig(device), out, 0., out);
        };
        if (!count) {
            auto out = alloc({tokens, top, hidden});
            zero(out);
            return out;
        }

        const auto gather = [&](const Tensor &table, const std::vector<int64_t> &indices) {
            auto index = Tensor::empty(rt, {indices.size()}, DataType::kInt64);
            rt.memcpyH2D(index->data(), indices.data(), index->nbytes(), false);
            auto out = Tensor::empty(rt, {indices.size(), table->size(1)}, table->dtype());
            execution::submit<Embedding>(rt, device_only, Embedding::DefaultConfig(device), index, table, out);
            return out;
        };
        auto inputs = gather(input->view({tokens, hidden}), groups.tokens);
        auto scales = gather(probabilities->view({tokens * top, 1}), groups.routed_slots);
        auto packed = alloc({count + 1, hidden});
        zero(packed->narrow({{0, 0, 1}}));
        auto results = packed->narrow({{0, 1, count}});

        for (size_t expert = 0; expert < gate_up->size(0); ++expert) {
            const auto start = groups.offsets[expert];
            const auto size = groups.offsets[expert + 1] - start;
            if (!size) {
                continue;
            }
            auto rows = inputs->narrow({{0, start, size}});
            auto gate_weight = gate_up->narrow({{0, expert, 1}})->view({2 * width, hidden});
            auto down_weight = down->narrow({{0, expert, 1}})->view({hidden, width});
            auto pair = linear(rows, gate_weight);
            auto gate = pair->narrow({{1, 0, width}})->contiguous(rt);
            auto up = pair->narrow({{1, width, width}})->contiguous(rt);
            auto result = linear(point(Op::GeluMultiply, gate, up), down_weight);
            execution::submit<Copy>(rt, device_only, Copy::DefaultConfig(device), result, false,
                                    results->narrow({{0, start, size}}));
        }

        auto fp32 = Tensor::empty(rt, results->shape(), DataType::kFloat32);
        auto weighted = Tensor::empty(rt, results->shape(), DataType::kFloat32);
        execution::submit<Cast>(rt, device_only, Config::Automatic(), results, fp32);
        execution::submit<Mul>(rt, device_only, Mul::DefaultConfig(device), fp32, scales, weighted);
        execution::submit<Cast>(rt, device_only, Config::Automatic(), weighted, results);
        return gather(packed, groups.output_rows)->view({tokens, top, hidden});
    }
};

class TextModel final : public InfinilmModel {
    TextConfig cfg;
    float eps, cap;
    size_t experts = 0, top = 0, expert_begin = 0;
    size_t tp_size = 1;
    size_t tp_rank = 0;
    size_t vision_tp_size = 1;
    bool row_parallel_projections = false;
    infinicclComm_t tp_comm = nullptr;

    // Rank-major shards -> token-major full rows.
    Tensor gather_features(Runtime &rt, const Tensor &local) const {
        if (tp_size == 1 || experts) {
            return local;
        }
        const auto width = local->shape().back();
        const auto rows = local->numel() / width;
        auto all = Tensor::empty(rt, {tp_size, rows, width}, local->dtype());
        engine::distributed::allgather_(rt, all, local, tp_comm);
        auto shape = local->shape();
        shape.back() *= tp_size;
        // A single row already stores its feature shards consecutively in rank order.
        if (rows == 1) {
            return all->view(shape);
        }
        return all->permute({1, 0, 2})->contiguous(rt)->view(shape);
    }

    Tensor output_projection(Ops &op, const Tensor &local, const Tensor &weight) const {
        if (!row_parallel_projections) {
            return op.linear(local, weight);
        }
        auto output = op.linear(local, weight);
        engine::distributed::allreduce_(op.rt, output, output, infinicclSum, tp_comm);
        return output;
    }

    size_t max_context;
    // Producer slots have independent geometry. Reuse layers alias a producer by index.
    struct KV {
        Tensor k, v;
    };
    mutable std::vector<KV> cache;
    using RotaryGeometry = std::tuple<size_t, double, double>;
    std::map<RotaryGeometry, Tensor> rotary_tables;
    mutable size_t valid_length = 0;
    const Tensor &weight(const std::string &name) const {
        return local_weights_.at("model.language_model." + name).tensor();
    }

public:
    TextModel(Runtime &rt, ModelConfigPtr config, const Rank &rank, Backend backend, const layers::moe::EPConfig &)
        : cfg(config->get_config_json()), eps(config->get<float>("rms_norm_eps")),
          cap(config->get<float>("final_logit_softcapping")), max_context(config->get<size_t>("max_position_embeddings")) {
        validate_runtime_construction(config, rt, rank);
        if (rank.world_size != rank.tp_size || (rank.tp_size > 1 && (cfg.ple_dim || !rank.comm))
            || rt.device().type() == runtime::Device::Type::kCpu
            || config->get_dtype() != DataType::kBFloat16 || backend != Backend::STATIC_ATTN) {
            throw std::invalid_argument("Gemma 4 requires BF16 static attention on an accelerator; PLE requires one rank");
        }
        tp_size = rank.tp_size;
        tp_rank = rank.tp_rank;
        tp_comm = rank.comm;
        if (cfg.query_heads % tp_size) {
            throw std::invalid_argument("Gemma Q heads must divide evenly across ranks");
        }
        for (const auto &layer : cfg.layers) {
            if (layer.kv_heads % tp_size) {
                throw std::invalid_argument("Gemma KV heads must divide evenly across ranks");
            }
        }
        auto &text = config->get_ref("text_config");
        if (text.value("enable_moe_block", false)) {
            experts = text.at("num_experts");
            top = text.at("top_k_experts");
            if (top != 8 || experts % tp_size) {
                throw std::invalid_argument("Invalid Gemma expert partition");
            }
            expert_begin = rank.tp_rank * (experts / tp_size);
        }
        row_parallel_projections = tp_size > 1 && !experts;
        model_config_ = config;
        const auto &vision_config = config->get_ref("vision_config");
        // Row-parallel output projection must sum partials before any output clipping.
        if (row_parallel_projections && !vision_config.at("use_clipped_linears").get<bool>()
            && vision_config.at("num_attention_heads").get<size_t>() % tp_size == 0
            && vision_config.at("num_key_value_heads").get<size_t>() % tp_size == 0) {
            vision_tp_size = tp_size;
        }
        const bool shard_mlp = shard_vision_mlp(vision_config, vision_tp_size);
        for (const auto &[key, shape] : media_weight_shapes(config->get_config_json())) {
            auto partition_dim = shape.size();
            if (vision_tp_size > 1 && key.find("model.vision_tower.encoder.layers.") == 0
                && key.find("_proj.linear.weight") != std::string::npos) {
                const bool attention = key.find(".self_attn.") != std::string::npos;
                const bool mlp = shard_mlp && key.find(".mlp.") != std::string::npos;
                if (attention || mlp) {
                    const bool reduce_output = key.find(".o_proj.") != std::string::npos
                                            || key.find(".down_proj.") != std::string::npos;
                    partition_dim = reduce_output ? 1 : 0;
                }
            }
            bind_weight(key, weights::Weight(rt, shape, DataType::kBFloat16, partition_dim, tp_rank, tp_size));
        }
        for (const auto &[key, shape] : text_weight_shapes(cfg, config->get_ref("text_config"))) {
            const bool shard = !experts && key.find("model.language_model.layers.") == 0 && (key.find("_proj.weight") != std::string::npos) && !cfg.ple_dim;
            auto partition_dim = shape.size();
            if (shard || key.find(".experts.") != std::string::npos) {
                const bool shard_input = row_parallel_projections
                                      && (key.find(".o_proj.weight") != std::string::npos
                                          || key.find(".down_proj.weight") != std::string::npos);
                partition_dim = shard_input ? 1 : 0;
            }
            bind_weight(key, weights::Weight(rt, shape, DataType::kBFloat16,
                                             partition_dim, rank.tp_rank, tp_size));
        }
        cfg.query_heads /= experts ? 1 : tp_size;
        for (auto &layer : cfg.layers) {
            layer.kv_heads /= experts ? 1 : tp_size;
        }
    }
    void reset_cache(const cache::CacheConfig *spec, Context &ctx, Backend, const Rank &) override {
        auto stat = dynamic_cast<const cache::StaticKVCacheConfig *>(spec);
        if (!stat || stat->max_batch_size() != 1) {
            throw std::invalid_argument("Gemma4 expects StaticKVCacheConfig with batch size one");
        }
        auto &rt = ctx.require_runtime();
        const auto requested = stat->max_cache_len();
        const auto len = requested ? std::min(max_context, requested) : max_context;
        std::vector<KV> slots(cfg.layers.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            auto &layer = cfg.layers[i];
            if (layer.kv_source_layer != i) {
                continue;
            }
            runtime::Shape shape{len, layer.kv_heads * layer.head_dim};
            slots[i] = {Tensor::empty(rt, shape, DataType::kBFloat16), Tensor::empty(rt, shape, DataType::kBFloat16)};
        }
        decltype(rotary_tables) tables;
        for (const auto &layer : cfg.layers) {
            const auto dim = layer.head_dim;
            const RotaryGeometry geometry{dim, layer.rope_theta, layer.rotary_fraction};
            auto [entry, inserted] = tables.try_emplace(geometry);
            const auto pairs = static_cast<size_t>(dim * layer.rotary_fraction / 2);
            if (!inserted || !pairs) {
                continue;
            }
            std::vector<float> frequencies(pairs);
            for (size_t j = 0; j < pairs; ++j) {
                frequencies[j] = 1.f / std::pow(static_cast<float>(layer.rope_theta), float(2 * j) / dim);
            }
            const auto make_table = [&](const float *inverse) {
                // These coefficients depend only on the position and model geometry.
                const auto width = pairs * 3;
                std::vector<uint16_t> host_table(len * width);
                for (size_t pos = 0; pos < len; ++pos) {
                    auto row = host_table.begin() + pos * width;
                    for (size_t j = 0; j < pairs; ++j) {
                        const float angle = float(pos) * inverse[j];
                        const float sine = std::sin(angle);
                        row[j] = Ops::bf16_bits(std::cos(angle));
                        row[pairs + j] = Ops::bf16_bits(sine);
                        row[pairs * 2 + j] = Ops::bf16_bits(-sine);
                    }
                }
                auto table = Tensor::empty(rt, {len, width}, DataType::kBFloat16);
                rt.memcpyH2D(table->data(), host_table.data(), table->nbytes(), false);
                return table;
            };
            entry->second = make_table(frequencies.data());
        }
        cache_config_ = stat->unique_copy();
        rotary_tables.swap(tables);
        cache.swap(slots);
        valid_length = 0;
    }
    Output forward(const Input &in, Context &ctx) const override {
        auto &rt = ctx.require_runtime();
        rt.assertOwnerThread();
        if (rt.isGraphRecording() || in.block_tables || cache.empty()) {
            throw std::invalid_argument("Gemma4 text needs eager static-cache generation");
        }
        const auto ids = in.input_ids.value(), positions = in.position_ids.value();
        if (ids->ndim() != 2 || ids->size(0) != 1 || ids->dtype() != DataType::kInt64 || positions->dtype() != DataType::kInt64 || positions->numel() != ids->numel()) {
            throw std::invalid_argument("Expected one unpadded text sequence and matching INT64 positions");
        }
        const auto n = ids->numel(), h = cfg.hidden_size, p = cfg.ple_dim, layers = cfg.layers.size();
        size_t past;
        if (ctx.attn_metadata.first_past_sequence_length) {
            past = *ctx.attn_metadata.first_past_sequence_length;
        } else {
            int32_t length;
            rt.memcpyD2H(&length, in.past_sequence_lengths.value()->data(), sizeof(length));
            past = length;
        }
        const auto capacity = cache[0].k->size(0);
        if (!n || past > capacity || n > capacity - past || (past && past != valid_length)) {
            throw std::invalid_argument("Invalid Gemma4 cache continuation or capacity");
        }
        valid_length = 0;
        Ops op{rt, eps};
        if (in.pixel_values.has_value() != in.tgt_sizes.has_value() || (in.pixel_values && past)) {
            throw std::invalid_argument("Gemma media features and metadata belong together in prefill");
        }
        Tensor vision_mask;
        const auto &config = model_config_->get_config_json();
        const bool use_image_blocks = in.pixel_values && !in.pixel_values->empty()
                                   && config.at("text_config").value("use_bidirectional_attention", nlohmann::json(nullptr)) == "vision";
        std::vector<int32_t> image_block_ends;
        auto lookup_ids = in.pixel_values ? media_lookup_ids(rt, ids, config, use_image_blocks ? &image_block_ends : nullptr) : ids;
        if (use_image_blocks) {
            // Image tokens can attend through the end of their block inside the sliding window.
            std::vector<uint16_t> mask(n * n, Ops::bf16_bits(-std::numeric_limits<float>::infinity()));
            for (size_t row = 0; row < n; ++row) {
                const auto end = row + 1;
                const auto begin = end > cfg.sliding_window ? end - cfg.sliding_window : 0;
                std::fill(mask.begin() + row * n + begin, mask.begin() + row * n + image_block_ends[row] + 1, 0);
            }
            vision_mask = op.alloc({n, n});
            rt.memcpyH2D(vision_mask->data(), mask.data(), vision_mask->nbytes(), false);
        }
        auto x = op.embed(lookup_ids, weight("embed_tokens.weight"), std::sqrt(h));
        Tensor ple;
        if (in.pixel_values) {
            merge_media(rt, x, ids, *in.pixel_values, *in.tgt_sizes, config, local_weights_, vision_tp_size, tp_comm);
        }
        if (p) {
            ple = op.embed(lookup_ids, weight("embed_tokens_per_layer.weight"), std::sqrt(p));
            auto projected = op.linear(x, weight("per_layer_model_projection.weight"));
            projected = op.point(Op::Scale, projected, {}, 1.f / std::sqrt(h));
            ple = op.point(Op::Scale, op.point(Op::Add, op.norm(projected, p, weight("per_layer_projection_norm.weight")), ple), {}, std::sqrt(0.5f));
            ple = ple->view({n, layers, p});
        }
        auto rotary_positions = positions->contiguous(rt)->view({1, n});
        std::map<RotaryGeometry, Tensor> rotary_coefficients;
        for (size_t i = 0; i < layers; ++i) {
            const auto &layer = cfg.layers[i];
            const auto dim = layer.head_dim;
            const std::string prefix = "layers." + std::to_string(i) + ".";
            auto w = [&](const std::string &name) -> const Tensor & { return weight(prefix + name + ".weight"); };
            auto normalized = op.norm(x, h, w("input_layernorm"));
            const RotaryGeometry geometry{dim, layer.rope_theta, layer.rotary_fraction};
            auto [coefficients, new_geometry] = rotary_coefficients.try_emplace(geometry);
            if (new_geometry) {
                const auto &table = rotary_tables.at(geometry);
                if (table) {
                    coefficients->second = op.embed(rotary_positions, table, 1.f)->view({n, 1, table->size(1)});
                }
            }
            auto q = op.norm(op.linear(normalized, w("self_attn.q_proj")), dim, w("self_attn.q_norm"));
            q = op.rotary(q, cfg.query_heads, coefficients->second);
            auto &kv = cache[layer.kv_source_layer];
            if (layer.kv_source_layer == i) {
                auto raw_key = op.linear(normalized, w("self_attn.k_proj"));
                auto k = op.norm(raw_key, dim, w("self_attn.k_norm"));
                k = op.rotary(k, layer.kv_heads, coefficients->second);
                auto v = op.norm(layer.shared_kv_projection ? raw_key : op.linear(normalized, w("self_attn.v_proj")), dim);
                using infini::ops::Copy;
                const auto config = Copy::DefaultConfig(rt.device().type());
                execution::submit<Copy>(rt, Ops::device_only, config, k->view({n, layer.kv_heads * dim}),
                                        false, kv.k->narrow({{0, past, n}}));
                execution::submit<Copy>(rt, Ops::device_only, config, v->view({n, layer.kv_heads * dim}),
                                        false, kv.v->narrow({{0, past, n}}));
            }
            auto attended = op.attention(q, kv.k, kv.v, past, cfg.query_heads, layer.kv_heads, dim,
                                         layer.sliding ? cfg.sliding_window : 0, vision_mask);
            auto att_out = output_projection(op, attended, w("self_attn.o_proj"));
            x = op.residual_norm(x, att_out, h, w("post_attention_layernorm"));
            normalized = op.norm(x, h, w("pre_feedforward_layernorm"));
            auto gate = op.linear(normalized, w("mlp.gate_proj"));
            auto up = op.linear(normalized, w("mlp.up_proj"));
            auto ff = op.point(Op::GeluMultiply, gate, up);
            auto down = output_projection(op, ff, w("mlp.down_proj"));
            if (experts) {
                auto shared = op.norm(down, h, w("post_feedforward_layernorm_1"));
                auto ids = Tensor::empty(rt, {n, top}, DataType::kInt64);
                auto probs = Tensor::empty(rt, {n, top}, DataType::kFloat32);
                auto host_ids = op.route(x, weight(prefix + "router.scale"), w("router.proj"),
                                         weight(prefix + "router.per_expert_scale"), ids, probs);
                const char *capture = (!expert_begin && !past) ? std::getenv("GEMMA_MOE_CAPTURE") : nullptr;
                auto dump = [&](const char *suffix, const Tensor &v) {
                    if (!capture) {
                        return;
                    }
                    std::vector<char> host(v->nbytes());
                    rt.memcpyD2H(host.data(), v->data(), host.size());
                    std::ofstream file(std::string(capture) + "/" + std::to_string(i) + suffix, std::ios::binary);
                    file.write(host.data(), host.size());
                    if (!file) {
                        throw std::runtime_error("Failed to write Gemma router diagnostic");
                    }
                };
                dump(".input", x);
                dump(".ids", ids);
                dump(".weights", probs);
                auto input = op.norm(x, h, w("pre_feedforward_layernorm_2"));
                auto slots = op.expert_slots(input, weight(prefix + "experts.gate_up_proj"),
                                             weight(prefix + "experts.down_proj"), probs, host_ids, expert_begin);
                if (tp_size > 1) {
                    engine::distributed::allreduce_(rt, slots, slots, infinicclSum, tp_comm);
                }
                auto agg = op.combine_experts(slots);
                dump(".expert_input", input);
                dump(".expert_output", agg);
                down = op.point(Op::Add, shared, op.norm(agg, h, w("post_feedforward_layernorm_2")));
            }
            x = op.residual_norm(x, down, h, w("post_feedforward_layernorm"));
            if (p) {
                auto identity = ple->narrow({{1, i, 1}})->contiguous(rt)->view({1, n, p});
                auto gated = op.point(Op::GeluMultiply, op.linear(x, w("per_layer_input_gate")), identity);
                x = op.residual_norm(x, op.linear(gated, w("per_layer_projection")), h,
                                     w("post_per_layer_input_norm"), weight(prefix + "layer_scalar"));
            } else {
                x = op.point(Op::Scale, x, weight(prefix + "layer_scalar"));
            }
        }
        x = op.norm(x, h, weight("norm.weight"));
        auto sample_input = in.sample_all_positions ? x : x->narrow({{1, n - 1, 1}});
        auto head_weight = weight("embed_tokens.weight");
        const auto vocab_size = head_weight->size(0);
        const bool shard_vocab = tp_size > 1 && !experts && vocab_size % tp_size == 0;
        if (shard_vocab) {
            // Only the output projection is sharded. Input embedding still indexes the full table.
            const auto local_vocab = vocab_size / tp_size;
            head_weight = head_weight->narrow({{0, tp_rank * local_vocab, local_vocab}});
        }
        auto scores = op.linear(sample_input, head_weight);
        if (shard_vocab) {
            scores = gather_features(rt, scores);
        }
        auto logits = op.point(Op::Softcap, scores, {}, cap);
        valid_length = past + n;
        return {logits, x};
    }
};
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4, TextModel, configure);
} // namespace infinilm::models::gemma4
