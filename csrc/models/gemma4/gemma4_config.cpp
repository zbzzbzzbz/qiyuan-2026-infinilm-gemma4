#include "gemma4_config.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {
namespace {
size_t dimension(const nlohmann::json &value, bool allow_zero = false) {
    if (!value.is_number_integer() || value.get<int64_t>() < (allow_zero ? 0 : 1)) {
        throw std::invalid_argument("Gemma4 configuration has an invalid dimension");
    }
    return value.get<size_t>();
}
} // namespace

TextConfig::TextConfig(const nlohmann::json &model) {
    if (model.at("model_type") != "gemma4") {
        throw std::invalid_argument("Expected gemma4 model_type");
    }
    const auto &text = model.at("text_config");
    hidden_size = dimension(text.at("hidden_size"));
    query_heads = dimension(text.at("num_attention_heads"));
    sliding_window = dimension(text.at("sliding_window"));
    ple_dim = dimension(text.at("hidden_size_per_layer_input"), true);
    const auto count = dimension(text.at("num_hidden_layers"));
    const auto shared = dimension(text.at("num_kv_shared_layers"), true);
    const auto &types = text.at("layer_types");
    if (!types.is_array() || types.size() != count || shared >= count) {
        throw std::invalid_argument("Invalid Gemma4 layer configuration");
    }
    // Each consumer reuses the last producer with its own attention type.
    size_t last_local = count, last_global = count;
    for (size_t i = 0; i < count; ++i) {
        const auto type = types.at(i).get<std::string>();
        const bool sliding = type == "sliding_attention";
        if (!sliding && type != "full_attention") {
            throw std::invalid_argument("Unsupported Gemma4 attention type: " + type);
        }
        auto &source = sliding ? last_local : last_global;
        if (i < count - shared) {
            source = i;
        }
        if (source == count) {
            throw std::invalid_argument("Missing Gemma4 KV producer for " + type);
        }
        const auto &rope = text.at("rope_parameters").at(type);
        const auto dim = dimension(text.at(sliding ? "head_dim" : "global_head_dim"));
        const bool shared_projection = !sliding && text.value("attention_k_eq_v", false);
        const auto heads = dimension(text.at(shared_projection ? "num_global_key_value_heads" : "num_key_value_heads"));
        const auto theta = rope.at("rope_theta").get<double>();
        const auto fraction = rope.value("partial_rotary_factor", 1.0);
        if (query_heads % heads || !std::isfinite(theta) || theta <= 0 || !std::isfinite(fraction) || fraction <= 0 || fraction > 1) {
            throw std::invalid_argument("Invalid Gemma4 GQA or RoPE geometry");
        }
        layers.push_back({sliding, shared_projection, dim, heads, source, theta, fraction});
    }
}
} // namespace infinilm::models::gemma4
