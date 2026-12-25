#pragma once

#include <cstddef>
#include <nlohmann/json.hpp>
#include <vector>

namespace infinilm::models::gemma4 {

struct AttentionLayerConfig {
    bool sliding;
    bool shared_kv_projection;
    size_t head_dim;
    size_t kv_heads;
    size_t kv_source_layer;
    double rope_theta;
    double rotary_fraction;
};

struct TextConfig {
    size_t hidden_size;
    size_t query_heads;
    size_t sliding_window;
    size_t ple_dim;
    std::vector<AttentionLayerConfig> layers;

    explicit TextConfig(const nlohmann::json &model);
};

} // namespace infinilm::models::gemma4
