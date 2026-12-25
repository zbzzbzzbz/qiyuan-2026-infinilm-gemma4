#include "checkpoint.hpp"

namespace infinilm::models::gemma4 {
CheckpointShapes text_weight_shapes(const TextConfig &cfg, const nlohmann::json &text) {
    CheckpointShapes shapes;
    const auto h = cfg.hidden_size, p = cfg.ple_dim, n = cfg.layers.size();
    const size_t vocab = text.at("vocab_size"), intermediate = text.at("intermediate_size");
    const std::string root = "model.language_model.";
    shapes[root + "embed_tokens.weight"] = {vocab, h};
    shapes[root + "norm.weight"] = {h};
    if (p) {
        shapes[root + "embed_tokens_per_layer.weight"] = {text.at("vocab_size_per_layer_input").get<size_t>(), n * p};
        shapes[root + "per_layer_model_projection.weight"] = {n * p, h};
        shapes[root + "per_layer_projection_norm.weight"] = {p};
    }
    for (size_t i = 0; i < n; ++i) {
        const auto &layer = cfg.layers[i];
        const auto prefix = root + "layers." + std::to_string(i) + ".";
        const auto attn = prefix + "self_attn.";
        const size_t dim = layer.head_dim;
        shapes[attn + "q_proj.weight"] = {cfg.query_heads * dim, h};
        shapes[attn + "o_proj.weight"] = {h, cfg.query_heads * dim};
        shapes[attn + "q_norm.weight"] = {dim};
        const bool producer = layer.kv_source_layer == i;
        if (producer) {
            shapes[attn + "k_proj.weight"] = {layer.kv_heads * dim, h};
            if (!layer.shared_kv_projection) {
                shapes[attn + "v_proj.weight"] = {layer.kv_heads * dim, h};
            }
            shapes[attn + "k_norm.weight"] = {dim};
        }
        const auto width = intermediate * ((!producer && text.at("use_double_wide_mlp").get<bool>()) ? 2 : 1);
        shapes[prefix + "mlp.gate_proj.weight"] = shapes[prefix + "mlp.up_proj.weight"] = {width, h};
        shapes[prefix + "mlp.down_proj.weight"] = {h, width};
        for (const auto *name : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                                 "post_feedforward_layernorm"}) {
            shapes[prefix + name + ".weight"] = {h};
        }
        if (text.value("enable_moe_block", false)) {
            const size_t experts = text.at("num_experts"), width = text.at("moe_intermediate_size");
            shapes[prefix + "experts.gate_up_proj"] = {experts, 2 * width, h};
            shapes[prefix + "experts.down_proj"] = {experts, h, width};
            shapes[prefix + "router.scale"] = {h};
            shapes[prefix + "router.per_expert_scale"] = {experts};
            shapes[prefix + "router.proj.weight"] = {experts, h};
            for (auto name : {"post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"}) {
                shapes[prefix + name + ".weight"] = {h};
            }
        }
        if (p) {
            shapes[prefix + "post_per_layer_input_norm.weight"] = {h};
            shapes[prefix + "per_layer_input_gate.weight"] = {p, h};
            shapes[prefix + "per_layer_projection.weight"] = {h, p};
        }
        shapes[prefix + "layer_scalar"] = {1};
    }
    return shapes;
}
} // namespace infinilm::models::gemma4
