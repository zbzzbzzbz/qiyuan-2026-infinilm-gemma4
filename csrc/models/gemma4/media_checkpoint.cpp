#include "checkpoint.hpp"

namespace infinilm::models::gemma4 {
CheckpointShapes media_weight_shapes(const nlohmann::json &root) {
    CheckpointShapes result;
    auto projection = [&](const std::string &prefix, size_t out, size_t in, bool clip) {
        result[prefix + ".linear.weight"] = {out, in};
        if (clip) {
            for (auto suffix : {".input_min", ".input_max", ".output_min", ".output_max"}) {
                result[prefix + suffix] = {};
            }
        }
    };
    const auto &v = root.at("vision_config");
    const size_t h = v.at("hidden_size"), d = v.at("head_dim"), patch = v.at("patch_size");
    const size_t q = d * v.at("num_attention_heads").get<size_t>(), kv = d * v.at("num_key_value_heads").get<size_t>();
    const size_t f = v.at("intermediate_size"), text = root.at("text_config").at("hidden_size");
    const std::string vision = "model.vision_tower.";
    result[vision + "patch_embedder.input_proj.weight"] = {h, 3 * patch * patch};
    result[vision + "patch_embedder.position_embedding_table"] = {2, v.at("position_embedding_size").get<size_t>(), h};
    if (v.at("standardize").get<bool>()) {
        result[vision + "std_bias"] = result[vision + "std_scale"] = {h};
    }
    result["model.embed_vision.embedding_projection.weight"] = {text, h};
    for (int i = 0; i < v.at("num_hidden_layers").get<int>(); ++i) {
        auto layer = vision + "encoder.layers." + std::to_string(i) + ".";
        bool clip = v.at("use_clipped_linears");
        for (auto name : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            result[layer + name + ".weight"] = {h};
        }
        projection(layer + "self_attn.q_proj", q, h, clip);
        projection(layer + "self_attn.k_proj", kv, h, clip);
        projection(layer + "self_attn.v_proj", kv, h, clip);
        projection(layer + "self_attn.o_proj", h, q, clip);
        result[layer + "self_attn.q_norm.weight"] = result[layer + "self_attn.k_norm.weight"] = {d};
        projection(layer + "mlp.up_proj", f, h, clip);
        projection(layer + "mlp.gate_proj", f, h, clip);
        projection(layer + "mlp.down_proj", h, f, clip);
    }
    if (!root.contains("audio_config") || root.at("audio_config").is_null()) {
        return result;
    }
    const auto &a = root.at("audio_config");
    const size_t width = a.at("hidden_size"), out = a.at("output_proj_dims"), kernel = a.at("conv_kernel_size");
    const size_t c0 = a.at("subsampling_conv_channels").at(0), c1 = a.at("subsampling_conv_channels").at(1);
    const std::string audio = "model.audio_tower.", sub = audio + "subsample_conv_projection.";
    result[sub + "layer0.conv.weight"] = {c0, 1, 3, 3};
    result[sub + "layer1.conv.weight"] = {c1, c0, 3, 3};
    result[sub + "layer0.norm.weight"] = {c0};
    result[sub + "layer1.norm.weight"] = {c1};
    result[sub + "input_proj_linear.weight"] = {width, (c0 / 4) * c1};
    result[audio + "output_proj.weight"] = {out, width};
    result[audio + "output_proj.bias"] = {out};
    result["model.embed_audio.embedding_projection.weight"] = {text, out};
    for (int i = 0; i < a.at("num_hidden_layers").get<int>(); ++i) {
        auto layer = audio + "layers." + std::to_string(i) + ".";
        bool clip = a.at("use_clipped_linears");
        for (auto name : {"norm_pre_attn", "norm_post_attn", "norm_out", "lconv1d.pre_layer_norm", "lconv1d.conv_norm"}) {
            result[layer + name + ".weight"] = {width};
        }
        for (auto ff : {"feed_forward1.", "feed_forward2."}) {
            result[layer + ff + "pre_layer_norm.weight"] = result[layer + ff + "post_layer_norm.weight"] = {width};
            projection(layer + ff + "ffw_layer_1", 4 * width, width, clip);
            projection(layer + ff + "ffw_layer_2", width, 4 * width, clip);
        }
        for (auto name : {"q_proj", "k_proj", "v_proj", "post"}) {
            projection(layer + "self_attn." + name, width, width, clip);
        }
        result[layer + "self_attn.per_dim_scale"] = {width / a.at("num_attention_heads").get<size_t>()};
        result[layer + "self_attn.relative_k_proj.weight"] = {width, width};
        projection(layer + "lconv1d.linear_start", 2 * width, width, clip);
        projection(layer + "lconv1d.linear_end", width, width, clip);
        result[layer + "lconv1d.depthwise_conv1d.weight"] = {width, 1, kernel};
    }
    return result;
}
} // namespace infinilm::models::gemma4
