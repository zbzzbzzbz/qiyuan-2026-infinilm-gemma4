#include "../../../csrc/models/gemma4/gemma4_config.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: gemma4_config_smoke MODEL_CONFIG [MODEL_CONFIG ...]\n";
        return 2;
    }
    for (int i = 1; i < argc; ++i) {
        std::ifstream stream(argv[i]);
        if (!stream) {
            std::cerr << "Cannot open " << argv[i] << '\n';
            return 2;
        }
        auto json = nlohmann::json::parse(stream);
        infinilm::models::gemma4::TextConfig config(json);
        const auto &text = json.at("text_config");
        if (config.layers.size() != text.at("num_hidden_layers") || config.ple_dim != text.at("hidden_size_per_layer_input")) {
            return 1;
        }
        for (size_t j = 0; j < config.layers.size(); ++j) {
            const auto &layer = config.layers[j];
            if (layer.kv_source_layer > j || layer.sliding != config.layers[layer.kv_source_layer].sliding || config.query_heads % layer.kv_heads != 0) {
                return 1;
            }
            const auto &producer = config.layers[layer.kv_source_layer];
            if (producer.kv_source_layer != layer.kv_source_layer || producer.head_dim != layer.head_dim || producer.kv_heads != layer.kv_heads) {
                return 1;
            }
        }
        auto broken = json;
        broken["text_config"]["layer_types"][0] = "unsupported";
        try {
            infinilm::models::gemma4::TextConfig invalid(broken);
            return 1;
        } catch (const std::invalid_argument &) {
        }
        std::cout << argv[i] << " " << config.layers.size() << " layers\n";
    }
}
