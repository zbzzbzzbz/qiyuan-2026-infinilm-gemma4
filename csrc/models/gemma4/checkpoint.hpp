#pragma once
#include "gemma4_config.hpp"
#include "runtime/tensor.hpp"
#include <map>
#include <string>

namespace infinilm::models::gemma4 {
using CheckpointShapes = std::map<std::string, runtime::Shape>;
CheckpointShapes media_weight_shapes(const nlohmann::json &root);
CheckpointShapes text_weight_shapes(const TextConfig &cfg, const nlohmann::json &text);
} // namespace infinilm::models::gemma4
