#pragma once
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <infiniccl/infiniccl.h>

namespace infinilm::models::gemma4 {
using MediaWeights = std::unordered_map<std::string, weights::Weight>;
inline bool shard_vision_mlp(const nlohmann::json &config, size_t vision_tp_size) {
    return vision_tp_size > 1 && config.at("intermediate_size").get<size_t>() % vision_tp_size == 0;
}
runtime::Tensor media_lookup_ids(runtime::Runtime &rt, const runtime::Tensor &ids, const nlohmann::json &config,
                                 std::vector<int32_t> *image_block_ends = nullptr);
void merge_media(runtime::Runtime &rt, runtime::Tensor &embeddings, const runtime::Tensor &ids,
                 const std::vector<runtime::Tensor> &values, const std::vector<runtime::Tensor> &metadata,
                 const nlohmann::json &config, const MediaWeights &weights,
                 size_t vision_tp_size, infinicclComm_t tp_comm);
} // namespace infinilm::models::gemma4
