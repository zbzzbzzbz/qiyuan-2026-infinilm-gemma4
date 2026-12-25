#include "native_media.hpp"

namespace infinilm::models::gemma4 {
using media::D;
using media::Json;
using media::T;

T media_lookup_ids(runtime::Runtime &rt, const T &ids, const Json &cfg, std::vector<int32_t> *image_block_ends) {
    auto tokens = media::host_ids(rt, ids);
    auto image = cfg.at("image_token_id").get<int64_t>(), audio = cfg.at("audio_token_id").get<int64_t>();
    auto pad = cfg.at("text_config").at("pad_token_id").get<int64_t>();
    if (image_block_ends) {
        image_block_ends->resize(tokens.size());
        for (size_t i = tokens.size(); i > 0; --i) {
            const auto row = i - 1;
            const bool continues = i < tokens.size() && tokens[row] == image && tokens[i] == image;
            (*image_block_ends)[row] = continues ? (*image_block_ends)[i] : static_cast<int32_t>(row);
        }
    }
    for (auto &id : tokens) {
        if (id == image || id == audio) {
            id = pad;
        }
    }
    auto out = T::empty(rt, ids->shape(), D::kInt64);
    rt.memcpyH2D(out->data(), tokens.data(), out->nbytes(), false);
    return out;
}
void merge_media(runtime::Runtime &rt, T &embeddings, const T &ids, const std::vector<T> &values,
                 const std::vector<T> &metadata, const Json &cfg, const MediaWeights &weights,
                 size_t vision_tp_size, infinicclComm_t tp_comm) {
    if (values.empty() || values.size() != metadata.size()) {
        throw std::invalid_argument("Missing Gemma media tensors");
    }
    auto tokens = media::host_ids(rt, ids);
    std::vector<size_t> slots[2];
    size_t used[2] = {};
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == cfg.at("image_token_id").get<int64_t>()) {
            slots[0].push_back(i);
        }
        if (tokens[i] == cfg.at("audio_token_id").get<int64_t>()) {
            slots[1].push_back(i);
        }
    }
    if (!embeddings || embeddings->ndim() != 3 || embeddings->size(0) != 1 || embeddings->size(1) != tokens.size() || !embeddings->is_contiguous() || embeddings->device() != rt.device() || embeddings->dtype() != D::kBFloat16) {
        throw std::invalid_argument("Expected one contiguous Gemma embedding sequence on the worker");
    }
    auto width = embeddings->shape().back();
    for (size_t i = 0; i < values.size(); ++i) {
        const auto &v = values[i], &m = metadata[i];
        if (!v || !m || v->ndim() != 3 || (m->ndim() != 2 && m->ndim() != 3) || v->device() != rt.device() || m->device() != rt.device() || v->dtype() != D::kBFloat16 || m->dtype() != D::kInt64 || v->size(0) != m->size(0) || v->size(1) != m->size(1)) {
            throw std::invalid_argument("Invalid Gemma media shapes or devices");
        }
        if (!v->size(0) || !v->size(1) || !v->size(2)) {
            throw std::invalid_argument("Gemma media inputs must have nonempty dimensions");
        }
        bool image = m->ndim() == 3;
        if (image && m->size(2) != 2) {
            throw std::invalid_argument("Expected XY positions for image patches");
        }
        auto &config = cfg.at(image ? "vision_config" : "audio_config");
        media::Ops op{rt, weights, config.at("rms_norm_eps").get<float>()};
        auto encoded = image ? media::vision(v, m, config, op, vision_tp_size, tp_comm) : media::audio(v, m, config, op);
        auto projected = op.linear(op.norm(encoded), image ? "model.embed_vision.embedding_projection" : "model.embed_audio.embedding_projection");
        auto &dest = slots[image ? 0 : 1];
        auto &cursor = used[image ? 0 : 1];
        if (projected->size(0) > dest.size() - cursor || projected->size(1) != width) {
            throw std::invalid_argument("Gemma media features exceed placeholder count or width");
        }
        for (size_t row = 0; row < projected->size(0);) {
            size_t run = 1;
            while (row + run < projected->size(0) && dest[cursor + run] == dest[cursor] + run) {
                ++run;
            }
            auto source = projected->narrow({{0, row, run}});
            auto target = embeddings->narrow({{1, dest[cursor], run}})->view(source->shape());
            op.run<infini::ops::Copy>(source, false, target);
            row += run;
            cursor += run;
        }
    }
    if (used[0] != slots[0].size() || used[1] != slots[1].size()) {
        throw std::invalid_argument("Missing features for Gemma media tokens");
    }
}
} // namespace infinilm::models::gemma4
