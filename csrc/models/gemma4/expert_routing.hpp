#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {

struct ExpertGroups {
    std::vector<std::size_t> offsets;
    std::vector<int64_t> tokens;
    std::vector<int64_t> routed_slots;
    std::vector<int64_t> output_rows;
};

inline ExpertGroups group_expert_routes(const std::vector<int64_t> &ids, std::size_t top,
                                        std::size_t first, std::size_t local) {
    if (top == 0 || ids.size() % top != 0 || local == 0) {
        throw std::invalid_argument("Invalid Gemma expert dispatch dimensions");
    }
    // Unowned slots read the zero row. Owned slots read row 1 + their packed index.
    ExpertGroups groups{std::vector<std::size_t>(local + 1), {}, {}, std::vector<int64_t>(ids.size())};
    std::vector<std::vector<int64_t>> by_expert(local);
    const auto tokens = ids.size() / top;
    // Match the reference's slot-major order within each expert's input batch.
    for (std::size_t slot = 0; slot < top; ++slot) {
        for (std::size_t token = 0; token < tokens; ++token) {
            const auto position = token * top + slot;
            const auto expert = ids[position];
            if (expert >= 0 && static_cast<std::size_t>(expert) >= first
                && static_cast<std::size_t>(expert) - first < local) {
                by_expert[static_cast<std::size_t>(expert) - first].push_back(static_cast<int64_t>(position));
            }
        }
    }
    for (std::size_t expert = 0; expert < local; ++expert) {
        for (const auto position : by_expert[expert]) {
            groups.tokens.push_back(position / static_cast<int64_t>(top));
            groups.routed_slots.push_back(position);
            groups.output_rows[position] = static_cast<int64_t>(groups.tokens.size());
        }
        groups.offsets[expert + 1] = groups.tokens.size();
    }
    return groups;
}

} // namespace infinilm::models::gemma4
