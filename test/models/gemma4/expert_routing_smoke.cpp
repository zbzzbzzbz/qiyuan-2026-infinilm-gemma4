#include "../../../csrc/models/gemma4/expert_routing.hpp"

#include <cassert>

int main() {
    using namespace infinilm::models::gemma4;
    const std::vector<int64_t> ids{0, 2, 3, 1, 0, 1};
    const auto left = group_expert_routes(ids, 2, 0, 2);
    const auto right = group_expert_routes(ids, 2, 2, 2);
    assert((left.offsets == std::vector<std::size_t>{0, 2, 4}));
    assert((left.tokens == std::vector<int64_t>{0, 2, 1, 2}));
    assert((left.routed_slots == std::vector<int64_t>{0, 4, 3, 5}));
    assert((left.output_rows == std::vector<int64_t>{1, 0, 0, 3, 2, 4}));
    assert((right.offsets == std::vector<std::size_t>{0, 1, 2}));
    assert((right.output_rows == std::vector<int64_t>{0, 1, 2, 0, 0, 0}));
    const auto empty = group_expert_routes({2, 3}, 2, 0, 2);
    assert(empty.tokens.empty() && empty.routed_slots.empty());
    assert((empty.output_rows == std::vector<int64_t>{0, 0}));

    bool rejected = false;
    try {
        group_expert_routes({0, 1, 2}, 2, 0, 2);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}
