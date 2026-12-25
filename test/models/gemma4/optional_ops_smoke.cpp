#include <infini/ops.h>
#include <iostream>
#include <stdexcept>

// Check the generated contract on the CPU + MetaX SDK without a Topk provider.
// Only metadata is needed. No tensor is allocated and no computation is run.
int main() {
    using namespace infini::ops;
    const Device device{Device::Type::kMetax, 0};
    if (!Topk::active_implementation_indices(device.type()).empty()) {
        std::cout << "Topk provider installed, unavailable case inapplicable\n";
        return 0;
    }
    Tensor input(nullptr, {2, 4}, DataType::kFloat32, device);
    Tensor values(nullptr, {2, 2}, DataType::kFloat32, device);
    Tensor indices(nullptr, {2, 2}, DataType::kInt64, device);
    if (Topk::CanMake(Config::Automatic(), input, int64_t{2}, int64_t{-1}, true, true, values, indices)) {
        return 1;
    }
    try {
        (void)Topk::DefaultConfig(device.type());
    } catch (const std::invalid_argument &e) {
        std::cout << "unavailable Topk rejected: " << e.what() << '\n';
        return 0;
    }
    return 1;
}
