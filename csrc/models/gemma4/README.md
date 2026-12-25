# Gemma 4 源码导读

1. [模型配置](gemma4_config.cpp)和[权重映射](checkpoint.cpp)决定当前模型启用哪些层与模态。媒体权重映射见 [media_checkpoint.cpp](media_checkpoint.cpp)。
2. 先读[视觉编码器](vision_cuda.cxx)和[音频编码器](audio_cuda.cxx)，再看[媒体输入](media_cuda.cxx)如何接入[文本前向](text_cuda.cxx)。
3. 对照[投影实现](projection.hpp)与[专家路由](expert_routing.hpp)，查看 31B 和 26B-A4B 的分卡方式。各设备使用的 InfiniOps 补丁见[适配目录](../../../test/models/gemma4/patches/)。

[算子接口](../../../test/models/gemma4/interfaces.md) · [验收指南](../../../test/models/gemma4/README.md)
