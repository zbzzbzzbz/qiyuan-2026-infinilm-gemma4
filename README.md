# Gemma 4 多模态推理引擎

**2026 秋季启元人工智能大赛 · 推理引擎赛道 · 题目 1** · AAA推理小子

我们在 [InfiniLM](https://github.com/InfiniTensor/InfiniLM) 中实现了 Gemma 4 四款模型的 BF16 推理，并为 [InfiniOps](https://github.com/zbzzbzzbz/InfiniOps/tree/gemma4-midterm) 补充了多模态算子和设备后端支持。在沐曦 C550 上完成了 **8 个必测组合**和 **2 个 MoE 加分组合**的测试。

[模型源码](csrc/models/gemma4/) · [算子改动](https://github.com/zbzzbzzbz/InfiniOps/compare/7ccd7827fd5e97620da134bd46ddc59c47c94e90...bd13178aa41ffea56726128686a31a24d117d0ef) · [完整实测数据](test/models/gemma4/validation/c550.md) · [构建与复测](test/models/gemma4/README.md)

## 沐曦 C550 实测结果

四款模型在官方文本用例中合计命中 **78/80**。E4B、31B 和 26B-A4B 各命中 20/20。**12/12 个图文用例**和 **4/4 个音文用例**均返回非空回答，四款模型也都完成了双图生成。

下表列出 2026 年 12 月 14 日直接调用 `InferEngine` 测得的输出吞吐（token/s）。最后一列为单独评测的文本命中数。

| 模型 | C550 卡数 | 文本 | 图文 | 音文 | 文本命中 |
|---|---:|---:|---:|---:|---:|
| E2B | 1 | 49.22 | 43.41 | 48.24 | 18/20 |
| E4B | 1 | 36.20 | 34.20 | 36.88 | 20/20 |
| 31B | 2 | 17.35 | 19.54 | — | 20/20 |
| 26B-A4B | 2 | 13.13 | 13.21 | — | 20/20 |

**性能对照**　10 组吞吐为另一台 C550 上历史 Transformers 基线的 **1.99–2.38 倍**。各组输入 token ID 的哈希一致。26B-A4B 的 Transformers 基线按层分卡，InfiniLM 按专家分卡。

**测试条件**　单请求、静态 KV 缓存、贪心生成 128 个 token。纯文本输入为 2048 个 token。每组使用相同配置完整预热 1 次，正式运行 3 次，取中位数。[逐项数据](test/models/gemma4/validation/c550.md)包含首 token 时延、解码耗时和峰值显存。

[查看逐模型验收结果](test/models/gemma4/validation/c550.md#correctness) · [MoE 路由对照](test/models/gemma4/validation/c550.md#moe-checks) · [设备执行记录](test/models/gemma4/validation/c550.md#execution-evidence)

## 模型与算子实现

| 模块 | 实现要点 | 源码 |
|---|---|---|
| 模型加载 | 根据配置识别模型结构，映射文本、视觉和音频权重 | [配置解析](csrc/models/gemma4/gemma4_config.cpp) · [权重映射](csrc/models/gemma4/checkpoint.cpp) |
| E2B / E4B | 跨层复用 K、V 投影，将图像和音频特征写入对应的输入位置 | [视觉编码](csrc/models/gemma4/vision_cuda.cxx) · [音频编码](csrc/models/gemma4/audio_cuda.cxx) · [特征合并](csrc/models/gemma4/media_cuda.cxx) |
| 31B | 双卡切分稠密投影与输出词表，按分片顺序收集词表分数 | [投影计算](csrc/models/gemma4/projection.hpp) · [分片与通信](csrc/models/gemma4/text_cuda.cxx) |
| 26B-A4B | 两张卡各负责 64 个路由专家，共享分支在每张卡上各保留一份 | [专家分组](csrc/models/gemma4/expert_routing.hpp) · [前向计算](csrc/models/gemma4/text_cuda.cxx) |

配套的 [InfiniOps 源码](https://github.com/zbzzbzzbz/InfiniOps/tree/gemma4-midterm)覆盖 MetaX 多模态逐元素计算、FP32 矩阵乘精度控制，以及昇腾视觉、音频、归一化和 TopK 算子。[算子接口说明](test/models/gemma4/interfaces.md)列出了输入输出形状、精度要求和设备分工。

## 复现 C550 测试

先获取中期版本并检查[验收配置](test/models/gemma4/acceptance.json)。这一步只需要 Python，无需加载模型。

```bash
git clone --branch midterm-2026 https://github.com/zbzzbzzbz/qiyuan-2026-infinilm-gemma4.git
cd qiyuan-2026-infinilm-gemma4
python -m unittest discover -s test/models/gemma4 -p 'test_*.py' -v
```

1. 准备 MACA 环境、对应模型权重和赛题评测素材。按[构建指南](test/models/gemma4/README.md#reproduce-the-c550-build)初始化子模块，配置 SDK 路径。
2. 运行 [C550 构建脚本](test/models/gemma4/build_metax.sh)。脚本从固定版本的 InfiniOps 创建临时源码目录并应用所需补丁，无需额外克隆或手动覆盖算子仓库。
3. 按[验收指南](test/models/gemma4/README.md#acceptance)运行正确性测试，再用[性能测试脚本](test/models/gemma4/bench_metax.py)采集吞吐、时延和显存数据。

其他设备的独立验证记录见 [MetaX C500 单卡测试](docs/gemma4-c500/README.md)和 [Ascend 910B2C E2B 测试](test/models/gemma4/validation/ascend-e2b-910b2c.json)。

基于 [InfiniTensor/InfiniLM](https://github.com/InfiniTensor/InfiniLM/commit/6e7f58a65d4692909ae3ba74d22720d34e8aa138) 开发。参见[第三方声明](python/infinilm/licenses/THIRD_PARTY.txt)。
