# Gemma 4 在沐曦 C500 上的单卡验证

2026 年 12 月 1 日，E2B-it 和 E4B-it 在单张 C500 上均完成文本、图文和音文生成。测试通过 InfiniLM 的 Python 示例入口运行，使用 BF16、单请求、静态 KV 缓存和贪心解码。

逐 token 回归覆盖纯文本场景。该轮测试使用 C500 专用算子，与 [C550 测试](../../test/models/gemma4/validation/c550.md)的构建环境不同，两组结果独立记录。
