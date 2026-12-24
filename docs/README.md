# BVR 文档

第一次使用先看 [快速开始](QUICKSTART.md)，其余文档按主题查阅。

| 文档 | 内容 |
| --- | --- |
| [快速开始](QUICKSTART.md) | 安装、模型准备，以及多轨分解、日志、ASR、声纹、GUI、评测和 Python API 的用法 |
| [接入其他系统](INTEGRATION.md) | 不 clone 仓库安装、wheel 分发、CLI JSON 契约、常驻 worker 与离线部署 |
| [多轨分解](DECOMPOSITION.md) | 输出工程结构、处理流程、关键选项、轨道语义与质量边界 |
| [架构与关键不变量](ARCHITECTURE.md) | 模块职责、处理链路、输出状态、数据与并发约束 |
| [基准评测](EVALUATION.md) | 分离、声纹 trial、说话人日志的评测命令、口径与代表性结果 |
| [外部模型](MODELS.md) | 模型清单、上游与许可、固定校验值、声纹模型选择 |

## 阅读路径

- 第一次使用：从 [快速开始](QUICKSTART.md) 安装并跑通一个功能。
- 调整分解效果：看 [多轨分解](DECOMPOSITION.md) 的选项、路由和失败语义。
- 接入自己的系统：看 [接入其他系统](INTEGRATION.md) 的安装方式、JSON 契约与 worker 示例，再看 [架构](ARCHITECTURE.md) 的模块划分。
- 复测或对比模型：看 [基准评测](EVALUATION.md) 与 [外部模型](MODELS.md)。
