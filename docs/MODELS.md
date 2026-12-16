# 外部模型

BVR 不在 Git 中存放 ONNX 权重。`bvr models download` 从固定的官方发布地址下载，并在落盘前校验大小和 SHA-256。

| 组件 | 用途 | 上游 | 许可 |
| --- | --- | --- | --- |
| `campplus_zh-cn_16k.onnx` | 192 维说话人嵌入 | [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker)，经 [sherpa-onnx speaker-recognition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 发布 | Apache-2.0 |
| `silero_vad.onnx` | 神经语音活动检测 | [Silero VAD](https://github.com/snakers4/silero-vad)，经 [sherpa-onnx asr-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 发布 | MIT |
| `gtcrn_simple.onnx` | 条件语音增强 | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)，经 [sherpa-onnx speech-enhancement-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) 发布 | MIT |
| `audio_tagger/model.int8.onnx` 及标签表 | AudioSet 语义门控 | [sherpa-onnx audio-tagging-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/audio-tagging-models) | Apache-2.0 |

## 固定校验值

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `campplus_zh-cn_16k.onnx` | 28,281,139 | `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25` |
| `silero_vad.onnx` | 643,854 | `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6` |
| `gtcrn_simple.onnx` | 535,638 | `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534` |
| `audio_tagger/model.int8.onnx` | 27,038,066 | `69304b8a1b96bbe6b7d16c24079f0732c65faf3568a14cb82a8238c709afe76c` |
| `audio_tagger/class_labels_indices.csv` | 14,675 | `cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429` |
| 音频标签压缩包（下载后解包并删除） | 111,034,072 | `07e2fafcdcbc461f2816188d9b0bbafced12584030cf67d5652e549ef256a2c6` |

如果上游替换了同名 release 文件，固定 SHA 校验会失败，而不会静默加载变化后的权重。此时需要显式审查新文件、更新清单和模型 ID，并使用新声纹库重新注册。

AudioSet 标签输出是公开数据集的类别概率，不等同于声纹身份结论。它负责排除音乐、动物、警报和环境声等非人声素材，并通过 Speech 标签辅助判断是否值得继续做人声特征处理。

