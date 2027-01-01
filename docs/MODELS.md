# 外部模型

BVR 不在 Git 中存放 ONNX 权重。`bvr models download` 从清单锁定的发布地址下载，并在落盘前校验大小和 SHA-256。

| 组件 | 用途 | 上游 | 许可 |
| --- | --- | --- | --- |
| `campplus_zh-cn_16k.onnx` | 192 维说话人嵌入 | [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker)，经 [sherpa-onnx speaker-recognition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 发布 | Apache-2.0 |
| `eres2net_base_200k_zh-cn_16k.onnx` | 默认说话人嵌入/可选高质量日志嵌入 | [3D-Speaker ERes2Net-Base 200k](https://github.com/modelscope/3D-Speaker)，经 [sherpa-onnx speaker-recognition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 发布 | Apache-2.0 |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` | 英文说话人嵌入与英文声纹验证 | [WeSpeaker](https://github.com/wenet-e2e/wespeaker)，经 [sherpa-onnx speaker-recognition-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 发布 | Apache-2.0 |
| `silero_vad.onnx` | 神经语音活动检测 | [Silero VAD](https://github.com/snakers4/silero-vad)，经 [sherpa-onnx asr-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 发布 | MIT |
| `sensevoice/model.int8.onnx`、`sensevoice/tokens.txt` | 中文、英文、粤语、日语、韩语语音转写与 token 时间戳 | [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)，经 [固定 INT8 ONNX 转换](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) 发布 | [FunASR Model License](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) |
| `nemo_en_titanet_large.onnx` | 可选的 192 维说话人嵌入 | [NVIDIA TitaNet-Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)，由 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 转为 ONNX | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `gtcrn_simple.onnx` | 条件语音增强 | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)，经 [sherpa-onnx speech-enhancement-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) 发布 | MIT |
| `audio_tagger/model.int8.onnx` 及标签表 | AudioSet 语义门控与流式纯背景/纯音乐识别 | [sherpa-onnx audio-tagging-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/audio-tagging-models) | Apache-2.0 |
| `diarization/pyannote_segmentation_3_0.onnx` | 说话人日志分段 | [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)，经 [sherpa-onnx speaker-segmentation-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) 发布 | MIT |
| `voxlock/enroll.onnx`、`voxlock/chunk_int8.onnx` | 目标说话人提取与重叠人声剥离 | [VoxLock](https://github.com/arbazsiddiqui/voxlock)，经 [sherpa-onnx speech-enhancement-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) 发布 | Apache-2.0 |
| `sepformer_libri3mix/*.ckpt`、`hyperparams.yaml` | 最多 3 路盲说话人分离（可选 PyTorch 前端） | [SpeechBrain SepFormer-Libri3Mix](https://huggingface.co/speechbrain/sepformer-libri3mix) | Apache-2.0 |
| `convtasnet_libri2mix_16k/pytorch_model.bin` | 短对白中逐对核对不同人的前后两段语音（Libri2Mix 16 kHz） | [Joris Cosentino / Asteroid 模型卡](https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_16k/blob/e1ef95ab7a037950f3a606b9a56760cf94701d3d/README.md) | CC BY-SA；上游元数据标注 4.0，正文许可声明指向 3.0 |
| `convtasnet_libri3mix_16k/pytorch_model.bin` | 短对白高频归属的独立复核（Libri3Mix 16 kHz） | [Joris Cosentino / Asteroid](https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k) | CC BY-SA 4.0 |
| `spleeter/vocals.int8.onnx`、`spleeter/accompaniment.int8.onnx` | 音乐伴奏/残余歌声分离 | [Spleeter](https://github.com/deezer/spleeter)，经 [sherpa-onnx source-separation-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/source-separation-models) 发布 | MIT |
| BandIt v2 双输出权重（可选） | 复核影视配乐中的歌声 | [原始多语言 DnR 模型](https://zenodo.org/records/12701995)、[固定版本的 FP16 转换](https://huggingface.co/ph99/bandit-v2-fp16/tree/3abc5166ca729575cb7804af5c7c28d7588ee66f) | CC BY-SA 4.0 |

ASR 模型不随默认的 `bvr models download` 下载，单独运行 `bvr models download --asr-only` 会校验识别模型、配套词表、Silero VAD 和 AudioSet 音效标签器，合计约 267 MB。标签器用于流式转写识别纯背景和纯音乐安全窗；离线部署如果只分发旧的 ASR 三个文件，流式接口会自动退回 VAD 加单段上限。

## 只读部署

同时使用分轨和转写时，先在可写目录分别运行 `bvr models download` 和 `bvr models download --asr-only`。将准备好的目录以只读方式挂载到宿主，设置 `BVR_MODELS_DIR` 并在运行时指定 `--offline` 或 `auto_download=False`。

`ensure_models(download=False)` 和 `ensure_asr_models(download=False)` 不创建模型目录、不打开下载锁，也不联网。它们仍按文件大小和 SHA-256 校验所选权重及解包文件。下载进程之间通过 `.models.lock` 串行写入，离线校验不会等待下载完成。同一目录正在更新时，校验可能暂时报缺失或损坏，请在更新结束后重试。工程输出、声纹库和第三方运行库的缓存另行配置。

`Transcriber.open_stream()` 每次创建新检测器前都会只读复验 Silero VAD 权重。缺失或损坏会抛出 `ModelUnavailableError` 或 `ModelChecksumError`。启用流式语义门控时，实例在首次开流时再校验 AudioSet 模型和标签表。两者都没安装时直接使用 VAD 和时长上限。安装不完整、校验失败或标签器加载失败时记录一次告警并使用同样的回退方式。修复缓存后请新建实例以启用门控。`stream_semantic=False` 会跳过这些可选文件。开流不会触发下载。

## 离线使用 SepFormer

`enable_blind_speaker_separation=True` 是默认值，表示可用时启用。关闭时跳过 SepFormer。CPU 缺少 Torch 或 SpeechBrain 时，分轨器沿用已有的安装提示。显式选择 MPS 时必须能启动对应的分离器。

Python 依赖已装好、`sepformer_libri3mix` 下四个文件都未安装时，以下条件同时满足才允许继续分轨。

- 离线，推理和分离设备均为 CPU，`single` 为 `all` 或 `speech`，人数自动估计。
- 说话人分段、目标提取和盲发现均开启，所需的核心模型通过校验。
- 未请求连续 SepFormer 音轨、声纹库引导、拥挤语音精修、对白缺口补全或影视歌声复核。

这时可用说话人分段和 VoxLock 处理对白，但重叠发言可能漏拆或误拆。工程的 `warnings` 会带有 `blind_speaker_separation_unavailable:` 提示，`metadata.separator_device` 为 `null`。需要盲分离时请在部署前运行 `bvr models download` 并重新创建实例。仅用 ConvTasNet 宽带权重无法代替 SepFormer。宽带模型仍按需校验和加载。

分轨器探测到 Python 依赖、准备启用 SepFormer 时，离线缓存中部分文件缺失、链接失效或校验不通过均会报错。直接调用 `ensure_models(include_blind_separation=True, download=False)` 也始终要求四个文件齐全且校验通过。

## 固定校验值

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `sensevoice/model.int8.onnx` | 239,233,841 | `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51` |
| `sensevoice/tokens.txt` | 315,894 | `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc` |
| `campplus_zh-cn_16k.onnx` | 28,281,139 | `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25` |
| `eres2net_base_200k_zh-cn_16k.onnx` | 39,593,766 | `78d4730ad5a6dc1ed86914e2d76c796c6bfc6852f558dd1cbb9b16abd3c3f672` |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` | 26,530,589 | `ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b` |
| `silero_vad.onnx` | 643,854 | `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6` |
| `nemo_en_titanet_large.onnx` | 101,405,493 | `d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77` |
| `gtcrn_simple.onnx` | 535,638 | `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534` |
| `audio_tagger/model.int8.onnx` | 27,038,066 | `69304b8a1b96bbe6b7d16c24079f0732c65faf3568a14cb82a8238c709afe76c` |
| `audio_tagger/class_labels_indices.csv` | 14,675 | `cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429` |
| 音频标签压缩包（下载后解包并删除） | 111,034,072 | `07e2fafcdcbc461f2816188d9b0bbafced12584030cf67d5652e549ef256a2c6` |
| `diarization/pyannote_segmentation_3_0.onnx` | 5,992,913 | `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079` |
| `voxlock/enroll.onnx` | 12,476,014 | `5d06048c156bb8cd422d29848e6d38fb26a7b39f6f7fd92eccf2a6ed1ce003c6` |
| `voxlock/chunk_int8.onnx` | 66,608,910 | `df61a9d0062b0adbcf1182302b1eb8b815f15ac47ea4923e8e164c1aff64121d` |
| `sepformer_libri3mix/hyperparams.yaml` | 1,473 | `4f0ae05600c66d7f8cf1269f54fd32dad576d4d473ad7169ef6ab26190658233` |
| `sepformer_libri3mix/encoder.ckpt` | 17,272 | `e949e80c1a96965b723460209bb155eac1fdb2f6d2cf4e7b3e1d3152716f38d0` |
| `sepformer_libri3mix/decoder.ckpt` | 17,272 | `9afdda4e4ecb9eefb5d49329193c7a9215ae7443aab206f2fe4eb0f50988ca53` |
| `sepformer_libri3mix/masknet.ckpt` | 113,375,814 | `416af7b09d912c486261dd824788dd92d3b21373c8ec4d029209792522f4dbcb` |
| `convtasnet_libri2mix_16k/pytorch_model.bin` | 20,394,640 | `8d97f012f7b2f22bb79cb0d0983a7ba27a52c1796ee3f63cbf25b4d28630adce` |
| `convtasnet_libri3mix_16k/pytorch_model.bin` | 20,658,832 | `d6d512bf70fde36d2bcce4fc9873d823f4db278b95fee7107862141d9eaf75a9` |
| `spleeter/vocals.int8.onnx` | 26,238,864 | `6e9721864c0c1a6d86eaae92de71637b2daeb3df769c9c536053b46be8dd10aa` |
| `spleeter/accompaniment.int8.onnx` | 26,238,869 | `53a96a0d1520b45b8f3cc53262e3725defb686fc3a17490932f050721f4583f1` |
| pyannote 分段模型压缩包（下载后解包并删除） | 6,958,444 | `24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488` |
| VoxLock int8 压缩包（下载后解包并删除） | 72,508,647 | `bcb947f9e8676d3e963f6048b0088505c84f0843bfdc88cb26dde3264d81570b` |
| Spleeter int8 压缩包（下载后解包并删除） | 48,623,481 | `c5dc8edfa08cc9a6d82670fcca15cfe671e446385e1a28c9da8c1816d238ea17` |
| bandit_v2/bandit-v2-fp16.bin（可选） | 57,244,688 | d7e2e4c71ba09219d7258e384965036001d9f0a8be5ea47b2916c242f1b81063 |

如果上游替换了同名 release 文件，固定 SHA 校验会失败，而不会静默加载变化后的权重。此时需要显式审查新文件、更新清单和模型 ID，并使用新声纹库重新注册。

AudioSet 标签输出是公开数据集的类别概率，不等同于声纹身份结论。它负责排除音乐、动物、警报和环境声等非人声素材，并通过 Speech 标签辅助判断是否值得继续做人声特征处理。

## 声纹模型选择

| `--embedding-model` | 推荐场景 | 默认阈值 | 说明 |
| --- | --- | ---: | --- |
| `eres2net_base` | 默认、中文、中英混合 | 0.525 | 综合表现与速度均衡 |
| `eres2net_wespeaker` | 可选的双模型声纹库 | 0.49875 | 同一段语音各推理一次，对 ERes2Net-Base 和 WeSpeaker ResNet34-LM 的单位向量分别乘以 √3 和 1，拼接并归一化。单次嵌入之间的余弦等于两模型余弦的 3:1 加权平均 |
| `wespeaker_en_r34_lm` | 英文语音消息、英文会议、VoxCeleb 风格素材 | 0.42 | VoxCeleb 训练；Mini VoxCeleb1 300 trial 的 EER 为 0.67% |
| `campplus` | 快速模式、兼容旧 CAM++ 声纹库 | 0.50 | 体积小、推理快；复杂噪声下精度低于默认模型 |
| `titanet_large` | 英文朗读声纹与音轨命名 | 0.40 | NeMo 将原始余弦加一再除以二，验证阈值 0.70 对应 BVR 原始余弦 0.40。[NeMo 验证实现](https://github.com/NVIDIA/NeMo/blob/v2.2.1/nemo/collections/asr/models/label_models.py) |

用 `bvr models download --titanet` 预下载权重，注册时选择 `--embedding-model titanet_large` 和独立的 `--gallery` 路径。分轨时传入该库，BVR 会按库内指纹加载命名模型。NVIDIA 将 LibriSpeech 列入训练语料，针对该语料的结果应与其他语料分开评估。[NVIDIA 训练数据说明](https://huggingface.co/nvidia/speakerverification_en_titanet_large#datasets)

在 LibriSpeech 426、8238 的两段三人混音上，TitaNet 在各自全员注册和移除本人的四次导出中均通过波形和姓名验收。声纹模型的表现随录音域变化。在另一组 12 人的 VCTK 干声上，使用初始预设并逐一移除查询者，72 次查询中，TitaNet 的库外误认经注册样本复核从 30 次降至 22 次，ERes2Net 与 WeSpeaker 融合库误认 4 次。干声与整段分轨对照见 [EVALUATION.md](EVALUATION.md)

模型不是自动语言检测器：调用方需按已知语言选择，或在目标数据上实测后固定配置。不同模型及嵌入配方使用不同 SQLite gallery 指纹，切换模型时应使用对应声纹库重新注册。WeSpeaker 英文模型目前只用于声纹验证、辨认和已注册说话人映射，不用于日志聚类；日志聚类继续使用 CAM++ 或 ERes2Net-Base。


## 影视歌声复核（可选）

这一步用于人数未知、已分出至少两条对白、检测到配乐、却没有导出歌声轨的重叠分离项目。先安装 `bvr[sepformer]`，再运行：

```sh
bvr models download --cinematic-vocals
bvr decompose video.mp4 --out result --offline --cinematic-vocals
```

两个选项都不是默认值。Python 调用可设置 `DecompositionConfig(cinematic_vocals=True)`。模型只使用 PyTorch CPU 算子，不依赖系统音频框架或 GPU。它先取影视音乐，再从中取人声，同时交换分离顺序作为复核。两次估计共享模型，不能当作独立真值。它不会用影视模型的对白输出替换说话人轨。

原始权重作者为 Karn Watcharasupat、Chih-Wei Wu、Iroro Orife（[多语言 DnR 发行](https://zenodo.org/records/12701995)）。使用 [MarginGloss 的非官方转换](https://huggingface.co/ph99/bandit-v2-fp16/blob/3abc5166ca729575cb7804af5c7c28d7588ee66f/README.md)：保留对白和音乐两个输出，矩阵转为 FP16。原权重及转换遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)；BVR 校验文件后在内存中解包，不随代码分发权重。

---

相关文档：[快速开始](QUICKSTART.md) · [接入其他系统](INTEGRATION.md) · [多轨分解](DECOMPOSITION.md) · [架构与关键不变量](ARCHITECTURE.md) · [文档索引](README.md)
