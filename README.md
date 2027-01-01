# BVR — Bines Voiceprint Recognition & Multitrack Decomposition

BVR 是一个本地音频多轨分解与声纹识别模块。输入混合音频，输出与原音频严格对齐的多轨工程：原始母带、说话人轨、背景残差、音乐/伴奏、歌声以及动物/环境事件轨。声纹识别给说话人轨附加身份标签，ASR 可为每条人声轨生成与母带对齐的字幕。

第一次使用请先看 [快速开始](docs/QUICKSTART.md)，完整文档入口见 [docs/README.md](docs/README.md)。

## 输出结构

```text
project/
├── master.wav                 # 解码后的原始主音频
├── timeline.json              # 轨道、片段、标签、置信度和模型来源
└── tracks/
    ├── speech.speaker_01.wav  # 已对齐的独立说话人轨
    ├── speech.speaker_02.wav
    ├── background.wav         # master - Σ speech - music.vocals 的残差混合
    ├── music.wav              # Spleeter 伴奏平行视图（检测到音乐时）
    ├── music.vocals.wav       # 检测到 Singing 时的独立歌声轨
    ├── animal.wav             # 动物声区域切片
    └── environment.wav        # 环境/机械/警报等区域切片
```

所有派生轨都从 `t=0` 开始，并与母带保持相同采样率和总帧数。`timeline.json` 允许片段重叠，两个人同时说话时，两条语音轨在同一时间段都有内容。如需分别静音对白、歌声、伴奏和剩余背景，请运行 `bvr decompose input.wav --single remix --out project/`（需要 PyTorch 与 BandIt v2 模型，见[独立混音轨](docs/DECOMPOSITION.md#独立混音轨remix)）。

默认 `all` 的重建关系为 `单声道参考 ≈ Σ speech.* + music.vocals + background`。`music.wav` 是伴奏平行视图，不参与这条重建和。单声道参考通常取母带各声道均值。若非静音双声道录音从头到尾逐样本严格反相，BVR 用左声道作为参考，避免相加后人声消失。详见[声道与极性](docs/DECOMPOSITION.md#声道与极性)。

## 安装

需要 Python 3.11、3.12 或 3.13。媒体容器解码由随包安装的 PyAV 提供，无需系统 `ffmpeg`。

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
uv run bvr models download
```

可选依赖：

```bash
uv pip install -e '.[dev,sepformer]'   # SepFormer-Libri3Mix 盲分离
uv pip install -e '.[gui]'             # 多轨试听界面
uv pip install -e '.[eval]'            # 分离/声纹评测指标
```

模型默认下载到用户缓存目录，可用 `BVR_MODELS_DIR` 或 `--models-dir` 改写；声纹库默认放在用户数据目录，可用 `BVR_DATA_DIR` 或 `--gallery` 改写。模型清单、许可与校验值见 [docs/MODELS.md](docs/MODELS.md)。

## 图形界面

```bash
bvr gui
bvr gui project/
```

拖入音频并选择保存位置，输出保存在新建的 `文件名.bvr/` 工程目录。点击频谱或拖动游标定位，「播放输入」和「播放输出」从同一位置切换；每轨可单独试听、静音，有声时高亮。

顶部「配置」按钮可设置 `asr`、`use_itn` 和 `single`（`speech` / `vocal` / `all`），配置会保存到本地。开启 ASR 时，分轨完成后自动生成逐轨字幕。打开含对白轨的工程目录或其 `timeline.json`，可用「重跑 ASR」按当前 ITN 设置刷新字幕。单独打开 `timeline.asr.json` 或其他名称的清单时只能试听。GUI 使用离线 ASR。

通过文件链接打开录音时，当前窗口和新工程目录沿用链接名。分轨读取链接指向的实际文件，工程清单的 `source_name` 会记录实际文件名，不含目录。分享工程前请确认文件名是否包含敏感信息。

## 命令行

### 多轨分解

```bash
bvr decompose input.wav --out project/
```

如果目标是把每个人的发言和背景分别导出，可以这样运行。先用 `bvr models download` 备齐模型，重叠发言还需要安装 `bvr[sepformer]`。

```bash
bvr decompose meeting.wav --out meeting/ --single speech --offline
```

逐人试听 `meeting/tracks/speech.speaker_*.wav`，剩余声音在 `meeting/tracks/background.wav`。未知人数时留空 `--num-speakers`，BVR 会检查重叠，再用两套声纹模型把同一个人的多次发言归到一轨。轨号在当前录音内有效。需要识别真实姓名时可提供已登记的声纹库。带明显配乐的音频建议使用默认模式，以启用音乐分离。

常用选项：

```bash
bvr decompose input.wav --out project/ --num-speakers 2          # 已知人数
bvr decompose meeting.wav --out project/ --max-speakers 8       # 默认自适应估计，最多 8 人
bvr decompose meeting.wav --out project/ --no-background-reduction  # 关闭持续底噪处理
bvr decompose meeting.wav --out project/ --identity-review on      # 需要复核时要求双模型就绪
bvr decompose song.wav --out project/ --single vocal            # 只保留 music.vocals 歌声轨
bvr decompose input.wav --out project/ --gallery voices.sqlite3 # 可选：给匿名轨命名
bvr decompose input.wav --out project/ --gallery voices.sqlite3 --gallery-guided
bvr decompose input.wav --out project/ --no-music --no-events
bvr decompose reverb.wav --out project/ --continuous-sepformer-stems   # 混响/噪声场景
bvr decompose video.mp4 --out project/ --single remix --separator-device mps  # Apple Silicon 多人分轨加速，默认 cpu
bvr decompose video.mp4 --out project/ --overwrite --json
```

`--overwrite` 在新工程完成后更新旧清单登记的音轨，并移除失效的字幕。其他文件会保留。输入音频若是待替换的母带或音轨，请另选输出目录。已有工程只支持单写者，详见[覆盖与失败恢复](docs/INTEGRATION.md#覆盖与失败恢复)。

更多选项：

- 人数与聚类：`--speaker-count-mode adaptive|threshold`、`--cluster-threshold`、`--min-speaker-eigengap`、`--diarization-embedding`、`--diarization-boundary-padding`。
- 分离与门控：`--voiceprint-model`、`--no-target-extraction`、`--no-blind-separation`、`--no-extraction-consistency`、`--no-crosstalk-gating`。
- 配乐与短对白复核：`--music-first-speaker-similarity`、`--refine-crowded-speech`、`--recover-dialogue-gaps`、`--cinematic-vocals`。
- 声纹库引导：`--gallery-guided` 用已注册声纹复核并恢复常规路由漏掉的说话人轨，支持双人补轨、双输入速率复核、相似声线归属和递归分离。该选项需要可用的 SepFormer，密集重叠窗口会多次运行分离模型；实际路径记录在 `metadata.separation_route` 与相关字段中。

`bvr diarize meeting.wav --json` 只输出说话人日志和聚类诊断。轨道规则、路由与失败语义见 [docs/DECOMPOSITION.md](docs/DECOMPOSITION.md)。

### 本地语音转写

```bash
bvr models download --asr-only
bvr transcribe project/ --offline        # 生成 project/timeline.asr.json
bvr transcribe interview.wav --json      # 输出带时间戳的 utterances
```

转写使用 SenseVoiceSmall INT8 和 sherpa-onnx CPU，默认自动识别语种并开启 ITN，输出带标点和规范化数字的文本，也可指定 `--language zh|en|yue|ja|ko`。命令行用 `--no-itn`、Python 调用用 `Transcriber(use_itn=False)` 关闭 ITN 和标点输出。单段音频由 Silero 检测发言区间。工程使用原有 `speech` 轨道和片段，仅在派生时间线里添加 `tracks[].utterances` 和 `metadata.asr`。每条字幕含轨道 ID、可选说话人 ID、语种、文本和母带毫秒区间。句段起止是识别窗口边界，`tokens[].time_ms` 是模型给出的 token 时间点。两个人同时说话时，各自的字幕可重叠。

Bines 可以常驻一个 `Transcriber`。整段 PCM 可用 `asr.transcribe((samples, sample_rate))`；麦克风可按任意块长连续传入 16 kHz 单声道浮点或 int16 PCM。每路录音使用独立的流，停顿、语义安全收口或达到单段时长时返回定稿字幕，结束时用 `flush()` 取回末句。流式默认静音 200 ms 收句、单段最长 8 秒；AudioSet 音效标签模型可用时，每 0.5 秒用最近 1 秒窗口判断内容，连续四个同类重叠窗口确认纯背景或纯音乐、且当前段至少持续 1 秒后，在首个安全窗结束处提前收口。切点之后的音频继续交给 VAD 重新判定，不会丢掉新起音；说话、带音乐说话、歌声和模糊内容继续收集。一次提前收口后会等到重新出现非安全内容才再次触发，避免持续底噪反复切出空字幕。标签模型缺失时自动退回 VAD 加 8 秒上限。可在 `open_stream` 上传 `vad_threshold`、`min_silence_ms`、`max_speech_seconds` 和 `semantic_policy` 调整，也可用 `Transcriber(stream_semantic=False)` 关闭语义门控。每次 `accept()`/`flush()` 后，`stream.activity` 给出逐帧 VAD 语音活动快照（当前是否在语音中、当前语音段起点和已持续时长、本块结束的语音段区间、累计语音时长），宿主不用等字幕定稿就能判断流里是否包含语音并触发下游推理。

```python
from bvr.asr import Transcriber

asr = Transcriber(auto_download=False)
stream = asr.open_stream(track_id="mic", offset_ms=0)
for chunk in microphone_chunks:
    for caption in stream.accept(chunk):
        handle_caption(caption.to_dict())
for caption in stream.flush():
    handle_caption(caption.to_dict())
```

### 基准评测

```bash
bvr evaluate separation --librimix-root /data/LibriMix --subset test --mode min --limit 100
bvr evaluate separation --manifest cases.jsonl --out separation.json
bvr evaluate stems project/ --references ref0.wav ref1.wav ref2.wav
bvr evaluate wsj0mix three-voices.wav anonymous-project --sources 3
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --p-target 0.01
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --room-responses rirs/short
bvr evaluate diarization --reference meeting.rttm --timeline project/timeline.json --collar 0.25
```

评测口径和结果摘要见 [docs/EVALUATION.md](docs/EVALUATION.md)。

### 声纹识别

```bash
bvr models status
bvr models download                 # 下载默认模型集；--voiceprint-only 只下载声纹模型
bvr models download --titanet       # 额外下载 NVIDIA TitaNet-Large
bvr analyze input.wav               # 检查人声、环境音污染和质量
bvr enroll alice a1.wav a2.wav a3.wav --name "Alice"
bvr identify question.wav --top-k 5
bvr verify alice question.wav
bvr profiles list
bvr profiles threshold alice 0.58
bvr profiles calibrate --target-far 0.05 --apply
bvr calibrate pairs.csv --target-far 0.01
```

可选声纹模型：

- `eres2net_base`：默认，中文及中英混合。
- `wespeaker_en_r34_lm`：英文场景。
- `campplus`：快速模式，兼容旧库。
- `eres2net_wespeaker`：双模型融合库。
- `titanet_large`：英文朗读声纹与音轨命名。

```bash
bvr enroll alice en1.wav en2.wav --embedding-model wespeaker_en_r34_lm
bvr identify question.wav --embedding-model wespeaker_en_r34_lm
bvr enroll alice a1.wav a2.wav --embedding-model eres2net_wespeaker --gallery fused.sqlite3
bvr decompose mix.wav --out project/ --gallery fused.sqlite3 --gallery-guided
```

使用默认 ERes2Net-Base 声纹库时，`identify` 会对库内声纹做中心化复核并在多文件注册时检查样本间一致性；证据不足时返回 `ambiguous` 或 `unknown / insufficient_enrollment_support`，候选列表保留原始分数。

所有结果命令支持 `--json`。退出码：`0` 表示有效/匹配/辨认成功，`2` 表示无人声、质量不足、未知、歧义或不匹配，`1` 表示输入或运行错误。

## Python API

宿主需要同时取得分轨文件与逐轨字幕时，可以复用一个 `BVRPipeline`。先分别运行 `bvr models download` 和 `bvr models download --asr-only` 准备两套模型。每次调用指定一个尚不存在的工程目录，分轨与转写都成功后才会生成该目录。

```python
from bvr import BVRPipeline
from bvr.asr import ordered_utterances

pipeline = BVRPipeline()  # 不传配置时禁止联网下载
timeline = pipeline.process("meeting.wav", "meeting.bvr")
for row in ordered_utterances(timeline):
    print(row.start_ms, row.end_ms, row.speaker_id or row.track_id, row.text)
```

[`ordered_utterances`](docs/INTEGRATION.md#按时间读取多轨字幕) 按开始时间排列对白，保留同时发言、重复句子和 token 时间。

`process` 也支持编码后的音频字节和 `(PCM 数组, 采样率)`，返回值与 `timeline.asr.json` 一致。**传入 `DecompositionConfig` 时两阶段都沿用其 `auto_download`，该配置项默认开启。** 离线部署请显式设为 `False`。详见[进程内接入](docs/INTEGRATION.md#2-方式一python-系统进程内接入)。

使用其他语言的宿主可以启动 `python -m bvr.examples.stdio`，通过[逐行 JSON 协议](docs/INTEGRATION.md#4-方式三常驻-worker跨语言实时)生成工程、只读转写已有工程或发送实时 PCM。此离线示例仅适用于可信本地进程。

也可以分别调用声纹和分轨接口。

```python
from bvr import Decomposer, DecompositionConfig, EngineConfig, RecognitionStatus, VoiceprintEngine

engine = VoiceprintEngine(EngineConfig(auto_download=False))
engine.enroll("alice", ["alice_01.wav", "alice_02.wav", "alice_03.wav"], display_name="Alice")
result = engine.identify("unknown.wav")
if result.status is RecognitionStatus.IDENTIFIED:
    print(result.speaker_id, result.score, result.threshold)

check = engine.verify("alice", "question.wav")
print(check.verified, check.score)

decomposer = Decomposer(DecompositionConfig(auto_download=False))
project = decomposer.decompose("input.wav", "project/")
```

`RecognitionStatus` 包括 `identified`、`unknown`、`ambiguous`、`multiple_speakers`、`no_speech` 和 `low_quality`。

## 降噪与阈值

默认 `denoise_mode=auto`：先用 Silero VAD 找人声候选，再由 AudioSet 检查 Speech 与干扰概率。原始人声证据不足时直接拒绝，不启动降噪；原始片段足够干净时保留原始声纹；只有干扰较高时才尝试 GTCRN，并在增强后再次检查质量。通过增强门控的片段会按原位置和响度写回上下文波形；原声与增强声纹达到同人阈值时才等权融合。

满足条件时，BVR 对重建后的完整录音提取一次上下文向量；否则回退到 2 秒窗口聚合。不同模型和嵌入配方绑定各自的 SQLite 声纹库指纹，切换模型时需要用对应模型重新注册。当前默认整段配方带 `:gated-enhancement` 指纹；已有 `agg2` / `agg3` 库可指定 `--legacy-raw-context` 恢复旧策略。

默认阈值：ERes2Net-Base `0.525`、CAM++ `0.50`、WeSpeaker 英文 ResNet34-LM `0.42`、TitaNet-Large `0.40`、双模型融合 `0.49875`；`match_margin=0.05`。阈值必须在目标麦克风、语言、距离和噪声环境中重新校准。

## 输入与隐私

- 支持 WAV、FLAC、OGG 以及 M4A、MP4、WebM 等容器；多声道输入会混为单声道并重采样到 16 kHz。
- 默认最长处理 30 分钟音频，全部载入内存。
- 声纹库只保存聚合向量、模型指纹和质量元数据，不保存原始音频或转写。
- 模型下载后推理不需要联网；`--offline` 或 `EngineConfig(auto_download=False)` 会禁止网络补下载。

## 能力边界

- 没有活体检测、防重放或完整的反合成语音模型；`Speech synthesizer` 只作为提示记录。
- 重叠说话人依赖 VoxLock、SepFormer 与残差剥离；极端重叠、相似声线或强混响时可能少拆或多拆。
- 动物、环境噪声没有通用盲源分离模型，相关轨是背景残差上的高置信时间段切片。
- 真实音乐视频若只有交替说话，不能替代同时重叠说话人的分离评测。
- 生产使用前应在目标设备和真实人群上校准阈值并复测覆盖率。

## todo
- [x] 声纹注册
- [x] 盲声纹归属判断
- [x] 音声分轨
- [ ] 流式音声分轨
- [ ] 相似声纹剥离优化
- [ ] 重叠人声剥离优化
- [ ] speech、vocal 分离优化
- [ ] 分轨正确性优化
- [x] asr
- [x] 分轨asr
- [x] 流式 ASR（端点定稿）
- [x] Python 分轨与逐轨 ASR 联合接口

## 文档

- [快速开始](docs/QUICKSTART.md)
- [文档索引](docs/README.md)
- [接入其他系统](docs/INTEGRATION.md)
- [架构与关键不变量](docs/ARCHITECTURE.md)
- [多轨分解流程与输出格式](docs/DECOMPOSITION.md)
- [基准评测](docs/EVALUATION.md)
- [外部模型与校验值](docs/MODELS.md)

## 许可证

BVR 自有代码与文档依据 [Apache License 2.0](LICENSE) 授权，版权与归属声明见 [NOTICE](NOTICE)。该许可允许使用、修改和再分发，但要求保留适用声明，并包含商标限制、担保免责及责任限制条款。

第三方模型、数据集、音频及可选依赖仍遵循各自上游许可，详见 [外部模型与校验值](docs/MODELS.md)。
