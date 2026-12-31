# BVR 快速开始

BVR 在本地完成四类工作：把混合音频拆成多轨、给说话人轨命名、给每条人声轨生成字幕、复测分离与声纹效果。模型下载完成后，推理不需要联网。

返回 [文档索引](README.md)。

## 功能一览

| 功能 | 入口 |
| --- | --- |
| 下载、校验模型 | `bvr models download`、`bvr models status` |
| 多轨分解 | `bvr decompose` |
| 只跑说话人日志 | `bvr diarize` |
| 语音转写与逐轨字幕 | `bvr transcribe`、`Transcriber` |
| 人声质量检查、声纹注册、辨认、验证 | `bvr analyze`、`bvr enroll`、`bvr identify`、`bvr verify` |
| 声纹库管理与阈值校准 | `bvr profiles`、`bvr calibrate` |
| 桌面试听 | `bvr gui` |
| 基准评测 | `bvr evaluate` |
| Python 调用 | `from bvr import ...`、`from bvr.asr import ...` |

## 1. 安装

需要 Python 3.11、3.12 或 3.13。媒体解码由 PyAV 自带，无需系统 `ffmpeg`。

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e .
```

没有 `uv` 时可用 `python -m pip install -e .`。按需安装可选组件：

| 功能 | 安装命令 |
| --- | --- |
| 桌面试听 `bvr gui` | `uv pip install -e '.[gui]'` |
| SepFormer 盲分离、`--gallery-guided`、`wsj0mix` | `uv pip install -e '.[sepformer]'` |
| PESQ、STOI 等评测指标 | `uv pip install -e '.[eval]'` |

安装后 `bvr` 与 `python -m bvr` 等价。

## 2. 准备模型

模型不进 Git 或 wheel，首次使用先下载并校验：

```bash
bvr models download                    # 默认：分解、声纹、日志、分离、音乐与事件
bvr models download --asr-only         # 下载 ASR 与流式语义门控模型（约 267 MB）
bvr models download --voiceprint-only  # 只下载声纹相关模型
bvr models download --titanet          # 额外下载 TitaNet-Large
bvr models download --cinematic-vocals # 影视歌声复核模型
bvr models status                      # 查看每个模型是否齐全、校验是否通过
```

默认模型目录：macOS/Linux 为 `~/.cache/bvr/models`，Windows 为 `%LOCALAPPDATA%\bvr\models`。可用环境变量 `BVR_MODELS_DIR` 或参数 `--models-dir` 改写。

声纹库默认位于用户数据目录下的 `voices.sqlite3`（`BVR_DATA_DIR` 可改写），也可用 `--gallery` 指定路径。模型清单、许可和校验值见 [MODELS.md](MODELS.md)。

## 3. 多轨分解

```bash
bvr decompose input.wav --out project/
```

输出一个与母带时间对齐的工程：

```text
project/
├── master.wav
├── timeline.json
└── tracks/
    ├── speech.speaker_01.wav
    ├── speech.speaker_02.wav
    ├── background.wav
    ├── music.wav
    ├── music.vocals.wav
    ├── animal.wav
    └── environment.wav
```

- 所有派生轨从 `t=0` 开始，与母带同采样率、同总帧数，可以跨轨重叠。
- 重建关系固定为 `master ≈ Σ speech.* + music.vocals + background`，`music.wav` 是伴奏平行视图。
- `timeline.json` 记录每条轨的 `track_id`、`kind`、`clips`、电平、模型来源和告警。
- 输入支持 WAV、FLAC、OGG、M4A、MP4、WebM 等常见格式。

常用写法：

```bash
bvr decompose input.wav --out project/ --num-speakers 2        # 已知人数
bvr decompose meeting.wav --out project/ --max-speakers 8     # 最多 8 人，默认自适应估计
bvr decompose meeting.wav --out project/ --single speech      # 只保留说话人轨和背景残差
bvr decompose song.wav --out project/ --single vocal          # 只保留 music.vocals 歌声轨
bvr decompose input.wav --out project/ --single all           # 默认：输出完整工程
bvr decompose input.wav --out project/ --no-music --no-events # 只要人声与背景
bvr decompose input.wav --out project/ --overwrite --json     # 覆盖旧工程并打印完整 JSON
bvr decompose reverb.wav --out project/ --continuous-sepformer-stems   # 混响/噪声场景
bvr decompose short.wav --out project/ --refine-crowded-speech         # 短对白里可能挤了 4–5 人
bvr decompose input.wav --out project/ --recover-dialogue-gaps         # 实验性：人数未知时从背景补回已有轨上的音节
bvr decompose video.mp4 --out project/ --cinematic-vocals              # 复核配乐里的歌声
```

`--cinematic-vocals` 需要安装 `.[sepformer]` 并先运行 `bvr models download --cinematic-vocals`。

`--single` 控制最终导出的轨道：`speech` 输出母带、`speech` 说话人轨与 `background` 残差，并关闭音乐分离与事件轨；`vocal` 只输出母带与 `music.vocals` 歌声轨；`all` 输出完整工程。

用声纹库给说话人轨命名：

```bash
bvr decompose input.wav --out project/ --gallery voices.sqlite3
bvr decompose input.wav --out project/ --gallery voices.sqlite3 --gallery-guided
```

`--gallery` 只按库内声纹命名。`--gallery-guided` 还会用注册声纹复核并补回常规路由漏掉的轨道，需要安装 `.[sepformer]`，耗时更长。

常用调参：

| 选项 | 用途 |
| --- | --- |
| `--speaker-count-mode adaptive\|threshold` | 默认自适应估计人数，`threshold` 使用旧的固定阈值聚类 |
| `--cluster-threshold`、`--min-speaker-eigengap` | 调整聚类阈值与多人判定门槛 |
| `--diarization-embedding campplus\|eres2net_base` | 日志聚类使用的声纹模型 |
| `--diarization-boundary-padding SECONDS` | 日志边界向空白扩展的时长，默认 0.25，`0` 关闭 |
| `--diarization-batch-size N` | adaptive 日志分段模型每次推理的窗口数，默认 `1`；增大可提速但占用更多内存 |
| `--voiceprint-model` | 声纹命名与复核使用的模型 |
| `--identity-review auto\|on\|off` | 用两套声纹模型分组独立话轮并复核匿名轨。默认只使用本地缓存 |
| `--no-background-reduction` | 关闭持续宽带底噪处理，保留背景轨导出 |
| `--no-target-extraction`、`--no-blind-separation` | 关闭目标说话人提取或 SepFormer 盲分离前端 |
| `--no-extraction-consistency`、`--no-crosstalk-gating` | 关闭一致性检查或串音门控 |
| `--threads N`、`--offline` | CPU 线程数与禁止补下载模型 |

完整选项见 `bvr decompose --help`，处理流程、路由和质量边界见 [DECOMPOSITION.md](DECOMPOSITION.md)。

## 4. 说话人日志

只输出说话人分段，不做分离：

```bash
bvr diarize meeting.wav --json
bvr diarize meeting.wav --rttm meeting.rttm --num-speakers 4
bvr diarize meeting.wav --speaker-count-mode adaptive --max-speakers 8
```

`--rttm` 只新建标准 RTTM 文件，自动创建缺失的父目录。已有文件（包括相同内容、空文件或手工标注）、目录和链接都会使命令退出并保留原内容。重复运行请指定新文件名。程序先在同一目录写完，再通过硬链接发布。文件系统或目录权限不支持时会报错。发布成功后若清理临时文件失败，命令仍返回成功并提示残留路径。没有说话人片段时生成空文件。

RTTM 第二列取输入文件名去掉最后一个扩展名后的部分。为保持列数和行数，空白字符和原有 `%` 按 UTF-8 百分号编码，其他字符保留。比如 `会议 50%.wav` 对应 `会议%2050%25`，换行符编码为 `%0A`，字面文本 `%20` 编码为 `%2520`。需要恢复名称时用 `urllib.parse.unquote` 解码一次。

`--embedding`、`--boundary-padding`、`--diarization-batch-size`、`--cluster-threshold`、`--min-speaker-eigengap` 的含义与分解命令一致。

## 5. 语音转写

使用 SenseVoiceSmall INT8 与 sherpa-onnx CPU 推理，支持 `auto`、`zh`、`en`、`yue`、`ja`、`ko`。默认开启 ITN，输出带标点和规范化数字的文本；命令行用 `--no-itn`、Python 调用用 `Transcriber(use_itn=False)` 关闭。

```bash
bvr models download --asr-only

bvr transcribe interview.wav                      # 终端逐行输出 [起–止] 文本
bvr transcribe interview.wav --json               # JSON，含 token 时间点
bvr transcribe interview.wav --language zh --threads 4
bvr transcribe interview.wav --no-itn             # 关闭 ITN，保留模型原始文本
bvr transcribe echo.wav --reduce-echo           # 尝试减弱单人录音的固定延时回声
bvr transcribe quiet.wav --quiet-vad             # 尝试检出整体音量偏低的对白

bvr transcribe project/ --offline                 # 生成 project/timeline.asr.json
bvr transcribe project/ --json                    # 把完整时间线打印到标准输出
```

已确认是单人录音、且听到固定延时的重复声音时，可以试用 `--reduce-echo`。它只调整交给识别器的语音，保留原文件和语音检测边界。快速复读、变动回声与多人录音可能误判。默认关闭，不能用于工程。

只有在确认录音含有对白、整体音量很低且常规转写漏句时，才建议尝试 `--quiet-vad`。它只提升语音检测的输入电平，识别器仍读取原始采样。变速机械噪声可能被误识别为人声。该开关默认关闭，只接受单个音频文件。

工程转写的规则：

- 只处理 `kind == "speech"` 的轨道。指定 `clips` 时只识别选区内的声音，选区外的留白与间隙用等长静音填充。请把完整发言放在选区内。
- 原 `timeline.json` 保持不变，结果写入同目录的 `timeline.asr.json`。
- 每条语音轨新增 `utterances`，顶层 `metadata.asr` 记录模型、修订版本、运行时、语种和 ITN 开关。
- 每条字幕包含 `track_id`、`speaker_id`、`start_ms`、`end_ms`、`text`、`language` 和 `tokens[{text, time_ms}]`。
- 字幕和 token 时间都是母带毫秒。句段起止是识别窗口边界，`tokens[].time_ms` 是模型给出的 token 时间点。
- 多人同时说话时，不同轨道的字幕可以重叠。
- `--offline` 禁止补下载模型，模型齐全后推理不需要联网。

### 分块流式转写

常驻一个 `Transcriber`，每路麦克风开一条流：

```python
from bvr.asr import Transcriber

asr = Transcriber(auto_download=False)
stream = asr.open_stream(track_id="mic", speaker_id="alice", offset_ms=0)

for chunk in microphone_chunks:          # 16 kHz 单声道 float 或 int16，块长任意
    captions = stream.accept(chunk)
    activity = stream.activity
    if activity.speech_detected:         # 当前仍在语音中，还没等到端点
        print(activity.started_ms, activity.active_ms)
    for span in activity.spans:          # 本块内结束的语音段，母带毫秒
        print(span.start_ms, span.end_ms)
    for caption in captions:
        handle_caption(caption.to_dict())

for caption in stream.flush():           # 录音结束，取回最后一句
    handle_caption(caption.to_dict())
```

停顿、语义安全收口或达到单段最大时长时返回定稿字幕，不提供逐词草稿。流式默认用 200 ms 静音收句、单段最长 8 秒。AudioSet 音效标签模型可用时，流式门控每 0.5 秒用最近 1 秒窗口评估一次，连续四个同类重叠窗口确认纯背景或纯音乐、且当前段至少持续 1 秒后，在首个安全窗结束处提前收口；切点之后的音频会重新送入 VAD，避免切掉新起音。说话、带音乐说话、歌声以及音乐分数处于模糊区间的窗口继续收集；一次提前收口后会等待重新出现非安全内容，避免持续底噪反复切出空字幕。标签模型缺失时自动退回 VAD 加单段上限。需要适配具体环境时可在 `open_stream` 上传 `vad_threshold`、`min_silence_ms`、`max_speech_seconds` 和 `semantic_policy`，或用 `Transcriber(stream_semantic=False)` 关闭语义门控。每条字幕只输出一次，`flush()` 可重复调用。

每次 `accept()` 或 `flush()` 后，`stream.activity` 返回这一块处理完时的 `SpeechActivity`。`contains_speech` 表示本块内是否检测到语音（含仍在持续的语音），`speech_detected` 表示当前是否仍在语音中，`started_ms` 和 `active_ms` 是当前语音段的起点和已持续时长，`spans` 是本块内结束（自然端点、语义安全收口或单段上限）的语音段区间，`speech_ms` 是这条流累计检测到的语音时长。时间都是带 `offset_ms` 的母带毫秒；活动状态按逐帧 VAD 判定，适合在字幕定稿前触发下游推理或判断流里是否包含语音。

## 6. 声纹识别

先检查一段音频里有没有可用人声：

```bash
bvr analyze voice.wav
```

注册、辨认和验证：

```bash
bvr enroll alice a1.wav a2.wav a3.wav --name "Alice"
bvr enroll alice new1.wav --replace          # 替换已有注册

bvr identify question.wav --top-k 5          # 开放集辨认，输出候选与分数
bvr verify alice question.wav                # 1:1 验证是否本人
```

管理声纹库与阈值：

```bash
bvr profiles list
bvr profiles rename alice "Alice Zhang"
bvr profiles remove alice
bvr profiles threshold alice 0.58            # 单说话人阈值
bvr profiles threshold alice default         # 恢复默认
bvr profiles calibrate --target-far 0.05 --apply
bvr profiles calibrate --reset

bvr calibrate pairs.csv --target-far 0.01    # CSV 列：file_a,file_b,same
```

上述声纹命令都支持 `--json`。退出码：`0` 表示有效、匹配或辨认成功，`2` 表示无人声、质量不足、未知、歧义或不匹配，`1` 表示输入或运行错误。

用 `--embedding-model` 选择声纹模型：

| 模型 | 适用场景 | 默认阈值 |
| --- | --- | ---: |
| `eres2net_base` | 默认，中文及中英混合 | 0.525 |
| `wespeaker_en_r34_lm` | 英文 | 0.42 |
| `campplus` | 快速模式、兼容旧库 | 0.50 |
| `eres2net_wespeaker` | 双模型融合库 | 0.49875 |
| `titanet_large` | 英文朗读、音轨命名 | 0.40 |

声纹库与模型指纹绑定，切换模型时使用另一个 `--gallery` 重新注册。阈值应在目标麦克风、语言和噪声环境中重新校准，详见 [MODELS.md](MODELS.md)。

## 7. 桌面试听

```bash
uv pip install -e '.[gui]'
bvr gui                 # 拖入音频并选择保存位置
bvr gui project/        # 直接打开已有工程
```

界面提供频谱时间轴，点击或拖动游标定位，「播放输入」和「播放输出」从同一位置切换，每轨可单独试听、静音，有声时高亮。拖入音频后输出保存在新建的 `文件名.bvr/` 工程目录。

工程轨道带有 `utterances`，或同目录存在 `timeline.asr.json` 时，界面会在语音轨底部画出字幕块，右侧列出全部字幕，底部实时显示播放头处的字幕。点击任意字幕可定位，多条语音轨同时说话时会同时显示各轨字幕。

顶部「配置」按钮打开处理配置对话框，设置会保存到用户数据目录，下次打开继续沿用：

| 配置项 | 说明 |
| --- | --- |
| `asr` | 开启后，分轨完成时对 `speech` 轨运行 SenseVoice，写出 `timeline.asr.json` 并刷新字幕；关闭后只做分轨。 |
| `use_itn` | 控制 ITN 文本规范化与标点。关闭后保留模型原始文本，仅在 ASR 开启时生效。 |
| `single` | `speech` 只保留说话人轨和背景残差，适合会议、访谈和转写；`vocal` 只保留 `music.vocals` 歌声轨，没有 `speech` 轨，不会运行 ASR；`all` 输出完整工程。 |

打开已有工程且其中含 `speech` 轨时，顶部会出现「重跑 ASR」按钮，按当前 `use_itn` 设置重新生成字幕并刷新界面。当前 GUI 在分轨后统一使用离线 ASR，不提供流式处理开关。

## 8. 基准评测

```bash
# 带干净参考轨的分离评测：LibriMix 或自定义 JSONL 清单
bvr evaluate separation --librimix-root /data/LibriMix --subset test --mode min --limit 100 --out separation.json
bvr evaluate separation --manifest cases.jsonl --out custom-separation.json

# 检查已有工程的分轨
bvr evaluate stems project/ --references ref0.wav ref1.wav ref2.wav

# 固定人数的 WSJ0-Mix 匿名分轨，需 .[sepformer]
bvr evaluate wsj0mix three-voices.wav anonymous-project --sources 3

# 声纹 trial：AUC、EER、minDCF
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --p-target 0.01 --out speaker.json
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --room-responses rirs/short --allow-rejections

# 说话人日志：DER、JER
bvr evaluate diarization --reference meeting.rttm --timeline project/timeline.json --collar 0.25 --out diarization.json
```

安装 `.[eval]` 后分离评测会额外输出 PESQ 和 STOI。指标口径、清单格式和代表性结果见 [EVALUATION.md](EVALUATION.md)。

## 9. Python API

多轨分解：

```python
from bvr import Decomposer, DecompositionConfig

project = Decomposer(
    DecompositionConfig(auto_download=False)
).decompose("input.wav", "project/")
```

声纹：

```python
from bvr import EngineConfig, RecognitionStatus, VoiceprintEngine

engine = VoiceprintEngine(EngineConfig(auto_download=False))
engine.enroll("alice", ["a1.wav", "a2.wav"], display_name="Alice")

result = engine.identify("unknown.wav")
if result.status is RecognitionStatus.IDENTIFIED:
    print(result.speaker_id, result.score, result.threshold)

check = engine.verify("alice", "question.wav")
print(check.verified, check.score)
```

语音转写：

```python
from bvr.asr import Transcriber

asr = Transcriber(auto_download=False, language="auto", num_threads=4)

# 输入可以是文件路径、编码后的 bytes、(PCM, sample_rate) 或 AudioData
utterances = asr.transcribe("track.wav", track_id="speech", speaker_id="alice")

# 已有工程：读取 timeline.json，写出 timeline.asr.json
timeline = asr.transcribe_project("project/")
```

`bvr` 包还导出 `Gallery`、`TimelineProject`、`Track`、`TrackKind`、`RenderMode` 以及评测函数（`si_sdr`、`diarization_metrics`、`evaluate_separation` 等）。`bvr.asr` 导出 `Transcriber`、`TranscriptionStream`、`Utterance` 和 `TimedToken`。

## 10. 离线部署与外部集成

### 不 clone 仓库安装

```bash
# 方式一：从固定提交安装
python -m pip install "bvr @ git+https://github.com/Bines-Life/BVR.git@58e2735"

# 方式二：打包 wheel 后分发（推荐生产环境）
uv build --wheel                                   # 生成 dist/bvr-0.7.0-py3-none-any.whl
python -m pip install dist/bvr-0.7.0-py3-none-any.whl

# 方式三：使用 CI 构建的包（不发布 PyPI）
# 每次 push/PR 在 Actions 的 bvr-dist artifact 下载
python -m pip install https://github.com/Bines-Life/BVR/releases/download/v0.7.0/bvr-0.7.0-py3-none-any.whl
```

CI 在每次 push 和 PR 时构建 sdist 与 wheel 并上传为 `bvr-dist` artifact。合并到 `main` 且测试、打包通过后，若 `pyproject.toml` 的版本还没有对应的 `v*` tag，CI 会自动创建 tag 并把 wheel 和 sdist 附到同名 GitHub Release，相同版本不会重复发布。wheel 是纯 Python 包，包含 `bvr` 包与命令行入口；`av`、`sherpa-onnx`、`onnxruntime` 等原生依赖由 pip 按平台安装。模型权重不在 wheel 中，需要单独下载或分发。

### 三种接入方式

| 宿主系统 | 接入方式 | 说明 |
| --- | --- | --- |
| Python 系统 | 安装后进程内 import | `Decomposer`、`VoiceprintEngine`、`Transcriber` 启动时创建一次并复用 |
| 任意语言，批量/离线 | 子进程调用 `bvr ... --json` | 从 stdout 读 JSON，按退出码 `0`/`2`/`1` 区分成功、否定结果与错误 |
| 任意语言，常驻/实时 | 常驻 Python worker + JSON 行或本地 HTTP/gRPC | 模型常驻内存，麦克风分块用 `Transcriber.open_stream` |

### 离线模型分发

```bash
# 有网机器下载并校验
bvr models download                    # 全量
bvr models download --asr-only         # 只做转写，约 267 MB

# 复制整个模型目录到目标机后
bvr decompose input.wav --out project/ --models-dir /opt/bvr/models --offline
bvr models status --models-dir /opt/bvr/models --json
```

- 模型目录用 `--models-dir` 或 `BVR_MODELS_DIR` 指定，声纹库用 `--gallery` 或 `BVR_DATA_DIR` 指定。
- 依赖隔离：BVR 核心使用 sherpa-onnx 与 onnxruntime，只有 `.[sepformer]` 引入 PyTorch。宿主已有 FunASR/PyTorch 依赖时，给 BVR 单独建 venv 或 worker 进程即可。
- 输入与资源：音频统一重采样到 16 kHz 单声道做分析，默认最长 30 分钟并全部载入内存。
- 隐私：声纹库只保存聚合向量、模型指纹和质量元数据，不保存原始音频或转写文本。

各命令的 JSON 输出结构、退出码、子进程调用示例和常驻 worker 协议见 [INTEGRATION.md](INTEGRATION.md)。

## 下一步

- 查看子命令完整选项：`bvr <command> --help`
- 外部系统接入、JSON 契约与常驻 worker：[INTEGRATION.md](INTEGRATION.md)
- 分解流程与输出字段：[DECOMPOSITION.md](DECOMPOSITION.md)
- 架构与关键不变量：[ARCHITECTURE.md](ARCHITECTURE.md)
- 模型清单与校验值：[MODELS.md](MODELS.md)
- 基准评测：[EVALUATION.md](EVALUATION.md)
