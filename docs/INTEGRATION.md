# 把 BVR 接入其他系统

BVR 可以脱离源码仓库运行：宿主系统安装 wheel 或固定提交，模型目录单独分发。按宿主语言和调用方式选择下面的接入路径。

| 宿主系统 | 推荐方式 | 适用场景 |
| --- | --- | --- |
| Python 系统 | 安装后进程内 import | 用 `BVRPipeline` 联合分轨与转写，或单独调用各模块 |
| 任意语言，批量/离线 | 子进程调用 `bvr ... --json` | 任务式调用，进程隔离，接入成本最低 |
| 任意语言，常驻/实时 | `python -m bvr.examples.stdio`，宿主通过 JSON 行通信 | 按需加载和复用模型，适合频繁请求或麦克风分块转写 |

返回 [文档索引](README.md)。

## 1. 安装与自检

从 [v0.8.0 发布页](https://github.com/Bines-Life/BVR/releases/tag/v0.8.0) 下载 `bvr-0.8.0-py3-none-any.whl`。开发中的提交可能共用版本号和文件名。给 Bines 交付时，请一起记录**完整提交 SHA、实际交付的 wheel 的 SHA-256、Python 版本和所选依赖**。仅看 `bvr --version` 无法判断是否包含 `BVRPipeline` 和常驻进程。

### 拿到与提交对应的 wheel

- **从 CI 下载**。在 GitHub Actions 选择与目标提交 SHA 相同的 `ci` 运行。`package` 成功后，从 `bvr-dist` 解压 wheel。该构建产物保留 30 天。Release 中的同名文件可能来自较早的提交。
- **从本地提交构建**。在构建机的 BVR 仓库根目录运行下列 Bash 命令。这会从指定提交导出源码，不会打包工作区里未提交的修改。示例要求本地仓库已有 `v0.8.0` 标签。部署其他修订时请将 `REV` 设为目标提交的完整 SHA。

```bash
set -e
REV=$(git rev-parse --verify 'refs/tags/v0.8.0^{commit}')
OUT=$(mktemp -d)
mkdir "$OUT/src"
git archive --format=tar --output="$OUT/source.tar" "$REV"
tar -xf "$OUT/source.tar" -C "$OUT/src"
python -m pip wheel --no-deps --wheel-dir "$OUT" "$OUT/src"
printf '%s\n' "$REV" > "$OUT/commit.txt"
python -m pip hash "$OUT"/*.whl > "$OUT/wheel.sha256"
printf '构建目录 %s\n' "$OUT"
```

将 wheel、`commit.txt` 和 `wheel.sha256` 一起交给宿主。相同提交分次构建的压缩包字节也可能不同，请核对收到的那份 wheel 和构建方提供的摘要。

### 在宿主的新环境安装

目标机无需源码。进入只放有这次构建产物的目录，使用 Python 3.11–3.13 新建虚拟环境。下面以 Bash 为例。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip hash bvr-0.8.0-py3-none-any.whl
```

确认输出中的 `--hash=sha256:…` 与构建方给出的值相同，再按需要安装。以下两种安装命令任选其一。

```bash
# 多人重叠分离
python -m pip install "./bvr-0.8.0-py3-none-any.whl[sepformer]"

# 基础安装
python -m pip install ./bvr-0.8.0-py3-none-any.whl
```

wheel 包含 Python 代码和命令行入口。PyAV、NumPy、SciPy、SoundFile、sherpa-onnx、ONNX Runtime 等依赖由 pip 按平台安装。目标机断网时，先在匹配目标系统、架构和 Python 版本的联网环境中备好依赖，例如 `python -m pip download --only-binary=:all: -d packages "./bvr-0.8.0-py3-none-any.whl[sepformer]"`。把 `packages` 一起复制过去，在安装命令的 `install` 后加 `--no-index --find-links packages`。模型权重另外准备。

有 Git 和网络时，也可以在新环境中直接安装发布标签对应的版本。

```bash
python -m pip install "bvr[sepformer] @ git+https://github.com/Bines-Life/BVR.git@v0.8.0"
```

### 不加载模型的自检

在仓库外运行。`-I` 避免当前目录的同名模块或 `PYTHONPATH` 干扰导入。确认输出路径位于新环境的 `site-packages`。以下第三条命令通过标准输入发送一行 UTF-8 JSON，预期收到 `{"id": 1, "ok": true}` 并正常退出。请将日志所在的标准错误流与协议输出分开。最后一条命令使用 Bash 的 `printf`。

```bash
python -m pip check
python -I -c "import bvr; from bvr import BVRPipeline; from bvr.asr import Transcriber, ordered_utterances; assert callable(Transcriber.review_uncovered_speech); print(bvr.__file__)"
printf '%s\n' '{"id":1,"method":"shutdown"}' | python -I -m bvr.examples.stdio
```

这一步只检查依赖、导入和协议。完成模型准备后还需运行一段已知包含清晰对白的录音。默认使用 CPU。在 Apple Silicon 上可以为 `bvr decompose` 添加 `--separator-device mps`，单独为 SepFormer 选用 MPS。

可选依赖：

| extras | 内容 | 对应功能 |
| --- | --- | --- |
| `gui` | PySide6-Essentials、sounddevice | `bvr gui` 桌面试听 |
| `sepformer` | torch、torchaudio、speechbrain | SepFormer 盲分离、`--gallery-guided`、`wsj0mix`、`--cinematic-vocals` |
| `eval` | fast-bss-eval、pesq、pystoi | 分离评测的 PESQ、STOI 指标 |

### 模型不在 wheel 里

wheel 只包含代码。模型由 `bvr models download` 从清单锁定的地址下载，落盘前校验大小和 SHA-256。

```bash
# 有网机器：下载并校验
bvr models download                    # 分轨和声纹模型，不含转写
bvr models download --asr-only         # 转写模型约 267 MB，含流式语义门控模型
bvr models download --voiceprint-only  # 只做声纹时

# 把整个模型目录复制到目标机后，离线运行
bvr decompose input.wav --out /data/project --models-dir /opt/bvr/models --offline
bvr transcribe /data/project --models-dir /opt/bvr/models --offline
```

- 模型目录保持相对结构整体复制，运行时用 `--models-dir` 或环境变量 `BVR_MODELS_DIR` 指向它。
- `BVRPipeline`、`Decomposer`、`Transcriber` 和 `VoiceprintEngine` 在构造时绑定模型目录，分轨器和声纹引擎同时绑定声纹库路径。宿主之后切换工作目录或修改环境变量不会改变这些路径。请保持实际目录及其文件可用，部分模型会在首次使用时加载。
- `--offline`（CLI）或 `auto_download=False`（Python）禁止联网补下载。
- 用 `bvr models status --models-dir /opt/bvr/models --json` 检查选用的模型。每项的 `valid=true` 表示大小和 SHA-256 均匹配。命令成功退出只代表查询完成。未使用的可选模型可能缺失。
- 声纹库用 `--gallery /data/bvr/voices.sqlite3` 或 `BVR_DATA_DIR` 指定，只保存聚合向量、模型指纹和质量元数据。

## 2. 方式一：Python 系统进程内接入

SDK 的布尔选项（如 `auto_download`、`overwrite`、`write`、`replace` 和 `apply`）只接受 Python 或 NumPy 布尔标量。请在宿主解析配置时将字符串和数字转换成明确的布尔值。`bool("False")` 会得到 `True`。构造引擎时请传对应的配置实例，只有省略 `config` 或传 `None` 才会选用默认配置。

### 一次调用生成分轨与字幕

在 Bines 等宿主中，若任务完成的条件是同时取得音轨和逐轨字幕，可以常驻一个 `BVRPipeline`。先用 `bvr models download` 和 `bvr models download --asr-only` 在同一目录备齐两套权重。首次验收建议用一段已知内容的清晰录音，核对工程里的 `timeline.asr.json`、实际说话人数和字幕原文。

```python
from bvr import BVRPipeline, DecompositionConfig

pipeline = BVRPipeline(
    DecompositionConfig(single="speech", auto_download=False, num_threads=4),
    models_dir="/opt/bvr/models",
    language="auto",
    use_itn=True,
)

timeline = pipeline.process("call.wav", "jobs/call-001.bvr")
for track in timeline["tracks"]:
    if track["kind"] == "speech":
        for row in track["utterances"]:
            print(row["track_id"], row["speaker_id"], row["start_ms"], row["text"])
```

- **模型与网络**。构造时加载两套引擎，复用模型目录、下载策略和线程数。省略配置的 `BVRPipeline()` 默认离线。**传入 `DecompositionConfig()` 时，该配置的 `auto_download` 默认为 `True`，两阶段均可下载。** 可选的 `gallery_path` 供分轨阶段关联已注册姓名。带音乐的录音可用默认的 `single="all"`。歌声专用模式 `single="vocal"` 没有对白轨，联合入口会拒绝。
- **重叠语音**。宿主安装了 Torch 和 SpeechBrain，也可能没有分发 SepFormer 权重。默认 CPU 离线任务可在整套权重缺失时继续，重叠发言可能漏拆或误拆。请检查 `warnings` 中的 `blind_speaker_separation_unavailable:` 及 `metadata.separator_device`。依赖盲分离的宿主应安装 `bvr[sepformer]`、运行 `bvr models download` 并重新创建实例。详见[离线模型与回退条件](MODELS.md#离线使用-sepformer)。
- **输入**。支持文件路径、编码音频字节、`(numpy 数组, 采样率)` 和 `AudioData`。例如，宿主拿到完整录音后可调用 `pipeline.process((samples, 48000), "jobs/call-002.bvr", source_name="room-2")`。数组按帧排列，单声道形状为 `(frames,)`，多声道为 `(frames, channels)`。裸 PCM 不能直接当作编码字节传入。实时转写使用下文的 `open_stream`。
- **结果**。返回的字典与工程中的 `timeline.asr.json` 一致。原始 `timeline.json` 不含字幕。轨道的 `file` 相对于工程目录，时间以母带毫秒计。字幕只写入 `speech` 轨。没有语音轨或字幕列表为空也是成功，宿主可以检查 `warnings` 和 `metadata`。原有 `processing_seconds` 只统计分轨。
- **指定人数**。例如设置 `num_speakers=2` 时，工程会记录 `metadata.requested_num_speakers=2`。若 `warnings` 含 `speech_track_count_differs_from_request`，请向用户展示指定人数与实际导出的对白轨数，提示复核。统计 `tracks` 中 `kind="speech"` 的轨道时，字幕为空或多轨共享同一 `speaker_id` 也各计一条。数量相符仍可能串音或错分。自动估计和旧版工程可能缺少请求值，请勿从上限或提取数反推。工程转写会保留原有请求和提示。
- **发布与失败**。将工程写入输出路径同一父目录下的临时目录，转写成功后整体改名。输出路径必须是新路径，父目录可自动创建。检测到已有文件、空目录或符号链接时抛出 `BvrError`，不接受 `overwrite=True`。任一阶段失败时清理本次暂存并传递原异常，例如 `AudioLoadError`、`ModelError` 或文件系统的 `OSError`，可继续用同一实例重试。若希望在 ASR 失败时保留分轨成果，请分别调用下文的两个接口。
- **并发**。同一实例的 `process` 会串行执行。并行作业应使用独立实例和独立的输出路径。父目录可以包含符号链接和 `..`，暂存和发布在解析后的实际父目录内完成。请选择宿主管理的本地父目录，并在处理期间保持目录和链接不变。如果发布前发现父目录改指别处，操作会失败。外部程序替换暂存目录或分轨回滚后仍有来历不明的文件时，BVR 会记录告警并跳过清理。目录改名提供完整工程的可见性，进程被强制终止时可能遗留 `.bvr-*` 暂存目录。

### 每次任务的进度与取消

`process` 可接收一个同步进度回调和一个独立的 `threading.Event`。两者都可以单独使用。例如，宿主界面把这次任务的“取消”按钮绑定到 `cancel.set`，让工作线程执行下面的调用。

```python
from threading import Event
from bvr import PipelineCancelledError
from bvr.progress import ProgressEvent

cancel = Event()

def on_progress(event: ProgressEvent) -> None:
    if event.busy:
        print(event.label, event.detail)
    else:
        print(f"{event.fraction:.0%}", event.label, event.detail)

try:
    result = pipeline.process(
        "call.wav", "jobs/call-003.bvr", progress=on_progress, cancel=cancel
    )
except PipelineCancelledError:
    print("已取消，未发布新工程")
```

- 分轨、转写和发布各占总进度的 80%、18% 和 2%。这些权重只表示处理阶段。每次任务独立计数，只有输出目录发布后才会发送一次 `stage="publish"`、`fraction=1.0` 的事件。
- 等待同一实例、收到中间进度、切换阶段和即将发布时都会检查取消信号。正在运行的原生推理可能要等到返回才能响应。请为每个任务准备单独的事件，结束前保持取消信号。发布开始后到达的取消不会撤销结果。取消可能留下自动创建的空父目录。
- 回调在处理线程同步执行，适合向界面队列投递事件。回调内重入同一实例会抛出 `BvrError`。请勿在回调中等待需要该实例的另一个任务。中途回调抛出的异常会中止任务，已发布后的普通通知异常只记入日志。

### 分别调用各模块

```python
from bvr import Decomposer, DecompositionConfig
from bvr import EngineConfig, VoiceprintEngine
from bvr.asr import Transcriber

# 服务启动时各初始化一次，请求之间复用
decomposer = Decomposer(
    DecompositionConfig(auto_download=False),
    models_dir="/opt/bvr/models",
)
engine = VoiceprintEngine(
    EngineConfig(auto_download=False),
    models_dir="/opt/bvr/models",
    gallery_path="/data/bvr/voices.sqlite3",
)
asr = Transcriber(
    models_dir="/opt/bvr/models",
    auto_download=False,
    num_threads=4,
)
```

`Transcriber` 默认 `use_itn=True`，输出标点和规范化数字。需要保留无标点原文时传 `use_itn=False`。

三个入口彼此独立：只做转写不需要下载分解模型，只做声纹用 `VoiceprintEngine`。三者都在构造时加载模型，不要在每次请求里重新创建。

| 调用 | 返回 | 说明 |
| --- | --- | --- |
| `decomposer.decompose(audio, out)` | `TimelineProject` | 同时写出 `master.wav`、`tracks/`、`timeline.json`；`.to_dict()` 得到与 `timeline.json` 相同的结构 |
| `asr.transcribe(source, ...)` | `tuple[Utterance, ...]` | `source` 可为路径、编码后的 `bytes`、`(PCM, sample_rate)` 或 `AudioData`；每项 `.to_dict()` |
| `asr.transcribe_project(project, write=True)` | `dict` | 读取 `timeline.json`，返回补全后的时间线。默认写出 `timeline.asr.json`，只读时传 `write=False` |
| `asr.review_uncovered_speech(project)` | `tuple[Utterance, ...]` | 只读检查对白和歌声之外的背景，返回未归属的候选字幕 |
| `asr.open_stream(...)` | `TranscriptionStream` | 每条录音一条流，`accept(chunk)` 返回定稿字幕，`stream.activity` 给出逐帧语音活动快照，可用纯背景/纯音乐安全窗提前收口，结束时 `flush()` |
| `engine.identify(audio)` | `IdentificationResult` | `status`、`speaker_id`、`score`、`threshold`、`candidates`、`region_matches`、`analysis` |
| `engine.verify(speaker, audio)` | `VerificationResult` | `status`、`verified`、`score`、`threshold`、`analysis` |
| `engine.enroll(speaker, sources)` | `EnrollmentResult` | 注册或替换声纹，`replace=True` 替换已有档案 |

文件输入必须指向普通音频文件。单录音转写和声纹接口允许有效的软链接、硬链接和可遍历的 `..`。目录、命名管道、失效链接、含 NUL 或文件名末尾带 `/`、`/.` 的字符串会触发 `AudioLoadError`。请保留原始路径字符串，预先转成 `Path` 可能会去掉末尾的目录标记。

提供 `clips` 迭代器时，转写器在迭代前固定录音的绝对路径，迭代结束后再核对文件。迭代期间切换工作目录不会改读另一份同名录音。检测到录音被替换、修改或删除时，本次请求会失败。请在整个解码期间保持录音和链接稳定。

`engine.enroll` 将 `(PCM, sample_rate)` 视为一条录音。采样率接受 1000 至 768000 Hz 的 Python 或 NumPy 整数，不接受布尔值或浮点数。注册多条录音时可以传列表或元组，例如 `engine.enroll("alice", ((first, 16000), (second, 48000)))`，每条 PCM 都要附采样率。

`EngineConfig` 在加载模型前检查参数。开关只接受 Python 或 NumPy 布尔标量，传入字符串 `"False"` 或数字 `0` 会抛出 `TypeError`。线程数、`top_k`、内部采样率和毫秒数使用整数，时长与阈值必须是有限实数。无效数值会抛出 `ValueError`。`match_threshold=-1` 仍使用所选模型的默认值。Silero 的 `min_speech_ms` 和 `min_silence_ms` 必须为正，换算后的采样数须在 int32 范围内。

声纹窗口与步长按 16 kHz 换算，`embedding_hop_seconds` 取整后至少为一个采样。归一化目标与峰值上限须能安全换算成 float32 增益。长录音可以使用长窗，但如果单条短片段需要补超过 60 秒的静音，提取会在分配内存前报错。请缩短声纹窗口并确认与已有声纹库使用的参数一致。

Python 侧直接读 dataclass 字段。需要 JSON 时可用 `dataclasses.asdict` 并把 `Enum` 字段转成 `.value`，CLI 的 `--json` 已做同样转换。

对单人录音中的固定延时回声，可用 `asr.transcribe(source, reduce_echo=True)` 重试。它在语音检测之后、识别之前对每个 2 至 30 秒的窗口独立估计最多两个反射点，检查 30 至 500 毫秒之间的延迟。多个时间段的反射关系一致，且去除反射后相应时段仍有重叠能量，才将等长处理结果送入识别器。否则使用原窗口。原始音频、检测结果与窗口时钟不变，识别出的文字、词时间和是否输出该句仍可改变。录音中若有复读、多人或回声路径变化，可能损失原词。默认关闭，可与 `quiet_vad` 组合，不接受 `clips`（含空列表），也不用于工程、联合管线或流式识别。

若已确认某条录音含有对白、整体电平偏低且转写漏句，可在同一实例上用 `asr.transcribe(source, quiet_vad=True)` 重试。此选项只影响本次离线语音区间检测。单独启用时识别器使用原始采样，变速机械声仍可能引起误识别。默认关闭，不能与 `clips`（含空列表）同时使用。工程和流式接口不接受该参数。

单录音自动检测和 `open_stream` 会跳过只含规则数字脉冲的识别窗口，语音活动和时钟仍按原检测结果计算。按原始 16 kHz 候选窗口判断，整窗必须只有两个电平，首尾为相同底线，至少四次同幅脉冲。脉宽不超过 2 ms，间隔至少 20 ms，总占空比不超过 2%，各脉宽和各周期的最大差均不超过一个采样点。检测在补零和回声处理之前进行。显式 `clips` 和背景复核沿用原处理。手写工程省略 `clips` 时仍走自动检测。不规则噪声和间歇白噪声仍可能误出字幕。

#### 已确认只有两人重叠讲话的录音

对已知只有两名说话人、有持续重叠的干净语音，可单独试用 `MossFormer2Separator`，再把两路候选波形各自交给 ASR。不要用它判断人数、认人或处理单人、三人、音乐及明显回声。即使返回了两路，也可能有串音、漏字、伪声或短时换位。保留原录音和常规工程供复核。它不会被 `BVRPipeline`、CLI、worker 或 `num_speakers=2` 自动启用。跨语言宿主可用下文的 `transcribe_confirmed_pair` 显式试用。

使用基础 wheel 已包含的 ONNX Runtime。请自行准备 [MossFormer2 SS 16K](https://huggingface.co/alibabasglab/MossFormer2_SS_16K) 的[指定第三方 ONNX 导出](https://huggingface.co/mhavo/mossformer2-ss-16k-onnx/tree/3be7f95237b5121caf41dec4c62b0af341a640af) 中的 `mossformer2_ss_16k.onnx`。构造函数只读取本地普通文件，固定校验 245120037 字节和 SHA-256 `54f956bd96736b6f8713d6d31599c31f12cfe591875768088cbe893193f7f1b6`。模型不随 wheel 分发，也不属于 `bvr models` 管理的缓存。路径、校验或推理出错会抛出 `ModelError` 或其子类。

```python
from bvr import PairSeparationError
from bvr.asr import Transcriber
from bvr.audio import load_audio
from bvr.separation import MossFormer2Separator

separator = MossFormer2Separator("/opt/models/mossformer2_ss_16k.onnx", num_threads=2)
asr = Transcriber(auto_download=False)
audio = load_audio("two-voices.wav", target_rate=16000)
try:
    waves = separator.separate(audio.samples, sample_rate=audio.sample_rate)
except PairSeparationError:
    print("无法可靠地分成两路，请复核原录音")
else:
    for i, wave in enumerate(waves, 1):
        lines = asr.transcribe((wave, 16000), track_id=f"candidate-{i}", speaker_id=None)
        print(i, [line.text for line in lines])
```

输入须为一维、有限、幅度在 `[-1, 1]` 以内的 16 kHz `float32` 数组。传入整段连续混音并保留静音，先裁掉停顿会破坏时钟。两份返回数组与输入等长，互相独立。首个有声窗决定匿名顺序。少于 320 毫秒、能量不足、检测到冲突、跨静音缺乏同一声部的对应证据或输出超幅时，会抛出 `PairSeparationError`，不交付部分结果。低电平串音、短至几十毫秒的局部换位和部分反向直流偏移仍可能通过检查。

此路径适合离线试验。每窗 4 秒，长录音每次最多前进 2 秒。单实例复用 CPU 会话，`num_threads` 取 1 至 32。在一台 arm64 Mac 上用 ONNX Runtime 1.32、双线程连续跑同一窗 10 次，单窗约 4 秒，进程峰值约 2.8 GiB。请在目标机器实测吞吐和内存。

`separate` 可传入 `progress` 回调和 `cancel` 事件。每窗前在调用线程发送一次 `ProgressEvent`，`stage="speech"`，全部校验通过才发送 100%。回调异常原样传出。设置 `threading.Event` 会在排队或窗口边界抛出 `PipelineCancelledError`，已进入的单窗推理会先跑完。在 100% 回调里设置事件已经来不及取消本次调用。

#### 只读转写与字幕更新

评测已有分轨或使用只读挂载时，可调用 `timeline = asr.transcribe_project("jobs/call-001.bvr", write=False)`。传入工程目录时只读 `timeline.json` 和对白音频，不会读取或写入同目录的旧字幕，也无需创建临时文件。返回值同样包含 `tracks[].utterances` 和 `metadata.asr`。若显式传入字幕文件作为输入，则会读取该文件。

默认的 `write=True` 和 `bvr transcribe PROJECT` 会创建或刷新 `timeline.asr.json`。允许替换带有 BVR 识别模型信息的 v1 转写结果和历史空对象 `{}` 占位文件。**明确指定合法的 `timeline.asr.json` 作输入时，会原位更新该字幕。** 手工编辑过的 BVR 字幕若保留了这些字段，也会被更新。需要保留时请先另存或用 `write=False`。目标是链接、工程音频、未知文件或在处理期间发生变化时，写入会失败。一个工程只应有一个写者。

相对工程路径按调用时的工作目录解释。工程目录和语音文件可以经有效符号链接访问，清单本身需为普通文件。含 `..` 的路径会按文件系统实际路径逐级检查。中间目录缺失、不可访问或是普通文件时会报错，以免读到邻近的同名录音。语音轨最终必须位于工程目录内。解码或发布前若发现工程目录或语音文件已改指其他目标，本次转写会中止，保留原字幕。

在 Windows 上，BVR 处理音频和工程路径时会先解析 `..` 前的目录链接，再访问实际父目录。若 `alias` 指向 `D:\audio\child`，BVR 会将 `alias\..\job` 解释为 `D:\audio\job`。宿主直接用 Win32 打开原字符串可能先消去 `alias\..`。建议跨程序传递已确定的实际目录，避免两边打开不同的同名文件。

两种模式都会在解码前检查语音轨路径、轨道标识和时间范围，返回结果或发布字幕前再核对清单和每个语音轨指向的文件。处理期间请保持工程路径和录音不变。不同轨道可以使用同一 WAV，允许重叠区间。缺少 `clips` 时会运行 VAD，`clips=[]` 表示此轨没有待转写片段。区间应为非负整数毫秒，结束时间大于开始时间，且不超出工程或语音轨时长。手写清单可省略 `duration_ms`，WAV 还会按原始采样率及帧数检查边界。

工程语音轨和 `asr.transcribe(source, clips=...)` 都只识别指定区间的并集。起点包含在内，终点不包含。单录音接口接受 Python 或 NumPy 整数毫秒，拒绝布尔值和小数，越出录音的部分会裁掉。请在片段内保留完整的起音和尾音。相距不超过 300 ms 的片段可共用推理窗口，选区外的间隙及首尾各最多 100 ms 的留白用静音填充。字幕时间可能包含这些留白，原录音和时间轴不变。

#### 复核背景中漏掉的发言

宿主可以单独显示候选供人试听。调用不依赖工程告警，既有分轨、说话人和字幕保持原样。

```python
from bvr.asr import Transcriber

asr = Transcriber(auto_download=False)
for row in asr.review_uncovered_speech("jobs/call-001.bvr"):
    print(row.track_id, row.start_ms, row.end_ms, row.text)
```

传入本地可信的 BVR 工程目录或原始 `timeline.json`。保留全部逐采样对齐的 WAV 文件、母带和唯一的单声道或双声道 `residual_mix` 背景轨。复核期间请勿修改工程。方法不读取或更新 `timeline.asr.json`。可传 `progress=on_progress`，进度和回调异常沿用只读工程转写的规则。

方法先扣除所有 `speech` 和 `music_vocals` 的 `clips`。缺少该字段视为覆盖全轨，空列表表示没有选区。背景轨自身的环境事件标注不参与扣除。只检查剩余的连续 250 毫秒以上的空档。对轻声尝试提升语音检测电平，要求语音检测选区贡献至少一半的去直流能量。带上下文的识别窗口和只保留检测选区的版本都需要本地 AudioSet 标签器给出明确的语音证据。后者在清零选区外采样后另加前后各 100 毫秒静音，静音不计入标签器所需的最短语音长度。即使关闭了流式标签检测，此处仍需标签模型。有可复核空档但本地缺少标签模型时会抛出 `ModelUnavailableError`，复核期间不会下载模型。

返回值按工程时间排序，句子和词元均使用原始毫秒时标，`track_id` 指向背景轨，`speaker_id` 为 `None`。不超过 2.5 秒的识别窗口距已占用区间不足 100 毫秒时，会在两侧各补 100 毫秒静音重听。两次识别必须给出相同语种。若两端均紧邻已占用区间，还要求至少一个正文词元在原时标上相差不超过 160 毫秒。候选沿用首遍识别的内容与时间。重叠发言、短促词和弱声仍可能漏检，回声、串音和噪声也可能被误识别。空元组只说明没有候选，请勿据此认定分轨完整或将候选直接拼入正式字幕。

#### 音效标签窗口

`DecompositionConfig` 的 `event_window_seconds` 和 `event_hop_seconds` 默认分别为 2 秒和 1 秒。启用事件检测或音乐分离时，这两个值按 16 kHz 采样时钟对齐。窗口必须在 1360 个采样（85 ms）和 60 秒之间。60 秒只限制每次模型分析的窗口，长录音仍会按步长分窗处理。步长至少为一个采样，可以长于窗口。较长的窗口会增加内存使用，较短的步长会增加推理次数。只处理对白或同时关闭两项功能时，配置不受标签器窗口长度限制。

分窗分析时，短录音按指定窗口补静音，结果时间和进度只覆盖真实录音。单独判断片段时，若音频不足标签模型的最低输入长度，`SemanticAssessor.probabilities` 返回空字典。声纹注册和分轨判断不会靠缺失的标签确认语音，也不会仅凭补静音后的标签删除这个短片段。非 16 kHz 输入按模型重采样后的有效样本数判断。当输入采样率与 16000 的最小公倍数超出有符号 32 位整数范围时，先用 PyAV 分块转换为 16 kHz。分窗位置和输出时标仍以原始采样为准。

#### 工程转写进度

`Transcriber(progress=on_progress)` 在构造时报告一次模型准备进度。`transcribe_project(..., progress=job_callback)` 仅在本次调用使用指定回调，不重放初始化进度。未传回调时使用构造参数，嵌套调用也遵循这条规则。单独调用转写模块时，进度跟踪器会忽略显示回调中的 `OSError` 和 `ValueError`。联合接口在发布前会向宿主传递这些回调异常。每次 `transcribe_project()` 从模型已就绪的 8% 开始，单独计算进度。完成输入复核和字幕发布后才发送一次 100% 事件。只读模式在结果可用时报告完成。终点回调抛出的普通异常不会撤销已完成的结果，`KeyboardInterrupt` 和 `SystemExit` 会继续向上传递。

多个线程共用实例时，同一个回调可能交错收到不同工程的事件。回调可以读取 `asr.progress_tracker` 区分当前任务。嵌套转写返回时该属性恢复为外层任务的跟踪器。在转写之外，它指向初始化时的跟踪器。没有设置回调时，该属性为 `None`。

`bvr transcribe --progress` 对工程和单文件都在标准输出刷新成功后才报告 100%。如果标准输出失败，工程字幕文件可能已经写好。

#### 按时间读取多轨字幕

`bvr.asr.ordered_utterances` 在内存中整理定稿字幕，返回 `tuple[Utterance, ...]`。可以传入 `pipeline.process` 或 `asr.transcribe_project` 的返回值、从 `timeline.asr.json` 或单文件 `bvr transcribe --json` 解析出的字典，也可以直接传入 `asr.transcribe` 返回的元组。

```python
from bvr.asr import ordered_utterances

for line in ordered_utterances(timeline):
    who = line.speaker_id or line.track_id
    print(line.start_ms, line.end_ms, who, line.text)
```

多路实时输入先收齐每路 `accept` 和 `flush` 返回的定稿句子，再调用 `ordered_utterances([*mic_a, *mic_b])`。各路需使用同一时间零点，开流时设置的 `offset_ms` 已经计入句子和 token 时间。

- 按 `start_ms` 升序排列。开始时间相同时按输入顺序排列，工程先按轨道顺序，再按轨内原顺序。重叠发言、重复文本和逐个 token 的时间都保留。
- 工程只取 `kind="speech"` 的轨道。句子省略轨道或说话人标识时沿用所属轨道的值，显式 `speaker_id=null` 保持匿名。
- 已转写的静音录音返回空元组。工程的每条语音轨都要有 `utterances` 列表，无语音轨时用 `metadata.asr.model` 确认已经转写过。缺少转写结果、文本无法编码为 UTF-8、身份冲突、句子越界或 token 时间倒退时会抛出 `BvrError`。函数不读取文件、不调用模型，也不修改原始结果。

#### 并发说明

- `Transcriber` 对共享的 SenseVoice 解码加锁，多线程调用安全但解码串行。吞吐不够时用多个 worker 进程。
- `TranscriptionStream` 是有状态对象，每条录音或麦克风一路，按顺序喂入，不要跨录音复用。
- `stream.accept(chunk)` 接收一维、16 kHz 单声道的归一化浮点或有符号 16 位整数数组。网络传来的大端 PCM 可用 `np.frombuffer(data, dtype=">i2")` 解读，小端用 `"<i2"`。请根据来源指定字节序，每次送入完整采样。格式错误或转换到 float32 后含非有限值的块会被拒绝，流的时钟和未处理的尾帧保持不变。
- `transcribe` 和 `open_stream` 的 `offset_ms` 接受非负 Python 或 NumPy 整数，输出时间戳用 Python 整数。布尔值不作数值参数。开流时 `vad_threshold` 转为 float32 后须大于 0.01 且小于 1，`min_silence_ms` 须为正整数，换算后的采样数须在 int32 范围内。`max_speech_seconds` 可设为 0.8 至 60 秒。上限过短可能截断词语，降低识别准确率。
- `SemanticCutPolicy` 的窗口和步长至少为一个 16 kHz 采样，按最接近的整采样对齐，恰好半个采样时取偶数。开启流式语义门控时，`Transcriber` 要求窗口对齐后为 1360 点（85 ms）至 60 秒。项目锁定的 AudioSet 标签模型在 1359 点时会报卷积输入形状错误。关闭语义门控时没有这项模型长度限制。
- `stream.activity` 在每次 `accept()`/`flush()` 后更新：`contains_speech` 表示本块内是否检测到语音，`speech_detected` 表示当前是否在语音中，`started_ms`/`active_ms` 是当前语音段的起点和已持续时长，`spans` 是本块内结束的语音段，`speech_ms` 是累计语音时长。持续背景声下宿主可在字幕定稿前用这个快照触发下游推理。
- `open_stream` 默认用更短的流式端点参数（静音 200 ms、单段最长 8 秒），持续背景声不会让一条流无限期占在同一段里。AudioSet 标签模型可用时，语义门控每 0.5 秒检查最近 1 秒窗口，连续四个同类重叠窗口确认纯背景或纯音乐、且当前段至少持续 1 秒后，在首个安全窗结束处提前收口；切点之后的音频会重新送入 VAD，新起音不会丢。说话、歌声和模糊内容继续收集；可用 `vad_threshold`、`min_silence_ms`、`max_speech_seconds` 和 `semantic_policy` 覆盖，或用 `Transcriber(stream_semantic=False)` 关闭。离线模式缺少标签模型时会自动退回 VAD 加单段上限。
- 已确认麦克风电平偏低且经常漏检时，可在单条流试用 `asr.open_stream(vad_gain=4)`。只接受整数 1、2、4、8、16，默认 1。它只放大送给语音检测器的信号，每 512 点按峰值逐档降低倍数，避免增益造成削波。语义门控和 ASR 仍读取原始采样。增益可能同时放大底噪和串音，改变活动时长、收口时机和识别结果。请用实际设备对照静音误报和漏词，需要还原时在新流设为 1。
- `asr.open_stream(recover_onset=True)` 默认尝试在自然停顿或最终 `flush()` 时补回 100 ms 的真实起音，减少吞掉句首音节的情况。只取当前流中尚未解码的采样，保留原有收口时机和单段上限。字幕与 token 按实际解码窗口计时，起点可能比逐帧 VAD 活动更早，`stream.activity` 仍按 VAD 报告。在噪声或快速换人时可能带入前一句尾音。需要原有解码窗口时用 `asr.open_stream(recover_onset=False)`。直接构造低层 `TranscriptionStream` 默认关闭此选项。
- `VoiceprintEngine` 共享的 ONNX 推理对象内部用锁串行化。声纹库每次操作使用独立 SQLite 连接，开启 WAL 和 30 秒 busy timeout，多进程共享同一个 `--gallery` 文件是设计内用法。
- `VoiceprintEngine` 在首次使用声纹库时才打开 SQLite。新库可延迟创建。无效的库路径不会影响单独调用 `analyze`，访问库时会抛出 `GalleryError`。引擎和直接构造的 `Gallery` 都会固定已有符号链接的实际目标。已绑定的库丢失或被其他文件替换时，原实例会拒绝访问，已取出的内存快照仍可使用。
- 分轨器在每次任务开始时读取一次声纹快照，同一任务中各条轨道看到相同的身份和阈值，正常注册的更新会在下次任务生效。构造时未能绑定可选声纹库的实例继续匿名分轨。已绑定的库在某次读取时不可用，该次分轨会保留告警并使用匿名轨道。
- 多进程应使用同一个实际数据库路径。不能通过不同的硬链接名称共用同一个库，否则 SQLite 可能使用不同的 WAL 日志。迁移或恢复数据库前请关闭使用该库的实例，完成后创建新实例。使用期间请勿直接移动或改写 SQLite 文件及其日志。文件身份和模型检查不能识别同一文件内用相同模型覆盖的全部情况。
- 每个 `Decomposer` 实例可顺序复用。调用 `decompose` 后到本次调用返回为止，同一实例收到并发任务或回调重入时会立即抛出 `BvrError`。完成回调也在这个范围内。需要排队处理时可由宿主串行调度，或使用自带串行队列的 `BVRPipeline.process`。需要同时分轨时请使用独立实例和输出目录。

### 覆盖与失败恢复

`Decomposer.decompose`、`BVRPipeline.process` 和 `bvr decompose` 按调用时的工作目录解释相对路径。音频和输出父目录可以经软链接访问，`..` 前的每一级都必须是实际可进入的目录。可以自动创建新的普通输出子目录，但不会为解析 `missing/../job` 创建 `missing`。输出目录允许尾斜杠。音频文件名末尾的 `/` 和 `/.` 会导致错误。若宿主已将输入转成 `Path`，这些后缀可能已被去掉，保留原始字符串可检查它们。

分轨前会固定实际输入，清单默认保留传入的音频文件名。请在任务期间保持源文件、工程目录、暂存目录和链接稳定。发布前若发现父目录改指其他位置，任务会失败。失败清理只移除本次创建并能核实身份的文件和空目录。发现未登记的文件或被替换的暂存目录时，程序会将其保留并发出告警，请检查相关路径。

`Decomposer.decompose` 默认只接受新目录或空目录。使用 `DecompositionConfig(overwrite=True)` 或 `bvr decompose --overwrite` 更新已有工程时，BVR 先在同一文件系统中生成完整结果，需预留一份新工程的磁盘空间。解码、推理或暂存写入失败时，旧工程保持原样。

- 只有原始 `timeline.json` 中按 BVR v1 约定登记的 `master.wav` 与 `tracks/<track_id>.wav` 可以被替换或移除。保留其他文件和子目录。旧清单损坏、文件名与用户文件冲突、工程目录或待更新路径为链接、输入为将被替换的文件时，请改用新目录。
- 新分轨会使旧 `timeline.asr.json` 失效。成功后移除它，再调用 `transcribe_project` 生成新字幕。为兼容旧工程，单独存在的 `timeline.asr.json` 若内容是空对象 `{}` 也视为字幕占位文件。字幕中的轨道列表不能授权删除音频。
- 新建工程通过目录改名发布。更新已有目录时会备份原件并逐个替换文件，最后写入清单。替换异常时尝试还原旧工程。若还原也失败，`BvrError` 会给出保存未还原原件的 `.bvr-backup-*` 目录。此时请先检查备份和工程，再决定如何恢复。
- 同一目录只允许一个写者，完成前请勿并发读取或修改文件。多文件更新无法保证断电或进程被强制终止时的完整性。进度的完成事件在发布后发出，此时通知回调失败不会改变已发布的结果。

## 3. 方式二：子进程调用 CLI（任意语言）

所有带 `--json` 的命令都向 stdout 输出一个 JSON 文档，错误与进度走 stderr。

```bash
bvr decompose /data/in/call.wav --out /data/out/call \
  --models-dir /opt/bvr/models --offline --json

bvr transcribe /data/out/call \
  --models-dir /opt/bvr/models --offline --json

bvr identify /data/in/voice.wav --gallery /data/bvr/voices.sqlite3 \
  --models-dir /opt/bvr/models --offline --json
```

退出码约定：

| 退出码 | 含义 |
| ---: | --- |
| `0` | 成功，或 `identify` 命中、`verify` 匹配、`analyze` 可用 |
| `2` | 业务上的否定结果：无人声、质量不足、未知、歧义、多人或声纹不匹配。stdout 仍有完整 JSON |
| `1` | 参数、输入、模型或运行错误，stderr 为 `error: ...` |

宿主应把退出码 `2` 当正常结果读取 stdout，不要当进程异常。例如：

```python
import json
import subprocess

completed = subprocess.run(
    [
        "bvr", "identify", "voice.wav",
        "--gallery", "voices.sqlite3", "--offline", "--json",
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
)
if completed.returncode == 1:
    raise RuntimeError(completed.stderr.strip())
result = json.loads(completed.stdout)   # 返回码 0 或 2 都有 JSON
if completed.returncode == 2:
    print("未确认身份：", result["status"], result["reason"])
```

常用命令的 `--json` 输出：

| 命令 | stdout JSON |
| --- | --- |
| `bvr decompose AUDIO --out DIR --json` | 完整时间线：`schema_version`、`duration_ms`、`tracks`、`warnings`、`models`、`metadata` |
| `bvr diarize AUDIO --json` | `speakers`、`segments`（`start`、`end`、`speaker`、`confidence`）、可选 `clustering` |
| `bvr transcribe AUDIO --json` | `{"utterances": [...]}` |
| `bvr transcribe PROJECT --json` | 补全后的时间线（`tracks[].utterances`、`metadata.asr`），同时写 `timeline.asr.json` |
| `bvr analyze AUDIO --json` | `status`、`reason`、`duration_seconds`、`speech_seconds`、`speech_ratio`、`quality`、`regions`、`model_id`、`warnings` |
| `bvr enroll ... --json` | `profile_id`、`display_name`、`accepted_seconds`、`sample_count`、`quality_score`、`consistency`、`replaced`、`warnings` |
| `bvr identify ... --json` | `status`、`speaker_id`、`display_name`、`score`、`threshold`、`margin`、`candidates`、`region_matches`、`analysis` |
| `bvr verify ... --json` | `status`、`verified`、`speaker_id`、`display_name`、`score`、`threshold`、`analysis` |
| `bvr models status --json` | 模型状态数组，每项含 `key`、`path`、`present`、`valid`、`size`、`sha256`、`license`、`source` |
| `bvr profiles list --json` | 声纹档案数组，每项含 `profile_id`、`display_name`、`threshold`、`sample_count` 等 |

`bvr evaluate stems` 固定输出 JSON 并可用 `--out` 落文件。`bvr gui` 和 `bvr evaluate wsj0mix` 没有 `--json`。

时间线中的 `Utterance` 结构固定为：

```json
{
  "track_id": "speech.speaker_01",
  "speaker_id": "alice",
  "start_ms": 546,
  "end_ms": 4934,
  "text": "为环境保护提供更加完备有效的法治保障",
  "language": "zh",
  "tokens": [{"text": "为", "time_ms": 610}]
}
```

时间都是母带毫秒。`start_ms`、`end_ms` 是识别窗口边界，`tokens[].time_ms` 是模型给出的 token 时间点。

## 4. 方式三：常驻 worker（跨语言、实时）

wheel 内附一个**仅供可信本地宿主调用**的单线程示例。安装 BVR 后，在能访问模型和录音的环境中运行以下命令。

```bash
python -m bvr.examples.stdio --models-dir /opt/bvr/models --language auto
```

进程始终离线。启动前用 `bvr models download --asr-only` 备齐转写模型，若要生成分轨工程，再用 `bvr models download` 准备分轨模型。请将两套模型放到同一目录，也可用 `BVR_MODELS_DIR` 指定。常规转写与流式输入共用一个 `Transcriber`。第一次 `process` 会另建并复用 `BVRPipeline`，两种用法同时启用时会在内存中保留两套 ASR 实例。

`--language` 可选 `auto`、`zh`、`en`、`yue`、`ja`、`ko`，在启动时统一设置。`auto` 无法保证一句话内每次语言切换都能正确识别。已知各路使用不同语言时，可以分进程指定语言。

### 发送请求

向 stdin 写入 UTF-8 JSON，每行一个对象，行末使用 LF 并刷新。这里的 `pcm` 示例只含两个静音采样，接入时按采集顺序连续发送实际音频块。

```jsonl
{"id":1,"method":"transcribe","audio":"/data/in/call.wav"}
{"id":2,"method":"stream_open","stream_id":"mic-1","offset_ms":120}
{"id":3,"method":"stream_accept","stream_id":"mic-1","pcm":"AAAAAA=="}
{"id":4,"method":"stream_flush","stream_id":"mic-1"}
{"id":5,"method":"process","audio":"/data/in/call.wav","output_dir":"/data/out/new-call"}
{"id":6,"method":"transcribe_project","project":"/data/out/new-call"}
{"id":7,"method":"review_uncovered_speech","project":"/data/out/new-call"}
{"id":8,"method":"shutdown"}
```

stdout 逐行返回 UTF-8 JSON，每条响应立即刷新。`id` 可省略，也可以是整数或非空字符串。响应回传该值，缺失或解析失败时为 `null`。成功时 `ok` 为 `true`，除 `shutdown` 外都有 `result`。失败示例为 `{"id":3,"ok":false,"error":"无效的 Base64 数据"}`。推理或文件系统错误只返回异常类型，避免将音频和路径带入响应。宿主需持续读取或另行重定向 stderr，避免原生库日志填满管道，切勿把它与 stdout 合并。

| 方法 | 输入和返回 |
| --- | --- |
| `transcribe` | `audio` 为共享文件路径，或用 `"encoding":"base64"` 传带容器的音频字节。返回定稿字幕数组。可选布尔值 `quiet_vad`、`reduce_echo`。 |
| `process` | `audio` 同上，`output_dir` 必须尚不存在。可选 `source_name`。成功时发布新工程，返回与 `timeline.asr.json` 一致的对象。 |
| `transcribe_project` | `project` 指向工程目录或清单。按 `write=False` 只读重转，返回带字幕的清单，既有字幕文件保持原样。 |
| `review_uncovered_speech` | 仅接受 `project`，指向完整工程目录或原始 `timeline.json`。只读复核对白和歌声选区之外的背景，返回候选字幕数组，无候选时为 `[]`。 |
| `transcribe_confirmed_pair` | 仅限宿主已确认恰好两人持续重叠的干净录音。用下方的完整请求返回两路候选字幕。 |
| `transcribe_confirmed_speech` | 仅限宿主已确认含真人语音并划好首尾的一条短句。跳过语音检测，返回候选字幕。 |
| `stream_open` | 必填 `stream_id`，可选 `vad_threshold`、`min_silence_ms`、`max_speech_seconds`、整数 `vad_gain`（1、2、4、8、16，默认 1）和布尔值 `recover_onset`。后者默认开启，传 `"recover_onset":false` 可关闭本流的起音恢复。成功返回空数组。 |
| `stream_accept` | 传 `stream_id` 和 `pcm`。后者是 16 kHz 单声道、有符号 16 位小端 PCM 的标准 Base64，块长任意，须为完整采样。返回本块新定稿的字幕数组。 |
| `stream_flush` | 传 `stream_id`，取完剩余字幕并关闭流。 |
| `stream_cancel` | 传 `stream_id`，丢弃待处理内容并关闭流。返回空数组。 |
| `shutdown` | 返回成功响应后退出。退出和 stdin 到达 EOF 都会丢弃未结束的流，需要尾句时先逐条 `stream_flush`。 |

每种方法只接受本节列出的字段。传入不支持的字段会直接报错，流状态不变。例如 `transcribe` 不接受 `clips`，需要限定选区时可准备带 `clips` 的工程清单并调用 `transcribe_project`。`stream_accept` 的音频格式固定，请在宿主端转换后发送。

`transcribe` 和 `stream_open` 都接受 `track_id`、`speaker_id` 和整数 `offset_ms`。默认轨道名分别为 `speech` 和 `mic`。`stream_id` 需要非空字符串或整数，多条流可以交错发送。重复打开已存在的流会报错并保留原流。Base64 或采样格式错误可修正后重发，进入推理后失败则关闭受影响的流，避免重放已处理的采样。

复核背景时，候选保留工程时间和背景轨的 `track_id`，`speaker_id` 为 `null`。宿主应单独展示供人工确认，避免把误识别的声音自动并入定稿字幕。该调用不读写 `timeline.asr.json`，也不触发工程重转。有待复核的空档时需要本地语义标签模型，缺失时请求失败。

### 宿主已确认的单人短句

当宿主已确认有人说话并保留了整句原声时，可以直接送入选区。例如在对讲界面里，用户可以回听并选中刚刚说完的一句话。按键事件本身不能证明录到了语音。**请勿在流式识别没有出字时自动调用。** 这条路径跳过语音检测和自动窗口过滤，噪声、歌曲和脉冲也可能产生看似合理的文字。候选须先复核，不能直接用来执行指令。

等当前 worker 的所有实时流都结束，或使用单独进程。以下示例把宿主截取的一段 PCM 编成一行请求。偏移量是整段在原录音中的起点，单位为毫秒。

```python
import base64
import json

def confirmed_request(pcm16le: bytes, start_ms: int) -> bytes:
    message = {
        "id": "ptt-1",
        "method": "transcribe_confirmed_speech",
        "confirmed_speech": True,
        "sample_rate": 16000,
        "channels": 1,
        "pcm": base64.b64encode(pcm16le).decode("ascii"),
        "offset_ms": start_ms,
        "track_id": "mic",
    }
    return (json.dumps(message) + "\n").encode("utf-8")
```

- 必须传 JSON 布尔值 `confirmed_speech: true`、整数 `sample_rate: 16000`、整数 `channels: 1` 和 `pcm`。仅接受标准 Base64 编码的单声道有符号 16 位小端裸采样。长度为 400 至 32000 点（25 毫秒至 2 秒）。下限沿用解码器最小窗口，上限将本次同步解码限制在短句内。格式合法不保证短音可识别。
- 可选 `offset_ms` 默认为 0，须为非负整数。偏移加上向上取整的整段毫秒数不得超过 2⁵³ − 1。可选 `track_id` 默认为 `speech`，`speaker_id` 默认为 `null`。两个标识仅透传，服务不验证身份。
- 成功时 `result` 包含 `candidate_only: true`、`sample_rate`、采样数 `samples`、`offset_ms`、两个标识和 `utterances`。句子和词的时间已含偏移。恒定电平、无识别结果时字幕数组为空，均不自动重试。请求不读写项目或录音文件。
- Python 宿主可对同一段非恒定原声调用 `asr.transcribe((samples, 16000), clips=[TimelineClip(0, (len(samples) + 15) // 16)], offset_ms=start_ms)`。其中 `TimelineClip` 从 `bvr` 导入，`samples` 为一维 NumPy PCM16 数组。选区末端向上取整以涵盖最后一个采样，识别器会把时间限制在原录音内。

### 已确认双人重叠的候选字幕

宿主确定录音中**恰有两名说话人，且存在持续重叠**时，可用单独的 worker 试读完整录音。只指定本地文件，使用前文固定摘要的 MossFormer2 ONNX 导出和已缓存的 ASR 模型。

```bash
python -m bvr.examples.stdio --models-dir /opt/bvr/models --pair-model /opt/models/mossformer2_ss_16k.onnx
```

启动参数只允许此方法使用该文件。分离器在首次有效调用时校验并加载，成功后复用。未指定 `--pair-model` 或进程中有尚未关闭的流时，请求会失败，已有流可以继续接收音频。该方法同步运行，不能中途取消。需要实时响应的录音请留在另一个进程。

例如，宿主用以下 Python 代码生成一行请求，向上述进程的 stdin 发送。其他语言也可直接编码同样的裸采样。

```python
import base64
import json
import wave

with wave.open("two-voices.wav", "rb") as f:
    if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
        raise ValueError("需要 16 kHz 单声道 PCM16 WAV")
    pcm = f.readframes(f.getnframes())

print(json.dumps({
    "id": 9,
    "method": "transcribe_confirmed_pair",
    "confirmed_overlap": True,
    "sample_rate": 16000,
    "channels": 1,
    "pcm": base64.b64encode(pcm).decode("ascii"),
    "offset_ms": 120,
}), flush=True)
```

- `confirmed_overlap` 必须为 JSON 的 `true`。这同时确认人数和重叠。采样率、通道数必须为整数 `16000` 和 `1`。裸采样无法自行证明格式或人数，须由宿主核实。单人回声、第三个人短暂插话和音乐均可能导致误分。
- `pcm` 使用标准 Base64，保留所需的等号填充。只发送有符号 16 位小端裸采样，保留所有静音，无 WAV 头。为限制同步推理时长及缓冲区，示例进程接受 320 毫秒至 60 秒的整段音频。长录音可直接使用 Python 分离器。不要把多条独立请求的槽位拼成固定身份。
- 可选 `offset_ms` 为非负整数，默认 0。两路字幕和词元共用此起点。偏移加录音毫秒数向上取整后不得超过 `2**53 - 1`。
- 成功时 `result.candidate_only` 为 `true`。`result` 另含 `sample_rate`、采样数 `samples`、`offset_ms` 和两项 `tracks`。每项保留本次的 `track_id`（`pair-1`、`pair-2`）、`speaker_id: null` 和 `utterances` 字幕数组。未识别到词时该路为 `[]`。两路时段可以重叠，槽位只在本次请求内有效，也可能出现局部换位。
- 证据不足时返回 `ok: false` 和 `error: "PairSeparationError"`。加载模型或任一路转写失败也不会返回部分字幕。保留常规工程和原录音供复核。此调用不会写工程、改写已有字幕或推断说话人姓名。

### 短句、实时活动与失败处理

- `process` 默认需要累计约 0.6 秒的语音才能生成说话人轨，短指令可能落到背景。可以启动时指定 `--min-speaker-track-seconds 0.30`，对应 `DecompositionConfig(min_speaker_track_seconds=0.30)`。这会增加瞬态噪声被误拆的机会。是否能识别短句还取决于实际加载的分离模型和输入质量。该设置只影响分轨。
- `stream_accept` 和 `stream_flush` 还会返回与 `result` 并列的 `activity`，含 `stream.activity` 的各字段及计算属性 `contains_speech`。它在语音仍持续或本次有语音段结束时为真。VAD 与字幕定稿时机不同，尾部不足一帧的采样可能要等下一块或 `flush` 才会计入。毫秒取整后，亚毫秒的活动可能出现 `speech_ms == 0` 或起止时间相等。请直接读取 `contains_speech`。
- 进程顺序处理请求。`stream_cancel` 无法中断在途的 `process`。若生成工程后输出管道断开，宿主可能收不到已完成的响应，重试前应先检查目标目录。此示例可以读取本机路径和写入新目录，请勿直接暴露给网络或不受信任的输入。

## 5. 部署与依赖隔离

- 分发物是 wheel、模型目录和可选的声纹库文件。目标机不需要 clone 仓库，也不需要源码目录。
- 固定代码提交和 wheel 摘要。`bvr --version` 显示包版本，模型由 BVR 按清单 SHA-256 校验。
- 目标机自检：

  ```bash
  bvr --version
  bvr models status --models-dir /opt/bvr/models --json
  bvr transcribe sample.wav --models-dir /opt/bvr/models --offline --json
  ```

- BVR 核心依赖 sherpa-onnx 和 onnxruntime，只有 `.[sepformer]` 引入 PyTorch。宿主系统（例如使用 FunASR/PyTorch 的 Bines）依赖冲突时，给 BVR 单独建 venv 或 worker 进程，通过 CLI 或 JSON 行通信；依赖不冲突时可直接在 Python 宿主内 import。
- `--threads` 控制 ONNX Runtime 线程数。多路并发优先用多个 worker 进程，避免在单进程里叠加过多线程。
- 生产运行统一加 `--offline` 或 `auto_download=False`，避免运行期访问模型源。

Bines 若保留 FunASR 做其他任务，可以把 `python -m bvr.examples.stdio` 作为独立进程运行。Bines 的 ASR 模块按 `stream_open`、`stream_accept`、`stream_flush` 发送 16 kHz 单声道 PCM 并接收定稿字幕。如果 Bines 与 BVR 的 Python 依赖能共存，也可以直接持有一个 `Transcriber`，调用 `transcribe` 或 `open_stream`。

---

相关文档：[快速开始](QUICKSTART.md) · [架构与关键不变量](ARCHITECTURE.md) · [多轨分解](DECOMPOSITION.md) · [外部模型](MODELS.md) · [文档索引](README.md)
