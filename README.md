# BVR — Bines Voiceprint Recognition

BVR 是一个独立的本地声纹识别模块，只回答“这段音频里有没有可用人声、是谁在说”，不做语音转文字。它把语音活动检测、语义杂音过滤、条件降噪、说话人嵌入、声纹库、开放集辨认和阈值校准放在同一条可测试的处理链路中。

## 能做什么

- 使用 Silero VAD 找出可能包含人声的时间段。
- 使用 AudioSet 音效模型识别 Speech、Music、Singing、Animal、环境噪声、警报等语义，用于拒绝纯音乐、动物叫声和环境声。
- 只有在原始音频已经具有人声证据时，才按需调用 GTCRN 增强；降噪不会凭空“创造”一段人声来通过门控。
- 使用预训练 CAM++ 模型提取 192 维说话人嵌入；按固定 2 秒窗口、1 秒步长提取并按质量加权，减少输入长度和背景音对嵌入的影响。
- 支持多样本注册、嵌入一致性检查、SQLite 持久化声纹库、开放集辨认、1:1 验证和多片段匹配。
- 支持用带标签的同人/不同人配对计算 AUC、EER、目标 FAR 下的阈值。
- 音频只在本机解码和推理。默认不保存原始音频，只保存向量和质量元数据。

## 安装

需要 Python 3.11、3.12 或 3.13。

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/bvr models download
```

也可以使用普通 pip：

```bash
python -m pip install -e .
bvr models download
```

模型默认下载到用户缓存目录，可用 `BVR_MODELS_DIR` 或 `--models-dir` 改写；声纹库默认放在用户数据目录，可用 `BVR_DATA_DIR` 或 `--gallery` 改写。首次下载会校验固定大小和 SHA-256；模型清单与许可见 [docs/MODELS.md](docs/MODELS.md)。

## 命令行

查看或下载模型：

```bash
bvr models status
bvr models download
```

检查一段音频是否包含可用人声、是否触发了降噪：

```bash
bvr analyze input.wav
```

用多段音频注册一个说话人。建议提供 3–5 段不同时间、不同语速、不同距离的清晰语音：

```bash
bvr enroll alice samples/alice_01.wav samples/alice_02.wav samples/alice_03.wav \
  --name "Alice"
```

从声纹库进行开放集辨认：

```bash
bvr identify question.wav --top-k 5
```

验证是否属于某个已注册说话人：

```bash
bvr verify alice question.wav
```

管理声纹库：

```bash
bvr profiles list
bvr profiles rename alice "Alice Zhang"
bvr profiles threshold alice 0.58
bvr profiles remove alice
```

所有结果命令都支持 `--json`。退出码：`0` 表示有效/匹配/辨认成功，`2` 表示无人声、质量不足、未知、歧义或不匹配，`1` 表示输入或运行错误。

## Python API

```python
from bvr import EngineConfig, RecognitionStatus, VoiceprintEngine

engine = VoiceprintEngine(EngineConfig(auto_download=False))

enrolled = engine.enroll(
    "alice",
    ["alice_01.wav", "alice_02.wav", "alice_03.wav"],
    display_name="Alice",
)

result = engine.identify("unknown.wav")
if result.status is RecognitionStatus.IDENTIFIED:
    print(result.speaker_id, result.score, result.threshold)
else:
    print(result.status, result.reason, [(c.speaker_id, c.score) for c in result.candidates])

check = engine.verify("alice", "question.wav")
print(check.verified, check.score)

analysis = engine.analyze("noisy.wav")
print(analysis.status, analysis.reason, analysis.quality.score)
```

`RecognitionStatus` 包括：

- `identified`：最高分超过阈值，并且与第二候选有足够间隔。
- `unknown`：声纹库为空、最高分不足，或没有注册说话人能匹配。
- `ambiguous`：两个候选过于接近，或输入内部的说话人窗口不一致。
- `multiple_speakers`：不同人声片段分别稳定匹配到不同已注册说话人。
- `no_speech`：VAD 没有找到人声，或语义门控确认是音乐、动物声、环境声等非人声。
- `low_quality`：太短、太轻、削波、有效人声不足等。

## 降噪与杂音策略

默认 `denoise_mode=auto`。处理顺序如下：

1. Silero VAD 找出人声候选区。
2. AudioSet 标签模型检查原始候选区中的 Speech 概率，以及 Music、Animal、Noise 等干扰概率。
3. 原始人声证据不足 `min_raw_speech_evidence`（默认 0.15）时直接拒绝该区域，不启动降噪。
4. 原始片段已有足够 Speech、干扰低于 `high_interference_threshold` 时，直接使用原始人声提取嵌入。这一步很重要，较强的增强有时会改变说话人特征，因此不应无条件降噪。
5. 原始 Speech 足够但干扰较高时，尝试 GTCRN；增强后还需要再次通过 Speech 和残余干扰检查，否则回到原始片段或拒绝。
6. 嵌入前对有效片段做响度和峰值归一化，并按固定 2 秒窗口提取 CAM++ 向量。

`bvr analyze` 的结果会显示每个区域的原始 Speech 概率、最终 Speech 概率、原始/残余干扰概率、是否启用降噪和拒绝原因。

可以通过配置调整保守程度：

- `--no-semantic`：关闭语义音效过滤，只依赖 VAD。这个模式会把更多纯音乐或动物声误当成人声，不建议用于自动注册。
- `--denoise off`：始终只使用原始人声；适合声纹模型在目标噪声下已足够稳健时。
- `--denoise always`：对通过原始人声证据门控的片段都尝试增强；增强后仍要满足质量条件。
- `EngineConfig(min_raw_speech_evidence=..., high_interference_threshold=..., residual_interference_threshold=...)`：用于在目标麦克风和噪声环境中调参。

## 默认阈值与校准

默认 `match_threshold=0.50`、`match_margin=0.05` 只是 CAM++ 的保守起点，不代表对所有麦克风、语言、距离和噪声环境都最优。

准备一个 CSV，列名为 `file_a,file_b,same`，`same` 可用 `true/false` 或 `1/0`。相对路径按 CSV 所在目录解析：

```csv
file_a,file_b,same
alice_01.wav,alice_02.wav,true
alice_01.wav,bob_01.wav,false
alice_03.wav,bob_02.wav,false
```

运行：

```bash
bvr calibrate pairs.csv --target-far 0.01
bvr profiles threshold alice 0.57
```

建议至少准备几十对同人和不同人样本，覆盖真实麦克风、距离、语速、环境噪声和常见背景音乐。`profiles threshold` 保存的是该说话人的阈值覆盖值；其他说话人仍使用全局默认值。

## 输入与隐私

- 通过 soundfile 支持常见 WAV、FLAC、OGG 等格式；系统安装 ffmpeg 后还会回退解码 M4A、MP4、WebM 等容器中的音轨。
- 多声道输入会混合为单声道，并统一重采样到 16 kHz。
- 默认最长处理 30 分钟音频；这是内存安全边界，不作为长音频流式处理接口。
- 声纹库保存会话生成的声纹聚合向量、嵌入维度、模型 ID/哈希和质量元数据，不保存原始音频，也不保存语音转写。
- 模型下载后推理不需要联网；`--offline` 或 `EngineConfig(auto_download=False)` 会禁止网络补下载。

## 边界

BVR 是声纹识别模块，不是完整的安全认证系统：

- 没有活体检测、防录音重放或完整的反合成语音模型。AudioSet 的 `Speech synthesizer` 只会作为提示记录，不能当作反欺骗结论。
- 同一时刻多人重叠说话时，普通嵌入会混合；BVR 会用窗口一致性和片段匹配给出 `ambiguous` / `multiple_speakers`，但完整说话人日志需要额外的说话人分离模型。
- 清唱、极端低于信噪比边界的音乐混音和 VAD 完全漏掉的人声会被保守拒绝；这优先保证不把非人声污染写入声纹库。
- 阈值和语义过滤不替代实际部署评测。生产使用前应在目标设备和真实人群上校准。

更详细的设计与失败语义见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

