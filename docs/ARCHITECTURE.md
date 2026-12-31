# BVR 架构

BVR 的主目标是无参考地把混合音频按声纹拆成时间线多轨。声纹库默认只负责给已拆出的匿名轨附加姓名；显式启用 `--gallery-guided` 时，注册声纹才会参与复核和恢复漏掉的人声轨。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `cli/` | 命令行参数、子命令分发与输出格式 |
| `engine/` | 人声分析、声纹注册、辨认与验证 |
| `adaptive_diarization/` | pyannote 分块槽位、局部聚类与自适应日志 |
| `separation/` | 日志、目标说话人提取、SepFormer 与 Spleeter 模型适配 |
| `speaker_clustering/` | 人数估计、谱聚类、约束聚类与声纹原型匹配 |
| `decomposer/` | 多轨分解编排：音乐优先、盲分离、路由、门控、残差剥离、渲染和元数据 |
| `asr/` | SenseVoiceSmall + Silero VAD 离线转写、工程字幕 sidecar 与分块流式接口 |
| `evaluation/` | 分离、干声核查、WSJ0-Mix、说话人 trial 与日志评测 |
| `models/` | 模型清单、完整性校验、下载与同步 |
| `gallery.py` | SQLite 声纹库、模型指纹约束与阈值校准 |
| `gui/` | 基于 PySide6 与 sounddevice 的多轨试听与字幕工作台，可选依赖、懒加载 |
| `timeline.py` | `TimelineProject`、`Track`、`Utterance`、`TimedToken` 等时间线模型 |

`decomposer/` 通过 mixin 组合成 `Decomposer`：主流程在 `service.py`，跨阶段共享字段在 `context.py`，阶段状态与结果类型在 `types.py`。新功能落到对应职责模块，并由包入口导出稳定接口；测试目录与源码包保持镜像结构。

## 处理链路

```text
母带解码（soundfile / PyAV 内置 FFmpeg）
  -> 16 kHz 分析单声道
  -> 持续音乐/演唱证据且 Spleeter 回混误差合格？
       -> 是：Spleeter vocal/伴奏 -> speech/vocal_music 分类 -> 话轮聚类与局部伴奏投影
       -> 否：pyannote 分段 + 槽位声纹嵌入 + 人数估计/聚类
              -> 按路由选择 SepFormer 盲分离、窗口分离、VoxLock 提取或定向路由
              -> 可选 --gallery-guided：用注册声纹复核并恢复漏轨
  -> 轨道筛选、可选声纹库命名、背景事件分类
  -> master.wav + tracks/*.wav + timeline.json
  -> 可选 bvr transcribe：按 speech 轨的 clips 做 SenseVoice 转写
       -> timeline.asr.json（tracks[].utterances + metadata.asr）
```

`bvr analyze/enroll/identify/verify` 链路继续作为说话人质量门控、声纹库和阈值校准子系统。ASR 是独立的 `asr/` 子系统，只在显式运行 `bvr transcribe` 或调用 `Transcriber` 时加载。`bvr decompose` 本身不生成文字，也不会自动触发转写。

## 关键不变量

1. **VAD 不是人声证明。** Silero 对清唱、口哨、猫叫等也可能产生 Speech 候选，必须再由语义模型和语音质量条件确认。
2. **增强器不能作为人声存在的证据。** 原始片段没有人声证据时直接拒绝，不尝试用降噪“救回”。
3. **干净片段优先保留原始声纹特征。** 只有原始 Speech 不足或干扰较高时才启用增强，增强后再次检查残余干扰和有效人声。
4. **门控负责准入，整段上下文负责单说话人身份。** 有效语音占比、时长和窗口一致性满足条件时，对由已选波形重建的完整输入提取一次当前嵌入模型的上下文向量；否则回退到门控窗口聚合。通过增强门控的片段按原位置和响度写回，原声与增强声纹达到同人阈值时才融合。
5. **声纹模型与嵌入配方必须和声纹库绑定。** SQLite 元数据保存模型 ID、SHA-256、嵌入维度以及配方指纹；换模型或改变嵌入几何后拒绝打开旧库。当前整段配方带 `:gated-enhancement`，`legacy_raw_context=True` 可恢复旧指纹。
6. **原始音频默认不落盘。** 注册只保存聚合向量、有效时长和质量分数；查询只返回分数、候选和区域报告。
7. **先形成匿名声纹划分，再做提取与命名。** 人数估计和聚类只使用当前录音自身的分段声纹；声纹库默认不提供锚点、不改变簇数。样本充足且公共方向显著时，人数仍由原始空间估计；去均值后的划分只有在中心化空间轮廓分至少提升 0.03 且簇占比达标时才替换最终标签，原始空间判成单人时保持单人，返回质心仍保留在原始 embedding 空间。
8. **声纹库参与恢复时必须显式开启。** `--gallery-guided` 只在复核通过时替换或补充轨道，并记录实际采用的路由；未通过复核的结果保持原样。
9. **产物记录实际来源。** `timeline.json` 的 `models` 记录实际参与日志参考、目标提取、盲分离和声纹分析的模型；`notes` 记录匿名簇编号、相似度和修剪信息；`metadata` 固定人数模式、阈值、路由与声纹库模型。
10. **重建和固定。** `master ≈ Σ speech.* + music.vocals + background`；`music.wav` 是伴奏平行视图，不加入重建和。
11. **未知人数时保守。** 分离模型只负责提出候选，不直接决定人数；缺少独立证据的候选、伪 stream 和回声不会轻易扩成新轨。
12. **转写不修改原时间线。** `bvr transcribe` 读取 `bvr.timeline.v1` 工程，只处理 `kind == "speech"` 的轨道并沿用其 `clips`；结果写入同目录的 `timeline.asr.json`，原 `timeline.json` 保持不变。
13. **ASR 时间落在母带内。** 字幕与 token 的 `time_ms` 都是母带毫秒；识别窗口尾部夹回录音结束点，token 时间夹在所属字幕区间内。不同语音轨同时说话时，各自字幕可以重叠。
14. **流式转写只输出定稿，同时暴露逐帧语音活动。** `TranscriptionStream` 在 VAD 端点、语义安全收口或最大句长后输出字幕。语义门控只在最近 1 秒窗口连续四个同类重叠窗确认纯背景或纯音乐、且当前段至少持续 1 秒后，在首个安全窗结束处提前收口；切点之后的音频会交给重置后的 VAD 重新判定，避免把新起音切进旧段。说话、歌声和模糊窗口继续收集；一次收口后会重新等待非安全内容，避免持续底噪反复切出空字幕。标签模型不可用时仍由单段上限强制收口。每条字幕只输出一次，`flush()` 收尾后幂等，重复调用返回空结果。每次 `accept()`/`flush()` 后 `stream.activity` 给出逐帧 VAD 活动快照（`contains_speech`、`speech_detected`、`started_ms`、`active_ms`、`spans`、`speech_ms`），宿主可在字幕定稿前判断流里是否包含语音并触发下游推理。

### 流式 ASR 的时间边界

- `accept()` 按 512 个采样点（32 ms）处理完整帧，剩余采样留给下一次调用。`flush()` 将最后不足一帧的音频补零送入 VAD，只计入真实收到的采样。尾帧也可能首次触发语音活动。
- `activity` 从 VAD 首次报告语音的帧开始统计。Silero 可回看之前的音频，所以字幕起点可能更早。`open_stream(max_speech_seconds=...)` 的有效范围为 0.8 到 60 秒，限制送给识别器的实际窗口，包含回看的采样。下一整帧将超过上限时，在当前帧末收口。
- 原生 VAD 强制收口后重置，用已解码末尾最多 32 帧恢复状态。语义切点回退时，改为重放切点之后待判定的尾随帧。重放不重复累计语音时长。
- 同一路流只解码 VAD 片段中尚未消费的部分。硬切保证采样不重复，不能保证恰好切在词间。过短的上限可能使断点两侧的识别结果出现错字或重复词。

## 数据与并发

- 每个操作使用独立 SQLite 连接，开启外键、30 秒 busy timeout 和 WAL。
- 注册替换使用 `BEGIN IMMEDIATE` 事务，失败时整体回滚。
- ONNX 推理对象由各自的锁保护，跨线程调用不共享可变 stream。

## 声纹输出状态

| 状态 | 含义 |
| --- | --- |
| `ready` | 至少有一段通过人声和语义门控的语音。 |
| `no_speech` | 没有 VAD 候选，或所有候选都没有足够的人声证据。 |
| `low_quality` | 时长、电平、削波、有效人声或窗口一致性不满足要求。 |
| `identified` | 超过阈值且候选间隔足够。 |
| `unknown` | 没有超过阈值、库内支持不足或声纹库为空。 |
| `ambiguous` | 候选太接近，或输入内部的说话人窗口互相不一致。 |
| `multiple_speakers` | 不同区域或同一 VAD 段首尾稳定匹配到不同已注册说话人。 |

## 不做的事

- `bvr decompose` 不生成文字，字幕只在显式运行 ASR 后写入 `timeline.asr.json`。
- 不把声纹向量当作密码或敏感操作的唯一认证因子。
- 声纹库只保存聚合向量与质量元数据，不保存原始音频或转写文本；仓库不保存凭据或模型权重。

---

相关文档：[快速开始](QUICKSTART.md) · [接入其他系统](INTEGRATION.md) · [多轨分解](DECOMPOSITION.md) · [基准评测](EVALUATION.md) · [外部模型](MODELS.md) · [文档索引](README.md)
