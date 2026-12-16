# 多轨分解

`bvr decompose INPUT --out PROJECT_DIR` 把混合音频转换成一个时间线项目和一组对齐 WAV。

## 输出项目

```text
PROJECT_DIR/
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

母带保留源音频的采样率和声道数；派生轨是单声道、与母带同采样率且总帧数完全相同的 WAV。每个文件都从 `t=0` 开始，因此编辑器不需要手动补偿延迟。

`timeline.json` 的顶层字段：

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 当前为 `bvr.timeline.v1` |
| `duration_ms` / `sample_rate` / `channels` | 母带时间轴属性 |
| `master_file` | 固定为 `master.wav` |
| `tracks` | 母带和全部派生轨道 |
| `warnings` | 未解决语音、模型失败等显式告警 |
| `models` | 实际参与轨道生成的模型；由日志参考触发的语音轨会记录实际选用的日志嵌入模型，同时每条语音轨记录用于一致性、去重和可选身份映射的 `voiceprint_model` |
| `metadata` | 提取说话人数、标准化增益、`voiceprint_model`，以及日志是否启用、聚类嵌入模型、人数模式、自适应阈值、边界扩展、一致性与串音门控开关和累计剔除秒数等运行信息 |

每个轨道包含：

- `track_id`、`kind`、`label`、`file`；
- `render_mode`：`original_master`、`separated_stem`、`residual_mix` 或 `region_slice`；
- `clips`：`start_ms`、`end_ms`、多个 `labels` 和 `confidence`；
- 可选的 `speaker_id`、`display_name`、`identity_score`；
- `rms_dbfs`、`peak_dbfs`、`models` 和 `notes`。

## 处理流程

1. 解码母带，同时生成 16 kHz 分析单声道。
2. 默认日志嵌入为 ERes2Net-Base（可切回 CAM++）。未知人数且 `speaker_count_mode=adaptive` 时，按 pyannote 的 10 秒窗口/1 秒步长运行分段，排除重叠帧；每个 `(chunk, speaker_slot)` 的干净片段拼接后提取声纹。本地缩放 kNN 亲和图的谱特征值间隔产生人数候选：最多取前 3 个满足 `min_speaker_eigengap`（默认 0.01）且不低于最大间隔 15% 的候选；仅用语音占比 ≥20% 的嵌入定簇，其余嵌入分配到最近质心；在每个候选人数下分别计算完整链接 AHC 与谱 k-means，再按原始嵌入空间的时长加权轮廓选择最终划分与人数，默认最多考虑 8 人。少于 32 个嵌入或回退时使用加权轮廓人数选择。`--num-speakers` 正数或 `threshold` 模式沿用固定人数/旧阈值。最后将边界向相邻空白最多扩展 0.25 秒，并合并同一说话人的重叠或相接片段。
3. 对每个匿名簇优先用无重叠独白区间构造声纹原型。VoxLock 盲剥离连续提取主要说话人并始终按完整 VoxLock 输出扣减残差，以暴露后续说话人；候选与原型匹配后，仅在相似度过门槛且能保留至少 55% 候选时应用区块修剪，否则保守保留原候选并记录 fallback。
4. 盲剥离候选不足时，对尚未被覆盖且具有独白区间的日志簇用 3–5 秒参考做定向提取；整轨相似度过低则记录不一致且不扣减残差。最终候选按估计人数、轨道时长和置信度筛选，约为单人设置却出现两条足够强的独立候选时保留两者，再按首次出现时间重排匿名轨编号。若提供可选声纹库，最后才附加姓名。
5. 匿名轨编号按首次出现时间稳定生成。若提供可选声纹库，再用向量匹配附加姓名；最高分超过阈值且领先第二名至少 `match_margin` 时使用姓名，否则保持 `speaker_NN`。声纹库不参与人数估计、聚类或核心拆分。
6. 剩余背景用 2 秒窗口/1 秒步长的 AudioSet 标签分类成 music、singing、animal、environment 和 unknown 时间段。
7. Spleeter 分别从全混音和说话人提取后的残差中取得音乐伴奏与残余歌声，用时间窗遮罩输出音乐轨。
8. 渲染母带、所有轨道和 `timeline.json`。

## 轨道事实与估计

`render_mode` 明确区分可追溯到原始音频的结果和模型估计：

- `separated_stem`：来自 VoxLock 或 Spleeter 的实际模型输出。
- `residual_mix`：减去已确认说话人之后的完整背景残差，保留所有未分类声音。
- `region_slice`：背景残差上的时间段切片。动物、环境、警报等尚无通用盲源分离，因此这些轨道不是保证干净的独立声源。
- `original_master`：未改写的解码母带。

所有轨道都可以在时间线上重叠。例如背景音乐贯穿整段、一个人在第 3–6 秒说话时，`music.wav` 在第 3–6 秒仍有内容，`speech.speaker_01.wav` 只在该说话人出现的时间有内容，`master.wav` 永远保留完整混音。

## 质量与边界

- `possible_unresolved_speech_in_background` 表示提取后残差里仍有语音证据；可增大 `max_speakers` 或使用已知声纹参考。
- `--num-speakers N` 会约束日志聚类数；`--max-speakers N` 只限制最大提取轨数，不会强迫每次创建 N 条语音轨。
- `speaker_count_mode=adaptive` 是默认的无参考人数估计模式；`min_speaker_eigengap`（默认 `0.01`）控制谱间隔接受多人的绝对门槛，`max_eigengap_candidates`（默认 3）和相对最大间隔 15% 的过滤共同限制候选；`max_speakers` 默认 8，`min_cluster_weight_ratio` 默认 0.01。`threshold` 模式继续使用 `cluster_threshold`。
- `extraction_cluster_mismatch:N` 表示有 N 次定向 VoxLock 提取与目标匿名原型整体不一致，未扣减残差；`crosstalk_gate_fallbacks:N` 表示有 N 条候选因门控会过度删减或无可信区域而保守保留原轨。盲剥离候选自身继续扣减完整 VoxLock 输出，以保证下一轮能发现其他说话人。
- `extraction_consistency_threshold`（默认 `0.35`）、`extraction_consistency_margin`（默认 `0.05`）和 `enable_crosstalk_gating` 控制最终轨道纯度；`--no-extraction-consistency` / `--no-crosstalk-gating` 可分别关闭。门控越严格，错误串音越少，但可能降低弱语音或强混响片段的保留时长。
- 轨道 `notes` 中的 `speaker_cluster` 是匿名簇编号，`cluster_similarity` 是提取轨与目标簇原型的余弦相似度，`competitor_similarity` 是最接近的其他匿名原型分数，`crosstalk_gated_seconds` 是区块门控从该候选剔除的秒数。
- `--diarization-boundary-padding SECONDS` 控制日志边界扩展，默认 `0.25`，可设为 `0` 关闭。扩展主要降低切掉词首词尾造成的漏检，也会少量增加空白误报；若下游使用逐帧标签，应通过 `--diarization-boundary-padding 0` 保持旧边界。
- `ambiguous_speaker_identities:N` 表示有 N 条语音轨的最高入库候选虽过阈值，但领先第二候选不足 `match_margin`。这些轨道保留 `speech.speaker_NN`，`identity_score` 为空，并在轨道 `notes` 中记录 `identity withheld: top candidates are too close`；可通过增大声纹差异、补充注册样本或重新校准阈值解决。
- `music_separation_failed:*` 表示音乐模型运行失败，系统会保留背景残差并记录告警。
- 当前是批处理设计；长时间音频会全部载入内存。
- `music.vocals` 与 `speech.*` 在说话、说唱、清唱边界附近可能互相接近，结果应结合置信度复听。

