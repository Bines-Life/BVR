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
| `metadata` | 提取说话人数、标准化增益、`voiceprint_model`，以及日志是否启用、聚类嵌入模型、聚类阈值和边界扩展时长等运行信息 |

每个轨道包含：

- `track_id`、`kind`、`label`、`file`；
- `render_mode`：`original_master`、`separated_stem`、`residual_mix` 或 `region_slice`；
- `clips`：`start_ms`、`end_ms`、多个 `labels` 和 `confidence`；
- 可选的 `speaker_id`、`display_name`、`identity_score`；
- `rms_dbfs`、`peak_dbfs`、`models` 和 `notes`。

## 处理流程

1. 解码母带，同时生成 16 kHz 分析单声道。
2. pyannote segmentation ONNX + CAM++（快速）或 ERes2Net-Base（远场高精度）建立说话人日志。聚类完成后默认将每段边界向相邻、未被任何原始日志片段占用的时间最多扩展 0.25 秒，再合并同一说话人的重叠或相接片段；原始重叠保留，两个说话人可同时进入同一短空隙。
3. 对每个日志聚类生成 3–5 秒参考片段，交给 VoxLock 提取该说话人。
4. 从混音中减去已经验证的目标说话人波形成分；若残差仍检测到人声，则 VoxLock 自动选取残差中的主要说话人并继续提取，直到达到 `max_speakers`、残差能量过低或不再检测到人声。
5. 用已注册声纹库匹配说话人向量；最高分超过阈值且领先第二名至少 `match_margin` 时，轨道使用已注册身份与真实姓名。最高分不足或前两名过于接近时保持 `speaker_01`、`speaker_02`，不猜测姓名。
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
- `--diarization-boundary-padding SECONDS` 控制日志边界扩展，默认 `0.25`，可设为 `0` 关闭。扩展主要降低切掉词首词尾造成的漏检，也会少量增加空白误报；若下游使用逐帧标签，应通过 `--diarization-boundary-padding 0` 保持旧边界。
- `ambiguous_speaker_identities:N` 表示有 N 条语音轨的最高入库候选虽过阈值，但领先第二候选不足 `match_margin`。这些轨道保留 `speech.speaker_NN`，`identity_score` 为空，并在轨道 `notes` 中记录 `identity withheld: top candidates are too close`；可通过增大声纹差异、补充注册样本或重新校准阈值解决。
- `music_separation_failed:*` 表示音乐模型运行失败，系统会保留背景残差并记录告警。
- 当前是批处理设计；长时间音频会全部载入内存。
- `music.vocals` 与 `speech.*` 在说话、说唱、清唱边界附近可能互相接近，结果应结合置信度复听。

