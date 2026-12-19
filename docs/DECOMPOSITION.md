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
| `metadata` | 提取说话人数、标准化增益、`voiceprint_model`、日志/阈值/门控配置，以及音乐优先路由、话轮数、重叠残差比例和保守嵌入回退数等运行信息 |

每个轨道包含：

- `track_id`、`kind`、`label`、`file`；
- `render_mode`：`original_master`、`separated_stem`、`residual_mix` 或 `region_slice`；
- `clips`：`start_ms`、`end_ms`、多个 `labels` 和 `confidence`；
- 可选的 `speaker_id`、`display_name`、`identity_score`；
- `rms_dbfs`、`peak_dbfs`、`models` 和 `notes`。

## 处理流程

1. 解码母带并生成 16 kHz 分析单声道。WAV、FLAC、OGG 等音频由 soundfile 读取；M4A、MP4、WebM 等容器交给自动安装的 PyAV（内置 FFmpeg）解码默认音频流。macOS、Linux、Windows 共用这一实现，无需外部 `ffmpeg` 或平台工具，并保留源采样率和声道布局、忽略视频画面。
2. 当 AudioSet 对输入给出至少 `max(1 秒, 15% 时长)` 的持续 music/singing 强证据（单帧至少 0.50）时，先运行 `music_first` 候选路由：用 Spleeter 2-stem 分离 vocal 与伴奏，再以最小二乘把两路拟合回归一化混合；拟合误差超过 15% 时退回常规路由。Spleeter 输出首尾各设 32 毫秒异常保护区，只在峰值超过 1.0 且超过邻域 95 分位 8 倍时，清除离群采样附近 1 毫秒邻域，避免整段抹掉靠近边界的真实起音。vocal 轨经 100 毫秒窗/50 毫秒步长活动检测；再以相同的相对电平门槛、0.15 秒最短原始区间和 0.15 秒最短活动区扫一遍，只补入与已有话轮至少相隔 0.15 秒且 AudioSet 加权语音概率不低于 0.60 的独立 vocal 岛，不并入已有话轮之间的桥接区间。随后按 AudioSet 分为 speech、vocal_music 和 unclassified。speech 保留活动检测边界，不叠加常规日志的 0.25 秒空白扩展；每个短轮在伴奏能量显著时做绝对值不超过 0.25 的相关伴奏投影。未知人数按 `--music-first-speaker-similarity`（默认 0.50）对话轮声纹聚类，同时保留投影前后的声纹视图以稳定同一人的跨轮比较；长区间只把突出度至少 3 dB 的能量谷作为候选边界，并要求谷点两侧约 0.85 秒声纹相似度低于阈值才拆轮。声纹提取失败的话轮保守并入已有最大组，全部失败时合成一组，结果不超过 `num_speakers`/`max_speakers` 且片段按时间排序。是否真的重叠由日志 `raw_segments` 的原始边界判断；至少 0.15 秒不同说话人重叠时回退到第 3–7 步的常规分离，并用最终候选对 speech vocal 的残差比例检测漏分（超过 0.30 记 `possible_unresolved_speech_in_background`），没有候选时记 `possible_unresolved_overlap`。
3. 默认日志嵌入为 ERes2Net-Base（可切回 CAM++）。未知人数且 `speaker_count_mode=adaptive` 时，按 pyannote 的 10 秒窗口/1 秒步长运行分段；每个 `(chunk, speaker_slot)` 优先用独白区间拼接声纹。独白证据达到 `min_solo_evidence_seconds`（默认 1.0 秒）的槽位按独白时长参与聚类；较短的干净槽位不参与质心与人数选择，而是在聚类完成后按余弦相似度重新归属到可靠质心，同一窗口内优先使用未被可靠槽位占用的说话人，避免两个本地槽位塌缩到同一人；极短录音回退到最长槽位。分轨阶段通过 `reliable_segments` 只消费重归属之前的可靠槽位结果，防止改进后的日志时间线改写声纹原型和已校准的分轨行为。只在重叠中出现的槽位用重叠区间提取声纹，并按重叠时长乘 0.20 加权。本地缩放 kNN 的邻居数随槽位数缩放，谱特征值间隔产生人数候选：最多取前 3 个满足 `min_speaker_eigengap`（默认 0.01）且不低于最大间隔 15% 的候选；在每个候选人数下分别计算完整链接 AHC 与谱 k-means，再按原始嵌入空间的时长加权轮廓选择最终划分与人数，默认最多考虑 8 人。谱候选选中人数大于 2 时，还会补评被谱间隔筛选跳过的更少人数；只有簇权重平衡达标、加权轮廓至少领先当前最佳 0.12 且达到 `min_silhouette` 时才能覆盖，方法追加 `-lower-count-override`。少于 32 个嵌入、没有合格谱间隔或回退时使用加权轮廓人数选择，最佳多簇轮廓低于 `min_silhouette` 时也回退单人；空簇导致的谱 k-means 失败会按无效候选跳过。`--num-speakers` 正数或 `threshold` 模式沿用固定人数/旧阈值。最后将边界向相邻空白最多扩展 0.25 秒，并合并同一说话人的重叠或相接片段；`DiarizationResult.raw_segments` 保留扩展前的边界供重叠判定。
4. 安装了 `bvr[sepformer]` 且模型可用时，先对 8 kHz 归一化混合运行 SepFormer-Libri3Mix 得到 3 路并在 16 kHz 对齐。丢弃与混合相关度低于 0.50 或响度过低的伪 stream；按日志人数、三路相关度均衡与声纹独立性选择 1–3 路，最小二乘拟合回混合幅度。未知人数时，活跃 stream 若声纹余弦不低于 0.75，且在 25–600 毫秒非零延迟上的归一化互相关峰值不低于 0.20，会被合并为同一人的直达声与回声；该判定不把高重叠带来的零延迟相关误当成回声，显式 `--num-speakers` 不启用归并。若日志只给出 0–1 人证据，三路候选须同时满足相关度均衡且最大两两声纹余弦低于 0.80 才扩到三轨，否则保守保留单轨。前三路已饱和或日志目标人数高于选中路数时，用 `candidate.audio` 更新残差；否则残差视为分离误差，不再用 VoxLock 强制补人。对于至少 24 秒、未知人数、非 `--continuous-sepformer-stems` 且日志估计 2 人并形成两个原型的输入，跳过 SepFormer、窗口分离和盲剥离，改用未做边界 padding 的 `raw_segments` 建立原型并直接以 VoxLock 定向提取。
5. 对每个匿名簇优先用无重叠独白区间构造声纹原型。前三路饱和且日志目标超过 3 人时，先对门控残差再运行一次 SepFormer；与残差相关度不低于 0.50、响度不低于最大 stem 15%，且对全部已有候选余弦低于 0.65 的 stem 才会加入，来源记为 `sepformer:residual_pass`。若这一遍把候选数增至至少 4 人，且更新后的残余 RMS 不高于混合 RMS 的 15%，说明混合已被充分解释，不再让 VoxLock 放大分离残差。未知人数、非连续模式且录音长于 8 秒时，若当前全文件候选或日志目标表明可能存在 3 人以上，会在 VoxLock 前再运行 8 秒窗/6 秒步长（末窗对齐片尾）的 SepFormer 窗口前端：对每窗 3 路 stem 先按逐帧能量提取真实活动区间；在活动样本上计算与混合波形的有符号相关度，保留不低于 0.15 且非静音的 stem，负相关时整体反相，避免互不重叠窗口在最终最小二乘中相互抵消。只把实际活动样本送入声纹分析，避免静音 pad 或边界脉冲污染嵌入。仅当前面已有至少 4 个窗口且 8 秒主路由的片尾对齐窗相对前一窗只前进不足 0.75 秒时，才替换该前一近重复窗，再用 `cluster_constrained_speaker_embeddings` 强制同窗局部轨不能合并为同一人，并按加权轮廓选全局人数；仅保留活动时长达标的簇。若 8 秒窗聚类轮廓低于 0.5 且过滤后仍比 `min(max_speakers, 7)` 至少少 1 簇，再试 6 秒窗/3 秒步长、4 秒窗/2 秒步长、3 秒窗/1.5 秒步长和 2.5 秒窗/1.25 秒步长；各尺度按带轮廓证据下限的 `轮廓 + 0.8 × 簇数 / max_speakers` 选择，再以轮廓和簇数破平，避免仅用严重退化的聚类硬换人数；已接近上限的 7–8 簇结果不再重复短窗。若这些尺度仍全部不超过 5 簇，再执行 4 秒窗/1 秒高重叠步长作为最后手段，以同时保持跨窗身份连续性和更细的时间分辨率；已有 6 簇以上结果不进入此分支。每个全局簇在重叠超过 0.5 秒处再按波形相关对齐，以局部证据的 32 次幂软权重和 Tukey 窗重叠拼接，投影回混合幅度，clip 由拼接后的逐帧活动生成，不使用窗口并集，来源记为 `sepformer:windowed_3mix`。随后按独占能量、共同活动区波形相关和混合残差投影做证据剪枝：高相似同声纹且波形相关的局部互补视图按 50 毫秒块拟合当前残差后合并，保留能补回漏分的区域；低相似弱混合残响才删除，波形正交的轻声说话人保留。未知人数只用证据筛候选，不拿不可靠的日志人数硬截断，显式 `--num-speakers` 才限人数；剪枝后重新计算轮廓供短窗重试和多尺度选择。若全文件候选不超过 2 且日志人数也不超过 2，或当前残差 RMS 不高于混合的 12%，则保持全文件结果；否则窗口候选更多时须有至少 0.10 的聚类轮廓，或候选不增加但轮廓不低于 0.65 时才采用窗口结果并跳过 VoxLock，反之继续全文件盲剥离。显式 `--num-speakers` 与 `--continuous-sepformer-stems` 不自动切换。采用窗口结果替换旧候选时清除失效的 `crosstalk_gate_fallbacks` 计数。最终窗口候选再从“相对其他候选至少领先 3 dB 且总时长不低于 0.75 秒”的区段重建干净锚点，并以 1 秒窗/0.5 秒步长检查局部声纹相似度和竞争者间隔；无干净锚点时保守保留，有锚点时允许删除串音片段或严重混合候选，最后按清理结果重算残差。
6. 未采用窗口结果且残差仍明显时，继续 VoxLock 盲剥离和全时间线 VAD 锚点提取。VoxLock 只从残差扣除最终接受的候选音频；门控剔除的高串音片段不随残差删除。自动 enroll 停止后，会对归一化残差重新运行 VAD，按能量与时长选择整条时间线上尚未尝试的片段构造参考并继续定向提取，来源记为 `voxlock:residual_anchor`。候选与原型匹配后，仅在相似度过门槛且能保留至少 55% 候选时应用区块修剪，否则保守保留原候选并记录 fallback。
7. 盲剥离候选不足时，对尚未被覆盖且具有独白区间的日志簇用 3–5 秒参考做定向提取；整轨相似度过低则记录不一致且不扣减残差。盲剥离最多尝试 `min(max_speakers + 2, 10)` 次，最终候选以估计人数作为保留基线，再保留达到最长轨 30% 的额外强独立候选，因此日志少估人数时不会直接截掉已经分离出的重叠说话人；最终不超过 `max_speakers`，并按首次出现时间重排匿名轨编号。若提供可选声纹库，最后才附加姓名。
8. 匿名轨编号按首次出现时间稳定生成。若提供可选声纹库，按库内模型合并每条最终音轨的有效 clips 并提取命名向量。超过整段时长上限时逐 clip 分窗聚合。短于最少有效语音时长时，仅在模型相同且有有效片段的条件下允许沿用候选向量。模型、指纹或维度校验失败会记录告警。确认身份后附加姓名；最高分超过阈值且领先第二名至少 `match_margin` 时使用姓名，否则保持 `speaker_NN`。声纹库不参与人数估计、聚类或核心拆分。
9. 剩余背景用 2 秒窗口/1 秒步长的 AudioSet 标签分类成 music、singing、animal、environment 和 unknown 时间段；背景帧同时检查绝对电平不低于 -55 dBFS 的高置信语音证据并记录 `possible_unresolved_speech_in_background`。
10. `music_first` 直接复用拟合好的伴奏与 vocal 轨，其他路由由 Spleeter 分别从全混音和说话人残差中取得伴奏与歌声。`background = master - Σ speech.* - music.vocals`；`music.vocals` 只保留分类为 singing 的 vocal，稀疏但已扣除的歌声仍会生成轨道。`music.wav` 是伴奏平行视图，不加入重建和。
11. 渲染母带、所有轨道和 `timeline.json`。

### 用注册声纹恢复说话人

启用 `--gallery-guided --gallery DB` 后，在常规路由上以 3 秒窗、1.5 秒步长复用 SepFormer。局部通道先用最小二乘拟合到混音的电平和极性，再用库内模型在窗口首、中、尾计算声纹。每次查询沿用个人阈值、整库阈值和前两名分差规则。同一通道的已接受身份发生冲突时，该窗退出拼接。各人的局部波形按窗函数加权重叠相加，按实际覆盖权重归一。能量活动区与 VAD 识别到的语音相交时，保留整段活动区，以减少丢字。

当仍有显著语音频带能量时，还会对剩余信号做人声检测和身份查询。整段与多个互不重叠的语音片段须支持同一归属，才能把剩余语音补回已有轨或作为新轨。若余音只够一次有效声纹查询（默认 0.8 至不足 1.6 秒），只允许补到已有实名候选。此时已有轨与余音须分别通过同一身份的库内匹配，在分轨声纹模型上也须通过同人阈值并领先其余轨。剩余语音也可能来自库外人。BVR 复用常规分轨的首尾独立声纹检查，要求这两段符合模型的同人阈值，且彼此的相似度高于它们对所有已扣除人声的最高相似度至少一个匹配分差。声纹库对整段和每个不重叠子段均须判为未知，才可额外输出一条匿名轨。最终渲染轨还需在同一声纹库快照上独立通过整轨身份复核。算法同时检查人数上限、混音剩余能量、每条原轨在新音轨上的局部波形投影。任一条件未满足则采用原结果。音乐优先路由直接输出自身的分离结果。

若局部窗口的三路输出都有明显能量，且至少两个通道能对应不同注册者，还会尝试递归分离。每个窗口最长 8 秒，相邻窗口重叠一半。每次扣除已确认的人声后再分离余音，每层至多保留两种不同的取人顺序。每个候选同时查询完整窗口与有效语音，并检查前后半段是否指向其他人。模型工作在 8 kHz 采样率。BVR 根据各通道在 2.2–3.65 kHz 的局部能量比例分配原混音的高频，因此导出前还要用分离模型实际覆盖的频带单独复核实名。若只有一条轨缺少一致的实名证据，且该轨首尾声纹一致并可与其他人区分，可以保留语音并标为匿名。

递归候选至少要分出四个人，语音频带残差的 RMS 至多为原混音的 42%，且每条原有语音轨的局部波形至少有 75% 能量可由新轨解释。人数相同时，还要求新轨较原轨减少至少 15% 的语音频带残差 RMS。显式指定人数时仍须满足该人数。工程字段 `metadata.gallery_recursive_separation` 为真表示采用了递归候选。

## 轨道事实与估计

`render_mode` 明确区分可追溯到原始音频的结果和模型估计：

- `separated_stem`：来自 SepFormer-Libri3Mix、VoxLock 或 Spleeter 的实际模型输出。
- `residual_mix`：`master - Σ speech.* - music.vocals` 的完整背景残差，保留所有未分类声音。
- `region_slice`：背景残差上的时间段切片。动物、环境、警报等尚无通用盲源分离，因此这些轨道不是保证干净的独立声源。
- `original_master`：未改写的解码母带。

所有轨道都可以在时间线上重叠。例如背景音乐贯穿整段、一个人在第 3–6 秒说话时，`background.wav` 与平行的 `music.wav` 在第 3–6 秒仍有内容，`speech.speaker_01.wav` 只在该说话人出现的时间有内容，`master.wav` 永远保留完整混音。重建和固定为 `master ≈ Σ speech.* + music.vocals + background`；`music.wav` 不参与该和，避免把同一伴奏重复相加。

## 质量与边界

在默认的未知人数模式中，SepFormer 有时已提出独立人声，但该轨与整段混音的相关性低于 0.50，或者超过初步人数估计。常规路由现在会复核剩余候选。候选与混音的绝对相关性至少为 0.35，且 RMS 至少达到最强轨的 20%。BVR 从有效语音首尾分别截取最长 3 秒的互不重叠片段，默认每段至少 0.8 秒。每条轨的两段声纹必须达到模型匹配阈值，轨间最高交叉相似度还须比两条轨各自的轨内相似度都低至少一个匹配间隔。通过复核的候选在时间线记录 `sepformer:voiceprint_recovery`。这个判断只用输入音频，适用于没有声纹库的项目。

常规前端已有三条候选、初步人数估计也没有提供更多说话人证据时，VoxLock 在残差上发现的新身份同样需要两段一致的人声。搜索会越过证据不足的候选，其音频仍保留在背景残差中。对覆盖整段时间线的连续分离轨，默认命名模型先用 VAD 找到语音再提取声纹。

处理人数未知的长录音时，如果 BVR 初步检测到两位说话人，并用 VoxLock 提取了对白，BVR 会复核各轨内的声纹。只有同一轨内的两种声纹各自在至少两个片段中出现，且能与其他轨的声纹区分时，才按时间拆轨。拆出的两轨相加可还原原轨，时间线会标记 `recurrent_voice_split`。这一步可恢复交替出现的声音，无法拆开同一时刻叠在这条轨上的两个声音。

- `possible_unresolved_speech_in_background` 表示提取后残差在响度不低于 -55 dBFS 的时间帧里仍有高置信语音证据；可增大 `max_speakers`、使用已知声纹参考或检查上游源分离。`music_first_unresolved_overlap` 表示 music-first 检测到真实重叠，但回退后的候选未能解释至少 70% 的目标 vocal 能量。
- `--num-speakers N` 会约束日志聚类数；`--max-speakers N` 只限制最大提取轨数，不会强迫每次创建 N 条语音轨。
- `--continuous-sepformer-stems` 会让前三路 SepFormer 输出保留完整连续波形，不做 VAD 或原型门控；筛选改用混合相关度、相对响度、内部声纹一致性和 babble 主导 stream 检测。该模式面向混响/噪声，默认模式仍针对干净高人数会议优化。
- `speaker_count_mode=adaptive` 是默认的无参考人数估计模式；`min_speaker_eigengap`（默认 `0.01`）控制谱间隔接受多人的绝对门槛，`max_eigengap_candidates`（默认 3）和相对最大间隔 15% 的过滤共同限制候选；`max_speakers` 默认 8，`min_cluster_weight_ratio` 默认 0.03，`min_solo_evidence_seconds` 默认 1.0。`threshold` 模式继续使用 `cluster_threshold`。
- `extraction_cluster_mismatch:N` 表示有 N 次定向 VoxLock 提取与目标匿名原型整体不一致，未扣减残差；`crosstalk_gate_fallbacks:N` 表示有 N 条候选因门控会过度删减或无可信区域而保守保留原轨。盲剥离从残差扣除最终接受候选的音频；这一策略提高重叠召回，但可能保留同一说话人的残余并产生重复候选，需要后续去重。
- `extraction_consistency_threshold`（默认 `0.35`）、`extraction_consistency_margin`（默认 `0.05`）和 `enable_crosstalk_gating` 控制最终轨道纯度；`--no-extraction-consistency` / `--no-crosstalk-gating` 可分别关闭。门控越严格，错误串音越少，但可能降低弱语音或强混响片段的保留时长。
- 轨道 `notes` 中的 `speaker_cluster` 是匿名簇编号，`cluster_similarity` 是提取轨与目标簇原型的余弦相似度，`competitor_similarity` 是最接近的其他匿名原型分数，`crosstalk_gated_seconds` 是区块门控从该候选剔除的秒数。
- `--diarization-boundary-padding SECONDS` 控制常规日志边界扩展，默认 `0.25`，可设为 `0` 关闭。扩展主要降低切掉词首词尾造成的漏检，也会少量增加空白误报；重叠判定始终使用扩展前的 `raw_segments`，因此 padding 不会把普通接话误判成同时重叠。`music_first` 的 speech 片段使用活动检测边界，避免把空白/伴奏保护帧写进说话人 clip。
- `--music-first-speaker-similarity SCORE`（默认 `0.50`）控制未知人数时跨话轮的声纹归并阈值。短轮嵌入失败会并入最大已有组；没有可靠组时统一成一组，并记录 `speech_turn_embedding_unavailable:N` 与 `music_first_conservative_embedding_groups`。
- `ambiguous_speaker_identities:N` 表示有 N 条语音轨的最高入库候选虽过阈值，但领先第二候选不足 `match_margin`。这些轨道保留 `speech.speaker_NN`，`identity_score` 为空，并在轨道 `notes` 中记录 `identity withheld: top candidates are too close`；可通过增大声纹差异、补充注册样本或重新校准阈值解决。
- `music_separation_failed:*` 表示音乐模型运行失败，系统会保留背景残差并记录告警。
- 当前是批处理设计；长时间音频会全部载入内存。
- `music.vocals` 与 `speech.*` 在说话、说唱、清唱边界附近可能互相接近；局部伴奏投影是有界估计，不能证明任意混音都达到无串音。真实音乐视频若只包含交替说话，它证明的是音乐分离、话轮分组与时间遮罩，不能代替真正同时重叠说话人的分离评测。

