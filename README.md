# BVR — Bines Voiceprint Recognition & Multitrack Decomposition

BVR 是一个本地音频多轨分解与声纹识别模块。对输入混合音频，它可以生成与原音频严格对齐的多轨项目，包括原始母带、每个说话人轨、背景残差、音乐/伴奏轨、歌声轨，以及动物和环境事件轨。声纹识别负责给说话人轨加上身份标签；它不做语音转文字。

多轨项目的标准输出：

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

所有派生轨都从 `t=0` 开始，并重采样到母带采样率、补齐或裁剪到母带总帧数，因此可以直接拖入视频剪辑器。`timeline.json` 中存在重叠片段是完全正常的：两个人同时说话时，两条语音轨在同一时间段都有内容。

残差重建关系固定为 `master ≈ Σ speech.* + music.vocals + background`。`music.wav` 是用于试听和剪辑的伴奏平行视图，不加入这条重建和，因此它与 `background.wav` 可以在音乐段同时存在。

## 能做什么

- 默认使用无参考 `adaptive` 聚类与 ERes2Net-Base 槽位嵌入：按 pyannote 的 10 秒窗口/1 秒步长提取本地槽位，优先用独白区间拼接声纹；有独白的槽位至少积累 1 秒有效证据才参与质心与人数选择，较短槽位不单独制造碎片簇，而是在聚类后按余弦与同窗一对一约束重新归属到已有可靠质心，极短录音仍回退到最长槽位并输出单人。分轨阶段继续只使用可靠槽位构成的原日志锚点，避免重归属改写声纹原型。只在重叠中出现的槽位使用重叠声纹，按重叠时长乘 0.20 加权；最小簇权重默认为 3%。局部缩放 kNN 图的邻居数随样本量缩放（默认最多 30、至少 8、约为槽位数的 1/6），谱特征值间隔取前 3 个候选人数（要求间隔不低于绝对门槛 0.01 且不低于最大间隔的 15%），再在 AHC 与谱聚类划分之间按轮廓质量择优；缺少合格谱间隔时回退到加权轮廓选择，谱划分的最佳轮廓低于 `min_silhouette` 时也回退单人。当谱候选选出大于 2 人时，会补评被谱间隔筛选跳过的更少人数；只有簇权重平衡、加权轮廓至少领先当前最佳 0.12 且达到 `min_silhouette` 时才允许覆盖，避免把声纹连续漂移的少数说话人过分裂。`--num-speakers` 可直接给定人数，`--speaker-count-mode threshold` 保留旧的固定阈值模式。
- 使用独白日志生成匿名声纹簇原型。可选 SepFormer-Libri3Mix 盲分离前端先输出最多 3 路，按与混合波形的相关度过滤静音或伪 stream，再由日志人数与声纹独立性决定保留 1–3 路，并以最小二乘恢复到混合幅度；未知人数时，声纹余弦不低于 0.75 且 25–600 毫秒延迟互相关不低于 0.20 的两路会被视为同一人的直达声与回声并合并，显式 `--num-speakers` 不做这一步。日志只给出 0–1 人证据时，三路活跃 stem 只有在相关度均衡且最大两两声纹相似度低于 0.80 时才允许扩到三轨，否则保守保留单轨。前三路饱和或日志要求更多人数时，残差先运行第二遍 SepFormer，只有相对已有候选余弦低于 0.65 的声纹才会加入。未知人数、非连续混响模式的较长录音还会在 VoxLock 前运行 8 秒窗/6 秒步长窗口前端：每窗输出最多 3 路局部人声，先按与混合波形的有符号相关度统一极性，再以同窗不能合并为同一人的约束做声纹聚类与轮廓选人数，最后按重叠区波形相关和局部证据加权的 Tukey 窗拼接，来源记为 `sepformer:windowed_3mix`；仅当此前已有至少 4 个窗口且对齐后的 8 秒末窗相对前一窗只前进不足 0.75 秒时，才替换前一近重复窗，避免同一段局部分离被拆成额外说话人，又保留短录音里必要的过渡视图。每个局部 stem 在声纹分析前先裁到逐帧活动区；拼接后按实际逐帧活动生成 clips，并只保留通过低电平与最短时长检查的簇。随后按独占能量、共同活动区波形相关和对混合残差的投影做证据剪枝：近重复但波形正交的轻声说话人保留；同一说话人局部的互补窗口视图若声纹相近且能明显降低当前残差，按 50 毫秒块拟合并合；只有弱混合残响等缺少独立贡献的候选才删除。未知人数仍保留有独立证据的短说话人，显式 `--num-speakers` 才作为硬上限；剪枝后重新计算轮廓供短窗重试与多尺度选择。若 8 秒窗聚类轮廓低于 0.5 且簇数仍比 `min(max_speakers, 7)` 至少少 1 个，会再比较 6 秒/3 秒、4 秒/2 秒、3 秒/1.5 秒与 2.5 秒/1.25 秒步长窗口，并用带轮廓证据下限的“聚类轮廓 + 0.8 × 簇数/max_speakers”综合选择，避免仅靠多拆轨换取人数。如果这些尺度仍只得到不超过 5 簇，再尝试 4 秒窗/1 秒高重叠步长作为最后手段；该分支不会在已有 6 簇以上结果上继续扩簇。窗口候选更多时必须有不低于 0.10 的聚类轮廓，或候选不增加但聚类轮廓不低于 0.65 时，才采用窗口结果并跳过 VoxLock，否则继续全文件残差补人和 VoxLock 自动剥离/全时间线 VAD 锚点。补出至少 4 人且残余 RMS 已不高于混合 RMS 的 15% 时停止继续盲剥离。对于至少 24 秒、未知人数、常规模式且日志估计 2 人并形成两个原型的输入，会改用未做边界 padding 的 `raw_segments` 构造原型并直接调用 VoxLock 定向提取，跳过 SepFormer、窗口分离和盲剥离；短音频、显式人数与 `--continuous-sepformer-stems` 保持原路由。全文件来源记为 `sepformer:sepformer_3mix`、`sepformer:residual_pass`，其余为 `voxlock:blind_peel` 或 `voxlock:residual_anchor`。只对整轨相似度过低的定向提取记不一致；再用保守区块门控修剪串音。
- 使用 pyannote 分段与 CAM++/ERes2Net-Base 聚类建立说话人日志，并默认向相邻空白扩展最多 0.25 秒说话人边界，减少词首词尾漏检；已有重叠和其他说话人的时间不会被覆盖。声纹库只负责给已分出的匿名轨附加姓名，不参与核心拆分。
- 对持续音乐或演唱场景，当 AudioSet 证据足够且 Spleeter 两路回混误差不超过 15% 时，先运行 `music_first` 路由：在 Spleeter vocal 轨上检测活动，再按 AudioSet 分为 speech、vocal music 和 unclassified。speech 使用活动检测给出的紧凑边界，避免把常规日志的 0.25 秒空白扩展变成句首/句尾伴奏；与已有话轮至少相隔 0.15 秒、持续至少 0.15 秒且 AudioSet 语音概率不低于 0.60 的独立短弱 vocal 岛会被补回，不桥接已有话轮。短轮内对相关伴奏做有上限的局部投影。未知人数按话轮声纹聚类（`--music-first-speaker-similarity`，默认 `0.50`），对被残余伴奏桥接的长区间只在能量谷前后声纹确实不同才拆轮。话轮同时保留投影前后的声纹视图以稳定同一说话人的跨轮比较；提取失败的短轮保守并入已有组，不凭空增加人数或突破 `max_speakers`。原始日志边界有至少 0.15 秒真实重叠时回退到常规重叠分离，残差覆盖不足会记录 `possible_unresolved_overlap` 或 `possible_unresolved_speech_in_background`。
- 使用 VoxLock 做目标说话人提取；已知参考声音时直接按声纹提取，也支持从混合音频中连续提取并相减，从而拆开没有停顿的重叠说话人。
- 使用 Spleeter 2-stem 分离全混音伴奏与歌声，并在输出首尾 32 毫秒保护区中只清除超过邻域 95 分位 8 倍的图边界脉冲及其 1 毫秒邻域，保留接近时间边界的真实起音。AudioSet 音效模型标注 Music、Singing、Animal、环境噪声、警报等时间段。
- 使用 Silero VAD 找出可能包含人声的时间段。
- 只有在原始音频已经具有人声证据时，才按需调用 GTCRN 增强；降噪不会凭空“创造”一段人声来通过门控。
- 默认使用 ERes2Net-Base（200k，Apache-2.0）处理中文及混合语种声纹，另提供 CAM++ 快速模式和 WeSpeaker 英文 ResNet34-LM；门控通过后优先使用整段自然上下文嵌入，不满足单说话人安全条件时回退到 2 秒窗口聚合。
- 支持多样本注册、嵌入一致性检查、SQLite 持久化声纹库、开放集辨认、1:1 验证、多片段匹配和已注册说话人命名。
- 支持用带标签的同人/不同人配对计算 AUC、EER、目标 FAR 下的阈值。
- 音频只在本机解码和推理。默认不保存原始音频，只保存向量和质量元数据。

## 安装

需要 Python 3.11、3.12 或 3.13。

媒体容器解码依赖安装 BVR 时自动安装的 PyAV（其 wheel 内置 FFmpeg 动态库），macOS、Linux、Windows 使用同一套实现，不需要另行安装系统 `ffmpeg` 或平台专用解码工具。CI 配置覆盖 Ubuntu、macOS、Windows 的 Python 3.11–3.13；具体系统版本下限以 PyAV 及各依赖的 wheel 标签为准。

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
uv run bvr models download
```

启用 SepFormer-Libri3Mix 盲三路分离前端需要可选依赖：

```bash
uv pip install -e '.[dev,sepformer]'
```

未安装 `torch`/`speechbrain` 时 BVR 继续使用日志、VoxLock 与残差锚点链路，不阻断基础功能。

也可以使用普通 pip：

```bash
python -m pip install -e .
bvr models download
```

模型默认下载到用户缓存目录，可用 `BVR_MODELS_DIR` 或 `--models-dir` 改写；声纹库默认放在用户数据目录，可用 `BVR_DATA_DIR` 或 `--gallery` 改写。首次下载会校验固定大小和 SHA-256；模型清单与许可见 [docs/MODELS.md](docs/MODELS.md)。

## 图形界面

```bash
python -m pip install -e '.[gui]'
bvr gui
```

拖入音频，点「分解音轨」并选择保存位置。输出保存在新建的 `文件名.bvr/` 工程目录。已有工程可直接拖入，或用 `bvr gui project/` 打开。

点击频谱或拖动游标定位。「播放输入」和「播放输出」从同一位置切换。每轨可单独试听、静音，有声时高亮。含背景残差的工程默认静音伴奏、动物声和环境切片，避免混音时重复叠加。

## 命令行

### 多轨分解

```bash
bvr decompose input.wav --out project/
```

常用选项：

```bash
# 已知说话人数
bvr decompose input.wav --out project/ --num-speakers 2

# 无参考自动估计人数（默认 adaptive，最多按 8 人估计/提取）
bvr decompose meeting.wav --out project/ --max-speakers 8

# 复用旧的固定阈值聚类；仅 threshold 模式读取 cluster-threshold
bvr decompose meeting.wav --out project/ --speaker-count-mode threshold \
  --diarization-embedding eres2net_base --cluster-threshold 0.85

# 可选地给匿名轨附加已注册姓名，不影响核心拆分
bvr decompose input.wav --out project/ --gallery voiceprints.sqlite3

# 调整谱间隔人数门槛和串音门控
bvr decompose meeting.wav --out project/ --min-speaker-eigengap 0.01
bvr decompose input.wav --out project/ --no-extraction-consistency --no-crosstalk-gating

# 关闭日志边界扩展（默认 0.25 秒；也可传其他 0–1 秒值）
bvr decompose meeting.wav --out project/ --diarization-boundary-padding 0

# 调整音乐优先路由的话轮声纹归并阈值（默认 0.50）
bvr decompose mixed_music.wav --out project/ --music-first-speaker-similarity 0.50

# 关闭音乐分离或环境事件轨
bvr decompose input.wav --out project/ --no-music --no-events

# 混响或持续噪声场景：保留 SepFormer 完整连续 stem，不做 VAD/串音遮罩
bvr decompose reverb_meeting.wav --out project/ --continuous-sepformer-stems

# 允许覆盖已有的 BVR 输出文件
bvr decompose input.wav --out project/ --overwrite --json
```

轨道输出规则：

- `speech.*.wav`：常规路由下为 VoxLock 目标说话人提取轨；`music_first` 路由下来自 Spleeter vocal 轨、局部伴奏投影和话轮声纹分组，重叠检测命中时再回退到 SepFormer/VoxLock。对配乐下误按话轮切分或分离后明显残留的区间，也可在原混音中验证两路同时说话的声音并局部替换，见[配乐对白逐轨评测](docs/MUSIC_OVERLAP_EVALUATION.md)和[背景歌手误报回归](docs/SUNG_DIALOGUE_EVALUATION.md)。未知人数的单声道如果仍漏掉对白，BVR 也会尝试独立复核分离结果并保留原先分对的轨道，见[逐人波形与反例](docs/INDEPENDENT_DIALOGUE_EVALUATION.md)和[短发言与回声评测](docs/ECHO_DIALOGUE_EVALUATION.md)。
- 未指定人数的短单声道对白中，如果同一个三路分离器装不下四个同时发言的人，BVR 会尝试逐人减去后重新分离，再用另一套模型逐段核对。适用范围、实际分轨与失败例见[四人重叠评测](docs/FOUR_SPEAKER_EVALUATION.md)。
- 在配乐视频里，若能从其他话轮确认同一位说话人，BVR 可把误进歌声或背景的对白移回原说话人轨。对混入对白的歌声另做波形核对。见[真实视频的双向串音](docs/MANDARIN_SOUNDTRACK_EVALUATION.md)、[中文短插话](docs/MANDARIN_INTERJECTION_EVALUATION.md)、[弱对白与歌唱尾音](docs/MANDARIN_FAINT_DIALOGUE.md)及[未知人数下的中文插话与真实串音对照](docs/MANDARIN_WORD_RETURN_EVALUATION.md)。另见[中文歌唱与念词对照](docs/MANDARIN_SUNG_COMPONENT_EVALUATION.md)、[从背景找回中文弱音节](docs/MANDARIN_TURN_COMPLETION_EVALUATION.md)及[唱段中短插话的说话人归属](docs/MANDARIN_BRIEF_OWNER_EVALUATION.md)。
- 如果在背景里还能听到已有说话人的句尾，可用 `--recover-dialogue-gaps` 另做一次复核，不需要指定人数或下载新模型。该开关默认关闭；它对部分有声音节有效，但在短插话和轻伴奏上仍有限制，详见[中文实测](docs/MANDARIN_TURN_COMPLETION_EVALUATION.md)。
- 当多人配乐视频漏掉整条歌声轨时，可选用 `--cinematic-vocals` 复核。不需要提供人数，安装和离线运行方式见[模型说明](docs/MODELS.md#影视歌声复核可选)。
- 同一段短对白既可能把四个人多拆成五轨，也可能漏掉真正的第五人。BVR 可用可选的两人分离模型，对每一对候选人用前后两段语音交叉核对。见[四人和五人逐轨对照](docs/CROWDED_DIALOGUE_EVALUATION.md)，以及可选的 [`--refine-crowded-speech` 逐对核验与反例](docs/SUBSET_DIALOGUE_EVALUATION.md)。短对白若进了音乐路由，也可对[扣除伴奏后的多人语音做复核](docs/VARIABLE_COUNT_DIALOGUE.md)。对于带独白和重叠发言的短会议，BVR 还可用不同模型检查每位说话人的重叠语音，并原样保留已经分对的音轨。见[真实会议的逐人麦克风对照](docs/MEETING_TURN_RECOVERY.md)。
- 默认对 SepFormer stem 做 VAD/原型门控，优先服务干净 4 人以上会议；`--continuous-sepformer-stems` 改为保留完整连续 stem，并按与混合相关度、响应响度和内部声纹一致性筛选，适合混响或持续杂音，代价是干净高人数场景的轨数与分数可能下降。
- 默认 `adaptive` 模式按 `max_speakers=8` 运行：谱间隔先筛出最多 3 个候选人数，AHC 与谱聚类分别在各候选下生成划分，再按原嵌入空间的时长加权轮廓系数选择最终簇与人数；没有合格谱间隔时由加权轮廓选择人数。盲剥离最多运行 `min(max_speakers + 2, 10)` 次，估计人数作为保留基线，额外盲剥离候选达到最长轨 30% 时仍可保留，最终不超过 `max_speakers`。盲剥离从残差仅扣除最终接受的候选音频，保留串音门控剔除的其他声源供后续提取；区块门控仅在目标相似度过 `extraction_consistency_threshold` 且与竞争原型间隔过 `extraction_consistency_margin` 的片段上保留音频，如果会剔除超过 45% 的候选或没有任何片段达标，则保守回退为不修剪并记录 fallback。窗口化结果在最终化前先从各候选对其他候选至少领先 3 dB、总时长不低于 0.75 秒的区段重建干净声纹锚点，再用 1 秒窗/0.5 秒步长同时检查目标相似度和竞争者间隔；整条没有干净锚点或清理后不足最短时长时保守回退，有干净锚点时允许删除被确认的串音片段或严重混合候选。窗口结果替换全文件结果时会清除前一阶段已失效的 fallback 计数，只报告最终保留路径的统计。
- 日志后处理只把说话人片段扩展到紧邻、未被原始片段占用的时间；两个说话人面向同一短空隙时都可能进入该空隙，因此保留重叠说话的可能性。可用 `--diarization-boundary-padding 0` 恢复 v0.5 的原始边界。
- `bvr diarize meeting.wav --json` 在 `adaptive` 模式输出 `clustering` 诊断：`num_speakers`、被选划分的 `silhouette`、`eigengap`、`candidate_speaker_counts`、`method`（`spectral-eigengap+ahc`、`spectral-eigengap+spectral`、追加 `-lower-count-override` 的低人数覆盖结果，缺间隔证据时为 AHC 轮廓法）、AHC/谱划分的 `alternative_scores`、有效槽位嵌入数、`solo_embeddings`、`overlap_only_embeddings`，以及输入区块/槽位数量。每个片段的 `confidence` 是所属划分的点轮廓系数（`-1` 到 `1`；`-2` 表示单簇或嵌入不可用），不是身份概率。`threshold` 模式保留 Sherpa 原生的 silhouette 均值。
- 语音轨 `notes` 会记录去重后的 `speaker_cluster`、可用的 `cluster_similarity`/`competitor_similarity`，以及区块修剪的 `crosstalk_gated_seconds`。定向提取与原型的整体相似度过低时记录 `extraction_cluster_mismatch:N`；区块门控不足以安全修剪时记录 `crosstalk_gate_fallbacks:N`。
- `background.wav`：始终保留 `master - Σ speech.* - music.vocals` 的残差混合，避免未分类声音丢失，并为重建和闭环保留所有未被其他轨道解释的采样。
- `music.wav`：有音乐区域时，使用全混音 Spleeter 伴奏 stem 按音乐/歌声时间遮罩；它是平行视图，不参与残差重建和。
- `music.vocals.wav`：有歌声区域时，使用 Spleeter vocal stem 中分类为 singing 的部分；该轨已从 `background.wav` 扣除。
- `animal.wav` / `environment.wav`：尚无通用源分离模型，所以是从背景残差中按置信时间段切片得到的估计轨，`render_mode=region_slice`，不会冒充已经完全分离的独立 stem。
- `timeline.json` 会记录 `original_master`、`separated_stem`、`residual_mix`、`region_slice` 四种渲染方式。

更完整的项目格式和能力边界见 [docs/DECOMPOSITION.md](docs/DECOMPOSITION.md)。
`timeline.json` 的 `models` 会忠实记录由日志参考触发的轨道实际使用的 CAM++ 或 ERes2Net-Base，也会记录每条语音轨用于一致性、去重和可选身份映射的声纹模型；`metadata` 同步保存日志开关、聚类模型、`speaker_count_mode`、`max_speakers`、`min_speaker_eigengap`、阈值、边界扩展秒数、一致性/串音门控开关、累计剔除秒数和 `voiceprint_model`。音乐优先路由还会记录 `separation_route`、话轮数、声纹阈值、重叠残差比例和保守嵌入回退数。关闭日志时对应日志字段为 `null`。
分轨时，`--voiceprint-model` 选择匿名轨分析模型。指定 `--gallery` 后，BVR 读取库内模型标识，按该模型提取最终音轨有效 clips 的声纹。例如，使用默认 ERes2Net 分轨时，可以直接挂载 WeSpeaker 英文声纹库。时间线中的 `metadata.gallery_model` 记录命名模型。离线环境缺少该模型时，仍输出匿名轨并记录原因。

声纹库给轨道命名时与 `identify` 使用相同的歧义保护：最高分必须过阈值且领先第二名至少 `match_margin`。前两名过于接近时不写姓名并把轨道保留为 `speaker_NN`，同时在 `warnings` 增加 `ambiguous_speaker_identities:N`，在对应轨道 `notes` 解释身份被保留为未知。多轨竞争同一姓名时，只有领先其他轨至少 `match_margin` 的唯一最高分轨能获得该姓名。所有匿名轨保留各自的波形和时间线。

如果已注册可能出场的说话人，可以让声纹库参与恢复漏掉的人声轨。运行时可以省略人数。

```bash
bvr decompose input.wav --out project/ --gallery voices.sqlite3 --gallery-guided
```

BVR 用注册声纹把各时间窗里属于同一人的语音拼成一条轨。多人同时开口、占满 SepFormer 的三个通道时，它会尝试先取出声纹可确认的人，再从余音中分出其他人。如果已有一条前后声纹一致的匿名轨，BVR 也可以从这条轨提取本段录音的临时声纹，在分离余音时把它与注册者区分开。最终轨要同时通过声纹和波形复核，才能保留为匿名轨。递归分离需要覆盖原有语音，并新增说话人，或在人数相同时明显减少重建残差。可以在工程的 `metadata.separation_route` 和 `metadata.gallery_recursive_separation` 查看实际采用的路径。该选项需要可用的 SepFormer，密集重叠窗口会多次运行分离模型。

短录音中只注册了一位说话人时，也可以使用同一命令。对不超过 8 秒且检出两条人声候选的录音，BVR 可以用 VoxLock 重估其中一人，再用其余音复核另一人的声纹。两种估计支持不同姓名时，可以把有独立波形证据的第二人保留为匿名轨。音乐优先模式在划为对白的区域上做这项复核，采用结果时会记录 `music_first:gallery_pair`。常规模式下可在音轨的 `notes` 中查看 `sepformer:gallery_pair`。[双人语音实测](docs/EVALUATION.md#用另一位说话人的全带宽估计复核双人音轨)

不超过 8 秒的录音还可以用两个输入速率复核。BVR 分别对原速和 5/4 倍重采样的输入运行 SepFormer，恢复到原时轴后比较波形和声纹。同一位注册者被拆进两个通道时，另一速率的单条轨可以帮助合并这两部分。多人占满三个通道时，常规路径可以逐人扣除已确认的注册者，再把有独立波形和声纹证据的最后一人导出为匿名轨。实际采用的双人或递归估计分别记录 `sepformer:gallery_rate_pair` 和 `sepformer:gallery_rate_recursive`。额外的分离调用受 `--gallery-guided` 控制。[相似声线与四五人实测](docs/EVALUATION.md#用两种输入速率复核声纹归属)

当已有音轨只覆盖了两人中的一部分时，BVR 还可以从混音减去两次分离都支持的一条人声，再对余音提取声纹。同一姓名在两次估计中都需优先匹配同一条轨。通过复核的轨会记录 `sepformer:gallery_complement`。[双人补轨实测](docs/EVALUATION.md#用已确认的人声恢复另一条轨)

相似声线容易在逐窗拼接后被误标为同一位注册者。BVR 会用各人的单条注册录音复核有歧义的姓名，并保留语音。对于不超过 8 秒的多人重叠，BVR 还可以先扣除在两个速率下都能确认的声部，再一起判断余下各轨的归属。采用该结果时，音轨的 `notes` 会记录 `sepformer:gallery_anchor_group`。[相似声线与匿名声部实测](docs/EVALUATION.md#相似声线与匿名声部)

当同一姓名在两条轨上都取得高分时，BVR 可以用另一输入速率复核这个名字属于哪一条轨，再重新评估另一轨的候选人。导出的具名轨仍须独立通过声纹库的阈值与分差。采用该判断的音轨会记录 `sepformer:gallery_competing_pair`。如果原先只有一条人声轨，另一条分离通道和余音都指向同一位注册者，BVR 还可用 VoxLock 复核这个人，并以 `sepformer:gallery_vox_complement` 记录补回的结果。[相似声线的双轨姓名竞争](docs/EVALUATION.md#相似声线的双轨姓名竞争)

### 基准评测

安装可选评测指标依赖：

```bash
uv pip install -e '.[eval]'
```

运行 LibriMix/Libri2Mix 风格分离评测、VoxCeleb 风格 trial 评测和 RTTM 日志评测：

```bash
bvr evaluate separation --librimix-root /data/LibriMix --subset test --mode min --limit 100
bvr evaluate separation --manifest cases.jsonl --out separation.json
bvr evaluate wsj0mix three-voices.wav anonymous-project --sources 3
bvr evaluate stems anonymous-project --references ref0.wav ref1.wav ref2.wav
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --p-target 0.01
bvr evaluate speaker trials.txt --root /data/VoxCeleb1 --room-responses rirs/short
bvr evaluate diarization --reference meeting.rttm --timeline project/timeline.json --collar 0.25
```

`evaluate speaker --room-responses` 会让唯一语音按排序后循环经过目录内房间响应，验证完整 BVR 链路的混响鲁棒性。评测口径、数据准备和当前已运行的公开数据子集结果见 [docs/EVALUATION.md](docs/EVALUATION.md)。

已知有两位或三位说话人时，安装 `bvr[sepformer]` 后可用 `evaluate wsj0mix` 直接从混音导出匿名 WAV。`--sources` 选择固定路数的模型，`evaluate stems` 可对照干声逐轨核查。[固定路数实测](docs/EVALUATION.md#三组匿名接话录音的跨分支复验)

### 声纹识别

查看或下载模型：

```bash
bvr models status
bvr models download
```

`bvr models download` 默认下载多轨分解与声纹识别所需全部模型；只需要原有声纹功能时使用 `bvr models download --voiceprint-only`。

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

使用默认 ERes2Net-Base 声纹库时，至少三人且录音估计信噪比达到 15 dB，`identify` 会再检查候选人在减去库内声纹均值后能否与其他人区分开。证据不足时返回 `ambiguous`，原始候选分数仍可在结果中查看。调用时指定阈值、设置个人或整库阈值、采用非默认模型阈值时，使用对应的原始余弦判定。[开放集逐句实测](docs/EVALUATION.md#干声查询中的库外误认)

对于原始语音各段都通过门控、语音帧电平起伏达到 15 dB 的整段录音，ERes2Net、双模型融合和 TitaNet 的默认配方还会复核注册样本。在至少三人的库中，若候选人有多份录音，至少一份须对查询给出足够的同人证据。缺少支持时返回 `unknown / insufficient_enrollment_support`，候选列表保留原始余弦。

英文声纹场景可显式选择在 VoxCeleb 上训练的 WeSpeaker ResNet34-LM。切换模型时使用对应模型的独立声纹库。也可用 `titanet_large` 注册英语朗读音频，再将该库用于音轨命名。[声纹模型、许可和预下载方式](docs/MODELS.md#声纹模型选择)

```bash
bvr enroll alice english_01.wav english_02.wav \
  --embedding-model wespeaker_en_r34_lm
bvr identify english_question.wav --embedding-model wespeaker_en_r34_lm
```

要用两个模型判断相似声线的归属，可以把注册人的原始录音重新注册到一个独立的融合声纹库。这里用两人的干声注册，再将该库用于混音分轨。缺少可靠身份依据的轨道可以保留匿名。

```bash
bvr enroll alice alice_01.wav alice_02.wav --embedding-model eres2net_wespeaker --gallery fused.sqlite3
bvr enroll bob bob_01.wav bob_02.wav --embedding-model eres2net_wespeaker --gallery fused.sqlite3
bvr identify question.wav --embedding-model eres2net_wespeaker --gallery fused.sqlite3
bvr decompose mix.wav --out project/ --gallery fused.sqlite3 --gallery-guided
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
- `multiple_speakers` 表示不同人声片段匹配到不同的已注册说话人。连续对白落在同一个 VAD 段时，BVR 也会检查该段首尾两个互不重叠的完整声纹窗口。两侧各自通过阈值和候选间隔要求后，`region_matches` 会给出两处证据的时间。同一段音频用于 `verify` 时，多人证据会阻止整段通过单人验证。
- `no_speech`：VAD 没有找到人声，或语义门控确认是音乐、动物声、环境声等非人声。
- `low_quality`：太短、太轻、削波、有效人声不足等。

## 降噪与杂音策略

默认 `denoise_mode=auto`。处理顺序如下：

1. Silero VAD 找出人声候选区。
2. AudioSet 标签模型检查原始候选区中的 Speech 概率，以及 Music、Animal、Noise 等干扰概率。
3. 原始人声证据不足 `min_raw_speech_evidence`（默认 0.15）时直接拒绝该区域，不启动降噪。
4. 原始片段已有足够 Speech、干扰低于 `high_interference_threshold` 时，直接使用原始人声提取嵌入。这一步很重要，较强的增强有时会改变说话人特征，因此不应无条件降噪。
5. 原始 Speech 足够但干扰较高时，尝试 GTCRN；增强后还需要再次通过 Speech 和残余干扰检查，否则回到原始片段或拒绝。
6. 有效片段先做响度和峰值归一化，并保留 2 秒固定窗口向量，用于质量检查、说话人一致性和逐区域匹配。
7. 如果有效人声占比不低于 40%、时长不超过 60 秒，并且窗口一致性检查通过，再提取整段上下文向量。通过增强门控的片段会按原位置和响度写回用于提取的波形。仅当所有原始区域本身也通过门控，且原声与增强声纹达到模型的同人阈值时，才等权融合两者。ERes2Net-Base 与 CAM++ 要求所有 VAD 区域都通过门控；英文 WeSpeaker 额外允许每个不超过 0.60 秒、合计不超过全部候选区时长 15% 的拒绝片段，避免混响尾音或短噪声误触发使整段录音退回短窗口。至少一个区域通过的要求不变，其他模型仍采用严格边界。否则继续使用门控后的窗口聚合，避免长音乐/噪声或远距离非人声片段稀释声纹。多文件注册先检查每段录音与其余录音的平均余弦，均达到模型默认同人阈值后，再按样本有效时长和质量聚合。可用 `EngineConfig(min_enrollment_sample_similarity=...)` 单独校准文件间门槛。

`bvr analyze` 的结果会显示每个区域的原始 Speech 概率、最终 Speech 概率、原始/残余干扰概率、是否启用降噪和拒绝原因。

可以通过配置调整保守程度：

- `--no-semantic`：关闭语义音效过滤，只依赖 VAD。这个模式会把更多纯音乐或动物声误当成人声，不建议用于自动注册。
- `--denoise off`：始终只使用原始人声；适合声纹模型在目标噪声下已足够稳健时。
- `--denoise always`：对通过原始人声证据门控的片段都尝试增强；增强后仍要满足质量条件。
- 新默认整段配方使用 `:gated-enhancement` 指纹。使用新配方请在新库重新注册。已有 `agg2` / `agg3` 库可在原配置下指定 `--legacy-raw-context`，Python 对应 `legacy_raw_context=True`。
- `--no-full-context-embedding`：关闭整段上下文嵌入，恢复 v0.3.0 的逐段固定窗口算法和声纹库指纹。v0.3.1 默认算法会拒绝直接打开 v0.3.0 声纹库，避免混用两种向量；请注册到新库，或评估期间显式使用该开关。
- `EngineConfig(full_context_max_rejected_ratio=..., full_context_max_rejected_region_seconds=...)`：同时设置两个值可覆盖整段上下文的拒绝片段容忍度。v0.5.0 的 WeSpeaker 默认使用 `0.15 / 0.60 s`，配方指纹升级为 `agg3`，旧英文声纹库需重新注册；打开严格策略的旧英文 `agg2` 库时，将两个值设为 `0` 并启用 `legacy_raw_context`。
- `EngineConfig(min_raw_speech_evidence=..., high_interference_threshold=..., residual_interference_threshold=...)`：用于在目标麦克风和噪声环境中调参。

## 默认阈值与校准

`match_threshold` 会按模型选择起点：ERes2Net-Base 为 `0.525`，CAM++ 为 `0.50`，WeSpeaker 英文 ResNet34-LM 为 `0.42`；`match_margin=0.05`。显式传入 `--threshold` 或 `EngineConfig(match_threshold=...)` 会覆盖预设。所有阈值都必须按真实麦克风、语言、距离和噪声环境重新校准。

已有使用整段上下文的旧版 CAM++ 声纹库可按以下方式读取。

```bash
bvr identify question.wav --embedding-model campplus --legacy-raw-context
bvr decompose input.wav --out project/ --voiceprint-model campplus --legacy-raw-context --gallery voices.sqlite3
```

已有多人声纹库时，可以逐人留出，估计库外人被库内任意身份接收的阈值。命令默认只输出结果。下面以英文库为例。

```bash
bvr profiles calibrate --gallery voices.sqlite3 --embedding-model wespeaker_en_r34_lm --target-far 0.05
bvr profiles calibrate --gallery voices.sqlite3 --embedding-model wespeaker_en_r34_lm --target-far 0.05 --apply
bvr profiles calibrate --gallery voices.sqlite3 --embedding-model wespeaker_en_r34_lm --reset
```

每人的注册录音与其他人的档案比对，取最高异人分。每人贡献一个分数。结果给出样本人数、在建议阈值下被接受的人数及阈值。应用后，调用时指定的阈值、个人阈值、整库校准值、模型默认值依次生效。目标 FAR 描述这批库内留出试验；请用独立录音检查实际误接受和拒真率。添加或替换档案后可以重新校准。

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

建议至少准备几十对同人和不同人样本，覆盖真实麦克风、距离、语速、环境噪声和常见背景音乐。`profiles threshold` 保存的是该说话人的阈值覆盖值；其他说话人继承整库校准值或模型默认阈值。

## 输入与隐私

- 通过 soundfile 支持常见 WAV、FLAC、OGG 等格式；M4A、MP4、WebM 等容器由随包安装的 PyAV（内置 FFmpeg）统一解码默认音轨，macOS、Linux、Windows 无需单独安装系统 `ffmpeg` 或平台工具。
- 多声道输入会混合为单声道，并统一重采样到 16 kHz。
- 默认最长处理 30 分钟音频；这是内存安全边界，不作为长音频流式处理接口。
- 声纹库保存会话生成的声纹聚合向量、嵌入维度、模型 ID/哈希和质量元数据，不保存原始音频，也不保存语音转写。
- 模型下载后推理不需要联网；`--offline` 或 `EngineConfig(auto_download=False)` 会禁止网络补下载。

## 边界

BVR 是多轨音频分解与声纹模块，不是完整的安全认证系统：

- 没有活体检测、防录音重放或完整的反合成语音模型。AudioSet 的 `Speech synthesizer` 只会作为提示记录，不能当作反欺骗结论。
- 重叠说话人通过 VoxLock 连续提取并相减；`--max-speakers` 控制最大轨数。极端重叠、相似声线或混响较重时可能拆分不足或产生额外低能量轨。
- 音乐伴奏与歌声由 Spleeter 分离；动物、环境噪声之间没有通用盲源分离模型，因此这些轨是背景残差上的高置信时间段切片，重叠事件仍保留在 `background.wav`。
- 说话与演唱在部分混合音中可能相互接近；此时以置信度、`speech.*` 与 `music.vocals` 的实际波形和人工复核为准。
- `possible_unresolved_speech_in_background` 会在背景帧仍具备足够响度和语音证据时告警；`possible_unresolved_vocal_activity_in_background` 表示还有未分类的 vocal 活动。`music_first_unresolved_overlap` 表示检测到真实重叠但常规分离残差超过 30%。
- `unresolved_overlap` 与 `ambiguous_speakers` 只用于标识证据不足的区间，不会创建额外语音轨或伪说话人类别；未知人数仍由带轮廓与证据门槛的聚类决定。
- 真实音乐视频可能只有交替说话而没有真正同时重叠。MP4 等视频容器会读取默认音频流并保留母带采样率与声道，视频画面不参与分析；macOS、Linux、Windows 使用同一解码链路。同时重叠说话人的能力仍需用带真实重叠标注的评测集单独验收。
- 清唱、极端低于信噪比边界的音乐混音和 VAD 完全漏掉的人声会被保守拒绝；这优先保证不把非人声污染写入声纹库。
- 阈值和语义过滤不替代实际部署评测。生产使用前应在目标设备和真实人群上校准。

更详细的设计与失败语义见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

