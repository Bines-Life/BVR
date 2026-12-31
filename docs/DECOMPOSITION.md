# 多轨分解

`bvr decompose INPUT --out PROJECT_DIR` 把混合音频转换成一个时间线项目和一组对齐 WAV。

## Python 传入 PCM

`Decomposer.decompose((samples, sample_rate), output_dir)` 与离线转写、声纹分析共用 PCM 读取规则。为限制重采样的内存开销，输入和目标采样率须为 1000 至 768000 Hz 的整数。NumPy 数组形状为 `(帧数,)` 或 `(帧数, 声道数)`，两维都必须非空。

- 浮点采样按归一化幅度解释。分析路径先按[声道与极性](#声道与极性)的规则下混，再限制到 `[-1, 1]`，母带逐声道限制到该范围。
- 有符号整数按数据类型满量程缩放，例如 `int16` 的 `8192` 对应 `0.25`。无符号整数先减去中点，例如 `uint8` 的 `128` 对应静音。请保留原 PCM 的位宽，16 位采样直接转存为 `int32` 会改变电平。
- 布尔、复数、空声道和非整数采样率会触发 `AudioLoadError`。传入已处理的 `AudioData` 时，`samples` 应为一维有限浮点数组，原始多声道信息无法恢复。来源时长可省略，指定时应与样本时长一致，允许原始和当前各一个采样点加 1 毫秒的取整误差。再次重采样时按来源时长向上取整确定总帧数，对末尾裁切或补零，避免多次取整累积偏移。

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

母带保留源音频的采样率和声道数；派生轨为单声道、与母带同采样率且总帧数相同。`timeline.json` 的顶层字段：

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 当前为 `bvr.timeline.v1` |
| `duration_ms` / `sample_rate` / `channels` | 母带时间轴属性 |
| `master_file` | 固定为 `master.wav` |
| `tracks` | 母带和全部派生轨道 |
| `warnings` | 未解决语音、模型失败等显式告警 |
| `models` | 实际参与轨道生成的模型 |
| `metadata` | 人数模式、阈值、门控配置、声纹库模型与路由信息 |

每条轨道包含 `track_id`、`kind`、`label`、`file`、`render_mode`、`clips`（`start_ms`、`end_ms`、`labels`、`confidence`）、可选身份字段、`rms_dbfs`、`peak_dbfs`、`models` 和 `notes`。

### 媒体音轨的时间零点与空档

对由 PyAV 解码的容器，以默认音轨的第一个有效解码采样为 0。母带、分轨和字幕都沿用这个零点，不用视频开头或容器总时长补头补尾。音频帧格式、布局和采样率稳定且与输出同采样率时，若相邻帧时间戳之间有明确空档，解码器会在所有声道补等长静音。小于等于一个时间刻度或一个采样点的抖动不补。多个空档从同一段起点累计计时。若后续帧持续回到原来的时钟，解码器会撤回多计的静音。若录制端逐包取整造成持续单向偏差，解码器会重新确定计时起点，避免长时间漂移抵消已确认的大空档。空档与时钟漂移、抖动同时出现时，边界仍可能有毫秒级误差，接近或短于一个解码帧的空档也可能与抖动混淆而被忽略。

时间戳缺失、时基改变、显著逆序或格式切换会中断计时，不跨断点猜测静音时长，也不删除重叠的采样。已解码为连续采样且没有时间戳空档的媒体无法据此恢复停顿。为防异常时间戳耗尽内存，每个输入累计补入的 float32 静音按原始全部声道和 16 kHz 单声道分析缓冲中较大者计算，最多 128 MiB，超限抛出 `AudioLoadError`。只在宿主需要对齐外部视频时，另行计入音轨相对视频的起始偏移。

### 声道与极性

分轨、离线 ASR、声纹分析和单声道监听通常取各声道算术平均。双声道文件或 PCM 数组若在整段解码后满足 `R = -L`，所有采样均有限且至少有一个非零采样，平均会使整段声音消失。此时统一采用左声道，等价于翻转右声道极性后再取平均。立体声监听仍使用原来的左右声道。

判定在削波前进行。只要一个采样相差一个最低有效位、仅局部反相、左右增益不同，或输入超过两个声道，就沿用常规下混。媒体容器中的高精度采样在转换为 float32 前检查。遇到中途改变采样率、布局、帧格式或无法核验的格式，也沿用常规下混。

离线 ASR 仅指定少量片段时，双声道 WAV 会先检查选段附近。发现差异即可排除反相，否则会分块核验全文件，避免同一录音随选段改变下混方式。空选段不触发这项扫描。

确认严格反相后，工程在 `warnings` 中记录 `inverted_stereo_using_left_channel`，并设置 `metadata.analysis_downmix = "mono_master_left"`。此时 `channels` 仍为 2，母带电平和派生轨重建以左声道为准。为避免整数量化破坏严格反相，只有这类工程的 `master.wav` 使用双声道 32 位 FLOAT，采样数据比常规的 24 位 PCM 多三分之一。GUI 打开工程时会同时核对这项记录和母带采样，旧工程保留原先的下混方式。

## 处理流程

1. **解码母带**并生成 16 kHz 分析单声道。WAV/FLAC/OGG 由 soundfile 读取，M4A/MP4/WebM 等容器由 PyAV 解码默认音频流。
2. **音乐优先路由**：检测到持续 music/singing 证据时，先用 Spleeter 分离 vocal 与伴奏；回混误差超过 15% 时退回常规路由。vocal 按活动边界分为 speech、vocal_music 和 unclassified；speech 使用活动边界并做有界局部伴奏投影。未知人数按话轮声纹聚类；检测到真实重叠时回退到常规分离。
   当音乐优先路由未接管时，先检查[持续底噪与独立话轮](#持续底噪与独立话轮)。确认没有重叠的录音可以直接按话轮分轨，其余录音进入下列常规分离步骤。
3. **说话人日志与人数估计**：默认使用 ERes2Net-Base 槽位嵌入，在 pyannote 10 秒窗口/1 秒步长上提取局部槽位。可靠独白槽位参与质心与人数选择，较短槽位在聚类后按余弦相似度重新归属。人数由谱特征值间隔产生候选，结合 AHC、谱聚类和加权轮廓选择；证据不足时回退单人。样本充足且平均嵌入存在明显公共方向时，人数仍由原始空间估计，再在去均值空间尝试同人数重划，只有轮廓分至少提升 0.03 且簇占比达标才采用，避免公共分量压缩说话人差异；原始空间判成单人时不会仅凭中心化结果拆成多人。`--num-speakers` 或 `--speaker-count-mode threshold` 可改用固定人数或旧阈值。
4. **常规分离路由**：可用 SepFormer-Libri3Mix 输出最多 3 路盲分离候选，再按日志人数、混合相关度与声纹独立性筛选，并用最小二乘恢复幅度。残差明显时继续运行 VoxLock 目标提取、残差锚点和盲剥离；长音频未知人数还会使用多尺度窗口分离。
5. **定向复核路由**：针对单声道漏人、误拆、回声、短对白、配乐串音、弱对白或真实会议等场景，BVR 会在原混音、活动区间、重建误差和声纹一致性上复核候选；只有通过验证的候选才替换原轨。立体声且声像稳定时，可额外利用左右声道电平差恢复重叠对白。
6. **声纹库命名与引导**：`--gallery` 按库内模型对最终音轨提取命名向量；多轨竞争同一姓名时，只有领先其他轨至少 `match_margin` 的唯一最高分轨获得姓名。`--gallery-guided` 进一步用注册声纹复核常规路由，支持双人补轨、双输入速率复核、相似声线归属、互补轨恢复与递归分离；采用结果会记录 `sepformer:gallery_*`、`gallery:peer_verified`、`gallery:peer_consensus` 或 `music_first:gallery_pair` 等路径。
7. **背景与事件分类**：对剩余背景用 AudioSet 按 2 秒窗口分类为 music、singing、animal、environment 和 unknown；`background = master - Σ speech.* - music.vocals`，`music.wav` 是伴奏平行视图。
8. **渲染与记录**：输出母带、全部轨道和 `timeline.json`，并记录实际路由、模型来源、告警和门控统计。

## 已确认单人录音

宿主已确认只有一位说话人、只需要语音与剩余背景时，可以显式关闭三种分轨模型。先准备本地模型，接着运行以下命令。输出目录应为新目录。

```bash
bvr decompose recording.wav --out solo --offline --single speech \
  --num-speakers 1 --no-diarization --no-target-extraction --no-blind-separation
bvr transcribe solo --offline
```

也可以通过 Python 一次生成工程和字幕。

```python
from bvr import BVRPipeline, DecompositionConfig

config = DecompositionConfig(
    auto_download=False,
    single="speech",
    num_speakers=1,
    enable_diarization=False,
    enable_target_extraction=False,
    enable_blind_speaker_separation=False,
)
result = BVRPipeline(config).process("recording.wav", "solo-asr")
```

仅设置 `max_speakers=1`、缺少可选模型或开启声纹库引导、连续分轨、拥挤对白复核、影视歌声复核或对白缺口恢复时，都不会启用这条路径。检测到语音后，`metadata.separation_route` 为 `silero:single_speaker`。未传声纹库时 `speaker_id` 留空。提供声纹库仍须匹配通过才能命名。

Silero 先检测语音活动。每段独立排查持续窄带噪声，被排除的片段保留在背景里。默认每条轨累计至少 0.6 秒，Python 处理短指令可设置 `min_speaker_track_seconds=0.3`，更短的声音仍可能被 VAD 滤掉。通过时长、电平和声纹分析后，每段两端最多保留 200 毫秒上下文，受 `diarization_boundary_padding_seconds` 限制。重叠的区间会合并，靠得近的语句在转写时可能共用一个识别窗口。没有通过检查的语音时，工程没有语音轨。

这里没有进行说话人数验证。未加载语义分类器时，轨道 `confidence=1.0` 表示通过候选筛选，不能当作身份或人数的概率。带有明显谐波的机械声、变速电机和歌声仍可能产生错误字幕，窄带语音亦可能漏检。多人、重叠对白和同时响起的背景声会留在同一段里。对来源不明的录音，建议保留默认自动分轨。

## 两人上限下的候选复核

设置 `max_speakers=2` 且自动估计为两人时，较长的低频残余有时会挤掉较短的发言。常规分轨会复核这种情况。恢复原候选要求两个原始说话人原型分别与两路人声匹配，首尾声纹稳定，而且被挤掉的一路能解释另一人之外至少四分之一的有效信号功率。

只有后补的 VoxLock 轨缺少原型支持、超过九成交流功率集中在 50 Hz 以下，并通过短窗、谐波和语音活动检查，才会替换。若短窗内基音和高次谐波都支持同一周期，则保留原轨，保护与主声同时出现的弱音节。检查用的滤波不改变导出的原候选波形。恢复轨的 `notes` 包含 `sepformer:residual_review`。普通声纹库仍在筛选之后匹配姓名。指定固定人数、启用声纹引导或连续分离、缺少语义模型时沿用原排序。人数上限仍可能使极轻、极短的第三人留在背景中。

## 配乐下的独立发言

当配乐盖过对白时，混音分类可能把一句话归到歌声轨，导致工程转写跳过它。默认 `single="all"` 的音乐优先路线会复核**唯一、时长 2 至 8 秒、与已有对白隔开**的疑似歌声段。仅在已观察到其他对白、没有检测到重叠时尝试。伴奏需单独解释音乐，人声整段及每个小窗都要明确像对白。此外，主发言的分析电平须达到 `min_track_rms_dbfs`，语音活动检测与两次不同偏移下的单人检测须共同覆盖至少 70% 的发言。两种声纹模型都要支持前后半段是同一人，且与已分组的每个发言都不同。

通过时将原歌声轨的音频转入一条 `speech` 轨，并标记 `soundtrack:verified_spoken_turn`。已有说话人的波形保持不变，回混只扣一次该发言。检测到演唱、身份不确定、指定人数、使用声纹库、关闭身份复核或缺少本地双声纹模型时，沿用原分类。此规则不处理同时说唱、极短插话或已有说话人的回归，模型仍可能混淆说话与演唱。

## 被误判为伴奏的带回声对白

短录音里有时只有一个窗口报出歌唱，同一窗口的语音得分还更高。若先分人声和伴奏，一位发言人可能被分到伴奏而漏掉字幕。默认 `single="all"` 对 3 至 8 秒、只有一条连续对白的单声道录音做一次复核。原混音各窗的音乐分数须低于 0.25，整段明确为语音，伴奏估计也要能检出对白。已有独立歌声、其他配乐修复、未解决的重叠或使用声纹库时跳过。

默认自动估计人数。若调用方明确知道只有两人，可设置 `num_speakers=2`，同时保留 `speaker_count_mode="adaptive"` 和 `identity_review="auto"`。该配置仍由原生后端聚类。复核直接读取本地分段模型的逐帧活动，不使用强制聚类得出的两人标签作为证据。额外的声纹和宽带验证只使用本地模型。指定其他人数时跳过。

本地 ConvTasNet 两人模型与三个不同起点的 SepFormer 估计需能逐人配对，并在同一人上测得延迟和方向一致的反射。去回声只用于复核语音内容和活动。原混音的两人活动、两套估计中各路的单人活动及两路输出的语音检测须在相同采样上覆盖至少 35% 的录音，且前后半段各至少覆盖 20%。两种声纹模型复核前后半段，逐段核对旧对白和伴奏与新轨的波形。交付时保留反射声，按宽带估计的总和校准两路输出，并检查短窗内有没有被留在背景里的可听内容。

通过后 `metadata.separation_route` 标为 `sepformer:reflected_dialogue`，工程保留两条对白和背景残差，取消此前的伴奏视图。证据不足或缺少可选模型时保留原结果。短促插话、很轻的第三人或局部弱配乐仍可能夹在对白里。重采样和首尾静音也可能改变判定。

## 配乐中持续重叠的两人对白

有时两人几乎同时开口，按时间聚类会把同一次对话切成多个连续话轮。默认全轨模式会在局部修复未成功时复核 3 至 8 秒的单声道输入。只考虑两到六段首尾相接的发言，已有明确歌声、未分类人声、指定人数或使用声纹库时不启用。

原混音和分离出的人声都要在相同时间检出两人，且整段未观察到第三个说话人。两条候选对白在这些时间各自只能有一人发声。两次不同偏移下，这四组检测共同支持的时间须占整段至少 40%。SepFormer 的多个窗口位置与本地 ConvTasNet 要对两条人声、伴奏逐一达成一致。还要逐窗排除演唱，逐段核对旧发言的声纹和波形能否由新轨解释。新对白片段合起来须覆盖全部旧发言。每隔 20 毫秒在 80 毫秒的短窗中复核一次，防止旧轨中可听的词在两路新对白中同时消失。证据不足或本地缺模型时保留原结果。通过后在对白轨标记 `sepformer:continuous_music_overlap`。此时 `metadata.music_first_verified_overlap_intervals` 记录整段替换范围，个人的实际发言时间仍看各轨 `clips`。伴奏仍为平行视图。轻声、短插话及相似声纹仍可能漏检。

## 配乐中仍有未拆净的对白

3–8 秒单声道配乐片段若只有一条连续对白，默认配置会检查是否有两位主讲同时发声。原混音、去伴奏人声和旧对白的两次局部说话人检测需在同一时间支持重叠。三个偏移的 SepFormer 和本地 ConvTasNet 还要对两位主讲及伴奏分别达成一致，并通过语音、演唱、声纹和短窗波形检查。原对白区间内，分出的两轨相加应保留旧对白波形。两条轨的时间范围都限制在原对白区间。区间外的漏词仍留在背景。

通过后，`metadata.separation_route` 为 `music_first:partial_dialogue`，原有伴奏视图保留。按个人 `clips` 取实际输出范围。工程同时写入 `metadata.music_first_unresolved_overlap=true` 和 `possible_unresolved_overlap` 告警，表示两条轨里或背景中仍可能留有其他发言，不能据此判定只有两人。缺模型或证据不足时保留原轨。很短的首尾静音、音量变化或重采样都可能影响这项复核。

## 持续底噪与独立话轮

- **持续底噪**。默认 `all` 和 `speech` 模式按短块估计各频点的底噪。检测到持续宽带噪声后才加载 GTCRN。模型提供软掩码，输出保留原始相位，并限制高于噪声底的语音频点受到的衰减。相邻块交叉淡化。离线缺少模型、增强后没有语音证据或改动过大时保留原始输入。连续盲分离和声纹库引导跳过这一步。
- **轮流发言**。默认自适应人数且未指定身份时，检测停顿、复查多人同时活动，并用 ERes2Net-Base 和 WeSpeaker R34-LM 分组。降噪时按同一边界提取原音与增强声纹。边界靠近低能量停顿，邻接片段不重复使用同一段波形。详见[分组与复核](SPEAKER_IDENTITY_REVIEW.md)。
- **重叠发言**。SepFormer 使用原始混音。长音频按相邻块的共同波形对齐输出次序，无法可靠配对时保留原序。单声道补轨要求多次错位分离得到一致的额外波形，同时排除串音、相同声纹和延时反射。常规补轨标记为 `sepformer:overlap_complement`。短录音中，若主轨之外还有背景干扰，BVR 会用本地 ConvTasNet 交叉验证较弱的语音，并检查两次分段检出的重叠是否对应同一时段。通过的新增轨标记为 `convtasnet:verified_overlap`，原主轨保持不变。处理完漏人后，至多 8 秒的两至三轨录音可按已有频谱分摊增强差额，只修改已确认的发言区间。无法解释的残差过大时放弃修复。
- **带回声的交替对话**。若深停顿把录音分成 2 至 8 段短发言，BVR 会尝试为每段单独估计稳定的反射。只有去反射后的分段与错位盲分离都支持单人发言，并且原声与去反射后各半段的声纹分组一致，才按话轮保留原声。此时轨道来源含 `diarization:verified_echo_turns`。反射只在验证时去除。缺少 SepFormer、启用声纹库或证据不足时沿用常规分离。
- **明确指定两人**。在 `all` 或 `speech` 模式下，`num_speakers=2` 搭配默认自适应策略与 `identity_review="auto"` 时，也会对 4 至 64 秒的原声检查上述反射。只有原始分段提示重叠，每段又都能验证稳定反射，才继续核对。BVR 在聚类前读取活动。去反射后，两个时间偏移下每段都必须只有一个说话人，且两次检测的共同发音区间至少覆盖半段。两套声纹模型必须分别将原声话轮和去反射后的半轮归为同样的两人。
  - 若三个分离起点在同一短窗内都检出足够强的独立插话，BVR 会放弃按话轮裁切。BVR 还会以 10 毫秒为单位检查未分配的开头、间隙和结尾。若其中任一帧达到最小成轨电平，或不低于全段第 90 百分位帧功率减去 30 dB 的电平，则保留原分离流程及其告警。
  - 这项复核仅使用本地模型，可能增加分离耗时。已采用降噪波形、其他指定人数或禁用相关模型时不做这项复核。很轻的插话仍可能混在主讲人的轨道里，转写也可能漏掉这些词。
- **工程记录**。`metadata.background_reduction_applied` 标明最终候选是否采用了降噪结果。`metadata.separation_route` 为 `diarization:solo_turns` 时表示按独立话轮分轨。极短插话、持续混响、多人同时轻声发言仍可能漏分或错并，建议对照母带和背景试听。

## 轨道事实与估计

`render_mode` 区分可追溯输出和模型估计：

- `separated_stem`：经 SepFormer、VoxLock、Spleeter 或 GTCRN 等模型处理的输出。
- `residual_mix`：`master - Σ speech.* - music.vocals` 的完整背景残差。
- `region_slice`：原声中的独立话轮，或背景中的动物、环境、警报等时间段切片。
- `original_master`：未改写的解码母带。

背景在母带采样率上计算。默认 `all` 从[单声道参考](#声道与极性)中扣除实际导出的语音和歌声。`speech` 只扣语音。`music.wav` 和事件切片是平行视图，回混时无需再加。若独立背景峰值超过满幅，写出浮点 WAV 以保留反相抵消所需的幅度。常规 PCM 轨的量化会产生微小的重建误差。即使各轨之和准确，背景里也可能残留未能分离的人声。

### 独立混音轨（remix）

`bvr decompose INPUT --single remix --out PROJECT_DIR` 导出可直接相加的对白（可有多位说话人）、歌声、器乐和剩余背景。需要 `bvr[sepformer]` 的 PyTorch 和 BandIt v2 影视模型；离线部署可先执行 `bvr models download --cinematic-vocals`（此外需要常规分轨模型）。GUI 的“处理配置”中可选择“独立混音轨”。默认 `all` 和旧工程的播放方式不变。

算法保留原有的对白和歌声候选，对已有伴奏再过一次影视模型的音乐头，降低其中的非音乐成分，再在已扣除对白/歌声的信号上进行有界时频投影。分块带上下文并交叉淡化；不会把简单的时间切片导出为独立音乐轨。证据不足可以不出歌声/伴奏，不补造声源。`background` 是扣除实际输出后的剩余，而非保证干净的环境声；漏分的人声、音乐和分析带宽以外的内容仍可能留在里面。

新工程在 `metadata.remix_track_ids` 中显式列出参与混音的轨道（不含母带），同一段音频只在总和里计入一次。混音目标是**原采样率上的单声道参考**。通常取母带各声道均值，严格反相双声道则取左声道并设置 `metadata.remix_target = "mono_master_left"`。派生轨为 FLOAT WAV，允许瞬时超过 0 dBFS 以避免逐轨削波破坏相加关系。`background` 在母带采样率计算，保留未分配频段与直流。验收时既要检查总和，也要用独立参考验证静音某一轨后目标声是否真的被去除。

复跑对照：`python benchmarks/independent_stems.py SOURCES MODELS NEW_OUTPUT` 在同一版本、同一组权重上分别运行 `all` 和 `remix`，保存每个真实导出的 WAV 与 `scores.json`。`SOURCES` 是 `mandarin_soundtracks.py --extra-pairs` 准备的素材目录。加 `--field-recordings /path/to/ESC-50/audio` 可改跑三段实录环境声控制；脚本固定文件及哈希，不自动下载录音。分数包含逐源 SI-SDR、跨轨投影系数和重建误差；缺轨记录为 null，不是零误差。

### 分阶段计时与 Apple GPU

Apple Silicon 上可在 GUI「处理配置」勾选「Apple GPU 加速多人分轨（MPS）」，或执行 `bvr decompose INPUT --out PROJECT_DIR --single remix --separator-device mps`。仅 SepFormer 使用 GPU；声纹、标签器、BandIt 和 ASR 的设备不变。不减少滑窗、不改人数、不关闭复核。CPU 仍是默认值，适合不支持 MPS 的环境或需要沿用原数值路径的回归。选择 MPS 而设备不可用或盲分离前端启动失败时会报错，不以跳过盲分离代替加速。

`timeline.json` 的 `metadata.stage_seconds` 分别记录音频准备、语音分轨、身份复核、背景/混音、WAV 写出耗时。计时从 `decompose()` 开始，不含构造引擎加载模型、最后写清单或另行运行的 ASR。复测可用 `python benchmarks/decompose_speed.py AUDIO MODELS NEW_OUTPUT --device cpu`，再用同一文件、同一线程数和新目录将 `cpu` 换为 `mps`；脚本另记模型初始化和整体墙钟时间。异设备浮点结果可能略有不同，应同时比较每轨波形、片段边界和声纹决策。

离线工程转写遇到带 clips 的稀疏 WAV 时，仅解码标注附近并保留重采样的滤波上下文；短轨、密集轨和普通媒体使用原路径。`python benchmarks/sparse_asr_speed.py PROJECT MODELS` 可在不写字幕的情况下交替比较全读和稀疏读，核对文字和时间戳。

#### 实测：多人对白和配乐混合的视频

同一台 Apple Silicon Mac，使用离线模型，启用 `remix` 和双模型身份复核。下表区分初始化口径；未运行的组合不从片段外推。

| 对照 | 旧版 CPU（57c55ef） | 新版 CPU | 新版 MPS |
| --- | ---: | ---: | ---: |
| 完整 299.166 秒视频，分轨、混音、写 WAV（不含引擎初始化和 ASR） | 1240.119 s | 未重跑 | 570.847 s |
| 同片开头 42 秒，含引擎初始化，2 线程 | 141.338 s | 133.477 s | 57.652 s |

整片旧值来自同素材、同配置的历史导出；42 秒的新版 CPU/MPS 对照串行运行，每种一次。短片纯 CPU 少用 5.6%，不能据此推断所有文件；短片背景阶段约 16 秒，切换 MPS 并没有缩短它。整片 MPS 下，语音分轨 374.15 秒、身份复核 2.10 秒、背景/混音 190.31 秒。整片仍为六条对白：02 合并 05，其余编号不变；母带逐样本相同，各轨的片段边界一致，派生轨相对 L2 差异最大 0.0552%。这不是所有波形都逐位相同，也不是对未知输入的质量保证。

另以 5 个有独立参考轨的双人、三人中英重叠混音比较 SepFormer 前端，逐说话人 SI-SDR 改善量在 CPU/MPS 间最大差约 0.000025 dB（不是整条流水线的评分）。在六条原视频对白轨上，另用同一个已加载的 SenseVoice 交替执行全读、稀疏、稀疏、全读：均值 2.736 → 2.391 秒，65 条字幕的文字和时间戳一致。字幕耗时不计入表内分轨数据。

## 关键选项

| 选项 | 说明 |
| --- | --- |
| `--identity-review auto\|on\|off` | 独立话轮分组与末端匿名轨复核，默认复用缓存的双模型。[阈值、评测与边界](SPEAKER_IDENTITY_REVIEW.md) |
| `--num-speakers N` | 已知人数，约束日志聚类数 |
| `--max-speakers N` | 最大提取轨数，默认 8 |
| `--no-background-reduction` | 禁用宽带底噪估计和增强，不影响背景导出 |
| `--speaker-count-mode adaptive\|threshold` | 默认自适应估计；`threshold` 使用旧的固定阈值聚类 |
| `--min-speaker-eigengap` | 谱间隔接受多人的绝对门槛，默认 `0.01` |
| `--diarization-boundary-padding` | 日志边界向空白扩展的秒数，默认 `0.25`，设为 `0` 关闭 |
| `--diarization-batch-size N` | adaptive 日志分段模型每次推理的窗口数，默认 `1`；增大可提速但占用更多内存 |
| `--gallery-guided` | 用声纹库复核并恢复常规路由漏掉的说话人轨；需要 SepFormer |
| `--continuous-sepformer-stems` | 保留 SepFormer 完整连续 stem，不做 VAD/串音遮罩，适合混响/噪声 |
| `--refine-crowded-speech` | 短单声道对白仍混有多人时，额外搜索并核验四至五人 |
| `--recover-dialogue-gaps` | 实验性复核：从背景补回已有说话人轨上可验证的有声音节 |
| `--cinematic-vocals` | 复核配乐中被对白盖住的歌声（需可选模型） |
| `--no-extraction-consistency` / `--no-crosstalk-gating` | 分别关闭一致性检查和串音门控 |
| `--no-music` | 设置 `enable_music_separation=False`，禁用音乐优先路线及伴奏、歌声轨。仍可导出动物与环境事件轨 |
| `--no-events` | 设置 `enable_event_tracks=False`，关闭动物与环境事件轨。音乐分离、歌声判定和背景片段的分类标签仍可用 |

音乐分离和事件轨共用 AudioSet 标签模型。仅关闭事件轨时，旧版离线缓存可能缺少此模型，可先运行 `bvr models download`。两项都关闭或指定 `--single speech` 时，分轨无需 AudioSet、Spleeter 及影视音乐模型。关闭任一轨道类型都不会静音母带。

`--single vocal` 支持 `--no-events`，只有检测到歌声且成功取得分离波形时才会写出 `music.vocals`，否则仅保留母带。它不能与 `--no-music` 一起使用。`--single remix` 仍要求同时开启两项。Python 的 `DecompositionConfig` 对相同组合执行相同校验。从已有 `speech` 配置切换到 `vocal` 时，请使用 `dataclasses.replace(cfg, single="vocal", enable_music_separation=True)` 恢复音乐分离。

## Python 配置

`DecompositionConfig` 在加载模型或写入工程前校验参数。所有开关仅接受 Python `bool` 或 NumPy `bool_` 标量。环境变量中的 `"False"` 是字符串，宿主应先把它明确解析为 `False`。直接传入字符串或数字 `0`、`1` 会抛出 `TypeError`。请特别检查允许下载模型的 `auto_download` 和允许更新已有工程的 `overwrite`。

线程数、人数及分段批量大小使用整数，支持 NumPy 整数，最大为 `2**31 - 1`。`num_speakers=-1` 仍表示自动判断。时长、阈值与电平须为有限实数，可继续使用负 dB 值。分段时长 `min_duration_on` 必须大于零，`min_duration_off` 与 `fade_ms` 可为零。无效数值会抛出 `ValueError`。有效标量统一转换为 Python 原生值。

## 质量与边界

- `possible_unresolved_speech_in_background` 表示背景中可能还有未分离的说话声。建议先试听背景轨，再检查人数限制和分离设置。完整工程在常规候选筛选中淘汰了部分语音轨时，如果原残差未触发此提示，且未走音乐优先路线、未输出独立歌声轨，会用已有标签模型复核实际导出的背景。复核沿用混音增益，在原始电平不低于 −55 dBFS、语音概率至少 0.65 且与最高非语音类别的分差大于 0.10 的时间格中累计证据。两轮判断均按有效采样点计时，多个不连续时间格恰好达到时长门槛也会提示。复核累计达到 1.5 秒和单轨最短时长两者中的较大值即停止。复核只补充提示，保留原来的分轨、事件和字幕。提示不能用来推断遗漏人数。
- `music_first_unresolved_overlap`：配乐分离检测到真实重叠，但未能充分解释目标 vocal。
- `extraction_cluster_mismatch:N` / `crosstalk_gate_fallbacks:N`：定向提取与匿名原型不一致，或串音门控因可能过度删减而保守回退的次数。
- `ambiguous_speaker_identities:N`：声纹库最高分候选虽过阈值，但领先第二候选不足 `match_margin`，轨道保留匿名编号。
- `sepformer:voiceprint_recovery`：常规路由对相关性偏低或超出初步人数的候选做首尾声纹复核后恢复的语音轨。
- `music_first_separation_failed:*` 表示音乐优先路线的预分离失败，已切换至常规语音分轨。背景阶段有足够证据时仍可重新分离音乐。
- `music_separation_failed:*` 表示背景阶段的音乐分离失败。本次没有伴奏和歌声轨，相关音频留在背景残差中。动物与环境事件仍可按区域导出。
- 当前为批处理设计，长时间音频会全部载入内存。
- `music.vocals` 与 `speech.*` 在说话、说唱、清唱边界附近可能接近；局部伴奏投影不能保证任意混音无串音。
- 真实音乐视频若只有交替说话，不能替代同时重叠说话人的分离评测。

---

相关文档：[快速开始](QUICKSTART.md) · [接入其他系统](INTEGRATION.md) · [架构与关键不变量](ARCHITECTURE.md) · [基准评测](EVALUATION.md) · [外部模型](MODELS.md) · [文档索引](README.md)
