# BVR 基准评测

小型集成测试只证明链路和指标代码工作，不能替代公开基准结果。以下命令用于在目标数据上复测；表中的历史数字来自确定性子集，不代表全量榜单成绩。

最新的[人声分轨与背景还原实测](SPEECH_SEPARATION_RESULTS.md)对比了 66 段中英文录音的实际导出，涵盖相似声线、重叠发言、带噪人声和母带重建。

`evaluate stems`、`separation`、`speaker` 和 `diarization` 的 `--out` 只创建新报告。省略时仅打印结果。已有文件、符号链接和目录均会被拒绝，重复评测请更换文件名。新建报告要求目标文件系统支持硬链接。只有带版本标识的 `evaluate asr` 报告支持原位更新，条件见下文。

## 1. 分离任务：带干净参考轨

```bash
bvr evaluate separation \
  --librimix-root /data/LibriMix \
  --subset test --mode min --limit 100 \
  --out reports/librimix-min.json
```

自定义 JSONL 清单：

```json
{"id":"case-001","mixture":"mix.wav","references":["s1.wav","s2.wav"],"overlap_ratio":0.4,"snr_db":0}
```

```bash
bvr evaluate separation --manifest cases.jsonl --out reports/custom.json
```

评测器计算排列不变的 SI-SDR、相对混合音的 SI-SDRi，并把每条估计轨投影到全部干净参考轨，输出平均/最差串音 `cross_talk_db` / `worst_cross_talk_db`（越低越干净）。安装 `fast-bss-eval`、`pesq`、`pystoi` 后同时输出 PESQ 和 STOI。评测时关闭音乐/环境轨，只验证说话人提取轨。

已知有两位或三位说话人时，还可以用固定路数的 WSJ0-Mix 模型直接导出匿名分轨，再用干声核查：

```bash
bvr evaluate wsj0mix three-voices.wav anonymous-project --sources 3
bvr evaluate stems anonymous-project --references ref0.wav ref1.wav ref2.wav
```

`evaluate stems` 可检查已导出工程中的漏轨、拆轨、换轨以及整段一对一 SI-SDR。

## 2. 声纹 trial 评测

支持 VoxCeleb 空白分隔 trial 列表 `file1 file2 label`，也支持 CSV/JSONL 清单：

```bash
bvr evaluate speaker trials.txt \
  --root /data/VoxCeleb1 \
  --p-target 0.01 \
  --out reports/vox1-o.json
```

清单使用 UTF-8，允许 BOM、空行和首个非空字符为 `#` 的注释行。在 `bvr evaluate speaker` 中，相对音频路径按 `--root` 解析，省略时使用当前工作目录。每条记录包含两个音频文件和一个同人标签。

- **空白分隔**支持 `a.wav b.wav 1` 或 VoxCeleb 的 `1 a.wav b.wav`。仅 `0` 和 `1` 能放在首列。如果首尾都可能是标签，或路径含空白，请改用 CSV。
- **CSV** 为三列，可无表头。表头须同时匹配 `left,right`、`a,b`、`file1,file2` 或 `file_a,file_b` 及第三列 `same` 或 `label`。路径首尾空白属于文件名。含逗号、空白或换行的文件名请加双引号，例如 `"甲,上.wav",乙.wav,0`。
- **JSONL** 每行一个对象，例如 `{"left":"甲.wav","right":"乙.wav","same":false}`。同人标签取自 `same`。允许附加元数据，重复字段会报错。

同人标签可用 `1`、`true`、`yes`、`same`、`target`。不同人可用 `0`、`false`、`no`、`different`、`nontarget`、`non-target`。文本标签忽略大小写和首尾空白。SDK 和 JSONL 也接受布尔值以及精确等于 0 或 1 的数值。未知标签、缺少必需字段以及 CSV 或空白分隔清单列数错误均会报错并给出行号。`--limit N` 只解析前 N 条记录，N 须为正整数。

单独校准阈值可运行 `bvr calibrate pairs.csv --target-far 0.01`。校准清单须有 `file_a`、`file_b` 和 `same` 三个列名，可以重排列顺序、添加具名列。列名不能重复，每条记录的列数须与表头一致。同人标签沿用上述约定。相对录音路径以 CSV 实际所在目录为准，若清单本身是符号链接，使用链接目标所在目录。

两条命令加载模型前都会检查选中的配对记录和录音路径。清单和录音须为可读取的普通文件，合法的文件别名可以使用。`--allow-rejections` 仅在评测时跳过未通过质量检查的录音，清单格式错误或路径不可达仍会中止评测。

`compute_calibration` 和 `min_dcf` 的分数与标签须为等长的一维序列或迭代器，含同人和不同人两类。每个分数须为有限实数，布尔值不能当分数。校准目标 `target_far` 可取 0 到 1。`min_dcf` 要求 `0 < p_target <= 1`，两种误判代价均为非负有限实数。评测按双精度计算。若非零输入或最小非零加权错误率会被舍入为零，程序会报告数值范围错误。若命令行的校准目标或同人先验因舍入而变成 0 或 1，请使用可区分的概率值。

输出 AUC、EER、EER 阈值和归一化 minDCF。官方 Vox1-O/E/H 使用对应 trial 列表；中文场景应增加 CN-Celeb trial。

声纹库相关能力还包括：

- 默认 ERes2Net-Base 声纹库的库内中心化复核，以及多文件注册时的样本一致性检查。
- `bvr profiles calibrate --target-far 0.05 --apply`：用留一说话人试验校准整库阈值。
- `--gallery-guided`：用注册声纹复核常规分轨，支持双人补轨、双输入速率复核、相似声线归属、互补轨恢复与递归分离；相关结果按双人/三人/四五人混音、跨麦克风和双模型库等场景分别验收。
- 可选声纹库模型：`eres2net_wespeaker` 双模型融合库、`titanet_large` 英文朗读声纹库。

## 3. 说话人日志：DER / JER

```bash
bvr decompose meeting.wav --out project/
bvr evaluate diarization \
  --reference meeting.rttm \
  --timeline project/timeline.json \
  --collar 0.25 \
  --out reports/meeting-der.json
```

也可直接比较两个 RTTM：`--hypothesis system.rttm`。报告除 DER、JER、miss、false alarm、confusion 外，还包含 `speaker_count_error`、`speaker_count_exact`、`track_purity` 和 `track_completeness`。AMI、VoxConverse、AISHELL-4、AliMeeting 应按各自约定的 collar 运行。

## 无参考说话人分离的核心验收口径

1. **人数与聚类划分**：预测人数是否等于参考人数、混淆时长、JER、`track_purity` 与 `track_completeness`。
2. **声纹簇质量**：`eigengap`、`candidate_speaker_counts`、加权轮廓 `silhouette` 与 AHC/谱划分的 `alternative_scores`，用于诊断。
3. **提取与聚类一致性**：`extraction_cluster_mismatch:N`、`crosstalk_gate_fallbacks:N`、`cluster_similarity`、`competitor_similarity`。
4. **最终轨道串音**：`cross_talk_db`、`worst_cross_talk_db` 与 SI-SDRi 同时报告，避免通过过度删减压低串音却损失目标语音。

建议按 0%、20%、50%、100% 重叠率、2–6 位说话人、相似声线、混响和背景噪声分层报告，并把“人数完全正确”和“最差轨串音”作为硬门槛。

## 4. 噪声和混响曲线

用 `bvr.evaluation.mix_at_snr(target, interference, snr_db)` 生成指定 SNR 的测试混合。MUSAN 用于音乐/噪声/babble，RIRS_NOISES 用于混响扫描。`load_room_response` 读取单个声道并归一为单位 RMS，`apply_room_response` 做保留完整混响尾部的卷积。

`evaluate speaker --room-responses DIR` 对排序后的唯一语音循环施加目录内 RIR，并经过完整 BVR 门控链路：

```bash
bvr evaluate speaker trials.txt --root /data/MiniVoxCeleb1 \
  --room-responses rirs/short --embedding-model wespeaker_en_r34_lm \
  --allow-rejections --offline --models-dir /path/to/models \
  --out reports/reverb-product.json
```

完整链路遇到门控拒绝时默认报错；`--allow-rejections` 会跳过不可用语音及涉及它们的 trial，并在 JSON 的 `coverage` 中记录逐文件覆盖率、被拒原因和保留 trial 数。

## 5. 分轨转写的字错率与词错率

`bvr evaluate asr` 直接比较已有字幕与同一段录音的逐人参考文本。评测时无需加载模型。`--out` 可以新建文件或更新同版本的 BVR 转写评测报告，遇到符号链接、输入文件或其他文件会拒绝覆盖。新建报告需文件系统支持硬链接，更新已有报告时请保证单写者。参考文件 `refs.json` 是每位说话人的 ID 到该人按时间顺序说出的全部文字的映射。

```json
{"alice": "早上好，今天几点出发？", "bob": "Let's go at nine."}
```

```bash
bvr transcribe meeting/ --offline --no-itn
bvr evaluate asr --reference refs.json --hypothesis meeting/ --out errors.json --json
```

`--hypothesis` 也可指向 `timeline.asr.json` 或单音频 `bvr transcribe input.wav --json` 的输出文件。单人录音的参考文件只需一项。Python 宿主可以直接传入结果字典。

```python
from bvr.evaluation import transcript_metrics, transcript_tracks

scores = transcript_metrics({"A": "你好"}, transcript_tracks(result), unit="char")
print(scores.errors, scores.reference_units, scores.error_rate)
```

- 工程只取 `kind=speech` 的轨。每轨按 `start_ms` 稳定排序，用空格连接字幕。缺少 `utterances` 的语音轨会报错，已转写但为空的轨正常计分。
- 默认 `--unit mixed` 沿用 BVR-Dialogue-46 的切分规则，中日韩文字按字，连续的其他字母和数字按词，保留字母数字间的撇号。选 `char` 按单个字母或数字计分（cpCER），选 `word` 按连续字母数字计分（cpWER，适用于有词界的文本）。各模式都使用 Unicode NFKC 与大小写折叠，忽略其他标点。数字写法不互换，建议参考文本和识别输出使用相同的 ITN 设置。
- 默认在全段做一次最小总代价的一一匹配。多余轨的文字全部算插入，漏轨的文字全部算删除。编辑总数有并列时，配对与每对的编辑路径都优先选替换较少的方案。报告给出配对、替换数 S、删除数 D、插入数 I 和参考总长度 N，不输出原文。
- `error_rate` 为 (S + D + I) / N，可超过 100%。参考无计分单位时 JSON 返回 `null`，保留插入数。汇总多段录音时用总错误数除以参考总长度。
- 默认配对对整条轨道换号不敏感。整段说话人标签互换也可能得到零错误，此处只用起始时间排序，字幕是否超出母带及时间偏移需另行核查。建议同时检查轨道人数和 DER。长文本的编辑距离计算量随两侧单位数的乘积增长。

### 固定说话人与字幕轨的对应关系

当宿主已知说话人身份，或已独立按整轨波形为参考声源匹配输出轨时，可以用同一份配对核查字幕是否交给正确的人。下面两人说的内容都识别对了，但给错了人。按文本最优配对会得到零错误，指定配对能检出两处替换。

```python
from bvr.evaluation import transcript_metrics

reference = {"alice": "早", "bob": "晚"}
hypothesis = {"speech.speaker_01": "晚", "speech.speaker_02": "早"}
assignment = {"alice": "speech.speaker_01", "bob": "speech.speaker_02"}
score = transcript_metrics(reference, hypothesis, assignment=assignment)
assert (score.substitutions, score.reference_units) == (2, 2)
```

命令行用 `--assignment` 指定一个 JSON 文件。配对、参考和转写的 JSON 都要保存在普通文件中，`--hypothesis` 也接受含 `timeline.asr.json` 的工程目录。文件内容与上例的 `assignment` 字典相同，值应与转写结果里的 `track_id` 完全一致。参考与轨道的 ID 均须是已有的非空字符串，每条轨最多分给一人。文件内有重复键、多个参考指定同一轨、出现未知 ID 或使用 `null` 都会报错。

```bash
bvr evaluate asr --reference refs.json --hypothesis meeting/ --assignment assignment.json --unit mixed --json
```

指定配对后，只比较明确关联的文本。未关联的参考文字全计删除，未关联的转写文字全计插入。传入 `{}` 会把两边所有文字分别计入删除和插入。省略选项或向 Python 传入 `assignment=None` 时才按文本自动配对。固定配对的错误率也包含归属错误，不能当作最优换序的 cpCER 或 cpWER。两种方法都不核对单词发音时刻，重名或相同文本仍需单独核验。

`TranscriptMetrics.assignment_mode` 分别为 `optimal` 和 `fixed`。默认生成的 `bvr.asr-metrics.v1` JSON 字段保持原样，固定配对报告额外包含 `"assignment_mode": "fixed"`。两种报告都可用 `--out` 原位更新。需要并排比较时请分别保存。

## 6. 从盲分轨工程复跑本地 ASR

在仓库根目录运行。每次使用一套已准备好的 [BVR-Turns](../benchmarks/bvr_turns/) 或 [BVR-Dialogue-46](../benchmarks/bvr_dialogue_46/) 数据，根目录内有 `manifest.json` 和 `cases/`。先按[集成指南](INTEGRATION.md)准备分轨及 ASR 模型，评测时只读本地模型。下列命令的第一步会生成 `projects/<ID>/`，已有同一版本的完整盲分轨工程时可跳过。

```bash
ROOT=/data/bvr-dialogue-46
MODELS="$HOME/.cache/bvr/models"
python -m benchmarks.bvr_dialogue_46.separate "$ROOT" "$MODELS" --workers 3 --threads 2
python -m benchmarks.project_asr "$ROOT" "$MODELS" > raw.json
python -m benchmarks.project_asr "$ROOT" "$MODELS" --itn > itn.json
```

评分只向标准输出写 JSON，不更新工程或 `timeline.asr.json`。如需保存，重定向到工程外的新文件。使用默认全轨模式，禁止把已知人数或声纹库用于盲分轨。评测会校验分轨记录、混音哈希、参考回混、母带与输出长度、时间戳及清单中每个工程的完整性。混用不同分轨提交或参数会报错。切换版本时使用新的输出目录，保留相同的输入和清单。处理期间请勿修改文件。

分轨命令在 `run.json` 的 `outputs` 中记录 `timeline.json` 和各音轨的 SHA-256。命中缓存或评测时都会复核，允许另行生成字幕。若重做了某个工程，请在新目录按同一提交复跑整套盲分轨。旧版没有输出校验值的工程可在评分命令加 `--allow-legacy`，报告会标注 `outputs_verified=false`。此选项不会跳过已记录但校验失败的文件，也不能混用新旧工程。校验值用于发现意外改动，无法证明原始记录的真实性。

- `audio` 给出非空对白轨人数、全员达到 8 dB 的条数、回混误差等。音频和文本分别做全段最优配对，可能采用不同映射。
- `total.project` 来自 `transcribe_project(write=False)`，只用实际分出的对白轨和片段。无语音轨时仍计全部删除。`total.clean` 来自相同识别器对单人参考 WAV 的独立转写，使用 VAD，不给人工片段。两项都自动判定语种，默认关闭逆文本正则化，传 `--itn` 可对照产品默认行为。
- `project` 和 `clean` 沿用全文编辑距离最小的配对。若两条字幕整轨互换，文字全对时这两项仍可能为零。要检查字幕归属，可同时看 `project_audio_aligned` 和 `clean_by_speaker`。前者在识别前按整轨 SI-SDR 总和最大的一对一配对固定归属，后者按干声所在的参考说话人计分。缺失的参考人声计全部删除，未配对轨上的文字计全部插入。
- `cases[].audio_match_slots` 按清单 `speakers` 顺序给出每个参考源配到的工程对白轨序号。序号从 0 开始，在原时间线的所有 `speech` 轨中计数，保留空轨位置。未配对记为 `null`。即使重新排列转写结果，计分仍按原轨 ID 关联。波形匹配受串音、近似同分等影响，无法凭此确认真实身份或逐词时间。
- `audio` 沿用原音频基准的全列匹配。固定字幕配对会先排除峰值不超过 `1e-5` 或去均值后能量不超过 `1e-10` 的输出轨，避免静音轨上的误识别抵消漏词。参考轨去均值后的能量若不超过 `1e-10`，评测会在加载 ASR 前报错，因为全静音或纯直流不能作为这些有文字标注的参考源。
- `cases` 按清单列出各条结果，`groups` 按语种、混音方式、人数预测情况分别汇总。每项用全部错误除以全部参考单位，计分规则见上节。报告省略原文、说话人 ID 和文件路径，保留样本编号、模型版本、清单哈希、分轨提交和本地 ASR 源码提交（可查时）。
- 工程与干声的差距还受到切窗和语音检测影响，不能直接当作分离损失。历史基准中的外部识别器、指定语种及文本转换选项也会影响结果，请在相同设置下比较。

## 7. 用同一批本地录音回放流式 ASR

用有标注的单声道录音检查漏句、分块差异和时钟漂移。每条录音开一条新流。一个清单可同时包含正常语音、轻声和无语音对照。叠音没有唯一词序，建议另用第 5 节的固定轨道配对评分。

在录音目录准备 UTF-8 文件 `manifest.json`。每行样本只含以下三个字段，将示例占位值替换为整个 WAV 文件的 SHA-256 小写十六进制摘要。在录音目录执行 `python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('call.wav').read_bytes()).hexdigest())"` 可以获取摘要。

```json
{
  "cases": [
    {"audio": "call.wav", "sha256": "<call.wav 的摘要>", "reference": "明天见"},
    {"audio": "fan.wav", "sha256": "<fan.wav 的摘要>", "reference": ""}
  ]
}
```

- 只读清单目录内的标准 PCM16 WAV（RIFF、格式码 1、单个数据块），采样率 16 kHz，单声道，路径相对清单目录。参考文本用实际说出的字词。空串专用于无语音对照。重复原声、空文件、摘要不符、只有标点的参考和重复字段均会令整批失败。
- 在源码仓库根目录执行，使用已缓存的模型。可选的 `--vad-gain` 额外测试一档检测增益（2、4、8 或 16）。默认组和关闭起音恢复组始终运行。原始文本和开启逆文本正则化的结果要分别比较。

```bash
python -m benchmarks.stream_asr "$MANIFEST" "$MODELS" --vad-gain 4 > stream-raw.json
python -m benchmarks.stream_asr "$MANIFEST" "$MODELS" --vad-gain 4 --itn > stream-itn.json
```

标准输出只有汇总和按清单从 0 开始编号的数值报告。报告记录清单内容摘要、源码提交、模型清单中的摘要及每条流是否实际开启语义门控，省略本地路径、录音摘要和转写文字。清单摘要按内容计算，统一 UTF-8 编码、排序字段并去掉字段间空白。错误堆栈和底层库的标准错误输出可能包含路径，请勿与报告一起公开。比较前请核对这些配置和清单摘要。默认开启语义门控的流在本地缺少可选模型时会自动回退。

- `speech` 按 `mixed` 计分，先汇总错误数和参考单位数再相除。`missed` 表示整条没有可计分的识别单位。`controls` 另报有字幕、含可计分单位的录音数和插入数，分母为空时错误率为 `null`。`comparisons` 按有词录音逐条比较每组与默认组的错误数，负差值代表改善。
- 每条录音先循环传入 97、4097、1600、577、2021 点的块，再用 512 点定长块复核。两次的解码窗口、字幕与 token、完成的语音区间及最终累计语音时长必须一致。`windows` 含未产出文字的候选窗口，`decoded_samples` 累加真实窗口长度。模型内部尾静音和重试不重复计数。每窗须与原声逐点一致，限长 8 秒且不得重叠。静音留白允许存在。校验失败直接退出，不能将不完整的批次当作结果。
- 交付统计取变长分块。`first_samples` 为首句返回时已交给流的样本数，`first_emit_minus_last_token_ms` 为该时刻与首句末 token 的时间差。二者按输入音频计时，未测量 CPU 耗时。没有对应事件时为 `null`。`flush_only` 表示到最终冲刷才首次收到文字。

## 代表性结果

以下均为小规模或特定配置的参考结果，复测时应以当前版本和实际环境为准。

| 数据与设置 | 指标摘要 |
| --- | --- |
| Libri2Mix 16k test-clean `min`，50 / 3000 条 | 平均 SI-SDR 8.23 dB，SI-SDRi +8.23 dB，PESQ 1.707，STOI 0.853；50 条中 5 条负 SI-SDRi |
| Mini VoxCeleb1，30 位 / 300 trial，整段上下文 | ERes2Net-Base EER 4.67%，minDCF 0.3933；WeSpeaker 英文 R34-LM EER 0.67%，minDCF 0.0400 |
| AMI 远场会议，4 场，ERes2Net-Base 自适应 | 4/4 人数正确，DER 16.35%–21.35%，JER 24.69%–38.37% |
| NOTSOFAR-1 eval，10 场，3–6 人 | 6/10 人数正确，平均 DER 16.87%，JER 28.75% |
| ICSI，3 场，7 人 | 1/3 人数正确，平均 DER 19.50%，JER 36.37% |
| MUSAN 噪声，1 位说话人 × 4 噪声 × 5 档 SNR | SI-SDRi +8.13 至 +11.92 dB，20 条中 0 条负 SI-SDRi |
| RIRS_NOISES 混响，完整门控链路 | ERes2Net-Base EER 8.05%–12.75%；WeSpeaker EER 0.68%–1.36%，长混响 minDCF 会升高 |

说明：

- 混响场景下 EER 与固定阈值工作点并不同步，生产部署应在目标房间重新校准阈值。
- AMI、NOTSOFAR、ICSI 的结果均使用对应公开数据子集，边界处理和重叠分离仍是主要误差来源。
- 真实音乐视频中的交替说话只能验证话轮分组、音乐分离与重建闭环，不能证明同时重叠说话人的分离质量。
- 声纹库引导、开放集复核和双模型库的结果依赖具体声纹库与录音域，应按目标场景重新复测。

---

相关文档：[快速开始](QUICKSTART.md) · [接入其他系统](INTEGRATION.md) · [多轨分解](DECOMPOSITION.md) · [外部模型](MODELS.md) · [文档索引](README.md)
