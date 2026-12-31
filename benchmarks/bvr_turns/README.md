# BVR 多人轮流发言

这套用例包含 10 组配对、20 段单声道录音。普通话与英语各有五组，覆盖两人、三人、四人、五人和一个三人彼此相似的组合。每位说话人在同一段里发言两次。136 个话轮共约 8 分 7 秒，单段约 14–37 秒。原句来自 33 位真人的 92 条录音，配对间故意共用同一部分原声。它们是朗读拼接的控制实验。

| 组 | 发言顺序 | 配对变化 |
|---|---|---|
| 双人 | A B A B | 更换 B |
| 三人 | A B C B A C | 更换 B |
| 四人 | A B A C D B D C | 更换 B |
| 五人 | A B C D A E C B E D | 更换 B |
| 三人两两相似 | A B C A C B | 更换 B 和 C |

同组两段采用相同的角色顺序、逐轮起点和总时长。共享说话人使用逐采样相同的原声，替换的说话人读各自的完整句子，句长和用词会有差异。全组无人同时说话，保留自然停顿并归一化每句的有效电平，背景轨为静音。

## 声纹筛选

候选池有 20 位普通话说话人（190 对）、30 位英语说话人（435 对）。先移除上一套 46 段盲测用过的原句。每位候选人预留四条校准句，前两句用于 CAM++，另两句用于 WeSpeaker。每套模型分别提取整句嵌入，取归一化均值，并将两人之间的余弦相似度换算为同语种池内百分位。校准语句与正式用例的语句完全分开。

相似组优先选两个模型上较低的那个百分位仍然高的组合，两人目标的四个规模每种语言各用一组互不重复的 A/B。三人组合按全部三对中最低的百分位选择。普通组保留 A，寻找两套模型百分位接近池中位数的替代人选。全部用例已在运行 BVR 前冻结。使用实际发言句另算相似度，14 次目标说话人配对比较在两套模型上均高于相应对照。相似度反映该候选池和所用模型的测量结果。

普通话来自 [AISHELL-1 test](https://huggingface.co/datasets/TwinkStart/AISHELL-1/tree/2a509ef3a7a88d3234205eaeecba39fdd9d50518/data)，英语来自 [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test)。文件 `manifest.json` 保存各人各轮的语料 ID、原文、源文件哈希、样本区间、增益、参考轨和相似度。结果包里的 `calibration.json` 保存完整候选池和校准句记录。

## 逐轮判分

BVR 在未知人数模式下只读 `mix.wav`。对输出的 speech 轨，每 20 毫秒按功率计量，参考语音活跃门槛取 −55 dBFS 与本轮峰值功率以下 35 dB 中较高者。在参考活跃的帧中，一条输出轨须高于 −55 dBFS、达到参考帧功率的 2.5%、且功率超过其余任何输出的四倍，才能获得该帧。某轨赢得本轮超过一半的参考活跃帧时，它成为该轮的主轨。其余话轮记为“无主轨”。

每段只做一次最优一对一说话人匹配，优先使正确归轨的话轮数最多，如有并列再比较两轮均正确的说话人数和帧级支持。两人进入同一轨时至多一人能计为归对。“两轮均归对”还要求同一人再次发言时回到原轨。此分数反映时间和能量归属。同时保留逐人波形 SI-SDR 和 Whisper large-v3 的逐说话人转写错误率 PI-WER。转写沿用 46 段用例的设置与中文按字、英文按词的计分方式。

## 历史实测

下表保留原始转写实验。新版本从混音重新导出的音频对照见[人声分轨与背景还原实测](../../docs/SPEECH_SEPARATION_RESULTS.md)。

| 条件 | 人数正确 | 归对话轮 | 两轮均归对的人次 | 分轨 PI-WER |
|---|---:|---:|---:|---:|
| 普通对照 | 3/10 | 57/68 | 25/34 | 56.9% |
| 相似声纹 | 5/10 | 42/68 | 16/34 | 87.4% |

英语三人两两相似组中，三个说话人的两轮发言分别出现在不同的轨上，六轮对应六轨。相应普通对照输出四轨，三个说话人的两轮主轨都能正确匹配。普通话三人 A/B 相似组中，B 的两句话与 A 的第二句话进入同一条主轨。每组只有一个配对，差异也包含替换朗读者和台词的影响。逐项分数见 [baseline.json](baseline.json)。

## 试听与复跑

解压结果包后直接打开 `report.html`。每组左右两栏分别是普通与相似声纹，均可切换输入、逐人参考和 BVR 的输出。点击话轮时间可以单独播放当前音轨的那一句，表格列出逐轮的实际主轨和匹配结果。

在 BVR 仓库根目录运行以下命令。`MODELS` 指向 BVR 模型目录并含有 CAM++、WeSpeaker。`WEIGHTS` 指向 Whisper large-v3 的 MLX 权重。首次盲分轨使用 `f61c1bf`，与上一套 46 段相同。源数据分片可使用上一轮的缓存。运行时使用安装了 BVR、PyArrow、SciPy、SoundFile 和可选 SepFormer 的 Python 环境。

~~~sh
OUT=.bvr-cache/bvr-turns
CACHE="$HOME/.cache/bvr-eval/bvr-dialogue-46/sources"
python benchmarks/bvr_turns/build.py "$OUT" "$CACHE" "$MODELS"
python benchmarks/bvr_dialogue_46/separate.py "$OUT" "$MODELS" --workers 3 --threads 2
for stage in sources outputs; do
  uv run --no-project --python 3.12 --with mlx-whisper==0.4.3 --with soundfile python benchmarks/bvr_dialogue_46/transcribe.py "$OUT" "$WEIGHTS" "$stage"
done
python -m benchmarks.bvr_turns.evaluate "$OUT"
python benchmarks/bvr_turns/report.py "$OUT"
~~~

输入与参考已另行重建，108 个 WAV 文件逐字节相同。换版本复测时，将包里的 `cases/` 和 `manifest.json` 复制进新输出目录，可从分轨步骤开始。`projects/` 保存完整 BVR 工程，`scores.json` 可查看全段匹配及逐轮归属。

## 无需转写的音频评测

完成 `separate.py` 后，在仓库根目录执行以下命令。BVR-Dialogue-46 的输出目录也可使用。

~~~sh
python -m benchmarks.bvr_turns.score_audio "$OUT"
~~~

`scores-audio.json` 记录每段的路由、耗时、人数、逐人 SI-SDR 和重建峰值误差。两套数据均按人数、语言和路由汇总，BVR-Turns 另按普通与相似分组并沿用上面的逐轮计分，BVR-Dialogue-46 另按发言方式和背景分组。可加 `--partial` 检查进行中的分轨，结果另存为 `scores-audio-partial.json`，其中 `missing` 列出未生成的工程。已经生成但波形缺失、长度不符或包含非有限采样的工程会报错。

- 逐人 SI-SDR 中位数只统计一对一匹配到的参考轨。漏人或多出人声轨都不能通过“人数正确且全员 ≥8 dB”。
- 语音总和 SI-SDR 比较全部语音轨之和与全部参考语音之和。背景 SI-SDR 只在参考背景有声时计入平均。残差电平是背景功率相对输入功率的分贝值，下限为 −120 dB。
- 重建误差取输入减去语音、歌声和背景之和的最大绝对值。缺省的背景按静音处理。默认伴奏和事件切片不参与加和，独立混音模式将伴奏计入背景。
