# 短对白被标成音乐时的分轨复核

Libri2Mix 测试配方 27 在 2.78 秒处截断后，基线 `048e91e` 只导出一轨。原混音并没有歌手或伴奏，但 AudioSet 同时给了 0.94 的对白分数和 0.92 的音乐分数。其中一个盲分离候选整段的对白分数是 0.94、音乐接近零，仅看其后半段却是对白 0.64、音乐 0.90。只看短片段的分类结果会丢掉真实说话人。

[AudioSet](https://research.google.com/audioset/) 的标注单位是 10 秒音频片段。[DCASE 的声音事件检测任务](https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes)明确区分没有时间边界的片段标签和带时间边界的事件标注。这里用标签判断一条候选轨的内容，用已有的局部发言检测器核对**何时**有不同的人同时讲话。没有训练新模型，也不要求传入人数、真人参考音或声纹。

只在自适应人数的单声道（或两声道完全相同）、常规重试未通过且仍有较大残差时尝试。原混音须有对白及持续重叠证据。对分离起点改变后仍能对齐的两到三位候选，分别查看完整波形和前后重叠的上下文，所有上下文都要明确偏向对白；还逐段检查是否换成了歌声。同一个时间点，原混音、单轨和逐对重混的发言活动要相符。改变发言检测时音频的位置后重复验证，并检查最终裁切后的音轨能否重建各小段混音。长音频沿用原有跨窗音轨对齐。通过该复核的时间线保留 `mono:activity_checked` 路由，并在相关轨的 notes 中记录 `audioset:context_checked_dialogue`。声纹模型和聚类逻辑未改。

| 诊断录音（未知人数） | 旧版 | 新版 |
| --- | --- | --- |
| 整段 2.78 秒，逐人 SI-SDR | 缺 / 3.35 dB | 19.47 / 23.55 dB |
| 只评两人同时发言的 1.48 秒，沿用整段同一映射 | 缺 / 3.35 dB | 17.56 / 23.58 dB |
| 第二人停顿后末尾 100 毫秒 | 本人轨静音 | 17.77 dB；停顿保留 |

新的 `speaker_02` 对应第一位朗读者，`speaker_01` 对应第二位。18 个匹配对照中，除定位录音外其余分轨未观察到改善。把第二人换成真实歌手、乐器、只留一人以及先后讲话，不能凭这些对照的轨数宣称已经分干净。例如一人加回声仍被误拆为两人；将同一对白重复到 11.12 秒时仍走配乐路由，第二人的全轨分数仅 2.93 dB。

另在固定的 LibriMix 第 36–45 行对新旧版本逐一评分，包括各 10 段双人、三人录音、两个单人对照。同一批录音分别测试整段与前三秒，不能相加作 40 段独立录音。整段 20 例的轨数正确 13/20，人数正确且所有人都 ≥8 dB 为 12/20；前三秒分别为 13/20、10/20。两版相同。另排除所有与定位样本共用朗读者的录音后，按预设规则找到 4 段自然停顿后又开口的例子，两版均有 3/4 达到逐人 8 dB。此修复解决了一个可复现的误拒，未在这些新配方上显示整体提升。

复现：在每个待比版本的 BVR 环境中运行同一版基准，将结果写入不同的空目录。参考仅用于合成、选切点和最终逐轨评分。

~~~sh
python benchmarks/short_dialogue.py public-audio song-audio short-matched --fetch --models-dir /path/to/models
python benchmarks/librimix_prefix.py public-audio full --batch 36-45 --fetch --models-dir /path/to/models
python benchmarks/librimix_prefix.py public-audio three-seconds --batch 36-45 --seconds 3 --models-dir /path/to/models
python benchmarks/edge_returns.py public-audio natural --batch 36-45 --exclude 2mix-27 --models-dir /path/to/models
python benchmarks/score_simultaneous.py short-matched/original
~~~
