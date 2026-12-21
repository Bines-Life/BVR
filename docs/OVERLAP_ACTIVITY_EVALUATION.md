# 同时发言：在导出前核对人声活动

以 `9b531fd` 为基线。所有样本都未给 BVR 人数、真人参考或回声参数。双人回声样本的盲分离已经给出了两条不同的波形，但用不同参考音调用 VoxLock 时，它反复提取同一个较强的声音，第二条没有导出。

现在可用已安装的 pyannote 分段模型核对实际音轨。它的[组合分类方法](https://www.isca-archive.org/interspeech_2023/plaquet23_interspeech.html)可以在一个时间窗内区分独白和重叠说话。这里沿用[上游对局部说话人组合的定义](https://github.com/pyannote/pyannote-audio/blob/develop/src/pyannote/audio/utils/powerset.py)，不把不同录音的局部编号当成同一个人。

1. 只检查在改变盲分离起点后仍然稳定的候选。原混音要有持续重叠；这些**相同时间**在两条单轨里分别只有一个人发声。移动分析窗口后结论仍须成立。如果有三条候选，还逐对重混和检查。同一条候选若轮流出现不同的局部说话人，也可被否决。
2. 取分段模型判为单人发声的帧，把一人的发言分为两半，用 BVR 原有的提取一致性检查互相复核，并与其他人的相应片段比较；不会改变声纹模型、图库或阈值。若是短促插话且已有一条可靠的原轨，则分别检查独白和重叠：原说话人在重叠期间仍须匹配原轨，插话者要在重叠的前后两半都得到支持。
3. 新旧波形能一一对应时保留旧轨及其顺序；无法解释旧对白或无法降低残差的提议不替换输出。只通过这项检查的单声道输出标为 `mono:activity_checked`；有回声的保留 `echo:verified_speech`，相关轨的 notes 和 models 也记录实际依据。长音频可在现有重叠窗内复核，跨窗仍需匹配实际音轨。

这条路径复用默认自适应分段和盲分离组件，不增加模型下载。未安装盲分离依赖、关闭分段或使用不提供局部活动的分段后端时，仍可走原有路径。

| 诊断样本 | 真值 | 旧 → 新轨数 | 逐人 SI-SDR（dB，旧 → 新） |
| --- | ---: | ---: | --- |
| 两人经过相同反射 | 2 | 1 → 2 | 7.49 / 缺 → 17.25 / 14.59 |
| 三人重叠的短发言 | 3 | 2 → 3 | 15.47 / 2.00 / 缺 → 15.47 / 12.42 / 9.22 |
| 同一回声环境里的小声插话 | 2 | 1 → 2 | 13.61 / 缺 → 28.62 / 16.09 |

三人例中原本正确的第一条 WAV 逐字节未变。另一条小声插话样本里只有大声说话人有回声，仍然漏人。实测房间响应的样本中，候选轨自身还能检测到两人同时说话，没有把它们当成验证通过的单人轨。

上轮预留的五例本轮已用于诊断：人数正确 2/5 → 4/5，人数正确且每人 ≥8 dB 为 1/5 → 3/5。五例小声插话和房间对照分别为 2/5 → 3/5、1/5 → 2/5。**另取八例**（三个此前未参与评测的朗读者，一位已知朗读者的两次新录音）独立对照：人数正确 4/8 → 4/8，人数正确且每人 ≥8 dB 为 2/8 → 2/8。包括同时开始的两人、跨窗对白、房间混响以及同一人两次录音叠加。已知难点是旧轨数过多、重混响以及窗口之间换人；不能从上表推断任意真实多人音频都能分开。

~~~sh
python benchmarks/stereo_sources.py public-audio --mono-holdout --echo-holdout --activity-holdout
python benchmarks/echo_dialogue.py public-audio room.wav echo-report --fetch-room --models-dir /path/to/models
python benchmarks/echo_dialogue.py public-audio room.wav dev-report --unseen --models-dir /path/to/models
python benchmarks/echo_dialogue.py public-audio room.wav quiet-report --challenge --models-dir /path/to/models
python benchmarks/echo_dialogue.py public-audio room.wav holdout-report --activity-holdout --models-dir /path/to/models
~~~

每个案例都导出输入、每人的参考（保留各自声学路径）和实际分轨；以同一映射逐一比较最终 WAV。人数和波形门槛分别统计，缺轨不能通过波形门槛。

## 实测房间里的外部模型对照

另对照 [SpeechBrain 在 WHAMR! 数据上训练的双人 SepFormer](https://huggingface.co/speechbrain/sepformer-whamr/tree/9950fd8055b38679d2af5bef2366b5dba600ec66)。给它本来就是两个人的混音；推理不读参考，只在最后按最佳排列评分。用原混音频谱补偿分离器的残差后，三个双人实测房间样本的逐人分数约为 **1.57 / −1.75、4.01 / −1.05、1.47 / 3.31 dB**。本项目以“每个人在原录音中实际可听到的声音（含房间反射）”为参考，这与模型发布方自己的测评不同。单凭更换这个模型还不足以解决这里的房间问题，因此没有纳入运行依赖。离线复核：

~~~sh
python benchmarks/room_model_probe.py /path/to/sepformer-whamr echo-report/two-recorded-room dev-report/blind-two-room holdout-report/two-recorded-room
~~~
