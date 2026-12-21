# 一轨里还混有两位参会者时

BVR 在未知人数、2–8.5 秒的单声道（或左右完全相同）对白上，可以用独白判断哪条候选轨属于谁，再核对重叠时的声波。默认启用，不用指定人数，也不需要声纹库。需要已有的分段、语音分类、SepFormer 和 16 kHz Conv-TasNet 模型；音乐优先、显式人数、连续分离、已知身份或证据不够时，保留原结果。

在普通分离仍漏人时，BVR 从三个不同的分段起点检查每位说话人的独白和重叠发言。把独白分成两段，两段必须指向分离器的同一路；到了同时发言的时段，两个独立模型也必须支持各自的波形。另有一种情况：旧的两条轨几乎用完了混音，但其中一轨内还能听到两人。如果另一轨只有一个人，并且能在原混音的独立分离结果中找到同一段波形，BVR 保留那条轨，减去它后只分剩下的两个人。只有裁剪和淡入淡出后的轨道仍能重建混音、覆盖旧对白、通过原有身份检查和逐对复核时，才写入新 WAV。导出路径标记为 `mono:verified_overlap_turns`。

对照了微软 [NOTSOFAR 的连续语音分离实现](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/css/css.py)：它会比较相邻窗口的一组通道排列，再把输出接起来。本轮借用“同一段语音在不同观察中应有一致归属”的思路。对 EN2002b 的同一段混音，额外试过其公开单声道模型直接产生的三路语音掩码：按整段 SI-SDR 与三条个人麦克风一对一匹配后的整轨 SI-SDR 为 4.9、−11.3、−3.3 dB。此处只比较单次掩码输出，没有运行上游完整的分段拼接、日志或识别流程，也没有将其模型引入 BVR。

## 逐人听测与分数

只将 16 kHz 会议混合声道交给 BVR。导出后，使用 AMI 的个人头戴麦克风语句作为参考，对每段录音做一次一对一匹配，重叠时不能换人。麦克风可能串音，不是录音室干声。只有两套数据说话人名单一致、每人有独白校准、各麦克风与混音独白的相关系数均达 0.85、各路正增益可共同重建混音（SI-SDR ≥10 dB）时，才报波形分数。其余片段只报告人数和标注活动的一致程度。

| 会议 / 说话人 | 原整轨 SI-SDR | 新整轨 SI-SDR | 新重叠段 SI-SDR |
|---|---:|---:|---:|
| EN2002b / FEO072 | 未匹配 | 12.43 | 13.08 |
| EN2002b / MEE071 | 0.34 | 6.97 | 6.09 |
| EN2002b / MEE073 | 0.55 | 5.55 | 4.96 |
| ES2004b / FEE013 | 未匹配 | 10.77 | 8.46 |
| ES2004b / FEE016 | 9.99 | 15.77 | 19.96 |
| ES2004b / MEE014 | 13.97 | 13.97 | 12.03 |

单位 dB，越高越好；重叠段只取目标麦克风与至少另一人同时有参考的时段。基线提交 2ecffb1。两段均从 2 轨变成 3 轨；ES2004b 的 MEE014 仍是原先的 speaker_02，WAV 逐字节相同。EN2002b 的独白宏平均 F1 从 0.470 到 0.645，重叠时可闻轨数与标注相等的时间占比从 0 到 23.8%；ES2004b 分别从 0.480 到 0.723、23.9% 到 29.3%。正确的人数不代表重叠语音已全部分清。

原组、追加组各 12 段，人数正确分别从 8 到 9、4 到 5。两组用来开发和检查修复，有些不同场次是同一批人，不用于估计对新参会者的成功率。原本错误的 TS3003a 三人段仍只有一轨。27 个单人或无对白负例及《瑞克和莫蒂》《猪猪侠》原媒体重跑，全部输出 WAV 与已有导出相同。长节目跨片段的身份保持不在这组测试范围内。

另从 validation 分片按时间标注选了 3 场会议、12 段录音，10 位参会者均未出现在上述两组中。人数正确仍为 8/12，所有输出 WAV 的哈希均与基线相同。ES2011c、IB4010、TS3004d 的三人片段分别只导出 2、2、1 轨；TS3004d 的双人重叠片段则多拆出一轨。这组独立评测尚未显示对新参会者的改善。

## 复现

[混音及时间标注](https://huggingface.co/datasets/diarizers-community/ami/tree/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0/ihm)取 test 的第 0 个分片；[个人麦克风语句](https://huggingface.co/datasets/edinburghcstr/ami/tree/46f28f2503e2ec48f8867a84eef356c70476beab/ihm)取 test 的全部四个分片。两者均来自 AMI Meeting Corpus，CC BY 4.0。脚本校验分片哈希。输入目录及输出目录由调用者指定，以下以追加组为例（Python 环境需安装 BVR、pyarrow，并备好离线分离模型）。

~~~sh
python benchmarks/ami_meeting_trials.py mixed/test-00000-of-00003.parquet exported --models-dir models --group additional
python benchmarks/score_ami_microphones.py mixed/test-00000-of-00003.parquet exported speakers.json headset/test-00000-of-00004.parquet headset/test-00001-of-00004.parquet headset/test-00002-of-00004.parquet headset/test-00003-of-00004.parquet --group additional
~~~

对完全不同说话人的组，使用 [validation 的第 0 个混音分片](https://huggingface.co/datasets/diarizers-community/ami/resolve/8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0/ihm/validation-00000-of-00003.parquet) 和 `--group unseen`；该组只用混音和时间标注评分，不使用 test 的个人麦克风。

对原组使用 `--group original`。逐人端到端回归见 [test_integration_meeting_turns.py](../tests/test_integration_meeting_turns.py)；普通 CI 不下载录音或大模型。
