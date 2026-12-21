# 短对白进入音乐路由时的多人复核

一段纯对白也可能被音乐分离器估出少量伴奏，随后几个人被归到同一条按轮次切出的轨。使用 `--refine-crowded-speech` 时，如果同一轨还有多人证据，BVR 可以在保留原伴奏的前提下，重新分离扣除伴奏后的对白。目前只检查 2–8 秒的单声道或左右完全相同的双声道、未指定人数、没有已知身份且无已识别歌唱或未分类区间的片段。常规单声道的[四至五人搜索](SUBSET_DIALOGUE_EVALUATION.md)仍可独立使用。

这一步借用 [SR-CorrNet 的公开实现](https://github.com/dmlguq456/SR_CorrNet_SS/tree/7340365b9cc9a021bf7d400f52fce4b88593b67a)和 [WSJ 2–5 人权重](https://huggingface.co/shinuh/sr-corrnet-ss-1ch-wsj-var-2-5spk/tree/e92af46a2bc3b7f53c14a951c4cc551abea6d637)提出波形，不给模型人数提示。通常输入扣除伴奏后的信号；若每个时间块的伴奏都很弱，则用原混音保留对白细节。8 kHz 候选对齐回 16 kHz，最后在扣除伴奏的信号上重建并核验。若五路中有两路前后半段都含有相同波形，BVR 会单独检查原对白减去其他三人后的信号；只有分段器和独立的两人模型都支持同一个人，才尝试将这两路合并。若仍有串音，可从对白中减去其他候选，再用独立的 16 kHz 两人模型重分这两人。只有实际裁剪后的每对人声都通过活动、说话类别、前后段身份和多个独立分离器的核验，才替换旧轨。另检查可闻伴奏在每个时间块仍留在可加和的背景里；平行播放的 `music.wav` 沿用原先的音频和片段。成功的路由为 `music_first:verified_crowded_dialogue`。

## 本地启用

默认不运行这套模型。先按项目说明安装 BVR 的 `sepformer` 可选依赖，使用 `bvr models download --models-dir models` 准备离线模型（含 16 kHz 的二人、三人 Conv-TasNet）。以下命令在同一个 Python 环境执行：

~~~sh
python -m pip install "sr-corrnet-ss[cpu] @ git+https://github.com/dmlguq456/SR_CorrNet_SS.git@7340365b9cc9a021bf7d400f52fce4b88593b67a"
~~~

从上面固定版本的权重页取 `model.pt` 和 `config.yaml`，保留原文件名，放到 BVR 模型目录的 `sr-corrnet-wsj-var-2-5spk/` 子目录。例如装有 Hugging Face CLI 时：

~~~sh
hf download shinuh/sr-corrnet-ss-1ch-wsj-var-2-5spk model.pt config.yaml --revision e92af46a2bc3b7f53c14a951c4cc551abea6d637 --local-dir models/sr-corrnet-wsj-var-2-5spk
bvr decompose input.wav --offline --models-dir models --refine-crowded-speech --out project
~~~

安装是可选的，BVR 运行时不下载 Python 代码或这套权重。使用前核验两个文件的 SHA-256。源码采用 MIT 许可；权重链接保留了发布者及版本。普通 CI 不安装该模型；准备好模型和 `crowd_count_trials.py` 生成的混音后，设置 `BVR_RUN_VARIABLE_COUNT=1`、`BVR_MODELS_DIR`、`BVR_CROWD_COUNT_FIXTURES`，运行 `python -m pytest tests/test_integration_crowded_bus.py`。

## 对照与局限

在固定的 `a-5-full` 真人朗读混音中，旧版 `6f7b224` 只导出一条夹着五人的轨道。开启可选复核后，五条导出音轨分别对应五位读者。下列分数均在导出后按整段一次性匹配；没有把参考音轨送入 BVR。

| 读者 | 整轨 SI-SDR（dB） | 五人同时发言的 2.70 秒（dB） |
|---|---:|---:|
| 1 | 16.48 | 16.63 |
| 2 | 9.62 | 9.58 |
| 3 | 10.11 | 9.17 |
| 4 | 14.00 | 13.91 |
| 5 | 10.35 | 10.95 |

对同组只保留前四位读者的四人混音（a-4-full），旧版仍只出一轨。新版独立确认两路重复的声音属于同一人，最后导出四轨，逐人 SI-SDR 为 16.89、9.88、10.47 和 15.10 dB。四人同时发言 2.96 秒，最弱一轨为 9.64 dB。两段的伴奏 WAV 均与基线逐字节相同。

五人混音最差一轨的其他人/本人线性投影功率比为 −22.60 dB；这不涵盖所有失真。四秒素材在有其他负载的本地 CPU 上耗时数分钟。此样本用来定位和验证实现，不是未知录音上的成功率。公开模型单独处理同组四人混音时会给出五个输出，三人混音也可能给四个；因此不能直接把模型的输出路数当作人数。在 B 组，五人仍只出一轨、三人只出两轨；A 组加入第六人时也仍只出一轨。对 22 段单人、5 段无对白，以及《瑞克和莫蒂》和《猪猪侠》重跑，输出 WAV 均与基线逐字节相同（原已有的错误也仍在）。长节目、真正的立体声、已识别出的歌声仍使用原处理方式。对实际轮流和重叠发言的另一组测试见 [AMI 会议对照](AMI_MEETING_EVALUATION.md)。
