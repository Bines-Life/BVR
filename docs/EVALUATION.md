# BVR 基准评测

BVR 的评测分为四层。小型集成测试只能证明链路和指标代码工作，不能替代公开基准的全量结果。

## 1. 分离任务：带干净参考轨

首选 Libri2Mix/Libri3Mix test-clean 与 SparseLibriMix。BVR 接受两种输入：

```bash
bvr evaluate separation \
  --librimix-root /data/LibriMix \
  --subset test --mode min --limit 100 \
  --out reports/librimix-min.json
```

或自定义 JSONL 清单：

```json
{"id":"case-001","mixture":"mix.wav","references":["s1.wav","s2.wav"],"overlap_ratio":0.4,"snr_db":0}
```

```bash
bvr evaluate separation --manifest cases.jsonl --out reports/custom.json
```

评测器计算排列不变的 SI-SDR、相对混合音的 SI-SDRi；安装 `fast-bss-eval`、`pesq`、`pystoi` 后同时输出 PESQ 和 STOI。评测时关闭音乐/环境轨，只验证说话人提取轨。

## 2. 声纹 trial 评测

支持 VoxCeleb 常见空白分隔 trial 列表 `file1 file2 label`，也支持 CSV/JSONL 清单：

```bash
bvr evaluate speaker trials.txt \
  --root /data/VoxCeleb1 \
  --p-target 0.01 \
  --out reports/vox1-o.json
```

输出 AUC、EER、EER 阈值和归一化 minDCF。官方 Vox1-O/E/H 使用对应 trial 列表；中文场景应增加 CN-Celeb trial。

## 3. 说话人日志：DER / JER

先把真实录音分解为项目，再将 `timeline.json` 与人工 RTTM 比较：

```bash
bvr decompose meeting.wav --out project/
bvr evaluate diarization \
  --reference meeting.rttm \
  --timeline project/timeline.json \
  --collar 0.25 \
  --out reports/meeting-der.json
```

也可以直接比较两个 RTTM：`--hypothesis system.rttm`。报告包含 DER、JER、miss、false alarm 和 confusion。AMI、VoxConverse、AISHELL-4、AliMeeting 应按数据集约定的 collar 分别运行，不应混用阈值。

## 4. 噪声和混响曲线

用 `bvr.evaluation.mix_at_snr(target, interference, snr_db)` 生成指定 SNR 的测试混合。MUSAN 用于音乐/噪声/babble，RIRS_NOISES 用于混响扫描。`bvr.evaluation.load_room_response` 读取单个声道并归一为单位 RMS，`apply_room_response` 做保留完整混响尾部的卷积。

`evaluate speaker` 可用 `--room-responses DIR` 对排序后的唯一语音循环施加目录内 RIR，并继续经过 BVR 的人声门控、降噪和整段上下文策略，用于验证产品完整链路：

```bash
bvr evaluate speaker trials.txt --root /data/MiniVoxCeleb1 \
  --room-responses rirs/short --embedding-model eres2net_base \
  --offline --models-dir /path/to/models --out reports/reverb-product.json
```

每档 RIR 单独运行；目录内支持 WAV、FLAC、OGG。报告附加响应数量和确定性分配方式。若要隔离嵌入模型本身的鲁棒性，下面的受控实验直接对归一化后的整段音频取向量，不经过 BVR 门控。

## 已执行的公开数据子集结果（2026-12-16）

以下结果是公开数据的确定性子集，不是全量榜单成绩。运行环境为 Apple M5 Pro CPU、2–4 个 ONNX Runtime 线程。

### Libri2Mix 16k test-clean `min`：50 / 3000 条

从公开 3000 条 test-clean `min` 混合中按排序后文件名等间隔抽取 50 条，关闭音乐/环境轨，只评估 VoxLock 说话人提取。

| 指标 | 结果 |
| --- | ---: |
| 平均 SI-SDR | 8.23 dB |
| 混合基线 | 0.00 dB |
| 平均 SI-SDRi | **+8.23 dB** |
| 中位数 SI-SDRi | +9.46 dB |
| P10 / P90 SI-SDRi | +0.65 / +14.28 dB |
| 最差 / 最好 SI-SDRi | -3.93 / +17.81 dB |
| PESQ | 1.707 |
| STOI | 0.853 |
| 负 SI-SDRi | 5 / 50 |

全部 50 条都输出了两条估计轨，但 10% 出现负 SI-SDRi，说明整体均值不能代表困难样本。该结果只覆盖 16k `min` test-clean 的 50 条子集；完整的 3000 条、noisy `mix_both`、`max` 和 SparseLibriMix 曲线尚未运行。

v0.3.1 切换到整段上下文声纹嵌入后再次运行同一 50 条子集，分离指标保持为 SI-SDR 8.23 dB、SI-SDRi +8.23 dB、PESQ 1.707、STOI 0.853，没有出现分离回归。

### Mini VoxCeleb1：30 位说话人 / 300 条 trial

使用公开 `s3prl/mini_voxceleb1` test 划分：30 位说话人、每位 10 条语音。构造 150 个同人 trial 和 150 个不同人 trial（同人与不同人各占一半），每个唯一文件只提取一次声纹后计算分数。

| 处理 | AUC | EER | EER 阈值 | minDCF(p=0.01) |
| --- | ---: | ---: | ---: | ---: |
| CAM++ 原始文件嵌入（早期对照） | 0.9668 | 10.00% | 0.5290 | 0.4867 |
| CAM++ + BVR 门控/固定窗（v0.3.0） | 0.9603 | 10.67% | 0.5054 | 0.6067 |
| CAM++ + BVR 整段上下文（v0.3.1） | 0.9694 | 9.33% | 0.5345 | 0.5933 |
| ERes2Net-Base 原始文件嵌入（早期对照） | 0.9875 | 5.33% | 0.5346 | **0.3533** |
| ERes2Net-Base + BVR 门控/固定窗（`--no-full-context-embedding`） | 0.9849 | 6.00% | 0.5244 | 0.4600 |
| **ERes2Net-Base + BVR 整段上下文（v0.3.1 默认）** | **0.9864** | **4.67%** | **0.5395** | **0.3933** |
| WeSpeaker 英文 R34-LM + BVR 门控/固定窗 | 0.9988 | 1.33% | 0.3033 | 0.1267 |
| **WeSpeaker 英文 R34-LM + BVR 整段上下文（v0.4.0 英文选项）** | **0.9997** | **0.67%** | **0.4197** | **0.0400** |

ERes2Net-Base 仍是默认模型，`--embedding-model campplus` 保留为快速模式。v0.3.0 的主要损失来自把 VAD 区域继续切成短片段，并分别补零到固定 2 秒窗口。v0.3.1 保留门控、窗口一致性检查和回退，但在全部区域通过门控且语音占比足够时，对完整录音提取一次上下文向量；注册也改为按样本聚合该向量。ERes2Net-Base 的 EER 从 6.00% 降到 4.67%，minDCF 从 0.4600 降到 0.3933，CAM++ 的 EER 和 minDCF 也同步下降。

v0.4.0 在同一整段上下文链路上增加显式英文模型 `wespeaker_en_r34_lm`。它在 Mini VoxCeleb1 上把 EER 从 ERes2Net-Base 的 4.67% 进一步降到 0.67%，AUC 达到 0.9997，minDCF 降到 0.0400；完整 BVR 门控、整段上下文和默认阈值 0.42 下与原始整段嵌入结果一致。该模型面向英文场景，中文默认模型仍为 ERes2Net-Base。另用 LibriSpeech test-clean 两位英文说话人构造重叠混合，注册其中一人后使用 WeSpeaker 执行 `decompose`：输出 2 条说话人轨，其中注册说话人以 `identity_score=0.748` 正确映射，另一轨保持未知。

同一轮在 2 线程下还做了一次系统级封闭集模拟：30 位说话人，每人前 3 条注册、其余 7 条作为 210 个查询，与 30 个原型逐一比较，共 6,300 个同人/不同人配对。

| 注册与查询 | Top-1 | EER | AUC | TAR@FAR=1% |
| --- | ---: | ---: | ---: | ---: |
| v0.3.0 门控/固定窗 | 93.33% | 5.71% | 0.9885 | 86.67% |
| **v0.3.1 整段上下文** | **94.76%** | **5.18%** | **0.9925** | **89.52%** |
| WeSpeaker 英文 R34-LM 门控/固定窗 | 99.52% | 0.44% | 0.99991 | 100% |
| **WeSpeaker 英文 R34-LM 整段上下文** | **100%** | **0.44%** | **0.99995** | **100%** |

对照实验还比较了逐区域补零窗口、带上下文滑动窗口、连续拼接已接受片段和压零非语音四类方案；它们的 EER 为 5.33%–6.00%，minDCF 均不低于 0.3867，未超过整段上下文方案，因此没有纳入默认实现。以上仍是自定义 mini 协议，不是官方 VoxCeleb1-O；ERes2Net-Base 默认阈值保留 0.525，EER 平衡点 0.5395 仅作为校准参考，WeSpeaker 英文模型默认阈值取 0.42。

### AISHELL-1 中文代理评测：20 位说话人

从公开 `AISHELL/AISHELL-1` 的按说话人压缩包流式解出 `S0002`–`S0021`，每位取 8 条、共 160 条 16 kHz 中文语音，仅用于本轮可复现实验。该集是安静室内朗读语料，不等同 CN-Celeb 的野生场景；CN-Celeb 官方 22 GB 归档当前公开镜像速率仅约 3–16 KB/s，尚未取得完整 test 数据。

干净子集按 160 个平衡 trial（80 同人、80 不同人）测试，CAM++、ERes2Net-Base、ERes2NetV2、WeSpeaker 中文与英文 ResNet34-LM 均达到 EER 0%，说明该干净代理已饱和，不能区分模型上限。

进一步取每位前 4 条共 80 条语音，与 4 条 MUSAN 噪声轮换混合，得到每个 SNR 80 个平衡 trial（40 同人、40 不同人）。下表是未经过 BVR 语义门控/降噪的原始整段嵌入，格式为 `EER / minDCF(p=0.01)`：

| 模型 | -5 dB | 0 dB | 5 dB |
| --- | ---: | ---: | ---: |
| ERes2Net-Base | 22.50% / 0.450 | 7.50% / 0.125 | 0% / 0 |
| CAM++ 中文 | **10.00% / 0.475** | **2.50% / 0.025** | 0% / 0 |
| ERes2NetV2 | 15.00% / **0.375** | **2.50% / 0.025** | 0% / 0 |
| WeSpeaker 中文 R34-LM | 30.00% / 0.950 | 17.50% / 0.300 | 5.00% / 0.050 |
| WeSpeaker 英文 R34-LM | 27.50% / 0.650 | 15.00% / 0.275 | 2.50% / 0.025 |

结果说明模型训练集名称不能直接代表低 SNR 鲁棒性：在这个小型中文噪声代理上，ERes2NetV2 的 -5 dB minDCF 最好，CAM++ 的 EER 最好，而中文 WeSpeaker 模型反而较弱；这些差异还需在完整 CN-Celeb 和真实噪声上复核，因此没有改动中文默认模型。进入 BVR 默认门控后，-5 dB 的 80 条中有 21 条不可用，剩余 39 个完整 trial 上 ERes2Net-Base 整段上下文 EER 为 20.53%、门控窗口为 25.66%，但 minDCF 为 0.60 对 0.55，方向并不一致且分母已筛选，不能据此宣称产品全量提升。

### AMI 真实远场会议：2 个会议

音频和参考话轮来自公开 `Trelis/tiron-eval-meetings` 的 AMI `Array1-01` 单远场麦克风数据；参考来自转录话轮，使用 0.25 秒 collar。AMI 为 4 人会议。

| 会议 | 聚类设置 | 预测人数 | DER | JER | miss | FA | confusion |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ES2004a（17.5 分钟） | 默认 threshold=0.5 | 36 | 56.00% | 95.24% | 15.78% | 2.79% | 37.44% |
| ES2004a | threshold=0.8 | 7 | 38.88% | 71.31% | 15.66% | 2.76% | 20.45% |
| EN2002a（35.7 分钟，留出） | 默认 threshold=0.5 | 52 | 64.99% | 97.14% | 14.72% | 1.24% | 49.03% |
| EN2002a（留出） | threshold=0.8 | 6 | **21.41%** | 51.47% | 14.76% | 0.96% | 5.70% |

该结果暴露了当前日志聚类的主要问题：默认 threshold 0.5 在远场会议上严重过聚类；提高到 0.8 能显著降低 DER，但在干净近场 LibriSpeech 样例上会从 4 人误并为 3 人、从 2 人误并为 1 人。当前不存在跨远近场统一的固定阈值，需要更好的日志聚类/嵌入模型或按环境校准。完整 AMI、VoxConverse、AISHELL-4、AliMeeting 尚未运行。

进一步将日志聚类嵌入换成 ERes2Net-Base（仍使用同一 pyannote 分段）：

| 会议 | ERes 设置 | 预测人数 | DER | JER |
| --- | --- | ---: | ---: | ---: |
| ES2004a | threshold=0.5 | 47 | 52.65% | 56.61% |
| ES2004a | threshold=0.75 | 13 | 33.90% | 34.97% |
| ES2004a | threshold=0.8 | 9 | 32.01% | 33.28% |
| ES2004a | threshold=0.85 | 6 | **23.36%** | **27.08%** |
| ES2004a | 已知 4 人 | 4 | 23.02% | 30.37% |
| EN2002a（留出） | threshold=0.8 | 6 | 23.33% | 28.09% |
| EN2002a（留出） | threshold=0.85 | 5 | **23.00%** | **28.04%** |

ERes2Net-Base 显著降低了 AMI JER，阈值 0.85 时两个会议 DER 降到约 23%；在已知 4 人时 ES2004a DER 为 23.02%。但 ERes 阈值 0.8 会把干净近场的 4 人/2 人样例误并为 3 人/1 人，阈值 0.5 才能保持 4/2。因此现在提供两种日志模式：CAM++ 快速模式，以及 `--diarization-embedding eres2net_base --cluster-threshold 0.85` 的远场高精度模式；已知人数时优先同时传入 `--num-speakers`。

WeSpeaker 英文 ResNet34-LM 虽然更适合英文声纹，但在 ES2004a 默认阈值 0.5 的日志聚类中预测 88 人，DER 77.67%、JER 73.40%，明显差于 ERes2Net-Base，因此 v0.4.0 只把它开放为英文声纹模型，不用于日志聚类。

### MUSAN 噪声 SNR 曲线与声纹保持

1 条 LibriSpeech 干净语音 + 4 条公开 MUSAN `free-sound` 噪声，按 5 档 SNR 混合，共 20 条：

| SNR | SI-SDR | SI-SDRi | PESQ | STOI | 负 SI-SDRi |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -5 dB | 5.81 dB | +10.80 dB | 1.58 | 0.773 | 0 / 4 |
| 0 dB | 11.92 dB | +11.92 dB | 2.05 | 0.894 | 0 / 4 |
| 5 dB | 15.84 dB | +10.84 dB | 2.51 | 0.953 | 0 / 4 |
| 10 dB | 20.12 dB | +10.12 dB | 2.97 | 0.980 | 0 / 4 |
| 15 dB | 23.14 dB | +8.13 dB | 3.29 | 0.990 | 0 / 4 |

这是 1 位说话人和 4 条噪声的曲线验证，不是完整 MUSAN/多说话人统计；RIRS_NOISES 的模型级混响结果见下一节。

对相同 20 条混合音，另比较混合音与对应干净语音的声纹余弦相似度。两种处理都通过了全部 20 条，4 条纯噪声则以 `no_speech` 全部拒绝：

| SNR | 门控/固定窗相似度 | 整段上下文相似度 | 样本 |
| ---: | ---: | ---: | ---: |
| -5 dB | 0.793 | **0.818** | 4 |
| 0 dB | 0.852 | **0.891** | 4 |
| 5 dB | 0.904 | **0.930** | 4 |
| 10 dB | 0.937 | **0.956** | 4 |
| 15 dB | 0.968 | **0.972** | 4 |

这里验证的是同一说话人在加噪后的声纹保持，不是跨说话人 EER。另用 Spleeter 从公开 `audio_example.wav` 提取伴奏，再与 LibriSpeech 语音按 -5、0、5、10 dB 混合：两种方法均接受，整段上下文在四档 SNR 下与干净语音的余弦相似度都更高（例如 -5 dB 为 0.691 对 0.683，10 dB 为 0.889 对 0.866）。ESC-50 的狗叫声与语音在 -5 dB 混合时被拒绝，在 0–10 dB 时接受且整段上下文相似度更高（0.990–0.991 对 0.983–0.985）。这些是定向压力样例，不是完整噪声集成绩。

### RIRS_NOISES 混响鲁棒性：EER 与 minDCF 并不同步

从公开 SLR28/RIRS_NOISES（经 Hugging Face 镜像流式抽取）取得 40 条房间响应：模拟小、中、大房间各 12 条，加 AIR 真实会议室、办公室、报告厅与隔音亭 4 条。多声道 RIR 取第 0 声道，去直流并归一为单位 RMS。按响应包络从 -5 到 -25 dB 的衰减粗略估计 T60 后分成四档；该估计受响应截断和噪声底影响，只用于稳定分组，不是数据集给出的官方 T60。

协议与上面的 Mini VoxCeleb1 一致：30 位说话人、300 个平衡 trial。将 300 条语音按排序后文件名与对应档位的响应循环配对，先取 16 kHz 干声，按 BVR 的 -20 dBFS 目标 RMS 与 -1 dBFS 峰值上限归一化，做完整卷积后对包含尾音的湿声再次归一化。下表直接对完整录音取单位向量并计算余弦分数，**关闭 VAD、语义门控、降噪和窗口回退**，目的是比较两个嵌入模型；不是完整 BVR 产品链路成绩。每格格式为 `EER / AUC / minDCF(p=0.01) / 相对干声平均余弦`。这里的干声行也在相同归一化流程下重新提取，因此 ERes2Net-Base 的干声 minDCF 为 0.380，与上文直接读取原始文件（0.353）或走完整产品门控（0.393）的口径不同。

| 条件 | 粗估 T60 中位数（范围） | RIR 数 | ERes2Net-Base | WeSpeaker 英文 R34-LM |
| --- | ---: | ---: | ---: | ---: |
| 干声 | — | — | 4.67% / 0.9868 / 0.380 / 1.000 | 0.67% / 0.9997 / 0.040 / 1.000 |
| 短混响 | 0.479 s（0.181–0.737） | 9 | 7.33% / 0.9804 / 0.473 / 0.947 | 0.67% / 0.9996 / 0.053 / 0.951 |
| 中混响 | 1.434 s（1.194–1.598） | 6 | 10.00% / 0.9643 / 0.713 / 0.915 | 0.67% / 0.9992 / 0.120 / 0.915 |
| 长混响 | 1.933 s（1.614–2.138） | 13 | 8.67% / 0.9616 / 0.560 / 0.896 | 2.00% / 0.9987 / 0.100 / 0.905 |
| 超长混响 | 2.425 s（2.245–5.123） | 12 | 11.33% / 0.9552 / 0.500 / 0.876 | 2.00% / 0.9961 / 0.267 / 0.879 |

两套模型的 AUC 均随混响总体下降，湿声与同人干声的平均余弦保持也逐档降低。英文 WeSpeaker 在四档混响下仍保持 0.67%–2.00% EER，明显强于 ERes2Net-Base 的 7.33%–11.33%，因此英文且已知混响较重的场景优先选择 WeSpeaker。ERes2Net-Base 的 EER 并不随粗估 T60 单调变化，且只有 30 位说话人、每档 150 个不同人 trial，不能据此微调模型排名或宣称完整 VoxCeleb 成绩。

更值得注意的是严格低误报工作点。直接使用默认阈值且不经门控时，ERes2Net-Base（0.525）在干声到超长混响上的 TAR 为 97.3% → 93.3%，FAR 从 6.0% 升至最高 17.3%；WeSpeaker（0.42）的 TAR 为 98.7% → 86.0%，FAR 始终保持不高于 0.7%。按 `p_target=0.01` 最小化 minDCF 时，WeSpeaker 在湿声各档的最优阈值约为 0.421–0.468，而默认 0.42 主要损失召回；ERes2Net-Base 的最优阈值约为 0.660–0.714。两套模型的 minDCF 都明显受混响影响，因此生产部署应在目标房间重新校准阈值，不能把干声 EER 阈值直接外推到混响环境。以上 TAR/FAR 只是 150 个负 trial 的小样本工作点；完整门控链路的混响曲线仍应使用 `bvr evaluate speaker --room-responses` 在目标数据上运行。

### 真实非人声拒识回归

选取 ESC-50 中 24 类代表性片段（狗、猫、蛙、牛、猪、鸡、乌鸦、鸟鸣、虫鸣、雨、海浪、风、火声、流水、水滴、雷暴、吸尘器、时钟闹钟、警报、汽车喇叭、电锯、教堂钟声等），加上公开 `audio_example.wav` 音乐/歌声样例，共 25 条。v0.3.1 默认语义门控与 VAD 组合将 25 条全部判为 `no_speech`（19 条在 VAD 阶段无候选，其余 6 条由 AudioSet 人声证据门控拒绝），没有进入声纹注册或比对。

### 早期 3 对合成混合冒烟

最早使用 3 位 LibriSpeech 说话人、6 条语音构造的 3 对全程重叠混合仍然保留在评测记录中：平均 SI-SDRi +7.43 dB，单条范围 -2.93 至 +14.98 dB。它现在仅作为最小回归样例，不再作为主要证据。

## 全量验收建议

1. Libri2Mix test-clean `min` 与 `max`，加 SparseLibriMix 重叠率曲线。
2. Vox1-O（英文）与 CN-Celeb trial（中文）报告 EER/minDCF。
3. AMI + VoxConverse（英文）、AISHELL-4 + AliMeeting（中文）报告 DER/JER。
4. 补全完整 BVR 门控链路的 MUSAN SNR 与 RIRS_NOISES 混响曲线，同时观察分离、轨道纯度与声纹是否退化。

