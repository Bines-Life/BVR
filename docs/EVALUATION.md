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

用 `bvr.evaluation.mix_at_snr(target, interference, snr_db)` 生成指定 SNR 的测试混合。MUSAN 用于音乐/噪声/babble，RIRS_NOISES 用于 T60 扫描。建议至少在 SNR `-5, 0, 5, 10, 15 dB` 和多档混响下分别统计 SI-SDRi、EER 与轨道纯度。

## 当前已执行的小规模冒烟结果

数据来自公开的 LibriSpeech `dev-clean` 校验集子集：3 位说话人、6 条 16 kHz 语音。由于只用于快速验证，以下数字**不是 Libri2Mix、VoxCeleb 或 AMI 的正式成绩**。

### 全程重叠分离

3 对不同说话人按 0 dB、100% 重叠混合，关闭音乐/环境支路，只评估 VoxLock 说话人提取轨：

| case | SI-SDR | 混合基线 | SI-SDRi | PESQ | STOI |
| --- | ---: | ---: | ---: | ---: | ---: |
| full_overlap_01 | 14.94 dB | -0.04 dB | +14.98 dB | 2.091 | 0.923 |
| full_overlap_02 | 10.32 dB | +0.06 dB | +10.25 dB | 1.609 | 0.885 |
| full_overlap_03 | -2.96 dB | -0.03 dB | -2.93 dB | 1.267 | 0.616 |
| 平均 | 7.43 dB | 0.00 dB | **+7.43 dB** | **1.656** | **0.808** |

第三对出现负 SI-SDRi，说明声线接近或提取失败时系统表现不稳定。全量 Libri2Mix/Libri3Mix 和 SparseLibriMix 重叠率曲线尚未运行。

### 声纹 trial

同一组 3 位说话人构造 6 个 trial（3 同人、3 不同人），结果为 AUC 1.000、EER 0%、minDCF 0。但样本量过小且来自同一朗读语料，只能验证指标链路，不能外推到 VoxCeleb1-O 或 CN-Celeb。

### 合成日志

一段全程双人重叠音响，以“两个说话人在整段均活跃”的人工 RTTM 为参考，`timeline.json` 测得 DER 11.38%、JER 11.38%，错误全部为遗漏，无 speaker confusion。该参考是人工重叠标签，不是 AMI/AISHELL-4/AliMeeting 的自然话轮标注。

## 全量验收建议

1. Libri2Mix test-clean `min` 与 `max`，加 SparseLibriMix 重叠率曲线。
2. Vox1-O（英文）与 CN-Celeb trial（中文）报告 EER/minDCF。
3. AMI + VoxConverse（英文）、AISHELL-4 + AliMeeting（中文）报告 DER/JER。
4. MUSAN SNR 曲线 + RIRS_NOISES T60 曲线，同时观察分离与声纹是否退化。

