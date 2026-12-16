# BVR 架构

BVR 的主目标是时间线多轨分解；声纹识别是负责说话人身份的子模块。

## 处理链路

```text
母带解码（保留原采样率/声道）
  -> 16 kHz 分析单声道
  -> pyannote segmentation + CAM++/ERes2Net-Base 说话人日志
  -> VoxLock 目标说话人提取 + 残差连续剥离
  -> 声纹库身份映射
  -> AudioSet 时间窗背景分类（music/singing/animal/environment）
  -> Spleeter 全混音伴奏 + 残差歌声
  -> 轨道遮罩、对齐、重采样到母带
  -> master.wav + tracks/*.wav + timeline.json
```

原有 `bvr analyze/enroll/identify/verify` 链路继续作为说话人质量门控、声纹库和阈值校准子系统。BVR 不包含 ASR、语言模型或文字生成。

## 关键不变量

1. **VAD 不是人声证明。** Silero 对清唱、口哨、猫叫等声音可能产生 Speech 候选。必须再由语义模型和语音质量条件确认。
2. **增强器不能作为人声存在的证据。** GTCRN 可能把清唱或动物声增强成类似 Speech 的标签；因此原始片段没有人声证据时直接拒绝，不尝试用降噪“救回”。
3. **干净片段优先保留原始声纹特征。** 只有原始 Speech 不足或干扰较高时才启用增强；增强后再次检查残余干扰和有效人声。
4. **固定窗口减少输入几何漂移。** 默认 ERes2Net-Base 与可选 CAM++ 都按固定 2 秒窗口提取；短片段补零，长片段用 1 秒步长覆盖并补齐尾窗。
5. **声纹模型与嵌入配方必须和声纹库绑定。** SQLite 元数据保存模型 ID、SHA-256、嵌入维度，以及由窗口长度、步长、响度归一化参数组成的 recipe ID。换模型或改变嵌入几何后拒绝打开旧声纹库，避免把不同向量空间的结果做余弦相似度。
6. **原始音频默认不落盘。** 注册只保存每个样本的聚合向量、有效时长和质量分数；查询只返回分数、候选和区域报告。

## 质量与路由

- `speech_probability`：Speech、Male/Female/Child speech、Conversation、Narration、Whispering、Speech synthesizer 中的最高概率。
- `interference_probability`：排除 Speech 类别、静音和房间/室内外场景描述后，最高的事件概率。
- `synthetic_probability`：`Speech synthesizer` 的单独概率，当前仅作为警告信号。
- 注册时会把所有有效窗口两两计算余弦平均，作为 `consistency`。默认低于 0.20 拒绝，低于 0.40 警告。
- 查询时若多窗口一致性低于 0.05，则返回 `ambiguous`，不把多个声音硬合并成一个身份。

## 数据与并发

- 每个操作使用独立 SQLite 连接，开启外键、30 秒 busy timeout 和 WAL。
- 注册替换是 `BEGIN IMMEDIATE` 事务：更新 profile、清理旧样本、写入新样本，要么全部成功，要么全部回滚。
- ONNX 推理对象由各自的锁保护；跨线程调用不会共享可变 stream。
- 注册、识别和验证可以并发读取不同音频；SQLite 写操作由数据库锁串行化。

## 输出状态

| 状态 | 含义 |
| --- | --- |
| `ready` | 至少有一段通过人声和语义门控的语音，可以提取嵌入。 |
| `no_speech` | 没有 VAD 候选，或所有候选都没有足够的人声证据。 |
| `low_quality` | 时长、电平、削波、有效人声或窗口一致性不满足要求。 |
| `identified` | 超过阈值且候选间隔足够。 |
| `unknown` | 没有超过阈值或声纹库为空。 |
| `ambiguous` | 候选太接近，或一个输入内部的说话人窗口互相不一致。 |
| `multiple_speakers` | 不同区域分别稳定匹配到不同已注册说话人。 |

## 不做的事

- 不生成文字。
- 不把声纹向量当作密码或敏感操作的唯一认证因子。
- 不绕过浏览器、录音或系统权限策略。
- 不保存原始音频、凭据或原始模型下载内容到 Git。

