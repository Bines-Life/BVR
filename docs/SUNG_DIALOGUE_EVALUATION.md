# 说话人与背景歌手同时发声

本文记录当时版本的结果；未知人数单声道及带歌声的后续结果见[独立复核评测](INDEPENDENT_DIALOGUE_EVALUATION.md)。

这组回归检查一个容易误判的结果：BVR 导出了两条有人声的轨，但其中一条是歌曲里的歌手，而非第二位说话人。还检查相同歌曲下真正有两位说话人时，过滤歌声会不会把对白合并。

使用提交 `aad980c` 作基线，分别对完全相同的输入运行默认离线分解，四线程、不指定人数。15 个样本来自 3 首歌，包含声道、歌手响度、说话人和重叠方式的变化，另有移除歌手的器乐反例；并非 15 首不同歌曲。下表 SI-SDR（dB）越高表示波形越接近原声。以整条轨匹配说话人，缺轨记为空。

| 案例 | 真实对白数 | 导出轨数：旧 → 新 | 旧版对白 SI-SDR | 新版对白 SI-SDR |
| --- | ---: | ---: | ---: | ---: |
| 旁白＋Karissa Hobbs 歌曲，声像分开 | 1 | 2 → 1 | 9.91 | 50.16 |
| 上一混音的单声道下混 | 1 | 2 → 1 | 9.91 | 9.91 |
| 两人全程重叠，共同叠在同一首歌上 | 2 | 2 → 2 | 9.55 / 6.04 | 16.02 / 14.89 |
| 两人轮流说话，同一首歌持续演唱 | 2 | 3 → 2 | 1.49 / 0.88 | 40.32 / 38.42 |
| 不同的旁白和歌曲 NightOwl，声像分开 | 1 | 1 → 1 | 4.45 | 47.01 |

人数正确从 6/15 到 9/15。前四行均导出了歌声轨；该歌曲只有整首歌的原声，不能把“背景＋歌声”的分数当作歌手单轨质量。单声道例中对白和背景 WAV 与旧版对应文件相同：变化是原先被错报为说话人的音频进入歌声轨。在 NightOwl 单人样本中，BVR 保住了已有对白且改善了波形，但没有可靠识别出歌手，保留未分类人声提示。高分来自固定声像的线性混音，不代表真实房间或任意配乐电影都能达到这个水平。

其余 10 个样本的所有导出分轨 WAV 与基线逐字节相同。其中仍有严重失败：NightOwl 上两位同时说话的人只有 −6.86 / −1.42 dB；另一首 Falcon 69 的中文混音仍漏掉唯一的说话人；15 秒循环混音保持两轨，但其中一条只有 0.11 dB。Falcon 69 与 NightOwl 有独立的歌手参考，本轮没有在这两首歌上证明歌手轨质量提升。15 组中对白＋背景＋歌声的最大相对重建误差小于 0.003；能还原混音并不代表分给了正确的人。

既有的 12 组配乐回归里，除已知的“一人＋歌曲”外，其余 11 组分轨 WAV 未变。另复跑《瑞克和莫蒂》两人和《猪猪侠》三人的既有真实视频断言；含歌曲的飞书视频 6 条导出分轨与上一版逐字节相同。

## 实现依据

- 单声道也能纠正错误：在被当成对白的分轨上检测唱词，并从去掉其他说话人的混音中用 Spleeter 独立估计歌声。只有两次都得到歌唱证据、波形一致、同一时刻另有独立对白才转移音频。只移动确认的时间范围，原有对白、背景与歌声的总和不变。[Spleeter 的两轨模型定义](https://github.com/deezer/spleeter#about) 是人声和伴奏；直接对原混音用它不能区分旁白与歌手。
- 当对白节目音和歌曲占据不同而稳定的立体声位置时，可以先恢复整个对白信号。位置估计借鉴 [Parra 与 Sajda：利用协方差变化做盲分离](https://www.jmlr.org/papers/v4/parra03a.html)，再用时频点核对位置是否稳定。对白信号本身可能含多人：使用现有 SepFormer，并将结果与原分轨逐段匹配；分离器返回的通道数不是说话人数。不调整声纹模型或注册阈值。
- 即使歌声标签不可靠，也只有能将原先每位说话人的内容一一对应到不同新轨时，才单独改善对白。此时不凭音乐证据删人。仍无法分类的音乐人声保留在背景，由时间线标出。没有可用空间信息也不会妨碍前述单声道纠错。

## 复跑与试听

~~~sh
python benchmarks/stereo_sources.py public-audio --music
python benchmarks/song_sources.py song-stems
python benchmarks/sung_dialogue.py public-audio song-stems song-report --models-dir /path/to/models
~~~

抓取脚本校验 SHA-256。对白和 Karissa Hobbs 的歌曲来自 [librosa 样例](https://github.com/librosa/data/tree/main/audio)及既有中文样本。Falcon 69 取自 [stempeg 的原始分轨容器](https://github.com/faroit/stempeg/tree/master/stempeg/data)，NightOwl 使用 [torchaudio Hybrid Demucs 教程列出的四条参考原轨](https://github.com/pytorch/audio/blob/main/examples/tutorials/hybrid_demucs_tutorial.py)，没有将这些参考或声像参数交给 BVR。评测需可选 SepFormer 及离线模型。每个案例保存原混音、可用的干净参照、BVR 分轨、时间线与指标；比较两个版本时，应在两个不同的空目录运行。

设置 `BVR_RUN_INTEGRATION=1`、`BVR_STEREO_TEST_SOURCES`、`BVR_SONG_STEMS` 和 `BVR_MODELS_DIR` 后，`tests/test_integration_sung_dialogue.py` 会用真实模型断言双人重叠、单声道歌手误报和独立歌曲上的对白质量。
