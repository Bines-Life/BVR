# BVR 对白盲测 46

54 位真人朗读者的 91 条完整语句合成了 46 段 16 kHz 单声道混音。普通话和英语各 23 段，其中 11 段单人、25 段双人、10 段三人。用例覆盖独白、轮流、同时起声、错开后重叠、低 10 dB 的插话，以及有色噪声、离散回声和合成器配乐。添加噪声或配乐时，整段语音相对背景的信噪比为 4 或 10 dB。全部样本在运行前固定。

普通话来自 [AISHELL-1 test](https://huggingface.co/datasets/TwinkStart/AISHELL-1/tree/2a509ef3a7a88d3234205eaeecba39fdd9d50518/data)，英语来自 [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test)。每段内部说话人互异，91 条原始语句均不同，说话人可跨用例复用。盲测指分轨时只给混音。两份语料与各模型训练集的重合情况未经审计。结果描述合成朗读条件下的回归表现。

## 首次实测

下表保留原始转写实验。新版本的逐人分轨、带噪背景和母带重建对照见[人声分轨与背景还原实测](../../docs/SPEECH_SEPARATION_RESULTS.md)。

| 用例 | 人数正确 | 原混音 PI-WER | BVR 分轨 PI-WER | 参考轨 PI-WER | 人数正确且全员 ≥8 dB |
|---|---:|---:|---:|---:|---:|
| 全部 | 27/46 | 61.9% | 51.7% | 6.6% | 12/46 |
| 1 人 | 10/11 | 10.0% | 30.0% | 8.6% | 4/11 |
| 2 人 | 16/25 | 58.5% | 35.1% | 5.0% | 8/25 |
| 3 人 | 1/10 | 90.7% | 92.9% | 9.0% | 0/10 |

全部 1,088 个参考字词中，原混音有 673 个编辑错误，BVR 分轨有 562 个，参考轨有 72 个。BVR 在 15 段里少出轨，在 4 段里多出轨。三人组仅 BVR-043 的人数正确，但它的三条轨都低于 0 dB SI-SDR，转写有 35/35 个编辑错误。作为成功对照，普通话 BVR-031 的两人分别达到 12.65 和 11.10 dB SI-SDR，转写有 1/31 个编辑错误，直接转写混音有 19/31 个。

按语种看，英语组分轨 PI-WER 为 29.8%，普通话组为 69.2%。普通话样本可观察到简繁差异。另用 OpenCC t2s 统一字形后重新匹配，普通话分轨为 68.4%，混音为 65.2%，参考轨为 9.4%。这个复核仅改变文本计分。

用例级结果保存在 [baseline.json](baseline.json)。

## 文件和试听

- 打开结果包中的 `report.html`，可以逐段对听混音、原声与分轨，并查看原文和实际转写。
- `manifest.json` 固定原句 ID、说话人、原文、源分片、文件哈希、裁去的首尾静音、放置位置、相对增益和混音 PCM 哈希。PCM 哈希基于小端 float32 单声道采样。
- `cases/<ID>/mix.wav` 是唯一的 BVR 输入。`ref-*.wav` 是时间和增益对齐的原声，回声用例包含各自的反射。所有人声参考加 `background.wav` 可逐采样重建混音。
- `projects/<ID>/` 是 BVR 工程。各工程的 `run.json` 记录输入文件 SHA-256、代码提交、模型目录和耗时。`scores.json` 包含逐条转写、字词数、编辑错误数、逐人整轨 SI-SDR，以及按人数、背景和说话方式的汇总。

## 复跑

在 BVR 仓库根目录运行。分轨使用装有 BVR 和 SepFormer 可选依赖的环境，`MODELS` 指向离线模型目录。首次测量使用 `f61c1bf`，其源码树与 `feat/multi` 的 `5252ca9` 相同。BVR 使用默认盲人数配置，启动时只按目录找到混音。每段的原文、参考轨、真实人数和声纹均不参与推理。

~~~sh
BENCH=benchmarks/bvr_dialogue_46
OUT=.bvr-cache/bvr-dialogue-46
SRC_CACHE="$HOME/.cache/bvr-eval/bvr-dialogue-46/sources"
uv run --no-project --python 3.12 --with pyarrow==26.0.1 --with numpy==2.5.5 --with scipy==1.18.1 --with soundfile==0.14.0 python "$BENCH/build.py" "$OUT" "$SRC_CACHE"
cmp "$BENCH/manifest.json" "$OUT/manifest.json"
python "$BENCH/separate.py" "$OUT" "$MODELS" --workers 3 --threads 2
~~~

从结果包复测时，把 `cases/` 和 `manifest.json` 复制到新输出目录，直接运行分轨。缓存结果须匹配输入校验值、代码版本与配置。更换模型权重时请使用新输出目录。

转写使用 Apple Silicon 上的完整 FP16 Whisper large-v3。把[固定版本的 MLX 权重](https://huggingface.co/mlx-community/whisper-large-v3-mlx/tree/49e6aa286ad60c14352c404340ded53710378a11)中的 `config.json` 和 `weights.npz` 放入 `WEIGHTS` 目录。权重文件 SHA-256 为 `05ff791ce3630fae47e7c51004e9666204d786246ec07cac6110af768099b40d`。

~~~sh
for stage in sources outputs; do
  uv run --no-project --python 3.12 --with mlx-whisper==0.4.3 --with soundfile python "$BENCH/transcribe.py" "$OUT" "$WEIGHTS" "$stage"
done
uv run --no-project --python 3.12 --with opencc-python-reimplemented==0.1.7 python "$BENCH/score.py" "$OUT" --simplified-zh
python "$BENCH/report.py" "$OUT"
~~~

## 计分

原混音、逐人参考和 BVR 语音轨使用相同的 ASR 设置。给 ASR 指定用例语言，温度为零，无参考文本或上文提示。文本做 NFKC 和大小写归一化，中文按字、英文按词，保留词内撇号。简繁字按各自字符计分。每段将参考与系统转写按最小编辑距离做一次整段一对一匹配，缺失的流以空串补齐，多余输出中的字词计作插入。总体 PI-WER 为全部编辑错误数除以全部参考字词数。混音基线把整段作为一条输出；参考轨基线反映同一 ASR 在已有人声分轨时的错误。

人数统计 BVR 导出且波形峰值大于 1e-5 的 speech 轨。波形质量另做整段一对一 SI-SDR 匹配。“全员 ≥8 dB”要求人数正确且每个人都达到门槛。缺轨及多轨用例都纳入分母。
