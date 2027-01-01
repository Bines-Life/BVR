"""分离与说话人日志（diarization）的边界行为：补齐、合并、参数校验和 Spleeter 边界脉冲喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import bvr.separation.diarizer as diarizer_module
from bvr.cli import build_parser
from bvr.decomposer import DecompositionConfig
from bvr.errors import ModelError
from bvr.separation import (
    DiarizationResult,
    DiarizationSegment,
    SepFormerSeparator,
    SpleeterSeparator,
    pad_diarization_segments,
)


def test_boundary_padding_expands_into_free_time_and_clips_to_duration() -> None:
    """边界补齐往两边各撑一段，撞到音频末尾就截断，不许越过总时长。"""
    segments = [DiarizationSegment(start=1.0, end=2.0, speaker=0)]

    padded = pad_diarization_segments(segments, 0.25, duration_seconds=4.0)

    assert padded == (DiarizationSegment(start=0.75, end=2.25, speaker=0),)
    # 结尾已经贴到 4.0 秒，向右只能原地不动。
    at_end = pad_diarization_segments(
        [DiarizationSegment(start=3.0, end=4.0, speaker=0)],
        0.5,
        duration_seconds=4.0,
    )
    assert at_end == (DiarizationSegment(start=2.5, end=4.0, speaker=0),)


def test_boundary_padding_keeps_original_overlap_and_fills_short_gap() -> None:
    """0.2 秒的小空隙会被补齐填满，重叠的时间轴保持原样不被改写。"""
    original = [
        DiarizationSegment(start=0.0, end=1.0, speaker=0),
        DiarizationSegment(start=1.2, end=2.0, speaker=1),
    ]

    padded = pad_diarization_segments(original, 0.25, duration_seconds=3.0)

    assert padded == (
        DiarizationSegment(start=0.0, end=1.2, speaker=0),
        DiarizationSegment(start=1.0, end=2.25, speaker=1),
    )
    # 第二段完全落在第一段内部时，两者都不该被补齐改动。
    overlapping = [
        DiarizationSegment(start=0.0, end=2.0, speaker=0),
        DiarizationSegment(start=1.0, end=1.5, speaker=1),
    ]
    assert pad_diarization_segments(overlapping, 0.3, duration_seconds=3.0) == (
        DiarizationSegment(start=0.0, end=2.3, speaker=0),
        DiarizationSegment(start=1.0, end=1.5, speaker=1),
    )


def test_boundary_padding_merges_same_speaker_runs_and_can_be_disabled() -> None:
    """同一人相邻的两段补齐后会并成一段，置信度取较低的那个；传 0 就是关闭，负数报错。"""
    original = [
        DiarizationSegment(start=0.0, end=1.0, speaker=0, confidence=0.8),
        DiarizationSegment(start=1.1, end=2.0, speaker=0, confidence=0.6),
    ]

    assert pad_diarization_segments(original, 0.25) == (
        DiarizationSegment(start=0.0, end=2.25, speaker=0, confidence=0.6),
    )
    assert pad_diarization_segments(original, 0.0) == tuple(original)
    with pytest.raises(ValueError, match="negative"):
        pad_diarization_segments(original, -0.1)


def test_decomposition_config_validates_boundary_padding() -> None:
    """配置默认值要钉住，越界的补齐值、人数模式和相似度阈值都要抛 ValueError。"""
    config = DecompositionConfig()
    assert config.diarization_boundary_padding_seconds == 0.25
    assert config.speaker_count_mode == "adaptive"
    assert config.diarization_embedding == "eres2net_base"
    assert config.min_speaker_eigengap == 0.01
    assert config.max_speakers == 8
    assert config.diarization_batch_size == 1
    assert config.enforce_extraction_consistency is True
    assert config.enable_crosstalk_gating is True
    assert config.music_first_speaker_similarity == 0.50
    # 0 是合法的，表示关掉边界补齐。
    assert (
        DecompositionConfig(
            diarization_boundary_padding_seconds=0.0
        ).diarization_boundary_padding_seconds
        == 0.0
    )
    with pytest.raises(ValueError, match="diarization_boundary_padding_seconds"):
        DecompositionConfig(diarization_boundary_padding_seconds=-0.1)
    assert DecompositionConfig(diarization_batch_size=4).diarization_batch_size == 4
    with pytest.raises(ValueError, match="diarization_batch_size"):
        DecompositionConfig(diarization_batch_size=0)
    with pytest.raises(ValueError, match="speaker_count_mode"):
        DecompositionConfig(speaker_count_mode="fixed")
    with pytest.raises(ValueError, match="extraction_consistency_threshold"):
        DecompositionConfig(extraction_consistency_threshold=1.2)
    with pytest.raises(ValueError, match="music_first_speaker_similarity"):
        DecompositionConfig(music_first_speaker_similarity=1.2)


def test_cli_exposes_boundary_padding_and_zero_disables_it() -> None:
    """CLI 上 `--boundary-padding 0` 能关掉补齐，各种开关和默认值也要对得上。"""
    parser = build_parser()
    diarize = parser.parse_args(["diarize", "meeting.wav", "--boundary-padding", "0"])
    decompose = parser.parse_args(["decompose", "meeting.wav", "--out", "project"])

    assert diarize.boundary_padding == 0.0
    assert decompose.diarization_boundary_padding == 0.25
    assert diarize.speaker_count_mode == "adaptive"
    assert decompose.speaker_count_mode == "adaptive"
    assert diarize.embedding == "eres2net_base"
    assert decompose.diarization_embedding == "eres2net_base"
    assert diarize.max_speakers == 8
    assert decompose.max_speakers == 8
    assert diarize.diarization_batch_size == 1
    assert decompose.diarization_batch_size == 1
    # 显式传一组非默认参数，检查每个都能解析到正确的字段上。
    adaptive = parser.parse_args(
        [
            "decompose",
            "meeting.wav",
            "--out",
            "project",
            "--speaker-count-mode",
            "threshold",
            "--min-speaker-eigengap",
            "0.2",
            "--music-first-speaker-similarity",
            "0.62",
            "--no-extraction-consistency",
            "--no-crosstalk-gating",
            "--diarization-batch-size",
            "4",
        ]
    )
    assert adaptive.speaker_count_mode == "threshold"
    assert adaptive.min_speaker_eigengap == 0.2
    assert adaptive.no_extraction_consistency is True
    assert adaptive.no_crosstalk_gating is True
    assert adaptive.music_first_speaker_similarity == 0.62
    assert adaptive.diarization_batch_size == 4
    diarize_batch = parser.parse_args(
        ["diarize", "meeting.wav", "--diarization-batch-size", "4"]
    )
    assert diarize_batch.diarization_batch_size == 4


def test_sherpa_diarizer_enables_cluster_confidence_and_pads_segments(
    tmp_path, monkeypatch
) -> None:
    """sherpa 后端要打开聚类置信度输出，并对返回的片段做边界补齐，原始片段另存一份。"""
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")
    captured = {}

    class FakeDiarizer:
        """替身 sherpa 分离器：只记下配置，并固定吐一段 1.0~2.0 秒的结果。"""

        sample_rate = 16000

        def __init__(self, config):
            """把传入的配置存到 `captured`，方便断言聚类选项。"""
            captured["config"] = config

        def process(self, audio):
            """忽略音频，返回一条带置信度的片段，以及一个排序用的空壳方法。"""
            segments = [
                SimpleNamespace(
                    start=1.0,
                    end=2.0,
                    speaker=0,
                    confidence=0.7,
                )
            ]
            return SimpleNamespace(
                sort_by_start_time=lambda: segments,
                num_speakers=1,
            )

    monkeypatch.setattr(
        diarizer_module.sherpa_onnx,
        "OfflineSpeakerDiarization",
        FakeDiarizer,
    )
    diarizer = diarizer_module.SherpaDiarizer(
        segmentation,
        embedding,
        cluster_threshold=0.85,
        boundary_padding_seconds=0.25,
        speaker_count_mode="threshold",
        num_threads=1,
    )
    result = diarizer.process(np.zeros(3 * 16000, dtype=np.float32))

    # 聚类置信度必须开启，阈值也要原样透传。
    assert captured["config"].clustering.compute_confidence is True
    assert captured["config"].clustering.threshold == pytest.approx(0.85)
    # segments 是补齐后的结果（0.75~2.25），raw_segments 保留原始的 1.0~2.0。
    assert result.segments == (
        DiarizationSegment(
            start=0.75,
            end=2.25,
            speaker=0,
            confidence=0.7,
        ),
    )
    assert result.raw_segments == (
        DiarizationSegment(
            start=1.0,
            end=2.0,
            speaker=0,
            confidence=0.7,
        ),
    )


def test_adaptive_diarizer_delegates_to_chunk_slot_backend(
    tmp_path, monkeypatch
) -> None:
    """自适应模式下要把两个模型路径和各项参数透传给 chunk slot 后端，并原样转交结果。"""
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")
    captured = {}

    class FakeAdaptiveDiarizer:
        """替身自适应 diarizer：记下构造参数与 `process` 收到的采样数。"""

        def __init__(self, segmentation_model, embedding_model, **kwargs):
            """保存两个模型路径和所有关键字参数，顺手补上采样率属性。"""
            captured["models"] = (segmentation_model, embedding_model)
            captured["kwargs"] = kwargs
            self.sample_rate = 16000

        def process(self, samples, sample_rate):
            """记录输入长度与采样率，固定返回一个单人结果。"""
            captured["samples"] = len(samples)
            captured["sample_rate"] = sample_rate
            return DiarizationResult(
                segments=(DiarizationSegment(0.0, 1.0, 0),),
                num_speakers=1,
                clustering={"estimated": True, "num_speakers": 1},
            )

    monkeypatch.setattr(
        diarizer_module,
        "AdaptivePyannoteDiarizer",
        FakeAdaptiveDiarizer,
    )
    diarizer = diarizer_module.SherpaDiarizer(
        segmentation,
        embedding,
        boundary_padding_seconds=0.0,
        min_speaker_eigengap=0.2,
        max_speakers=5,
        batch_size=4,
        num_threads=1,
    )

    result = diarizer.process(np.zeros(2 * 16000, dtype=np.float32))

    # 模型路径、人数上限、eigengap、补齐时长和采样数一个都不能漏传。
    assert captured["models"] == (segmentation, embedding)
    assert captured["kwargs"]["max_speakers"] == 5
    assert captured["kwargs"]["min_speaker_eigengap"] == 0.2
    assert captured["kwargs"]["boundary_padding_seconds"] == 0.0
    assert captured["kwargs"]["batch_size"] == 4
    assert diarizer.batch_size == 4
    assert captured["samples"] == 2 * 16000
    assert result.num_speakers == 1
    assert result.clustering == {"estimated": True, "num_speakers": 1}


def test_sherpa_diarizer_rejects_non_positive_batch_size(tmp_path) -> None:
    """batch_size 必须为正整数，0 或负数在构造阶段直接拒绝。"""
    segmentation = tmp_path / "segmentation.onnx"
    embedding = tmp_path / "embedding.onnx"
    segmentation.write_bytes(b"placeholder")
    embedding.write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="batch_size"):
        diarizer_module.SherpaDiarizer(segmentation, embedding, batch_size=0)


@pytest.mark.parametrize(
    "data", [np.empty((2, 0)), np.ones(8), np.ones((8, 2)), [[np.nan]], [[np.inf]]]
)
def test_spleeter_rejects_invalid_stems_before_reconstruction(data):
    separator = object.__new__(SpleeterSeparator)
    separator._separator = SimpleNamespace(
        process=lambda samples, sample_rate: SimpleNamespace(
            stems=(SimpleNamespace(data=samples), SimpleNamespace(data=data)),
            sample_rate=sample_rate,
        )
    )
    with pytest.raises(ModelError, match="Spleeter"):
        separator.separate(np.ones(8, dtype=np.float32))


def test_spleeter_separator_suppresses_boundary_impulses_without_truncating_output() -> (
    None
):
    """Spleeter 在首尾 guard 区内的边界脉冲要被压成 0，中间部分一个采样都不许被截掉。"""
    samples = np.linspace(0.05, 0.25, 4096, dtype=np.float32)
    vocal_stem = samples.copy()
    accompaniment_stem = -0.5 * samples
    # 人为在开头、结尾各插几个巨大脉冲，还有几个落在 guard 区内侧当边界用例。
    vocal_stem[2] = 1200.0
    accompaniment_stem[3] = -900.0
    vocal_stem[-3] = -800.0
    accompaniment_stem[-4] = 700.0
    vocal_stem[-200] = 500.0
    accompaniment_stem[-201] = -600.0

    class FakeSpleeter:
        """替身 Spleeter：校验输入形状后，把两个声道拼成一对 stems 返回。"""

        def process(self, samples, sample_rate):
            """确认进来的是双声道 4096 采样、16 kHz，然后原样吐出两条轨。"""
            assert samples.shape == (2, 4096)
            assert sample_rate == 16000
            stems = (
                SimpleNamespace(data=np.stack([vocal_stem, vocal_stem])),
                SimpleNamespace(
                    data=np.stack([accompaniment_stem, accompaniment_stem])
                ),
            )
            return SimpleNamespace(stems=stems, sample_rate=16000)

    # 绕过构造函数直接塞一个假内部实现，只测 `separate` 的边界处理。
    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=16000)

    # guard 长度由常量算出，512 采样也就是 32 ms，这里把数字钉死防止被悄悄改大。
    guard = round(SpleeterSeparator._BOUNDARY_TRANSIENT_SECONDS * 16000)
    assert guard == 512
    assert vocals.shape == samples.shape
    assert accompaniment.shape == samples.shape
    assert vocals.dtype == accompaniment.dtype == np.float32
    # 两端 guard 区里的脉冲全被清零。
    assert vocals[2] == 0.0
    assert accompaniment[3] == 0.0
    assert vocals[-3] == 0.0
    assert accompaniment[-4] == 0.0
    assert vocals[-200] == 0.0
    assert accompaniment[-201] == 0.0
    # guard 之外的值保持原样，没有被缩放或截断。
    assert vocals[guard // 4] == samples[guard // 4]
    assert accompaniment[guard // 4] == -0.5 * samples[guard // 4]
    assert vocals[-guard // 4] == samples[-guard // 4]
    assert vocals[-100] == samples[-100]
    np.testing.assert_array_equal(vocals[guard:-guard], samples[guard:-guard])
    np.testing.assert_array_equal(
        accompaniment[guard:-guard],
        -0.5 * samples[guard:-guard],
    )


def test_spleeter_separator_preserves_a_real_onset_at_sample_zero() -> None:
    """第 0 个采样就是真实起音时，不能把它当边界脉冲清掉，整段要原样保留。"""
    samples = np.linspace(0.05, 0.25, 4096, dtype=np.float32)
    vocal_stem = samples.copy()
    accompaniment_stem = -0.5 * samples

    class FakeSpleeter:
        """替身 Spleeter：不做形状检查，直接返回两条干净的 stem。"""

        def process(self, samples, sample_rate):
            """把同一对 stem 复制到左右声道后返回。"""
            stems = (
                SimpleNamespace(data=np.stack([vocal_stem, vocal_stem])),
                SimpleNamespace(
                    data=np.stack([accompaniment_stem, accompaniment_stem])
                ),
            )
            return SimpleNamespace(stems=stems, sample_rate=16000)

    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=16000)

    # 没有脉冲时输出应与输入逐点相同，包括第 0 个采样。
    np.testing.assert_array_equal(vocals, samples)
    np.testing.assert_array_equal(accompaniment, -0.5 * samples)


def test_spleeter_separator_chunks_long_audio_with_short_overlap() -> None:
    """超过单块上限的长音频要分块处理，尾块收短并靠交叉淡化无缝拼回原长度。"""
    sample_rate = 1000
    samples = np.linspace(0.05, 0.25, 65 * sample_rate, dtype=np.float32)
    calls: list[int] = []

    class FakeSpleeter:
        """替身 Spleeter：记录每块长度，并把输入原样作为两路 stem 返回。"""

        def process(self, samples, sample_rate):
            """校验双声道输入，返回按固定比例缩放的两条 stem。"""
            assert samples.shape[0] == 2
            assert sample_rate == 1000
            calls.append(samples.shape[1])
            mono = samples[0]
            stems = (
                SimpleNamespace(data=np.stack([mono, mono])),
                SimpleNamespace(data=np.stack([-0.5 * mono, -0.5 * mono])),
            )
            return SimpleNamespace(stems=stems, sample_rate=sample_rate)

    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=sample_rate)

    # 60 秒整块加一个 7 秒尾块，相邻两块共享 2 秒交叉淡化区。
    assert calls == [60_000, 7_000]
    assert vocals.shape == accompaniment.shape == samples.shape
    assert vocals.dtype == accompaniment.dtype == np.float32
    np.testing.assert_allclose(vocals, samples, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(accompaniment, -0.5 * samples, rtol=1e-6, atol=1e-7)


def test_spleeter_single_sample_crossfade_keeps_full_weight() -> None:
    """交叉淡化区只剩一个采样点时不能把两端权重都乘成零喵。"""
    np.testing.assert_array_equal(
        SpleeterSeparator._crossfade_ramp(1, rising=True),
        np.ones(1, dtype=np.float32),
    )


def test_spleeter_keeps_sixty_second_audio_in_a_single_call() -> None:
    """不超过 60 秒的音频保持单次推理，避免分块边界改变原有分轨结果喵。"""
    sample_rate = 1000
    samples = np.linspace(0.05, 0.25, 60 * sample_rate, dtype=np.float32)
    calls: list[int] = []

    class FakeSpleeter:
        """替身 Spleeter：记录单次输入长度并原样返回两条 stem。"""

        def process(self, samples, sample_rate):
            """返回与输入同长的两条 stem。"""
            calls.append(samples.shape[1])
            mono = samples[0]
            stems = (
                SimpleNamespace(data=np.stack([mono, mono])),
                SimpleNamespace(data=np.stack([mono, mono])),
            )
            return SimpleNamespace(stems=stems, sample_rate=sample_rate)

    separator = object.__new__(SpleeterSeparator)
    separator._separator = FakeSpleeter()

    vocals, accompaniment = separator.separate(samples, sample_rate=sample_rate)

    assert calls == [60_000]
    np.testing.assert_array_equal(vocals, samples)
    np.testing.assert_array_equal(accompaniment, samples)


def test_sepformer_chunks_long_audio_and_crossfades_each_source() -> None:
    """超长输入会被限制在 8 秒块内，三路输出按权重拼回原始长度喵。"""
    sample_rate = SepFormerSeparator.sample_rate
    calls: list[int] = []
    separator = object.__new__(SepFormerSeparator)

    def fake_direct(audio: np.ndarray) -> tuple[np.ndarray, ...]:
        """记录每次送入模型的长度，并返回三个不同常量作为三路输出。"""
        calls.append(len(audio))
        return tuple(
            np.full(len(audio), float(index + 1), dtype=np.float32)
            for index in range(separator.num_sources)
        )

    separator._separate_direct = fake_direct  # type: ignore[method-assign]
    samples = np.zeros(13 * sample_rate, dtype=np.float32)

    outputs = separator.separate(samples)

    assert calls == [8 * sample_rate, 7 * sample_rate]
    assert all(output.shape == samples.shape for output in outputs)
    assert all(output.dtype == np.float32 for output in outputs)
    for index, output in enumerate(outputs, 1):
        np.testing.assert_allclose(output, index, rtol=1e-6, atol=1e-6)


def test_sepformer_keeps_ten_second_audio_on_direct_path() -> None:
    """不超过 10 秒的输入仍走单次模型推理，保持现有短音频行为喵。"""
    sample_rate = SepFormerSeparator.sample_rate
    calls: list[int] = []
    separator = object.__new__(SepFormerSeparator)

    def fake_direct(audio: np.ndarray) -> tuple[np.ndarray, ...]:
        """记录单次输入长度并返回三路空信号。"""
        calls.append(len(audio))
        return tuple(np.zeros_like(audio) for _ in range(separator.num_sources))

    separator._separate_direct = fake_direct  # type: ignore[method-assign]
    separator.separate(np.zeros(10 * sample_rate, dtype=np.float32))

    assert calls == [10 * sample_rate]


def test_sepformer_separate_bounded_chunks_nine_second_audio() -> None:
    """调用方可以要求更小的单次上限，九秒输入会被切成两块八秒以内的片段喵。"""
    sample_rate = SepFormerSeparator.sample_rate
    calls: list[int] = []
    separator = object.__new__(SepFormerSeparator)

    def fake_direct(audio: np.ndarray) -> tuple[np.ndarray, ...]:
        """记录每块长度并返回三路常量信号。"""
        calls.append(len(audio))
        return tuple(np.ones_like(audio) for _ in range(separator.num_sources))

    separator._separate_direct = fake_direct  # type: ignore[method-assign]
    outputs = separator.separate_bounded(
        np.zeros(9 * sample_rate, dtype=np.float32), max_seconds=8.0
    )

    assert calls == [8 * sample_rate, 3 * sample_rate]
    assert all(len(output) == 9 * sample_rate for output in outputs)


def test_sepformer_follows_speakers_when_each_chunk_changes_slots(monkeypatch):
    """共享区能确认身份时，两次不同的槽位交换都必须在淡化之前还原。"""
    separator = object.__new__(SepFormerSeparator)
    rate = separator.sample_rate
    refs = np.random.default_rng(42).normal(0, 0.1, (3, 17 * rate)).astype("float32")
    chunks = iter(((0, (0, 1, 2)), (6, (2, 0, 1)), (12, (1, 0, 2))))

    def permuted(x):
        offset, slots = next(chunks)
        start = offset * rate
        return tuple(refs[i, start : start + len(x)] for i in slots)

    monkeypatch.setattr(separator, "_separate_direct", permuted)
    actual = separator.separate(refs.sum(axis=0))
    np.testing.assert_allclose(actual, refs, atol=1e-7)


def test_sepformer_keeps_order_without_unique_overlap_evidence(monkeypatch):
    """两个槽位共享完全相同的串音，另外一条是静音，不能据此重排后半段。"""
    separator = object.__new__(SepFormerSeparator)
    rate = separator.sample_rate
    common = np.random.default_rng(73).normal(0, 0.1, 2 * rate).astype("float32")
    left = np.zeros((3, 8 * rate), dtype="float32")
    left[:2, -len(common) :] = common
    right = np.zeros((3, 5 * rate), dtype="float32")
    right[1:, : len(common)] = common
    right[:, -1] = [1, 2, 3]
    chunks = iter((left, right))
    monkeypatch.setattr(separator, "_separate_direct", lambda x: tuple(next(chunks)))
    actual = separator.separate(np.zeros(11 * rate, dtype="float32"))
    np.testing.assert_array_equal(np.stack(actual)[:, -1], [1, 2, 3])


def test_sepformer_keeps_unmatched_slot_when_one_voice_continues(monkeypatch):
    """只有一个人的语音跨块持续时，第三个没有冲突的槽位保持原样。"""
    separator = object.__new__(SepFormerSeparator)
    rate = separator.sample_rate
    common = np.random.default_rng(19).normal(0, 0.1, 2 * rate).astype("float32")
    left = np.zeros((3, 8 * rate), dtype="float32")
    left[0, -len(common) :] = common
    right = np.zeros((3, 4 * rate), dtype="float32")
    right[1, : len(common)] = common
    right[:, -1] = [1, 2, 3]
    chunks = iter((left, right))
    monkeypatch.setattr(separator, "_separate_direct", lambda x: tuple(next(chunks)))
    actual = separator.separate_bounded(
        np.zeros(10 * rate, dtype="float32"), max_seconds=8
    )
    np.testing.assert_array_equal(np.stack(actual)[:, -1], [2, 1, 3])
