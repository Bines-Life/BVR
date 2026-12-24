"""未知说话人数的分离回归：落盘 WAV 后按原始参考语音打分喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

RATE = 16000


@pytest.fixture
def run(tmp_path):
    """返回 `clip` 与 `extract` 两个工具函数；缺少公开素材或可选分离模型时整条用例跳过。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires public fixtures and the optional separator")

    def clip(name, level, start=0):
        """从素材里截 10 秒，并按 RMS 归一到指定电平。"""
        x = load_audio(Path(root) / name).samples[start * RATE : (start + 10) * RATE]
        return x * (level / np.sqrt(np.mean(x * x)))

    def extract(mix, refs):
        """跑一遍分解，按参考顺序返回 speech 轨道，并顺带校验重构守恒。"""
        # 先压到 0.85 满刻度以内，避免削波把残差校验搅浑。
        gain = min(1.0, 0.85 / np.max(np.abs(mix)))
        mix = mix * gain
        mid = mix if mix.ndim == 1 else mix.mean(axis=1)
        proj = Decomposer(
            DecompositionConfig(auto_download=False, num_threads=4),
            models_dir=os.environ.get("BVR_MODELS_DIR"),
        ).decompose((mix, RATE), tmp_path)

        def read(kind):
            """读出所有指定 `TrackKind` 轨道的采样数据。"""
            return [
                load_audio(tmp_path / t.file).samples
                for t in proj.tracks
                if t.kind == kind
            ]

        speech = read(TrackKind.SPEECH)
        assert proj.metadata["speaker_count_estimated"] and len(speech) == len(refs)
        # 用匈牙利匹配拿到「参考 → 轨道」的排列，后面按这个顺序对齐打分。
        *_, order = permutation_metrics(mid, speech, refs, compute_audio_metrics=False)
        reconstructed = sum(
            speech + read(TrackKind.BACKGROUND) + read(TrackKind.MUSIC_VOCALS)
        )
        # 三类干声相加必须能还原输入，误差超过 1% 说明有能量丢了或被重复计入。
        assert np.linalg.norm(mid - reconstructed) / np.linalg.norm(mid) < 0.01
        return [speech[i] for i in order]

    return clip, extract


@pytest.mark.integration
def test_recovers_two_missing_mono_voices_without_losing_the_third(run):
    """三路单声道人声混在一起，两路原本缺失，验证三路都能各自找回。"""
    clip, extract = run
    n = 8 * RATE
    # 三个说话人用不同电平混入，其中两路刻意压得很低，模拟「被漏检」的声部。
    refs = [
        clip(name, level)[:n]
        for name, level in [
            ("6930-75918-0000.flac", 0.055),
            ("4446-2275-0005.flac", 0.047),
            ("8555-284447-0001.flac", 0.042),
        ]
    ]
    # 截断后的素材长度不齐，补零对齐到同一长度再相加。
    refs = [np.pad(x, (0, n - len(x))) for x in refs]
    tracks = extract(sum(refs), refs)
    # 每路各有 SI-SDR 下限：第三路最难，门槛放宽到 15 dB。
    for t, ref, floor in zip(tracks, refs, (8, 8, 15), strict=True):
        assert si_sdr(t, ref) > floor


@pytest.mark.integration
def test_two_dialogue_stems_keep_their_speaker_across_a_long_song(run):
    """两路对白叠在长歌上，整段节目内说话人映射必须前后一致。"""
    clip, extract = run
    n = 5 * RATE
    # 同一句话平铺三遍，模拟长节目里的重复台词。
    refs = [
        np.tile(clip(name, level)[:n], 3)
        for name, level in [
            ("198-209-0000.ogg", 0.065),
            ("3436-172162-0000.ogg", 0.050),
        ]
    ]
    s = sum(refs)
    # 立体声左右两声道给对白和歌曲不同比例，专门考验声道混叠下的身份保持。
    song = np.tile(clip("Karissa_Hobbs_-_Lets_Go_Fishin.ogg", 0.060, 42)[:n], 3)
    tracks = extract(
        np.column_stack((1.65 * s + 0.75 * song, 0.35 * s + 1.25 * song)), refs
    )
    # 整段只用一套映射，拼接点两侧也要各自达标喵。
    for t, ref in zip(tracks, refs, strict=True):
        assert (
            min(si_sdr(t[k : k + n], ref[k : k + n]) for k in range(0, len(t), n)) > 10
        )


@pytest.mark.integration
@pytest.mark.parametrize("windows,dual_mono", [(1, False), (3, True)])
def test_each_fragment_stays_with_its_speaker(run, windows, dual_mono):
    """单窗与多窗两种情况下，每个片段都要留在原说话人那条轨里。"""
    clip, extract = run
    a = clip("7176-92135-0009.flac", 0.060)[: 4 * RATE]
    b = clip("8455-210777-0023.flac", 0.048)[: 4 * RATE]
    # 多窗场景给第二路加 0.36 秒前导静音，错开两句的起始位置。
    if windows > 1:
        b = np.pad(b, (round(0.36 * RATE), 0))
    n = max(len(a), len(b))
    refs = [np.tile(np.pad(x, (0, n - len(x))), windows) for x in (a, b)]
    mix = sum(refs)
    tracks = extract(np.column_stack([mix, mix]) if dual_mono else mix, refs)
    # 每个 turn 都拿同一套映射打分，拼接点两侧一起算。
    for speaker, ref in zip(tracks, refs, strict=True):
        assert (
            min(
                si_sdr(speaker[k : k + n], ref[k : k + n])
                for k in range(0, len(ref), n)
            )
            > 12
        )


@pytest.mark.integration
@pytest.mark.parametrize("sentences", [1, 3])
def test_recovers_third_voice_from_residual_in_a_merged_two_track_scene(run, sentences):
    """前两路被合并成一条轨时，第三路仍要能从残差里被捞出来。"""
    clip, extract = run
    names = ("7176-92135-0009.flac", "8455-210777-0023.flac", "6829-68769-0002.flac")
    # 三路依次错开 0.36 秒进场，电平也各不相同。
    refs = [
        np.pad(clip(name, level)[: 4 * RATE], (round(offset * RATE), 0))
        for name, level, offset in zip(
            names, (0.060, 0.048, 0.052), (0, 0.36, 0.72), strict=True
        )
    ]
    n = max(map(len, refs))
    refs = [np.tile(np.pad(z, (0, n - len(z))), sentences) for z in refs]
    tracks = extract(sum(refs), refs)
    # 第三路来自残差，阈值按路分别给，第三路 13 dB 最严。
    for t, ref, floor in zip(tracks, refs, (12, 10, 13), strict=True):
        assert (
            min(
                si_sdr(t[lo : lo + n], ref[lo : lo + n]) for lo in range(0, len(ref), n)
            )
            > floor
        )
