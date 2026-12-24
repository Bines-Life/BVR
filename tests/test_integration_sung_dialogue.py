"""前景人声和带唱的伴奏，波形必须分开喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("two,mono", [(True, False), (False, True)])
def test_unknown_count_dialogue_and_simultaneous_singing(tmp_path, two, mono):
    """未知人数的对白与同时进行的演唱：两路对白或单路对白，立体声或单声道。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires public fixtures and optional SepFormer")
    rate = 16000

    def clip(name, start, level):
        """截 5 秒素材，按 RMS 归一化到指定电平；缺素材就跳过。"""
        path = Path(root) / name
        if not path.is_file():
            pytest.skip("fetch benchmarks/stereo_sources.py --music")
        x = load_audio(path).samples[start * rate : (start + 10) * rate]
        return x[: 5 * rate] * (level / np.sqrt(np.mean(x * x)))

    refs = [clip("198-209-0000.ogg", 0, 0.065)]
    song = clip("Karissa_Hobbs_-_Lets_Go_Fishin.ogg", 42, 0.060)
    # two=True 时再加一路对白，否则只留一路。
    if two:
        refs.append(clip("3436-172162-0000.ogg", 0, 0.05))
    voice = sum(refs)
    # 立体声左右声道给对白和歌曲相反的配比，逼模型靠空间线索分开它们。
    mix = np.column_stack([1.65 * voice + 0.75 * song, 0.35 * voice + 1.25 * song])
    gain = min(1.0, 0.85 / np.abs(mix).max())
    mix *= gain
    # 单声道取左右平均；用 float64 累加再转回 float32，别让求和精度拖后腿。
    mid = mix.mean(axis=1, dtype=np.float64).astype("float32")
    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mid if mono else mix, rate), tmp_path)

    def read(kind):
        """读出指定 `TrackKind` 的全部轨道波形。"""
        return [
            load_audio(tmp_path / t.file).samples
            for t in project.tracks
            if t.kind == kind
        ]

    speech = read(TrackKind.SPEECH)
    (vocals,) = read(TrackKind.MUSIC_VOCALS)
    (bg,) = read(TrackKind.BACKGROUND)
    assert len(speech) == len(refs) and project.metadata["speaker_count_estimated"]
    *_, order = permutation_metrics(mid, speech, refs, compute_audio_metrics=False)
    # 双人场景门槛更高：11 dB 对 8 dB。
    assert min(si_sdr(speech[i], r) for i, r in zip(order, refs, strict=True)) > (
        11 if two else 8
    )
    assert np.linalg.norm(vocals) > 0.2 * np.linalg.norm(gain * song)
    # 歌曲可能被拆进 background 和 music_vocals 两边，相加后一起打分。
    assert si_sdr(bg + vocals, song) > (20 if two else 8)
    assert np.linalg.norm(mid - sum(speech) - vocals - bg) / np.linalg.norm(mid) < 0.005


@pytest.mark.integration
def test_uncertain_song_does_not_prevent_recovering_a_verified_speaker(tmp_path):
    """歌能不能拆干净不确定时，已经确认的说话人也必须照样捞出来。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    sources = os.environ.get("BVR_SONG_STEMS")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root or not sources:
        pytest.skip("requires the two public benchmark source directories")
    rate = 16000
    n = rate * 5
    voice = load_audio(Path(root) / "3436-172162-0000.ogg").samples[: rate * 10]
    voice = voice[:n] * (0.05 / np.sqrt(np.mean(voice * voice)))
    # 取 hdemucs 分好的四轨，vocals 单独拿出来当歌曲里的唱，其余三轨合成伴奏。
    stems = [
        load_audio(Path(sources) / f"hdemucs_{kind}_segment.wav").samples[:n]
        for kind in ("vocals", "other", "drums", "bass")
    ]
    music = sum(stems[1:])
    song = stems[0] + music
    scale = 0.055 / np.sqrt(np.mean(song**2))
    v = stems[0] * scale
    music *= scale
    song = v + music
    mix = np.column_stack([0.4 * voice + 1.3 * song, 1.6 * voice + 0.7 * song])
    mix *= min(1.0, 0.85 / np.abs(mix).max())
    p = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, rate), tmp_path)
    (speaker,) = [
        load_audio(tmp_path / t.file).samples
        for t in p.tracks
        if t.kind == TrackKind.SPEECH
    ]
    assert p.metadata["speaker_count_estimated"] and si_sdr(speaker, voice) > 25
    # 如果没导出 music_vocals，至少要给出「背景里可能还有没解决的唱」这条警告。
    if not any(t.kind == TrackKind.MUSIC_VOCALS for t in p.tracks):
        assert "possible_unresolved_vocal_activity_in_background" in p.warnings
