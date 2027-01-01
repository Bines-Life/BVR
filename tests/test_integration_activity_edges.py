"""用整段录音共用一个说话人分配的方式，给真实导出的 WAV 打分喵。"""

import csv
import json
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import permutation_metrics, si_sdr


def export_case(tmp_path, count, row, env, stop=None):
    """读取 LibriMix 配方拼出混音并跑一遍分解，返回混音、参考、轨道、分轨、匹配顺序和背景。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not os.environ.get(env):
        pytest.skip("requires pinned LibriMix fixtures and local separation models")
    root = Path(os.environ[env])
    # 第 row 行的配方记录决定了这一条混音用哪几段素材、各乘多少增益。
    with (root / f"libri{count}mix_test-clean.csv").open(newline="") as f:
        recipe = next(islice(csv.DictReader(f), row - 1, None))
    refs = []
    for i in range(1, count + 1):
        x, sr = sf.read(root / Path(recipe[f"source_{i}_path"]).name, dtype="float32")
        assert sr == 16000
        refs.append(x * float(recipe[f"source_{i}_gain"]))
    # 所有参考截到同一长度，`stop` 给了就再按秒数提前截断。
    n = min(map(len, refs))
    if stop is not None:
        n = min(n, round(stop * sr))
    refs = [s[:n] for s in refs]
    # 统一缩放让混音峰值不超过 0.85，防止削波；参考也跟着乘同一增益喵。
    gain = min(1, 0.85 / np.abs(sum(refs)).max())
    mix = sum(refs) * gain
    refs = [s * gain for s in refs]
    timeline = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, sr), tmp_path)
    tracks = [t for t in timeline.tracks if t.kind is TrackKind.SPEECH]
    assert timeline.metadata["speaker_count_estimated"] and len(tracks) == count

    def read(t):
        """按输出文件的采样率读回整条轨，顺便确认长度和采样率跟混音一致。"""
        samples, rate = sf.read(tmp_path / t.file, dtype="float32")
        assert samples.shape == mix.shape and rate == sr
        return samples

    stems = [read(t) for t in tracks]
    # 最后一个元素是分轨到参考的最佳排列，后面各断言都按这个顺序对齐。
    order = permutation_metrics(mix, stems, refs, compute_audio_metrics=False)[-1]
    background = sum(
        (read(t) for t in timeline.tracks if t.kind is TrackKind.BACKGROUND),
        start=np.zeros_like(mix),
    )
    return mix, refs, tracks, stems, order, background


@pytest.mark.integration
@pytest.mark.parametrize(
    "count,row,env,floors",
    [
        (3, 19, "BVR_LIBRIMIX_HOLDOUT_TEST_SOURCES", (15, 10, 8)),
        (2, 30, "BVR_LIBRIMIX_EDGE_TEST_SOURCES", (16, 11)),
    ],
)
def test_unknown_count_preserves_each_overlapping_reader(
    tmp_path, count, row, env, floors
):
    """未知人数的整段分解里，每个重叠说话的朗读者都要被完整保留下来。"""
    mix, refs, tracks, stems, order, background = export_case(tmp_path, count, row, env)
    n, sr = len(mix), 16000
    # 按 320 点一帧算参考能量，再用相对峰值 -35 dB 且不低于 -55 dB 判同时发声。
    power = (np.pad(refs, ((0, 0), (0, -n % 320))).reshape(count, -1, 320) ** 2).mean(
        axis=2
    )
    simultaneous = (
        (power > np.maximum(10**-5.5, power.max(axis=1, keepdims=True) * 10**-3.5))
        .all(axis=0)
        .repeat(320)[:n]
    )
    # 素材得真的有足够长的全员重叠段，不然这测试就白测了喵。
    assert simultaneous.sum() > (1.8 if count == 3 else 4.8) * sr
    for i, ref, floor in zip(order, refs, floors, strict=True):
        assert si_sdr(stems[i], ref) > floor
        # 全员重叠时还能拆开，指标只允许比整段低 1 dB。
        assert si_sdr(stems[i][simultaneous], ref[simultaneous]) > floor - 1
    assert np.linalg.norm(mix - sum(stems) - background) < 0.01 * np.linalg.norm(mix)
    if count == 3:
        # 三人的样本额外检查 voxlock 切出的两个 clip 边界，以及中间停顿处静音喵。
        owner = order[0]
        assert "voxlock" in tracks[owner].models
        assert len(tracks[owner].clips) == 2
        a, b = tracks[owner].clips
        assert a.end_ms <= 2900 and 3450 <= b.start_ms <= 3500 and b.end_ms == 3575
        assert not stems[owner][round(2.90 * sr) : round(3.45 * sr)].any()
        late = slice(round(3.48 * sr), n)
        assert si_sdr(stems[owner][late], refs[0][late]) > 15
        assert np.linalg.norm(background[late]) < 0.08 * np.linalg.norm(refs[0][late])


@pytest.mark.integration
def test_returning_reader_with_no_shared_voice_or_recording(tmp_path):
    """同一副嗓子再次出场时，回来的朗读者要拿回自己的声音，而不是借用别人的。"""
    # 这份素材取的是 benchmarks/edge_returns.py 里配方 32 的第一次自然回归喵。
    _, refs, tracks, stems, order, _ = export_case(
        tmp_path, 2, 32, "BVR_LIBRIMIX_EDGE_TEST_SOURCES", stop=3.88
    )
    owner, other = order[1], order[0]
    assert "voxlock" in tracks[owner].models
    assert si_sdr(stems[other], refs[0]) > 4
    assert si_sdr(stems[owner], refs[1]) > 6.5
    assert not stems[owner][round(3.31 * 16000) : round(3.77 * 16000)].any()
    event = slice(-1600, None)
    assert si_sdr(stems[owner][event], refs[1][event]) > 14
    assert np.linalg.norm(stems[owner][event]) > 0.8 * np.linalg.norm(refs[1][event])


@pytest.mark.integration
def test_one_ambiguous_short_music_tag_cannot_discard_two_verified_readers(tmp_path):
    """一个含糊的短音乐标签，不能把两个已经验证过的朗读者一起丢掉喵。"""
    mix, refs, tracks, stems, order, background = export_case(
        tmp_path, 2, 27, "BVR_LIBRIMIX_EDGE_TEST_SOURCES", stop=2.78
    )
    assert all("audioset:context_checked_dialogue" in ",".join(t.notes) for t in tracks)
    for k, ref, floor in zip(order, refs, (16, 20), strict=True):
        assert si_sdr(stems[k], ref) > floor
    # 之前漏掉的第一位朗读者，在两人重叠的那段里必须出现才行。
    width = 320
    power = (np.stack(refs).reshape(2, -1, width) ** 2).mean(axis=2)
    together = (
        (power > np.maximum(10**-5.5, power.max(axis=1, keepdims=True) * 10**-3.5))
        .all(axis=0)
        .repeat(width)
    )
    assert together.sum() >= 1.4 * 16000
    assert all(
        si_sdr(stems[k][together], ref[together]) > 15
        for k, ref in zip(order, refs, strict=True)
    )
    # 第二位朗读者真正停顿之后才回来，别把另一个人的声音借过来填坑。
    assert not stems[order[1]][round(2.05 * 16000) : round(2.63 * 16000)].any()
    assert si_sdr(stems[order[1]][-1600:], refs[1][-1600:]) > 14
    assert np.linalg.norm(mix - sum(stems) - background) < 0.015 * np.linalg.norm(mix)


@pytest.mark.integration
def test_anonymous_pair_restores_the_quiet_end_of_a_sentence(tmp_path):
    """独立实录中，一人的句尾原来留在背景，另一人已经分清。"""
    mix, refs, tracks, stems, order, background = export_case(
        tmp_path, 2, 15, "BVR_LIBRIMIX_NEXT_TEST_SOURCES"
    )
    strong, quiet = order
    assert si_sdr(stems[strong], refs[0]) > 19
    assert si_sdr(stems[quiet], refs[1]) > 13
    assert "sepformer:corroborated_pair" in ",".join(tracks[quiet].notes)
    assert "sepformer:corroborated_pair" not in ",".join(tracks[strong].notes)
    used = {
        "convtasnet-libri2mix-16k",
        "convtasnet-libri3mix-16k",
        "pyannote-segmentation-3.0",
    }
    assert used.issubset(tracks[quiet].models)
    assert used.isdisjoint(tracks[strong].models)
    assert used.issubset(
        json.loads((tmp_path / "timeline.json").read_text(encoding="utf-8"))["models"]
    )
    tail = slice(5 * 16000, 6 * 16000)
    assert si_sdr(stems[quiet][tail], refs[1][tail]) > 8
    assert np.linalg.norm(mix - sum(stems) - background) < 0.01 * np.linalg.norm(mix)
