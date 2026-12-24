"""在未知人数的视频工程上，量一量 speech 与 background 之间实际挪了多少能量喵。"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _waves(folder):
    """给目录下每个 WAV 算一份 sha256，按相对路径索引，方便逐字节比较两轮导出。"""
    return {
        p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
        for p in folder.rglob("*.wav")
    }


@pytest.mark.integration
def test_owned_ending_in_actual_mandarin_video_exports():
    """真实普通话视频：只把句尾那点能量从 background 补回说话人，别的 WAV 一个字节都不许变。"""
    folders = [
        os.environ.get(v)
        for v in ("BVR_TURN_COMPLETION_BASE", "BVR_TURN_COMPLETION_EXPORT")
    ]
    if not all(folders):
        pytest.skip(
            "requires baseline and candidate video projects rendered with the same settings"
        )
    old, new = [Path(d) / "BV14bC1zAEES" for d in folders]
    tl = json.loads((new / "timeline.json").read_text())
    before = json.loads((old / "timeline.json").read_text())
    # 基线没开补全，候选开了；两边说话人数必须一致，都是 7 个。
    assert not before["metadata"]["recover_dialogue_gaps"]
    assert tl["metadata"]["recover_dialogue_gaps"]
    rate = tl["sample_rate"]
    assert (
        tl["metadata"]["speakers_extracted"]
        == before["metadata"]["speakers_extracted"]
        == 7
    )
    # 补全区间大约在 56.6 秒附近，边界留了一点余量。
    [(start, end)] = tl["metadata"]["soundtrack_completed_dialogue"]
    assert 56.58 <= start < 56.62 and 56.67 <= end <= 56.71
    a, b = _waves(old), _waves(new)
    assert a.keys() == b.keys()
    speaker, bg = (
        Path("tracks") / name for name in ("speech.speaker_07.wav", "background.wav")
    )
    # 两轮之间只能有这两条轨不同，其余都该逐字节一致。
    assert {name for name in a if a[name] != b[name]} == {speaker, bg}

    def read(d, k):
        """按 float64 读整条轨，后面要比 1e-6 级别的差。"""
        return sf.read(d / k, dtype="float64")[0]

    moved = read(new, speaker) - read(old, speaker)
    left = read(old, bg) - read(new, bg)
    # 挪进 speech 的量要精确等于 background 少掉的量，误差 1e-6。
    np.testing.assert_allclose(left, moved, atol=1e-6, rtol=0)
    l, h = round(start * rate), round(end * rate)
    assert np.linalg.norm(moved[l:h]) > 0.003 * np.sqrt(h - l)
    # 补全区间之外（留 10 ms 容差）波形差必须几乎为零。
    assert (
        np.max(abs(moved[: l - rate // 100])) < 1e-6
        and np.max(abs(moved[h + rate // 100 :])) < 1e-6
    )
    for tr in tl["tracks"]:
        if tr["file"] in (bg.as_posix(), speaker.as_posix()):
            assert {
                "spleeter",
                "voxlock",
                "convtasnet-libri2mix-16k",
                "convtasnet-libri3mix-16k",
            } <= set(tr["models"])
    # 另一个视频里有歌也有短答话，但这不构成把它们也延长的理由；同一次运行里它的导出必须原样保留。
    gu = "BV1MHUsY1EQu"
    assert _waves(Path(folders[0]) / gu) == _waves(Path(folders[1]) / gu) != {}


@pytest.mark.integration
def test_independent_mandarin_voices_never_complete_one_another(monkeypatch):
    """普通话独立人声之间不许互相「补全」，每个场景尾部的串扰增益都要小于 0.05。"""
    from bvr import Decomposer, DecompositionConfig

    models, sources = (
        os.environ.get(k) for k in ("BVR_MODELS_DIR", "BVR_MANDARIN_SOUNDTRACK_SOURCES")
    )
    if not models or not sources:
        pytest.skip("requires local Mandarin readers, singers and offline separators")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_turn_completions import probe

    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    # 五个固定场景：已知声、重叠、陌生人、演唱、静音。
    keys = {
        "dev-b-known",
        "hold-c-overlap",
        "hold-d-stranger",
        "fresh-e-singing",
        "fresh-f-silence",
    }
    result = probe(e, Path(sources), selected=keys)
    assert result.keys() == keys
    # tail_gains 里索引 1 和 2 是另外两路，都不能被尾巴沾上。
    for row in result.values():
        assert abs(row["tail_gains"][1]) < 0.05 and abs(row["tail_gains"][2]) < 0.05


@pytest.mark.integration
def test_completed_syllable_does_not_take_the_independent_interrupter():
    """补出来的那个音节，不能顺手把独立插话的人也吞进去。"""
    path = os.environ.get("BVR_TURN_COMPLETION_CHALLENGES")
    if not path:
        pytest.skip(
            "requires turn_completion_challenges.py report for the original video"
        )
    rows = json.loads(Path(path).read_text())
    # 七种补全模式，从整段替换到前后端轻微重叠都覆盖。
    modes = (
        "replace",
        "overlap",
        "early-overlap",
        "middle-overlap",
        "late-overlap",
        "early-quiet-overlap",
        "late-quiet-overlap",
    )
    # 六个测试目标：两位朗读者的词，加上两位歌手的唱与念白。
    names = (
        "BAC009S0915W0407",
        "BAC009S0769W0329",
        "ariel-sung",
        "ariel-spoken",
        "heycat-sung",
        "heycat-spoken",
    )
    for name in names:
        for mode in modes:
            assert abs(rows[name + ":" + mode]["intruder"]) < 0.05
    # 起音下面压着更轻的歌手时，仍要留下可测的对白；一味把所有试验都拒掉不算分离成功。
    onset = rows["ariel-sung:early-quiet-overlap"]
    assert onset["edits"] and onset["target"] > 0.25
