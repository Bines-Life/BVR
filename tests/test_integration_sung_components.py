"""打分参考用分开录制的普通话朗读、演唱和念白歌词喵。"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


def inputs(monkeypatch, var):
    """取 `var` 指定的素材目录和模型目录，缺一个就跳过，并把 benchmarks 挂进 import 路径。"""
    data = os.environ.get(var)
    models = os.environ.get("BVR_MODELS_DIR")
    if not data or not models:
        pytest.skip("requires local Mandarin recordings and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return Path(data), Path(models)


@pytest.mark.integration
def test_singer_in_a_spoken_turn_moves_back_to_song_without_losing_the_reader(
    tmp_path, monkeypatch
):
    """朗读 turn 里混进的唱腔要挪回 song 轨，朗读本身不许被带走，其余轨逐字节不变。"""
    data, models = inputs(monkeypatch, "BVR_MANDARIN_SOUNDTRACK_SOURCES")
    from mandarin_soundtracks import RATE, fixtures, score

    from bvr.decomposer import soundtrack_repair

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    key, refs, start, ix = next(
        x for x in fixtures(data, extra_pairs=True) if x[0] == "fresh-f-both0"
    )
    baseline, current = tmp_path / "before", tmp_path / "after"
    # 先把 remove_sung_components 换成空操作跑一份 before，再跑正常的 after 做对照。
    with monkeypatch.context() as m:
        m.setattr(
            soundtrack_repair,
            "remove_sung_components",
            lambda e, st, ts, song: (ts, song, []),
        )
        engine.decompose((refs.sum(0), RATE), baseline)
    tl = engine.decompose((refs.sum(0), RATE), current)
    assert tl.metadata["soundtrack_singing_from_speech"]
    old, new = (score(d, refs, start, ix) for d in (baseline, current))
    # 唱腔漏进 speech 的比例要明显下降（超过 7 个百分点），朗读本身波动不超过 0.025。
    assert old["sung_to_speech"] - new["sung_to_speech"] > 0.07, key
    assert abs(old["spoken_to_speech"] - new["spoken_to_speech"]) < 0.025
    assert new["sung_to_song"] - old["sung_to_song"] > 0.07
    assert old["speech_tracks"] == new["speech_tracks"] == 1

    def diff(file):
        """两轮之间同一条轨的波形差，用来查能量到底挪去了哪。"""
        return (
            sf.read(current / file, dtype="float32")[0]
            - sf.read(baseline / file, dtype="float32")[0]
        )

    # speech 少掉的量要精确等于 music.vocals 多出来的量，误差小于 1e-6。
    assert (
        np.max(
            abs(diff("tracks/speech.speaker_01.wav") + diff("tracks/music.vocals.wav"))
        )
        < 1e-6
    )
    for file in ("master.wav", "tracks/background.wav", "tracks/music.wav"):
        assert (current / file).read_bytes() == (baseline / file).read_bytes()


@pytest.mark.integration
def test_cinematic_heads_distinguish_same_singer_reading_and_singing(monkeypatch):
    """同一个歌手，念白和演唱要落到 cinematic 模型不同的 head 上。"""
    data, models = inputs(monkeypatch, "BVR_MANDARIN_SUNG_ROLES")
    from mandarin_sung_roles import cases

    from bvr.models.manifest import CINEMATIC_MODEL

    path = models / CINEMATIC_MODEL.filename
    if not path.is_file():
        pytest.skip("requires optional cinematic weights")
    # 权重先校验 sha256，下载坏了或被人换过就直接失败。
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CINEMATIC_MODEL.sha256
    from bvr.separation.cinematic import CinematicSeparator

    model = CinematicSeparator(path)
    for name, ref, start, mask in cases(data):
        if name not in ("ariel-song", "ariel-reading"):
            continue
        # 前后各留 32000 采样上下文，但最小二乘只在 mask 覆盖的位置上拟合。
        lo, hi = start - 32000, start + len(mask) + 32000
        indices = np.flatnonzero(mask) + start
        out = model.separate(ref[:, lo:hi].sum(0))
        gains = np.linalg.lstsq(ref[:, indices].T, out[:, indices - lo].T, rcond=None)[
            0
        ]
        # 唱段要落在第 1 个 head（索引 1），念白要落在第 2 个 head（索引 2）。
        if name.endswith("song"):
            assert gains[1, 1] > 0.70 and gains[1, 0] < 0.25
        else:
            assert gains[2, 0] > 0.70 and gains[2, 1] < 0.25


@pytest.mark.integration
def test_real_cinematic_transfer_preserves_all_the_other_audio():
    """同一来源、同一线程设置的两份真实导出，只差一个 opt-in 开关，其余音频必须原样保留。"""
    # 两份完整导出只有「是否开启该选项」不同；测试里不放原始媒体，也不写本机私有路径。
    root = os.environ.get("BVR_CINEMATIC_COMPARISON")
    if not root:
        pytest.skip("requires local paired film exports")
    old, new = [Path(root) / d / "BV1rC4y1Q7TQ" for d in ("发布分轨", "影视复核")]
    tl = json.loads((new / "timeline.json").read_text())
    assert [t["track_id"] for t in tl["tracks"] if t["kind"] == "speech"] == [
        "speech.speaker_01",
        "speech.speaker_02",
    ]
    # 用 bandit-v2-multilingual 的应该是这三条轨，多一条少一条都不对。
    assert {
        t["track_id"] for t in tl["tracks"] if "bandit-v2-multilingual" in t["models"]
    } == {"speech.speaker_02", "background", "music.vocals"}
    assert not (old / "tracks/music.vocals.wav").exists()
    assert (
        tl["metadata"]["soundtrack_singing_from_background"]
        == tl["metadata"]["soundtrack_singing_from_speech"]
    )
    assert tl["metadata"]["soundtrack_singing_from_speech"]

    def wave(d, name):
        """按 float32 读某条轨的波形。"""
        return sf.read(d / "tracks" / name, dtype="float32")[0]

    song = wave(new, "music.vocals.wav")
    assert np.max(abs(song)) > 0.002
    # 新出现的 music.vocals 能量应当来自 speech.speaker_02 和 background 两条轨。
    moved = [
        wave(old, n) - wave(new, n) for n in ["speech.speaker_02.wav", "background.wav"]
    ]
    assert min(np.linalg.norm(z) for z in moved) > 0.1 * np.linalg.norm(song)
    assert np.max(abs(song - sum(moved))) < 1e-6
    for file in ("master.wav", "tracks/music.wav", "tracks/speech.speaker_01.wav"):
        assert (new / file).read_bytes() == (old / file).read_bytes()
