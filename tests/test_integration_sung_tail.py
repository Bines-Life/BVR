"""歌手拖长音、朗读者接着答话时，两者该归到不同的主人名下喵。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_song_ending_with_known_singer_and_new_or_returning_reader(
    tmp_path, monkeypatch
):
    """歌尾长音的处理：续唱、老朗读者回来、新人接话、纯伴奏四种角色都要分开。"""
    sources = os.environ.get("BVR_MANDARIN_WORD_SOURCES")
    models = os.environ.get("BVR_MODELS_DIR")
    if not sources or not models:
        pytest.skip("requires local Mandarin word fixtures and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_song_endings import RATE, endings

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    checked = set()
    for name, refs, lo, hi in endings(Path(sources)):
        # 只跑 control 组，名字最后一段就是角色：continued / return / new / band。
        if not name.startswith("innovate-control-"):
            continue
        role = name.split("-")[-1]
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        tl = json.loads((dest / "timeline.json").read_text())
        speech = [t for t in tl["tracks"] if t["kind"] == "speech"]
        # 小工具：把某条轨读成 float32 波形。
        read = lambda t, folder=dest: sf.read(folder / t["file"], dtype="float32")[0]
        spoken = sum(map(read, speech))
        song = sum(read(t) for t in tl["tracks"] if t["kind"] == "music_vocals")
        if role == "continued":
            # 歌手把长音续下去：该记一条 sung_tail，两条 speech 轨，且区间内不许有朗读。
            assert tl["metadata"]["soundtrack_sung_tails"] and len(speech) == 2
            assert not np.any(spoken[lo:hi])
            a, b = tl["metadata"]["soundtrack_sung_tails"][0]
            region = slice(round(a * RATE), round(b * RATE))
            # 这段区间里 song 轨应以演唱成分为主（索引 1），朗读成分要更小。
            gain = np.linalg.lstsq(refs[:, region].T, song[region], rcond=None)[0]
            assert gain[1] > 0.15 and gain[1] > abs(gain[2])
        else:
            assert not tl["metadata"]["soundtrack_sung_tails"]
            gain = np.linalg.lstsq(refs[:, lo:hi].T, spoken[lo:hi], rcond=None)[0]
            # return 与 new 都要留下朗读；band 是纯伴奏，区间内必须全零。
            if role in ("return", "new"):
                assert gain[0] > abs(gain[2]) and gain[0] > 0.08
            else:
                assert not np.any(spoken[lo:hi])
        background = next(read(t) for t in tl["tracks"] if t["kind"] == "background")
        # speech、song、background 三者相加要还原混音，峰值误差小于 2e-5。
        err = refs.sum(0) - spoken - song - background
        assert np.max(abs(err - err.mean())) < 2.0e-5
        checked.add(role)
    assert checked == {"continued", "return", "new", "band"}
