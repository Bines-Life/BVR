"""拿从未喂给 BVR 的源素材，来验收导出的短词是不是真的对了喵。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_short_mandarin_turn_and_matched_singing_only_control(tmp_path, monkeypatch):
    """普通话短句插入与同场景纯演唱对照：前者要单独成轨，后者不许凭空造出语音。"""
    sources = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    models = os.environ.get("BVR_MODELS_DIR")
    if not sources or not models:
        pytest.skip("requires local AISHELL-1/MIR-1K recordings and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_soundtracks import RATE, fixtures

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    # 四个固定场景：两个短词插入、两个只有演唱的对照组。
    cases = {
        "dev-a-short0",
        "fresh-f-short0",
        "dev-a-song-after-dialogue",
        "fresh-f-song-after-dialogue",
    }
    for name, refs, start, _ in fixtures(
        Path(sources), extra_pairs=True, song_controls=True
    ):
        if name not in cases:
            continue
        cases.remove(name)
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        tl = json.loads((dest / "timeline.json").read_text())
        dirs = [t for t in tl["tracks"] if t["kind"] == "speech"]
        # 小工具：把某条导出轨读成 float32 波形。
        wave = lambda tr, folder=dest: sf.read(folder / tr["file"], dtype="float32")[0]
        speech = sum((wave(t) for t in dirs), start=np.zeros(refs.shape[1], np.float32))
        # refs[0] 是朗读词，refs[1] 是歌曲；从 start 开始才是插入点之后的片段。
        word = refs[0, start:]
        spoken = speech[start:]
        if name.endswith("dialogue"):
            # 对照组只该有演唱：speech 轨必须全零，也不能记录任何返回的 turn。
            assert (
                not np.any(spoken) and not tl["metadata"]["soundtrack_turn_intervals"]
            )
            continue
        # 正例必须恰好一条 speech 轨，并且打上了短插入的 note 标记。
        assert len(dirs) == 1 and "soundtrack:short_interjection" in str(
            dirs[0]["notes"]
        )
        ix = np.flatnonzero(word)
        sl = slice(ix[0], ix[-1] + 1)
        target = word[sl]
        est = spoken[sl]
        # 最小二乘拆增益：朗读成分要占大头，串进来的演唱成分得压到 0.10 以下。
        gains = np.linalg.lstsq(refs[:, start:][:, sl].T, est, rcond=None)[0]
        assert gains[0] > 0.45 and abs(gains[1]) < 0.10
        assert est @ target > 0.80 * np.linalg.norm(est) * np.linalg.norm(target)
        # 词窗之外不能有拖尾能量，否则说明切边没切干净。
        assert np.linalg.norm(spoken[: sl.start]) + np.linalg.norm(
            spoken[sl.stop :]
        ) < 0.16 * np.linalg.norm(est)
        stems = [
            wave(t)
            for t in tl["tracks"]
            if t["kind"] in ("speech", "background", "music_vocals")
        ]
        # 重构守恒：混音减掉三类干声后只剩常数直流偏移，峰值误差要小于 2e-5。
        err = refs.sum(0) - sum(stems)
        assert np.max(abs(err - err.mean())) < 2.0e-5
    assert not cases


@pytest.mark.integration
def test_verified_copy_with_a_contaminated_candidate_and_no_word_controls(monkeypatch):
    """直接测 `supported_copy`：候选轨被对手污染时只能接受干净的那部分，且不能凭空放行。"""
    sources = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    if not sources:
        pytest.skip("requires local AISHELL-1/MIR-1K recordings")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_soundtracks import fixtures

    from bvr.decomposer.soundtrack_copy import supported_copy

    checked = 0
    for name, refs, start, _ in fixtures(Path(sources), extra_pairs=True):
        if not name.endswith("both0"):
            continue
        # 拆出朗读、演唱、伴奏三路参考，下面手工按比例混合来造污染场景。
        speaker, singer, bed = refs[:, start:]
        prior = 0.6 * speaker
        song = 0.4 * speaker + singer
        lane = 0.4 * speaker + 0.16 * singer
        # 只隔离这一个修复阶段：已知目标里混着一部分对手。
        # 上面的端到端用例才是把混音整个丢给 BVR 的版本。
        move = supported_copy(lane, song, song + bed, prior, singer)
        gains = np.linalg.lstsq(refs[:, start:].T, move, rcond=None)[0]
        assert gains[0] > 0.15 and abs(gains[1]) < 0.015
        # 纯对手的候选（0.35 * singer）一个采样都不许接受。
        assert not supported_copy(0.35 * singer, song, song + bed, prior, singer).any()
        # 参考本身就选错成 singer 时，输出能量必须几乎为零。
        assert np.linalg.norm(
            supported_copy(lane, singer, singer + bed, prior, singer)
        ) < 0.01 * np.linalg.norm(singer)
        checked += 1
    assert checked == 6
