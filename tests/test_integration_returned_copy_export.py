"""验收普通话返回片段的导出波形，不能只看 metadata 喵。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
def test_only_the_verified_residual_moves_between_the_two_real_stems():
    """两轮真实工程对比：只有被验证的残差在 speech 与 music.vocals 之间挪动，其余 WAV 逐字节不变。"""
    root = os.environ.get("BVR_RETURNED_COPY_COMPARISON")
    if not root:
        pytest.skip(
            "requires same-configuration baseline and candidate projects for BV1MHUsY1EQu"
        )
    old, new = (Path(root) / folder / "BV1MHUsY1EQu" for folder in ("第四轮", "第五轮"))
    tl = json.loads((new / "timeline.json").read_text())
    rate = tl["sample_rate"]
    # 只应该有一段返回的残差，落在 153.1~154.6 秒之间。
    [(start, end)] = tl["metadata"]["soundtrack_residual_copies"]
    assert 153.1 < start < end < 154.6
    names = {p.relative_to(old) for p in old.rglob("*.wav")}
    assert names == {p.relative_to(new) for p in new.rglob("*.wav")}
    # 两轮之间必须只有这两条轨变过，别的一个字节都不许动。
    changed = {
        n.as_posix() for n in names if (old / n).read_bytes() != (new / n).read_bytes()
    }
    assert changed == {"tracks/speech.speaker_01.wav", "tracks/music.vocals.wav"}

    def read(d, n):
        """按 float64 读某条轨的完整波形，精度高一点才好比 2e-5 的差。"""
        return sf.read(d / "tracks" / (n + ".wav"), dtype="float64")[0]

    s = slice(round(start * rate), round(end * rate))
    prior = read(old, "speech.speaker_01")
    move = read(new, "speech.speaker_01") - prior
    song = read(old, "music.vocals")
    left = read(new, "music.vocals")
    # speech 多出来的部分要精确等于 music.vocals 少掉的部分，误差上限 2e-5。
    np.testing.assert_allclose(move, song - left, rtol=0, atol=2e-5)
    assert np.linalg.norm(left[s]) < 0.82 * np.linalg.norm(song[s])
    # 44.1 kHz 渲染会把 16 kHz 的编辑边界向外撑几个采样，所以留 10 ms 容差。
    assert not np.any(move[: s.start - rate // 100]) and not np.any(
        move[s.stop + rate // 100 :]
    )
