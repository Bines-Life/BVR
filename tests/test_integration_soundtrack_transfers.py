"""把第二轮导出直接和第一轮用户可审的波形对比喵。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
@pytest.mark.parametrize(
    "video,start,end,owner,other",
    [
        ("BV14bC1zAEES", 4.16, 5.17, "speaker_01", "background"),
        ("BV14bC1zAEES", 5.70, 6.27, "speaker_03", "background"),
        ("BV1MHUsY1EQu", 147.5, 154.975, "speaker_01", "music.vocals"),
    ],
)
def test_words_change_owner_in_the_exported_waves(video, start, end, owner, other):
    """被改判归属的词：波形要从 `other` 轨精确挪到 `owner` 轨，且 speech 轨数量不变。"""
    before = os.environ.get("BVR_FEEDBACK_PREVIOUS")
    after = os.environ.get("BVR_FEEDBACK_EXPORTS")
    if not before or not after:
        pytest.skip("requires both rounds of actual exported video projects")
    old, new = Path(before) / video, Path(after) / video
    r = json.loads((new / "timeline.json").read_text())["sample_rate"]

    def track(proj, name):
        """只读目标区间那一小段，别把整条长轨读进内存。"""
        return sf.read(
            proj / "tracks" / (name + ".wav"),
            start=round(start * r),
            stop=round(end * r),
            dtype="float32",
        )[0]

    orig = track(old, "speech." + owner)
    now = track(new, "speech." + owner)
    removed = track(old, other) - track(new, other)
    gain = now - orig
    # 挪过去的能量要有意义（超过 other 轨的 10%），并且和对方少掉的部分逐点相等。
    assert np.linalg.norm(gain) > 0.10 * np.linalg.norm(track(old, other))
    np.testing.assert_allclose(gain, removed, rtol=0, atol=2e-5)
    assert np.linalg.norm(track(new, other)) < 0.95 * np.linalg.norm(track(old, other))
    # 两轮的 speech 轨文件名集合必须一致，不能偷偷多出或少掉一条轨。
    assert sorted(f.name for f in (old / "tracks").glob("speech.*.wav")) == sorted(
        f.name for f in (new / "tracks").glob("speech.*.wav")
    )
