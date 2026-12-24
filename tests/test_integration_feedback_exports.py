"""检查两条反馈视频的真实导出结果，包括加性归属关系喵。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
@pytest.mark.parametrize(
    "video,lo,hi", [("BV1MHUsY1EQu", 147.5, 154.975), ("BV14bC1zAEES", 23.0, 31.0)]
)
def test_reported_soundtrack_exports(video, lo, hi):
    """验证两条被反馈的视频重新导出后，说话/清唱/背景之间只是能量搬家，总量守恒。"""
    baseline = os.environ.get("BVR_FEEDBACK_BASE")
    updated = os.environ.get("BVR_FEEDBACK_EXPORTS")
    if not baseline or not updated:
        pytest.skip("requires original and newly rendered full user video projects")
    old = Path(baseline) / video / "bvr"
    new = Path(updated) / video

    def waves(d):
        """只截取 [lo, hi] 这段窗口，分别把 speech、music_vocals、background 求和返回。"""
        tl = json.loads((d / "timeline.json").read_text())
        r = tl["sample_rate"]
        read = lambda t: sf.read(
            d / t["file"], start=round(lo * r), stop=round(hi * r), dtype="float32"
        )[0]
        x = {
            kind: [read(t) for t in tl["tracks"] if t["kind"] == kind]
            for kind in ("speech", "music_vocals", "background")
        }
        return sum(x["speech"]), sum(x["music_vocals"]), sum(x["background"]), tl

    before, song, bg, _ = waves(old)
    after, new_song, new_bg, tl = waves(new)
    # 旧导出的 speech 是全零，新导出现在有了真实说话声；master 与 music 本身没动过喵。
    assert not np.any(before) and np.sqrt(np.mean(after**2)) > 0.018
    assert (old / "master.wav").read_bytes() == (new / "master.wav").read_bytes() and (
        old / "tracks/music.wav"
    ).read_bytes() == (new / "tracks/music.wav").read_bytes()
    np.testing.assert_allclose(
        before + song + bg, after + new_song + new_bg, atol=2e-5, rtol=0
    )
    if video == "BV1MHUsY1EQu":
        # 这条视频里补出的说话声是从 music_vocals 里全额搬过来的。
        np.testing.assert_allclose(song - new_song, after, atol=2e-5, rtol=0)
        assert (
            np.linalg.norm(new_song) < 0.48 * np.linalg.norm(song)
            and np.linalg.norm(new_song) > 0
        )
        speech_files = list((new / "tracks").glob("speech.*.wav"))
        # speaker_02 的旧文件必须被改写，而 speaker_03 的旧文件应原样保留喵。
        assert all(
            (old / "tracks/speech.speaker_02.wav").read_bytes() != f.read_bytes()
            for f in speech_files
        )
        assert any(
            (old / "tracks/speech.speaker_03.wav").read_bytes() == f.read_bytes()
            for f in speech_files
        )
    else:
        # 另一条是从 background 里搬能量，而且新说话声集中在两段指定时间区间。
        np.testing.assert_allclose(bg - new_bg, after, atol=2e-5, rtol=0)
        rate = tl["sample_rate"]
        for start, end in [(24.4, 25.4), (28.05, 29.55)]:
            phrase = after[round((start - lo) * rate) : round((end - lo) * rate)]
            assert np.sqrt(np.mean(phrase**2)) > 0.025
