"""复核真实弱声短语的导出结果，不假设参考混音里只有干净的说话人喵。"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
def test_faint_voice_changes_only_the_existing_clips_and_their_background():
    """验证补回弱声只改动 `speaker_07` 与背景，且两者变化量正好相抵。"""
    # 需要两次连续运行留下的用户视频工程目录，缺一个就直接跳过。
    before, after = (
        os.environ.get(k) for k in ("BVR_FAINT_BASE", "BVR_FEEDBACK_EXPORTS")
    )
    if not before or not after:
        pytest.skip("requires two user video projects from consecutive runs")
    base, new = [Path(folder) / "BV14bC1zAEES" for folder in (before, after)]

    def hashes(folder):
        """对 master.wav 和 tracks 下每个 wav 算 SHA-256，用来比对哪些轨被动过。"""
        return {
            f.name: hashlib.sha256(f.read_bytes()).digest()
            for f in [folder / "master.wav", *(folder / "tracks").glob("*.wav")]
        }

    old, now = hashes(base), hashes(new)
    assert old.keys() == now.keys()
    # 除了 speaker_07 和 background，其他轨一个字节都不该变喵。
    assert {k for k in old if old[k] != now[k]} == {
        "speech.speaker_07.wav",
        "background.wav",
    }
    read = lambda folder, stem: sf.read(
        folder / "tracks" / (stem + ".wav"), dtype="float32"
    )[0]
    tl = json.loads((new / "timeline.json").read_text())
    r = tl["sample_rate"]
    speaker = read(new, "speech.speaker_07") - read(base, "speech.speaker_07")
    # 从背景里扣掉的能量，应当原样加到 speaker_07 上，符号相反数值相等。
    background = read(base, "background") - read(new, "background")
    np.testing.assert_allclose(background, speaker, rtol=0, atol=2e-5)
    # 这段真实素材里被找回的弱声恰好是两段，时间戳容差 1 ms。
    np.testing.assert_allclose(
        tl["metadata"]["soundtrack_faint_turns"],
        [(55.35, 55.75), (56.05, 56.55)],
        rtol=0,
        atol=0.001,
    )
    unchanged = np.ones(len(speaker), dtype=bool)
    for start, stop in tl["metadata"]["soundtrack_faint_turns"]:
        sl = slice(round(start * r), round(stop * r))
        assert np.sqrt(np.mean(speaker[sl] ** 2)) > 0.01
        # 给输出 resampler 的冲激响应留前后各 5 ms，别把正常的拖尾误当成改动喵。
        unchanged[round((start - 0.005) * r) : round((stop + 0.005) * r)] = False
    assert np.max(abs(speaker[unchanged])) < 1.0e-5
