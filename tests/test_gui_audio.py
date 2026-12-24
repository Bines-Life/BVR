"""桌面时间线和共享播放头的信号级回归测试喵。"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from bvr.gui.session import Lane, load_session, spectrogram
from bvr.timeline import TrackKind


def test_spectrum_places_frequencies_in_time_and_preserves_stereo_energy():
    """验证频谱图把频率放到正确的时间列，立体声左右反相也不会把能量抵消掉。"""
    rate = 8000
    t = np.arange(rate) / rate
    # 8 kHz 采样下 200 Hz 和 2500 Hz 各占 1 秒，中间夹 1 秒静音喵。
    low, high = (np.sin(2 * np.pi * f * t) for f in (200, 2500))
    mono = np.concatenate([low, np.zeros_like(t), high]).astype("float32")
    # 右声道取负，如果先混成单声道就会整段消掉，所以必须分声道保留能量。
    image = spectrogram(np.column_stack([mono, -mono]), rate)
    low_column, silent_column, high_column = (
        image[:, i * image.shape[1] // 6] for i in (1, 3, 5)
    )
    assert not silent_column.any()
    assert min(low_column.max(), high_column.max()) > 200
    # 低频的那列峰值行号应比高频更大，频率轴方向才对得上。
    assert low_column.argmax() > high_column.argmax()


def test_existing_project_uses_rendered_master_and_validates_alignment(tmp_path):
    """验证已有工程优先加载 master.wav，并且采样点对不上时报「未对齐」。"""
    speech = np.ones(1600, dtype="float32") / 8
    sf.write(tmp_path / "master.wav", np.column_stack([speech, -speech]), 16000)
    sf.write(tmp_path / "speaker.wav", speech, 16000)
    # 源文件故意写成不存在的 missing.mp3，名字只从 manifest 里读喵。
    manifest = {
        "schema_version": "bvr.timeline.v1",
        "source_name": "missing.mp3",
        "tracks": [
            {"kind": "speech", "file": "speaker.wav", "display_name": "张三"},
            {"kind": "master", "file": "master.wav"},
        ],
    }
    (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf8")
    session = load_session(tmp_path, 48000)
    assert session.project == tmp_path.resolve() and session.name == "missing.mp3"
    assert [lane.name for lane in session.lanes] == ["输入音频", "张三"]
    # 48 kHz 下重采样到 1600 * 3 = 4800 点；master 是双声道，speaker 是单声道。
    assert [lane.samples.shape for lane in session.lanes] == [(4800, 2), (4800, 1)]
    # 把 speaker 改短一个采样点，对齐检查应该直接抛错。
    sf.write(tmp_path / "speaker.wav", speech[:-1], 16000)
    with pytest.raises(ValueError, match="未对齐"):
        load_session(tmp_path, 48000)


def test_output_mix_mutes_activity_and_end_of_stream(monkeypatch):
    """验证输出混音的静音集合、渲染推进和播放头状态在边界处都正确。"""
    sd = pytest.importorskip("sounddevice")
    from bvr.gui.playback import Monitor

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda **_: {"default_samplerate": 48000, "max_output_channels": 2},
    )
    monitor = Monitor()

    def lane(kind, samples):
        """把一组采样包成单声道 Lane，给个占位的空频谱数组就行。"""
        audio = np.array(samples, dtype="float32").reshape(-1, 1)
        return Lane(kind.value, kind, audio, np.zeros((1, 1), dtype="uint8"))

    monitor.load(
        (
            lane(TrackKind.MASTER, [1] * 4),
            # speech 只有前两帧有声，后两帧为零，用于触发自动静音喵。
            lane(TrackKind.SPEECH, [0.25, 0.25, 0, 0]),
            lane(TrackKind.BACKGROUND, [0.125] * 4),
            lane(TrackKind.MUSIC, [0.5] * 4),
        )
    )
    monitor.solo = None
    # 第 3 条（music）正被静音；speech 虽然值为零但种类没被手动静音。
    assert monitor.muted == {3}
    out = np.empty((2, 2), dtype="float32")
    # 前两帧 speech 还活着，0.25 + 0.125 = 0.375；music 被静音不参与。
    assert not monitor.render(out)
    assert monitor.active == {1, 2}
    np.testing.assert_array_equal(out, 0.375)
    # 到第三帧 speech 变静音掉出 active，只剩 background 的 0.125。
    assert monitor.render(out)
    np.testing.assert_array_equal(out, 0.125)
    assert monitor.active == {2}
    # seek 到 0.25 秒再取消 music 静音、静音 background，检查下一段 5 帧输出。
    monitor.seek(0.25)
    monitor.mute(2, True)
    monitor.mute(3, False)
    out = np.empty((5, 2), dtype="float32")
    assert monitor.render(out)
    np.testing.assert_array_equal(out[:, 0], [0.75, 0.5, 0.5, 0, 0])
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    assert monitor.frame == 4 and monitor.active == {1, 3}
