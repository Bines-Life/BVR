"""Signal-level regressions for the desktop timeline and its shared playhead."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from bvr.gui.session import Lane, load_session, spectrogram
from bvr.timeline import TrackKind


def test_spectrum_places_frequencies_in_time_and_preserves_stereo_energy():
    rate = 8000
    t = np.arange(rate) / rate
    low, high = (np.sin(2 * np.pi * f * t) for f in (200, 2500))
    mono = np.concatenate([low, np.zeros_like(t), high]).astype("float32")
    image = spectrogram(np.column_stack([mono, -mono]), rate)
    low_column, silent_column, high_column = (
        image[:, i * image.shape[1] // 6] for i in (1, 3, 5)
    )
    assert not silent_column.any()
    assert min(low_column.max(), high_column.max()) > 200
    assert low_column.argmax() > high_column.argmax()


def test_existing_project_uses_rendered_master_and_validates_alignment(tmp_path):
    speech = np.ones(1600, dtype="float32") / 8
    sf.write(tmp_path / "master.wav", np.column_stack([speech, -speech]), 16000)
    sf.write(tmp_path / "speaker.wav", speech, 16000)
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
    assert [lane.samples.shape for lane in session.lanes] == [(4800, 2), (4800, 1)]
    sf.write(tmp_path / "speaker.wav", speech[:-1], 16000)
    with pytest.raises(ValueError, match="未对齐"):
        load_session(tmp_path, 48000)


def test_output_mix_mutes_activity_and_end_of_stream(monkeypatch):
    sd = pytest.importorskip("sounddevice")
    from bvr.gui.playback import Monitor

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda **_: {"default_samplerate": 48000, "max_output_channels": 2},
    )
    monitor = Monitor()

    def lane(kind, samples):
        audio = np.array(samples, dtype="float32").reshape(-1, 1)
        return Lane(kind.value, kind, audio, np.zeros((1, 1), dtype="uint8"))

    monitor.load(
        (
            lane(TrackKind.MASTER, [1] * 4),
            lane(TrackKind.SPEECH, [0.25, 0.25, 0, 0]),
            lane(TrackKind.BACKGROUND, [0.125] * 4),
            lane(TrackKind.MUSIC, [0.5] * 4),
        )
    )
    monitor.solo = None
    assert monitor.muted == {3}
    out = np.empty((2, 2), dtype="float32")
    assert not monitor.render(out)
    assert monitor.active == {1, 2}
    np.testing.assert_array_equal(out, 0.375)
    assert monitor.render(out)
    np.testing.assert_array_equal(out, 0.125)
    assert monitor.active == {2}
    monitor.seek(0.25)
    monitor.mute(2, True)
    monitor.mute(3, False)
    out = np.empty((5, 2), dtype="float32")
    assert monitor.render(out)
    np.testing.assert_array_equal(out[:, 0], [0.75, 0.5, 0.5, 0, 0])
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    assert monitor.frame == 4 and monitor.active == {1, 3}
