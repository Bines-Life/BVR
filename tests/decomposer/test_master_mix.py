import numpy as np
import pytest
import soundfile as sf

from bvr.audio import MasterAudio
from bvr.decomposer.master_mix import master_tracks
from bvr.decomposer.types import _RenderedTrack
from bvr.timeline import RenderMode, TrackKind


def track(kind, value):
    return _RenderedTrack(
        kind.value,
        kind,
        kind.value,
        np.full(1600, value, np.float32),
        RenderMode.SEPARATED_STEM,
        (),
    )


@pytest.mark.parametrize("mode", ["all", "speech", "remix"])
def test_written_remainder_uses_actual_foreground_including_singing(tmp_path, mode):
    t = np.arange(4801) / 48000
    mid = 0.1 * np.sin(2 * np.pi * 12000 * t) + 0.02
    master = MasterAudio(
        np.stack((mid + 0.2, mid - 0.2), axis=1).astype("float32"), 48000
    )
    tracks = [track(TrackKind.SPEECH, 0.1)]
    if mode != "speech":
        tracks.extend(
            [
                track(TrackKind.BACKGROUND, 0.7),
                track(TrackKind.MUSIC, 0.03),
                track(TrackKind.MUSIC_VOCALS, 0.12),
            ]
        )
    if mode == "all":
        tracks.append(track(TrackKind.ENVIRONMENT, 0.8))
    output = {}
    for item, samples, subtype in master_tracks(tracks, master, 16000, mode):
        path = tmp_path / f"{item.track_id}.wav"
        sf.write(path, samples, master.sample_rate, subtype=subtype)
        output[item.kind], sr = sf.read(path)
        assert sr == 48000 and len(output[item.kind]) == len(mid)
    total = output[TrackKind.BACKGROUND] + output[TrackKind.SPEECH]
    if mode != "speech":
        total += output[TrackKind.MUSIC_VOCALS]
    if mode == "remix":
        total += output[TrackKind.MUSIC]
    np.testing.assert_allclose(total, mid, atol=5e-7)


def test_remainder_preserves_headroom_and_vocal_has_no_background():
    master = MasterAudio(np.full((1600, 1), 0.9, np.float32), 16000)
    tracks = [track(TrackKind.MUSIC_VOCALS, -0.3)]
    assert len(list(master_tracks(tracks, master, 16000, "vocal"))) == 1
    (_, speech, _), (_, bg, subtype) = master_tracks(tracks, master, 16000, "all")
    assert subtype == "FLOAT" and bg.min() > 1
    np.testing.assert_allclose(speech + bg, master.samples[:, 0], atol=2e-7)
    assert not list(
        master_tracks([], MasterAudio(np.zeros((1600, 1)), 16000), 16000, "speech")
    )
