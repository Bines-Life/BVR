"""仅整段互为相反数的双声道才改用左声道。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import audio
from bvr.asr.clip_audio import sparse_windows
from bvr.asr.service import _windows
from bvr.decomposer.master_mix import master_tracks
from bvr.gui.session import load_session


@pytest.mark.parametrize("dtype", ["i1", ">i2", "i4", "i8", "u1", ">u2", "u4", ">u8"])
def test_polarity_is_exact_before_float_conversion(monkeypatch, dtype):
    monkeypatch.setattr(audio, "_STAT_CHUNK_SAMPLES", 2)
    scale = 1 << (np.dtype(dtype).itemsize * 8 - 1)
    zero = scale if np.dtype(dtype).kind == "u" else 0
    left = [0, 0, -scale + 1, 1, scale // 2]
    pcm = np.zeros((len(left), 4), dtype=dtype)[:, ::2]
    pcm[:] = [(zero + v, zero - v) for v in left]
    pcm.setflags(write=False)
    source = (pcm, 16000)
    master, analysis = audio.load_audio_pair(source)
    assert master.inverted_stereo and master.channels == analysis.source_channels == 2
    assert np.shares_memory(master.samples, master.processing_reference.samples)
    ((_, background, _),) = master_tracks([], master, 16000, "remix")
    np.testing.assert_array_equal(background, master.samples[:, 0])
    np.testing.assert_array_equal(analysis.samples, master.samples[:, 0])
    np.testing.assert_array_equal(audio.load_audio(source).samples, analysis.samples)
    np.testing.assert_array_equal(
        audio.load_audio((pcm[:, ::-1], 16000)).samples, -analysis.samples
    )
    for last in (
        (zero + scale // 2, zero - scale // 2 + 1),
        (zero - scale, zero - scale),
    ):
        broken = pcm.copy()
        broken[-1] = last
        master, analysis = audio.load_audio_pair((broken, 16000))
        assert not master.inverted_stereo
        assert master.processing_reference is master
        np.testing.assert_array_equal(analysis.samples, master.samples.mean(axis=1))


def test_float_decision_precedes_clipping_and_rejects_silence_or_bad_samples():
    x = np.array([2.0, -1.25, 0.5, -0.7])
    stereo = np.column_stack([x, -x])
    master, analysis = audio.load_audio_pair((stereo, 16000))
    assert master.inverted_stereo and analysis.clipping_ratio == 0.5
    np.testing.assert_array_equal(analysis.samples, master.samples[:, 0])
    for value in (1.5, np.nextafter(-2.0, 0.0), -1.5, np.nan, np.inf):
        altered = stereo.copy()
        altered[0, 1] = value
        master, analysis = audio.load_audio_pair((altered, 16000))
        assert not master.inverted_stereo
        assert np.isfinite(analysis.samples).all()
        assert not analysis.samples[1:].any()
    for samples in (stereo * 0, np.column_stack([x, -x, 0.25 * x]), stereo[:, :1]):
        assert not audio.load_master_audio((samples, 16000)).inverted_stereo


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 44100, 48000, 96000])
@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16", "PCM_32", "DOUBLE"])
def test_file_bytes_and_sparse_regions_use_the_same_whole_recording(
    tmp_path, rate, subtype
):
    # 首尾、非整数相位、首段静音。最后一帧的差异位于全部目标片段之外。
    left = np.zeros(rate * 7 + 31, dtype=np.float64)
    left[rate:] = (
        np.random.default_rng(41).integers(-8192, 8192, len(left) - rate) / 32768
    )
    left[-1] = 0.25
    source = np.column_stack((left, -left))
    path = tmp_path / "立体声.wav"
    spans = [(0, 500), (28643, 38302), (80344, 88123)]
    for inverted in (True, False):
        if not inverted:
            source[-1, 1] += {
                "PCM_16": 2**-15,
                "PCM_32": 2**-31,
                "FLOAT": 2**-25,
                "DOUBLE": 2**-51,
            }[subtype]
        sf.write(path, source, rate, subtype=subtype)
        master, full = audio.load_audio_pair(path)
        assert master.inverted_stereo is inverted
        assert audio.load_master_audio(path.read_bytes()).inverted_stereo is inverted
        np.testing.assert_array_equal(
            audio.load_audio(path.read_bytes()).samples, full.samples
        )
        blocks, duration = sparse_windows(path, spans)
        assert duration == len(left) / rate
        expected = list(_windows(full.samples, spans))
        assert [(a, a + len(x)) for a, x in blocks] == expected
        for (a, samples), (_, b) in zip(blocks, expected, strict=True):
            np.testing.assert_array_equal(samples, full.samples[a:b])
        assert bool(np.any(blocks[-1][1])) is inverted


def test_sparse_stereo_skips_unused_audio_and_stops_on_first_disagreement(
    tmp_path, monkeypatch
):
    path = tmp_path / "normal.wav"
    sf.write(path, np.full((160000, 2), 0.25), 16000)
    calls = []
    read = sf.SoundFile.read

    def observe(f, *args, **kwargs):
        samples = read(f, *args, **kwargs)
        calls.append(len(samples))
        return samples

    monkeypatch.setattr(sf.SoundFile, "read", observe)
    assert sparse_windows(path, []) == ([], 10.0)
    assert not calls
    blocks, _ = sparse_windows(path, [(78000, 81000)])
    assert sum(calls) < 16000
    np.testing.assert_array_equal(blocks[0][1], np.float32(0.25))


@pytest.mark.parametrize("subtype", ["PCM_32", "DOUBLE"])
def test_ordinary_high_precision_stereo_decodes_once(tmp_path, monkeypatch, subtype):
    path = tmp_path / "ordinary.wav"
    raw = np.random.default_rng(2).uniform(-0.5, 0.5, (210017, 2))
    sf.write(path, raw, 44100, subtype=subtype)
    expected = sf.read(path, dtype="float32")[0]
    monkeypatch.setattr(audio, "_STAT_CHUNK_SAMPLES", 16384)
    read = sf.SoundFile.read
    calls = []

    def observe(f, *args, **kwargs):
        samples = read(f, *args, **kwargs)
        calls.append((len(samples), samples.dtype))
        return samples

    monkeypatch.setattr(sf.SoundFile, "read", observe)
    master = audio.load_master_audio(path)
    np.testing.assert_array_equal(master.samples, expected)
    assert calls == [(16384, np.float64), (len(raw) - 16384, np.float32)]


@pytest.mark.parametrize(
    "codec,format,dtype,amplitude,step",
    [
        ("pcm_s16le", "s16", np.int16, 2**13, 1),
        ("pcm_s32le", "s32", np.int32, 2**29, 1),
        ("pcm_f64le", "dbl", np.float64, 0.25, 2**-52),
    ],
)
def test_container_polarity_precedes_float32_conversion(
    tmp_path, codec, format, dtype, amplitude, step
):
    import av

    path = tmp_path / "stereo.mov"
    left = np.full(12000, amplitude, dtype=dtype)
    stereo = np.column_stack([left, -left])
    for exact in (True, False):
        if not exact:
            stereo[-1, 1] += step
        with av.open(str(path), "w", format="mov") as writer:
            stream = writer.add_stream(codec, rate=16000)
            stream.layout = "stereo"
            frame = av.AudioFrame.from_ndarray(
                stereo.reshape(1, -1), format=format, layout="stereo"
            )
            frame.sample_rate = 16000
            for packet in stream.encode(frame):
                writer.mux(packet)
            for packet in stream.encode():
                writer.mux(packet)
        for source in (path, path.read_bytes()):
            master, analysis = audio.load_audio_pair(source)
            assert master.inverted_stereo is exact
            assert analysis.samples[0] == (0.25 if exact else 0.0)


@pytest.mark.parametrize("format", ["WAVEX", "RF64"])
def test_sparse_polarity_considers_audio_before_the_clip(tmp_path, format):
    raw = np.tile(np.array([0.25, -0.25], dtype=np.float32), (160000, 1))
    path = tmp_path / "track.wav"
    for first in (-0.25, 0.25):
        raw[0, 1] = first
        sf.write(path, raw, 16000, subtype="PCM_24", format=format)
        ((_, samples),), _ = sparse_windows(path, [(124001, 124500)])
        np.testing.assert_array_equal(samples, 0.25 if first < 0 else 0.0)


def test_mono_monitor_uses_source_decision_instead_of_each_playback_block(
    tmp_path, monkeypatch
):
    sd = pytest.importorskip("sounddevice")
    from bvr.gui.playback import Monitor

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda **_: {"default_samplerate": 16000, "max_output_channels": 1},
    )
    monitor = Monitor()
    path: Path = tmp_path / "反相.wav"
    raw = np.tile(np.array([0.25, -0.25], dtype=np.float32), (16000, 1))
    for whole in (True, False):
        if not whole:
            raw[-1, 1] = 0.25
        sf.write(path, raw, 16000, subtype="FLOAT")
        session = load_session(path, 16000)
        monitor.load(session.lanes)
        monitor.seek(0.5)
        output = np.empty((300, 1), dtype=np.float32)
        assert not monitor.render(output)
        np.testing.assert_array_equal(output, 0.25 if whole else 0)
        stereo = np.empty((300, 2), dtype=np.float32)
        monitor.render(stereo)
        np.testing.assert_array_equal(stereo, raw[:300])


def test_project_monitor_requires_both_original_decision_and_matching_master(tmp_path):
    manifest = {
        "schema_version": "bvr.timeline.v1",
        "tracks": [{"kind": "master", "file": "master.wav"}],
    }
    raw = np.tile(np.array([0.25, -0.25], dtype=np.float32), (16000, 1))
    master = tmp_path / "master.wav"
    timeline = tmp_path / "timeline.json"
    sf.write(master, raw, 16000, subtype="PCM_24")
    timeline.write_text(json.dumps(manifest), encoding="utf-8")
    assert not load_session(tmp_path, 16000).lanes[0].inverted_stereo
    manifest["metadata"] = {"analysis_downmix": "mono_master_left"}
    timeline.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_session(tmp_path, 16000).lanes[0].inverted_stereo
    raw[-1, 1] = 0.0
    sf.write(master, raw, 16000, subtype="PCM_24")
    assert not load_session(tmp_path, 16000).lanes[0].inverted_stereo


@pytest.mark.integration
def test_real_inverted_voice_keeps_tokens_and_stereo_master(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires decomposition models and the local pinned ASR fixture")
    from scipy.signal import resample_poly

    from bvr import BVRPipeline, DecompositionConfig
    from bvr.asr import Transcriber
    from bvr.timeline import TimelineClip

    voice, rate = sf.read(os.environ["BVR_ASR_TEST_WAV"], dtype="float32")
    assert rate == 16000
    rate = 44100
    left = np.pad(resample_poly(voice, 441, 160), (rate, 12 * rate))
    stereo = np.column_stack([left, -left])
    path = tmp_path / "反相录音.wav"
    sf.write(path, stereo, rate, subtype="FLOAT")
    asr = Transcriber(auto_download=False, stream_semantic=False, num_threads=1)
    for clips in (None, [TimelineClip(1000, 6800)]):
        expected = asr.transcribe((left, rate), clips=clips)
        assert "早上9点至下午5点" in "".join(u.text for u in expected)
        for source in (path, path.read_bytes(), (stereo, rate)):
            assert asr.transcribe(source, clips=clips) == expected

    output = tmp_path / "project"
    pipeline = BVRPipeline(
        DecompositionConfig(
            auto_download=False,
            num_threads=1,
            single="speech",
            num_speakers=1,
            enable_target_extraction=False,
            enable_blind_speaker_separation=False,
            enable_background_reduction=False,
            identity_review="off",
        )
    )
    project = pipeline.process(path, output)
    master = output / "master.wav"
    assert project["channels"] == 2 and sf.info(master).subtype == "FLOAT"
    np.testing.assert_array_equal(sf.read(master, dtype="float32")[0], stereo)
    np.testing.assert_array_equal(
        audio.load_audio(master).samples, audio.load_audio(path).samples
    )
    (speech,) = [t for t in project["tracks"] if t["kind"] == "speech"]
    assert "早上9点至下午5点" in "".join(u["text"] for u in speech["utterances"])
    stems = [
        sf.read(output / t["file"], dtype="float32")[0]
        for t in project["tracks"]
        if t["kind"] in {"speech", "background"}
    ]
    np.testing.assert_allclose(sum(stems), left, atol=5e-7)
