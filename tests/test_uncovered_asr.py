"""Unassigned suggestions use neither speaker IDs nor audio inside assigned spans."""

import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import Transcriber, service
from bvr.audio import load_audio
from bvr.errors import AudioLoadError, BvrError, ModelError, ModelUnavailableError
from bvr.timeline import TimedToken, Utterance
from bvr.vad import SpeechSegment


def _project(root, samples, rate=16000, *, assigned=(), vocals=()):
    duration = round(len(samples) / rate * 1000)
    clock = {"sample_rate": rate, "duration_ms": duration, "channels": 1}
    rows = []
    for kind, key, render, clips in (
        ("master", "m", "original_master", [(0, duration)]),
        ("background", "bg.one", "residual_mix", [(0, 1)]),
        ("speech", "speaker", "separated_stem", assigned),
        ("music_vocals", "vocal", "separated_stem", vocals),
    ):
        audio = samples if kind == "background" else np.zeros(len(samples), dtype="f")
        track = dict(
            clock, kind=kind, track_id=key, file=key + ".wav", render_mode=render
        )
        track["channels"] = 1 if audio.ndim == 1 else audio.shape[1]
        if clips is not None:
            track["clips"] = [{"start_ms": a, "end_ms": b} for a, b in clips]
        if kind == "speech":
            track["speaker_id"] = "known"
        sf.write(root / track["file"], audio, rate, subtype="FLOAT")
        rows.append(track)
    manifest = root / "timeline.json"
    manifest.write_text(
        json.dumps(
            dict(
                clock,
                schema_version="bvr.timeline.v1",
                master_file="m.wav",
                tracks=rows,
            )
        )
    )
    return manifest


def _wave(n):
    return np.random.default_rng(14).uniform(-0.3, 0.3, n).astype("f")


def _detect(wave, **kwargs):
    return [SpeechSegment(0, len(wave))]


def _engine():
    t = object.__new__(Transcriber)
    t._tracker = None
    t._project_progress = threading.local()
    t._vad = SimpleNamespace(segments=Mock(side_effect=_detect))
    t._recognize = Mock(
        return_value=SimpleNamespace(
            text="可以", lang="<|zh|>", tokens=["可", "以"], timestamps=[0.0, 90.0]
        )
    )
    t.stream_semantic = False
    t._semantic_lock = threading.Lock()
    t._stream_semantic_loaded = False
    model = SimpleNamespace(probabilities=Mock(return_value={"Speech": 0.91}))
    t._stream_semantic = model
    return t


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 44100, 44101, 48000, 96000])
@pytest.mark.parametrize("channels", [1, 2])
def test_native_clock_isolation_and_no_changes(tmp_path, rate, channels):
    # One ms of previously assigned speech and 75 ms of singing split the file.
    # Each is shorter than the regular ASR merge gap, including the VAD padding.
    t = _engine()
    samples = np.random.default_rng(33).uniform(-0.2, 0.2, 2 * rate).astype("f")
    times = np.arange(len(samples)) * 1000
    allowed = [(0, 617), (618, 1265), (1340, 2000)]
    masks = [(times >= a * rate) & (times < b * rate) for a, b in allowed]
    samples[~np.logical_or.reduce(masks)] = 0.99
    source = samples
    if channels == 2:
        source = np.column_stack([samples, -samples])
        source[~np.logical_or.reduce(masks)] = 0.99
    manifest = _project(
        tmp_path, source, rate, assigned=[(617, 618)], vocals=[(1265, 1340)]
    )
    sidecar = tmp_path / "timeline.asr.json"
    sidecar.write_bytes(b"unrelated content")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    actual = t.review_uncovered_speech(manifest)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert actual == tuple(
        Utterance(
            "bg.one",
            None,
            a,
            b,
            "可以",
            "zh",
            (TimedToken("可", a), TimedToken("以", b)),
        )
        for a, b in allowed
    )
    for mask, (a, b), detect, call in zip(
        masks,
        allowed,
        t._vad.segments.call_args_list,
        t._recognize.call_args_list[::2],
        strict=True,
    ):
        expected = load_audio((np.where(mask, samples, 0), rate)).samples[
            a * 16 : b * 16
        ]
        np.testing.assert_allclose(detect.args[0], expected, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(call.args[0], detect.args[0])


@pytest.mark.parametrize("stereo", [False, True])
def test_no_bleed_across_gap_even_in_polarity_test(tmp_path, stereo):
    t = _engine()
    rate = 44101
    y = np.zeros(rate, dtype="f")
    y[: (rate * 401 + 999) // 1000] = 1
    y[(rate * 801 + 999) // 1000 :] = 1
    source = np.column_stack([y, -y]) if stereo else y
    _project(tmp_path, source, rate, assigned=[(0, 401), (801, 1000)])
    assert t.review_uncovered_speech(tmp_path) == ()
    assert not np.any(t._vad.segments.call_args.args[0])
    t._stream_semantic.probabilities.assert_not_called()
    t._recognize.assert_not_called()


@pytest.mark.parametrize("rate", [16000, 44101])
def test_long_uncovered_audio_is_bounded_and_exact(tmp_path, rate, monkeypatch):
    t = _engine()
    wave = (
        np.random.default_rng(14).uniform(-0.5, 0.5, rate * 67 + rate // 3).astype("f")
    )
    _project(tmp_path, wave, rate, assigned=[(0, 111)])
    limit = round(len(wave) / rate * 1000)
    # The manifest ends at a rounded millisecond. Fractions beyond this half-open
    # interval cannot influence the final resampling filter either.
    clock = np.arange(len(wave)) * 1000
    kept = (clock >= 111 * rate) & (clock < limit * rate)
    reference = load_audio((np.where(kept, wave, 0), rate))
    original = sf.SoundFile.read

    def bounded(stream, frames, *args, **kwargs):
        assert 0 < frames <= rate * 33
        return original(stream, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", bounded)
    events = []
    got = t.review_uncovered_speech(tmp_path, progress=events.append)
    assert len(got) == 3
    assert got[0].start_ms == 111 and got[-1].end_ms == limit
    assert all(a.end_ms == b.start_ms for a, b in itertools.pairwise(got))
    assert all(len(v.args[0]) <= 30 * 16000 for v in t._recognize.call_args_list)
    full = np.concatenate([v.args[0] for v in t._recognize.call_args_list])
    np.testing.assert_allclose(
        full, reference.samples[111 * 16 : limit * 16], atol=1e-6, rtol=0
    )
    fractions = [event.fraction for event in events]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0 and fractions.count(1.0) == 1


@pytest.mark.parametrize("assigned", [None, [(0, 1000)], [(0, 751)]])
def test_no_reviewable_gaps_needs_no_models(tmp_path, assigned):
    t = _engine()
    _project(tmp_path, _wave(16000), assigned=assigned)
    t._review_semantic = Mock(side_effect=AssertionError)
    assert t.review_uncovered_speech(tmp_path) == ()
    t._vad.segments.assert_not_called()
    t._recognize.assert_not_called()


def test_disabled_stream_has_a_local_required_tagger_and_never_downloads(
    tmp_path, monkeypatch
):
    t = _engine()
    _project(tmp_path, _wave(16000))
    tagger = t._stream_semantic
    t._stream_semantic = None
    t._stream_semantic_loaded = True
    t._models_root = tmp_path
    t._num_threads = 1
    files = Mock(side_effect=[None, (tmp_path / "tagger", tmp_path / "labels")])
    monkeypatch.setattr(service, "stream_semantic_files", files)
    monkeypatch.setattr(service, "ensure_asr_models", Mock(side_effect=AssertionError))
    monkeypatch.setattr(service, "SemanticAssessor", Mock(return_value=tagger))
    with pytest.raises(ModelUnavailableError):
        t.review_uncovered_speech(tmp_path)
    t._recognize.assert_not_called()
    assert t._get_stream_semantic() is None
    assert t.review_uncovered_speech(tmp_path) == t.review_uncovered_speech(tmp_path)
    assert files.call_count == 2 and t._get_stream_semantic() is None


@pytest.mark.parametrize(
    "labels",
    [
        {"Speech": 0.95, "Singing": 0.9},
        {"Speech": 0.8, "Music": 0.7},
        {"Speech": 0.95, "Dog": 0.94},
        {"Speech": 0.5},
        {"Singing": 1.0},
    ],
)
def test_vad_alone_cannot_create_candidates(tmp_path, labels):
    t = _engine()
    _project(tmp_path, _wave(16000))
    t._stream_semantic.probabilities.return_value = labels
    assert t.review_uncovered_speech(tmp_path) == ()
    t._recognize.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"Speech": True},
        {"Speech": 1.2},
        {"Speech": 0.95, "Music": float("nan")},
        {"": 1},
    ],
)
def test_invalid_semantic_reading_is_not_silence(tmp_path, bad):
    t = _engine()
    _project(tmp_path, _wave(16000))
    t._stream_semantic.probabilities.return_value = bad
    with pytest.raises(ModelError):
        t.review_uncovered_speech(tmp_path)
    t._recognize.assert_not_called()


@pytest.mark.parametrize("bad", [(-1, 300), (0, 0), (False, 300), (100, 16001)])
def test_invalid_detection_never_reaches_recognizer(tmp_path, bad):
    t = _engine()
    _project(tmp_path, _wave(16000))
    t._vad.segments.side_effect = lambda x: [SpeechSegment(*bad)]
    with pytest.raises(ModelError):
        t.review_uncovered_speech(tmp_path)
    t._recognize.assert_not_called()


def test_review_does_not_swallow_invalid_residual_samples(tmp_path):
    t = _engine()
    y = _wave(16000)
    y[37] = np.nan
    _project(tmp_path, y)
    with pytest.raises(AudioLoadError):
        t.review_uncovered_speech(tmp_path)
    t._recognize.assert_not_called()


@pytest.mark.parametrize("change", ["manifest", "audio", "speech"])
def test_changed_files_do_not_release_stale_candidates(tmp_path, change):
    t = _engine()
    manifest = _project(tmp_path, _wave(16000))
    target = {
        "manifest": manifest,
        "audio": tmp_path / "bg.one.wav",
        "speech": tmp_path / "speaker.wav",
    }[change]

    def callback(event):
        if event.fraction != 1:
            target.write_bytes(target.read_bytes() + b" ")

    with pytest.raises(BvrError):
        t.review_uncovered_speech(tmp_path, progress=callback)
    t._recognize.assert_not_called()


def test_one_instance_shared_without_progress_or_caption_crossover(tmp_path):
    t = _engine()
    cases = []
    for j in range(4):
        p = tmp_path / str(j)
        p.mkdir()
        _project(p, _wave(16000), assigned=[(0, 100 + 40 * j)])
        cases.append(p)

    def run(p):
        events = []
        result = t.review_uncovered_speech(p, progress=events.append)
        assert sum(v.fraction == 1.0 for v in events) == 1
        assert len(result) == 1
        return result[0].start_ms

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(run, cases * 3)) == [100, 140, 180, 220] * 3


@pytest.mark.parametrize(
    "before,after,length,lang,text,accepted,count",
    [
        (0, 0, 400, "<|en|>", "anything", True, 1),
        (100, 0, 400, "<|en|>", "anything", False, 2),
        (0, 100, 400, "<|zh|>", "别的词", True, 2),
        (100, 100, 400, "<|zh|>", "别的词", False, 2),
        (100, 100, 400, "<|zh|>", "可以……。", True, 2),
        (100, 100, 400, "<|zh|>", "不行，吗", False, 2),
        (100, 100, 400, "", "可以", False, 2),
        (100, 100, 400, "<|zh|>", "。", False, 2),
        (100, 100, 2500, "<|en|>", "anything", False, 2),
        (100, 100, 2501, "<|en|>", "anything", True, 1),
    ],
)
def test_boundary_replay_requires_consistent_evidence(
    tmp_path, before, after, length, lang, text, accepted, count
):
    t = _engine()
    original = t._recognize.return_value
    other = SimpleNamespace(
        text=text, lang=lang, tokens=list(text), timestamps=[0.1] * len(text)
    )
    t._recognize.side_effect = [original, other]
    end = before + length
    assigned = [(0, before)] if before else []
    vocals = [(end, end + after)] if after else []
    audio = np.ones(16 * (end + after), dtype="f")
    audio[before * 16 : end * 16] = _wave(length * 16)
    _project(tmp_path, audio, assigned=assigned, vocals=vocals)
    rows = t.review_uncovered_speech(tmp_path)
    assert bool(rows) is accepted
    if rows:
        assert [(r.start_ms, r.end_ms, r.text) for r in rows] == [(before, end, "可以")]
        assert rows[0].tokens[0].time_ms == before
    assert t._recognize.call_count == count
    if count == 2:
        first, second = (v.args[0] for v in t._recognize.call_args_list)
        np.testing.assert_array_equal(first, audio[before * 16 : end * 16])
        np.testing.assert_array_equal(second, np.pad(first, 1600))


@pytest.mark.parametrize("start,accepted", [(102, False), (199, False), (200, True)])
def test_replay_edges_apply_to_padded_asr_not_raw_vad(tmp_path, start, accepted):
    t = _engine()
    _project(tmp_path, _wave(6300 * 16), assigned=[(0, 5570)], vocals=[(6022, 6300)])
    t._vad.segments.side_effect = lambda x: [SpeechSegment(start * 16, len(x))]
    t._recognize.side_effect = [
        t._recognize.return_value,
        SimpleNamespace(text="另外", lang="<|zh|>", tokens=[], timestamps=[]),
    ]
    rows = t.review_uncovered_speech(tmp_path)
    assert bool(rows) is accepted
    assert t._recognize.call_count == 2


def test_unidentified_language_is_not_repeatable_evidence_at_a_cut(tmp_path):
    t = _engine()
    _project(tmp_path, _wave(16000), assigned=[(0, 100)])
    t._recognize.return_value.lang = ""
    assert t.review_uncovered_speech(tmp_path) == ()


def test_recheck_when_decoder_finishes_before_reporting_success(tmp_path):
    t = _engine()
    path = _project(tmp_path, _wave(16000))

    def decode(samples):
        path.write_bytes(path.read_bytes() + b" ")
        return t._recognize.return_value

    t._recognize.side_effect = decode
    events = []
    with pytest.raises(BvrError):
        t.review_uncovered_speech(tmp_path, progress=events.append)
    assert events and not any(event.fraction == 1 for event in events)


def test_nested_review_preserves_progress_after_failure(tmp_path):
    t = _engine()
    _project(tmp_path, _wave(16000))
    outer = []
    error = RuntimeError("inner")

    def inner(event):
        raise error

    def report(event):
        outer.append(event)
        if len(outer) == 1:
            current = t.progress_tracker
            assert current is not None
            with pytest.raises(RuntimeError) as cause:
                t.review_uncovered_speech(tmp_path, progress=inner)
            assert cause.value is error and t.progress_tracker is current
            assert t.review_uncovered_speech(tmp_path)
            assert len(outer) == 1 and t.progress_tracker is current
        if event.fraction == 1:
            raise RuntimeError("display is gone")

    assert t.review_uncovered_speech(tmp_path, progress=report)
    assert t.progress_tracker is None
    assert sum(event.fraction == 1 for event in outer) == 1


@pytest.mark.parametrize("signal", ["zero", "dc", "floor", "mismatch"])
@pytest.mark.parametrize("middle", [False, True])
def test_padding_and_short_pause_cannot_supply_missing_speech(tmp_path, middle, signal):
    t = _engine()
    # 真正有力的声音只在 100 ms 留白或两检测区间之间的 300 ms 停顿。
    y = _wave(16000)
    segments = [(100, 350), (650, 900)] if middle else [(300, 600)]
    for lo, hi in segments:
        piece = y[lo * 16 : hi * 16]
        if signal == "dc":
            piece[:] = 0.5
        elif signal == "zero":
            piece[:] = 0
        elif signal == "floor":
            piece[:] = np.sign(piece) / 32768
        else:
            piece *= 0.01
    t._vad.segments.side_effect = lambda x: [
        SpeechSegment(a * 16, b * 16) for a, b in segments
    ]
    _project(tmp_path, y)
    assert t.review_uncovered_speech(tmp_path) == ()
    t._recognize.assert_not_called()


@pytest.mark.parametrize("mode", ["padding", "core", "both"])
def test_full_window_and_masked_detections_need_speech(tmp_path, mode):
    t = _engine()
    y = _wave(16000)
    t._vad.segments.side_effect = lambda x: [
        SpeechSegment(1600, 7000),
        SpeechSegment(8500, 14400),
    ]
    _project(tmp_path, y)
    seen = []

    def probability(audio, rate):
        seen.append(audio)
        masked = len(audio) > len(y)
        if (masked and mode == "padding") or (not masked and mode == "core"):
            return {"Speech": 0.1}
        return {"Speech": 0.95}

    t._stream_semantic.probabilities.side_effect = probability
    result = t.review_uncovered_speech(tmp_path)
    assert bool(result) == (mode == "both")
    if mode == "both":
        from bvr.audio import normalize_level

        core = y.copy()
        core[:1600] = core[7000:8500] = core[14400:] = 0
        assert len(seen) == 2
        assert any(
            np.array_equal(normalize_level(np.pad(core, 1600)), wave) for wave in seen
        )
        assert any(np.array_equal(normalize_level(y), wave) for wave in seen)
        np.testing.assert_array_equal(t._recognize.call_args.args[0], y)
    else:
        t._recognize.assert_not_called()


@pytest.mark.parametrize(
    "answer", [None, 42, [None], [SimpleNamespace(start_sample=0)]]
)
def test_malformed_detection_is_a_review_error(tmp_path, answer):
    t = _engine()
    t._vad.segments.side_effect = lambda x: answer
    _project(tmp_path, _wave(16000))
    with pytest.raises(ModelError):
        t.review_uncovered_speech(tmp_path)
    t._recognize.assert_not_called()


@pytest.mark.parametrize("language", ["<|nospeech|>", "<|NoSpeech|>", ""])
def test_no_speech_label_cannot_prove_speech(tmp_path, language):
    t = _engine()
    t._recognize.return_value.lang = language
    _project(tmp_path, _wave(16000))
    assert t.review_uncovered_speech(tmp_path) == ()


@pytest.mark.parametrize(
    "invalid", [{"lang": None}, {"text": 2}, {"tokens": None}, {"timestamps": [0.0]}]
)
@pytest.mark.parametrize("replay", [False, True])
def test_inconsistent_recognizer_data_is_a_review_error(tmp_path, invalid, replay):
    t = _engine()
    _project(tmp_path, _wave(16000), assigned=[(0, 100)])
    valid = t._recognize.return_value
    broken = SimpleNamespace(**{**vars(valid), **invalid})
    t._recognize.side_effect = [valid, broken] if replay else [broken]
    with pytest.raises(ModelError):
        t.review_uncovered_speech(tmp_path)


@pytest.mark.parametrize(
    "a,b,time,keep",
    [
        ("可", "可", 0.46, True),
        ("▁AUDIO", "audio. ", 0.3, True),
        ("audio", "auditor", 0.3, False),
        ("audio", "AUDIO", 0.461, False),
        ("词", "词", 0.14, True),
        ("词", "词", 0.139, False),
        ("，", "，", 0.3, False),
        ("*", "*", 0.3, False),
        ("▁", "▁", 0.3, False),
    ],
)
def test_two_cut_edges_need_a_shared_token_on_the_same_clock(
    tmp_path, a, b, time, keep
):
    t = _engine()
    _project(tmp_path, _wave(16000), assigned=[(0, 200), (800, 1000)])
    t._recognize.side_effect = [
        SimpleNamespace(
            text=a + "甲", lang="<|zh|>", tokens=[a, "甲"], timestamps=[0.2, 0.5]
        ),
        SimpleNamespace(
            text=b + "乙", lang="<|zh|>", tokens=[b, "乙"], timestamps=[time, 0.7]
        ),
    ]
    rows = t.review_uncovered_speech(tmp_path)
    assert bool(rows) is keep
    if rows:
        assert rows[0].text == a + "甲"
        assert rows[0].tokens[0].time_ms == 400


@pytest.mark.parametrize("n", [1, 512, 1359, 1360])
def test_tagger_zeros_do_not_count_towards_minimum_evidence(tmp_path, n):
    t = _engine()
    source = _wave(16000)
    source[n:] = 0
    t._vad.segments.side_effect = lambda x: [SpeechSegment(0, n)]
    _project(tmp_path, source)
    rows = t.review_uncovered_speech(tmp_path)
    if n < 1360:
        assert rows == ()
        t._stream_semantic.probabilities.assert_not_called()
        t._recognize.assert_not_called()
    else:
        assert len(rows) == 1
        first, second = t._stream_semantic.probabilities.call_args_list
        assert sorted([len(first.args[0]), len(second.args[0])]) == [n + 1600, n + 4800]
        np.testing.assert_array_equal(
            t._recognize.call_args.args[0], source[: n + 1600]
        )
