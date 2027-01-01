"""固定本地原声，检查分块、错误计数和基准自身的失败条件。"""

import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import SpeechActivity, SpeechSpan, TimedToken, Utterance


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("benchmarks.stream_asr")


@pytest.fixture
def manifest(tmp_path):
    rows = []
    for number, text in enumerate(("他 听见 secret", "")):
        path = tmp_path / f"secret-{number}.wav"
        pcm = np.arange(5011, dtype="int16") if text else np.zeros(901, "int16")
        sf.write(path, pcm, 16000)
        rows.append(
            {
                "audio": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reference": text,
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"cases": rows}))
    return path


class _Replay:
    """有声音时在 2048 点交付，静音误报只在 flush 时出现。"""

    def __init__(self, offset_ms, recover_onset=True, vad_gain=1):
        self.offset = offset_ms
        self.recover = recover_onset
        self.gain = vad_gain
        self._semantic_gate = None
        self._decode_at_limit = self._decode
        self._decode = self._decode
        self.buf = np.empty(0, np.int16)
        self.closed = self.sent = False
        self.activity = SpeechActivity()

    def _decode(self, x, start):
        if not self.recover and x.any():
            return None
        text = "他 听见 private" if x.any() else "noise"
        if self.gain == 4:
            if not x.any():
                return None
            text = "他 听见 secret"
        a, b = (
            self.offset + round(start / 16),
            self.offset + round((start + len(x)) / 16),
        )
        return Utterance("speech", None, a, b, text, "zh", (TimedToken(text, a),))

    def _emit(self, size):
        self.sent = True
        end = self.offset + round(size / 16)
        self.activity = SpeechActivity(
            spans=(SpeechSpan(self.offset, end),), speech_ms=end - self.offset
        )
        row = self._decode(self.buf[:size].astype("f") / 32768, 0)
        return () if row is None else (row,)

    def accept(self, chunk):
        if self.closed:
            raise ValueError
        self.buf = np.concatenate((self.buf, chunk))
        if len(self.buf) >= 2048 and not self.sent:
            return self._emit(2048)
        self.activity = SpeechActivity(speech_ms=self.activity.speech_ms)
        return ()

    def flush(self):
        if self.closed:
            return ()
        self.closed = True
        if not self.sent:
            return self._emit(len(self.buf))
        self.activity = SpeechActivity(speech_ms=self.activity.speech_ms)
        return ()


def test_report_has_separate_controls_and_no_private_content(
    bench, manifest, monkeypatch
):
    engine = Mock()
    engine.return_value.open_stream.side_effect = _Replay
    monkeypatch.setattr(bench, "Transcriber", engine)
    result = bench.evaluate(manifest, manifest.parent, itn=True, vad_gain=4)
    assert result["schema_version"] == "bvr.stream-asr.v1"
    engine.assert_called_once_with(
        models_dir=manifest.parent, auto_download=False, num_threads=2, use_itn=True
    )
    assert engine.return_value.open_stream.call_count == 12
    doc = json.dumps(result, allow_nan=False)
    for value in (str(manifest.parent), "secret", "private", "noise", ".wav"):
        assert value not in doc
    total = result["summary"]
    assert total["default"]["speech"]["reference_units"] == 4
    assert total["default"]["speech"]["substitutions"] == 1
    assert total["default"]["speech"]["error_rate"] == 0.25
    assert total["default"]["controls"]["insertions"] == 1
    assert total["default"]["controls"]["error_rate"] is None
    assert total["onset_off"]["speech"]["deletions"] == 4
    assert total["onset_off"]["speech"]["missed"] == 1
    assert total["gain"]["speech"]["errors"] == 0
    assert total["gain"]["controls"]["with_text"] == 0
    assert result["comparisons"]["gain"]["better"] == 1
    assert result["comparisons"]["onset_off"]["worse"] == 1
    speech, silent = result["cases"]
    assert speech["default"]["first_samples"] == 4194
    assert not speech["default"]["flush_only"]
    assert silent["default"]["flush_only"]
    assert silent["default"]["first_samples"] == 901
    assert silent["gain"]["first_samples"] is None
    assert speech["default"]["decoded_samples"] == 2048
    assert speech["onset_off"]["windows"] == 1


@pytest.mark.parametrize(
    "fault", ["clock", "pcm", "overlap", "late", "missing", "activity", "chunking"]
)
def test_audit_fails_the_run_on_drift(bench, manifest, monkeypatch, fault):
    class Broken(_Replay):
        def _emit(self, size):
            if fault == "pcm":
                self.buf[:size] += 1
            if fault == "late":
                self._decode_at_limit(np.zeros(len(self.buf) + 1, np.float32), 0)
            if fault == "missing":
                self.sent = True
                return (
                    Utterance(
                        "speech", None, self.offset, self.offset + 1, "a", None, ()
                    ),
                )
            rows = super()._emit(size)
            if fault == "overlap":
                self._decode(self.buf[:size].astype("f") / 32768, 0)
            if fault == "activity":
                self.activity = SpeechActivity(speech_ms=len(self.buf) + 1)
            return rows

        def _decode(self, x, start):
            u = super()._decode(x, start)
            if fault == "clock" and u:
                return Utterance(
                    "speech", None, u.start_ms, u.end_ms + 1, u.text, "en", ()
                )
            if fault == "chunking" and len(self.buf) == 2048 and u:
                return Utterance(
                    "speech", None, u.start_ms, u.end_ms, "other", "zh", ()
                )
            return u

    model = Mock()
    model.return_value.open_stream.side_effect = Broken
    monkeypatch.setattr(bench, "Transcriber", model)
    with pytest.raises(ValueError):
        bench.evaluate(manifest, manifest.parent)


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "duplicate",
        "repeated",
        "bad_hash",
        "absolute",
        "parent",
        "silence",
        "schema",
        "stereo",
        "float",
        "rate",
        "empty_wav",
    ],
)
def test_invalid_corpus_is_never_scored(bench, manifest, monkeypatch, bad):
    payload = json.loads(manifest.read_text())
    entries = payload["cases"]
    item = entries[0]
    if bad == "empty":
        entries.clear()
    elif bad == "repeated":
        entries[1] = item
    elif bad == "bad_hash":
        item["sha256"] = "1" * 64
    elif bad == "absolute":
        item["audio"] = str(manifest.parent / item["audio"])
    elif bad == "parent":
        item["audio"] = "../" + manifest.parent.name + "/" + item["audio"]
    elif bad == "silence":
        item["reference"] = "……"
    elif bad == "schema":
        item["unknown"] = 12
    elif bad in ("stereo", "float", "rate", "empty_wav"):
        target = manifest.parent / item["audio"]
        x = np.zeros((0 if bad == "empty_wav" else 3000, 2 if bad == "stereo" else 1))
        sf.write(
            target,
            x,
            8000 if bad == "rate" else 16000,
            subtype="FLOAT" if bad == "float" else "PCM_16",
        )
        item["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    source = json.dumps(payload)
    if bad == "duplicate":
        source = source.replace('"cases":', '"cases": [], "cases":')
    manifest.write_text(source)
    model = Mock()
    monkeypatch.setattr(bench, "Transcriber", model)
    with pytest.raises(ValueError):
        bench.evaluate(manifest, manifest.parent)
    model.assert_not_called()


def test_controls_only_are_scored_without_a_denominator(bench, manifest, monkeypatch):
    payload = json.loads(manifest.read_text())
    payload["cases"].pop(0)
    manifest.write_text(json.dumps(payload))
    model = Mock()
    model.return_value.open_stream.side_effect = _Replay
    monkeypatch.setattr(bench, "Transcriber", model)
    result = bench.evaluate(manifest, manifest.parent)
    assert set(result["summary"]) == {"default", "onset_off"}
    for group in result["summary"].values():
        assert group["speech"]["recordings"] == 0
        assert group["speech"]["error_rate"] is None
        assert group["controls"]["error_rate"] is None
        assert group["controls"]["with_units"] == 1


def test_rejects_external_link(bench, manifest, monkeypatch):
    root = manifest.parent
    payload = json.loads(manifest.read_text())
    internal = root / "corpus"
    internal.mkdir()
    shadow = internal / manifest.name
    shadow.write_text(manifest.read_text())
    try:
        for row in payload["cases"]:
            (internal / row["audio"]).symlink_to(root / row["audio"])
    except OSError:
        pytest.skip("本机无法创建软链接")
    with pytest.raises(ValueError):
        bench.evaluate(shadow, root)


def test_rechecks_the_bytes_that_reach_inference(bench, manifest, monkeypatch):
    model = Mock()

    def swap(**options):
        (manifest.parent / "secret-0.wav").write_bytes(b"changed")
        return model

    monkeypatch.setattr(bench, "Transcriber", swap)
    with pytest.raises(ValueError, match="校验"):
        bench.evaluate(manifest, manifest.parent)
    model.open_stream.assert_not_called()


def test_bad_parameters_do_not_load_models(bench, manifest, monkeypatch):
    model = Mock()
    monkeypatch.setattr(bench, "Transcriber", model)
    for opt in (
        {"vad_gain": 4.0},
        {"itn": 1},
        {"threads": True},
        {"threads": 0},
        {"threads": 2**31},
    ):
        with pytest.raises(ValueError):
            bench.evaluate(manifest, manifest.parent, **opt)
    model.assert_not_called()


@pytest.mark.parametrize(
    "where,value",
    [(20, 3), (28, 0), (28, 64000), (32, 1), (32, 3), (34, 9), (34, 12), (34, 15)],
)
def test_riff_validates_pcm_fields_with_leading_metadata(bench, manifest, where, value):
    payload = json.loads(manifest.read_text())
    item = payload["cases"][0]
    path = manifest.parent / item["audio"]
    b = path.read_bytes()
    assert b[12:16] == b"fmt "
    pad = b"JUNK" + (3).to_bytes(4, "little") + b"123\0"
    good = bytearray(b[:12] + pad + b[12:])
    good[4:8] = (len(good) - 8).to_bytes(4, "little")

    def replace(raw):
        path.write_bytes(raw)
        item["sha256"] = hashlib.sha256(raw).hexdigest()
        manifest.write_text(json.dumps(payload))

    replace(good)
    bench._corpus(manifest)
    width = 4 if where == 28 else 2
    start = where + len(pad)
    good[start : start + width] = value.to_bytes(width, "little")
    replace(good)
    with pytest.raises(ValueError):
        bench._corpus(manifest)


@pytest.mark.parametrize("suffix", ["/", "/."])
def test_file_path_must_not_be_used_as_a_directory(bench, manifest, suffix):
    payload = json.loads(manifest.read_text())
    payload["cases"][0]["audio"] += suffix
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        bench._corpus(manifest)
    manifest.write_text(json.dumps({"cases": payload["cases"][1:]}))
    with pytest.raises(ValueError):
        bench._corpus(str(manifest) + suffix)


@pytest.mark.parametrize(
    "extra",
    [b"data\x02\0\0\0\0\0", b"JUNK\xff\xff\xff\xff", b"JUNK\1\0\0\0a", b"fmt ", b"\0"],
)
def test_riff_does_not_ignore_a_second_signal_or_truncation(bench, manifest, extra):
    payload = json.loads(manifest.read_text())
    item = payload["cases"][1]
    f = manifest.parent / item["audio"]
    b = bytearray(f.read_bytes() + extra)
    b[4:8] = (len(b) - 8).to_bytes(4, "little")
    f.write_bytes(b)
    item["sha256"] = hashlib.sha256(b).hexdigest()
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        bench._corpus(manifest)


@pytest.mark.parametrize(
    "bad",
    [
        SpeechActivity(True, 403, 32, (), 32),
        SpeechActivity(True, 371, True, (), 32),
        SpeechActivity(1, 371, 32, (), 32),
        SpeechActivity(False, None, False),
    ],
)
def test_active_clock_cannot_run_ahead_or_use_booleans(bench, bad):
    class Invalid(_Replay):
        def accept(self, chunk):
            rows = super().accept(chunk)
            self.activity = bad
            return rows

    engine = Mock()
    engine.open_stream.side_effect = Invalid
    with pytest.raises(ValueError):
        bench._play(engine, np.ones(512, np.int16), {}, (512,))
