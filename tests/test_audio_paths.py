"""普通录音路径的原始语义、显式选区迭代和宿主错误恢复。"""

import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import AudioLoadError, EngineConfig, TimelineClip, VoiceprintEngine
from bvr._paths import audio_file
from bvr.asr import Transcriber
from bvr.audio import load_audio, load_audio_pair, load_master_audio
from bvr.cli import main


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "声音.WAV"
    sf.write(path, np.full(96000, 0.25, dtype=np.float32), 16000)
    return path


def _forbidden(*a, **kw):
    pytest.fail("无效的文件路径不能触发模型或解码器")


def test_all_loaders_reject_invalid_file_names_before_decode(
    tmp_path, wav, monkeypatch
):
    engine = object.__new__(Transcriber)
    (tmp_path / "regular").touch()
    invalid = [
        "",
        str(wav) + "/",
        str(wav) + "/.",
        str(wav) + "\0.wav",
        "~bvr-invalid-user/voice.wav",
        tmp_path / "missing" / ".." / wav.name,
        tmp_path / "regular" / ".." / wav.name,
        tmp_path,
    ]
    monkeypatch.setattr(sf, "SoundFile", _forbidden)
    monkeypatch.setattr("bvr.audio._read_soundfile", _forbidden)
    for source in invalid:
        for load in (load_audio, load_audio_pair, load_master_audio):
            with pytest.raises(AudioLoadError):
                load(source)
        for clips in (None, [], [TimelineClip(0, 1000)]):
            with pytest.raises(AudioLoadError):
                engine.transcribe(source, clips=clips)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires named pipe")
def test_fifo_is_rejected_even_for_empty_sparse_clips(tmp_path, monkeypatch):
    path, link = tmp_path / "pipe.wav", tmp_path / "link.WAV"
    os.mkfifo(path)
    link.symlink_to(path)
    monkeypatch.setattr(sf, "SoundFile", _forbidden)
    engine = object.__new__(Transcriber)
    for source in (path, link):
        with pytest.raises(AudioLoadError):
            engine.transcribe(source, clips=[])
        with pytest.raises(AudioLoadError):
            load_audio(source)


def test_preserve_alias_filename_and_actual_parent(tmp_path, wav, monkeypatch):
    child = tmp_path / "real" / "inner"
    child.mkdir(parents=True)
    alias = tmp_path / "link"
    alias.symlink_to(child, target_is_directory=True)
    recording = child.parent / "录音.wav"
    recording.symlink_to(wav)
    hard = tmp_path / "hard.WAV"
    hard.hardlink_to(wav)
    loop = tmp_path / "loop"
    loop.symlink_to("loop")
    hidden = tmp_path / "broken.wav"
    hidden.symlink_to("missing/../loop")
    monkeypatch.chdir(tmp_path)
    relative = Path("link/../录音.wav")
    bound = audio_file(relative)
    assert bound.requested.name == "录音.wav" and bound.physical == wav.resolve()
    samples = load_audio(wav).samples
    for source in (relative, hard, wav.read_bytes(), (samples, 16000), load_audio(wav)):
        np.testing.assert_array_equal(load_audio(source).samples, samples)
    with pytest.raises(AudioLoadError):
        load_audio(hidden)


@pytest.mark.parametrize(
    "change", ["cwd", "retarget", "replace", "overwrite", "empty", "remove"]
)
def test_clips_are_consumed_once_between_file_checks(
    wav, tmp_path, monkeypatch, change
):
    alternate = tmp_path / "other"
    alternate.mkdir()
    quiet = alternate / "alias.WAV"
    sf.write(quiet, np.zeros(96000, dtype=np.float32), 16000)
    alias = tmp_path / quiet.name
    alias.symlink_to(wav)
    monkeypatch.chdir(tmp_path)
    entered = []

    class Regions:
        def __iter__(self):
            entered.append(True)
            if change == "cwd":
                monkeypatch.chdir(alternate)
            return self.regions()

        def regions(self):
            if change != "empty":
                yield TimelineClip(0, 1000)
            if change in ("retarget", "empty"):
                alias.unlink()
                alias.symlink_to(quiet)
            elif change == "replace":
                old = wav.stat()
                os.utime(quiet, ns=(old.st_atime_ns, old.st_mtime_ns))
                quiet.replace(wav)
            elif change == "overwrite":
                wav.write_bytes(quiet.read_bytes())
            elif change == "remove":
                wav.unlink()

    engine = object.__new__(Transcriber)
    engine._decode = Mock(return_value=None)
    if change == "cwd":
        engine.transcribe(alias.name, clips=Regions())
        observed = engine._decode.call_args.args[0]
        assert np.max(observed) == 0.25
    else:
        monkeypatch.setattr(sf, "SoundFile", _forbidden)
        with pytest.raises(AudioLoadError):
            engine.transcribe(alias.name, clips=Regions())
        engine._decode.assert_not_called()
    assert entered == [True]


def test_cli_checks_audio_before_models_and_keeps_gallery(
    wav, monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr("bvr.cli.common.VoiceprintEngine", _forbidden)
    monkeypatch.setattr("bvr.cli.transcribe.Transcriber", _forbidden)
    monkeypatch.setattr("bvr.cli.diarize.ensure_models", _forbidden)
    gallery = tmp_path / "saved.db"
    gallery.write_bytes(b"existing")
    bad = str(wav) + "/."
    for args in (
        ["analyze", bad],
        ["identify", bad],
        ["verify", "x", bad],
        ["enroll", "x", str(wav), bad, "--replace", "--gallery", str(gallery)],
        ["diarize", bad],
        ["transcribe", ""],
        ["transcribe", bad],
        ["transcribe", bad, "--quiet-vad", "--progress"],
        ["transcribe", bad, "--reduce-echo", "--quiet-vad", "--progress"],
        ["transcribe", "~bvr-invalid-user/input.wav"],
    ):
        assert main([*args, "--json"]) == 1
        stdio = capsys.readouterr()
        assert not stdio.out and "Traceback" not in stdio.err
    assert gallery.read_bytes() == b"existing"


@pytest.mark.integration
def test_failed_registration_keeps_previous_voiceprint(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("需要离线声纹模型和 BVR_ASR_TEST_WAV")
    path = Path(os.environ["BVR_ASR_TEST_WAV"])
    engine = VoiceprintEngine(
        EngineConfig(auto_download=False), gallery_path=tmp_path / "db"
    )
    engine.enroll("one", path, display_name="原始")
    before = engine.gallery.get_profile("one")
    with pytest.raises(AudioLoadError):
        engine.enroll(
            "one", [path, str(path) + "/."], display_name="错误", replace=True
        )
    after = engine.gallery.get_profile("one")
    np.testing.assert_array_equal(after.pop("embedding"), before.pop("embedding"))
    assert after == before
