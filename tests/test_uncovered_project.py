"""只读背景复核的文件归属与半开工程时钟。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import BvrError
from bvr.asr.uncovered_project import uncovered_project
from bvr.timeline import RenderMode, TimelineClip, TimelineProject, Track, TrackKind


def _write(root: Path, data: dict) -> Path:
    manifest = root / "timeline.json"
    manifest.write_text(json.dumps(data), encoding="utf-8-sig")
    return manifest


def _project(root: Path, *, rate=44100, frames=44100, stereo=False) -> dict:
    root.mkdir(exist_ok=True)
    duration = round(frames / rate * 1000)

    def track(key, kind, mode, *regions, channels=1):
        samples = np.full((frames, channels), 0.125, dtype="f4")
        if channels == 2:
            samples[:, 1] *= -1
        file = f"{key}.wav"
        sf.write(root / file, samples, rate, subtype="FLOAT")
        return Track(
            key,
            TrackKind(kind),
            key,
            file,
            rate,
            channels,
            duration,
            RenderMode(mode),
            tuple(TimelineClip(*pair) for pair in regions),
        )

    return TimelineProject(
        duration_ms=duration,
        sample_rate=rate,
        channels=2,
        tracks=(
            track("master", "master", "original_master", (0, duration), channels=2),
            track(
                "背景",
                "background",
                "residual_mix",
                (0, 70),
                channels=2 if stereo else 1,
            ),
            track("s1", "speech", "separated_stem", (600, 900), (350, 500)),
            track("s2", "speech", "region_slice", (100, 200), (400, 460)),
            track("v", "music_vocals", "separated_stem", (200, 290), (640, 800)),
            track("music", "music", "separated_stem", (0, duration)),
            track("environment", "environment", "region_slice", (0, duration)),
        ),
    ).to_dict()


@pytest.mark.parametrize("stereo", [False, True])
def test_full_residual_excludes_speech_and_vocals_but_not_parallel_events(
    tmp_path, stereo
):
    data = _project(tmp_path, stereo=stereo)
    manifest = _write(tmp_path, data)
    result = uncovered_project(manifest)
    assert result.track_id == "背景"
    assert result.audio == (tmp_path / "背景.wav").resolve()
    assert (result.sample_rate, result.frames, result.channels) == (
        44100,
        44100,
        1 + stereo,
    )
    assert result.gaps == ((0, 100), (290, 350), (500, 600), (900, 1000))
    assert result == uncovered_project(tmp_path)
    data["warnings"] = ["possible_unresolved_speech_in_background"]
    data["tracks"][1]["clips"] = []
    _write(tmp_path, data)
    assert uncovered_project(tmp_path).gaps == result.gaps


@pytest.mark.parametrize("idx", [2, 4])
def test_omitted_clips_reserve_whole_time_but_empty_clips_reserve_none(tmp_path, idx):
    data = _project(tmp_path)
    for track in data["tracks"][2:]:
        track["clips"] = []
    target = data["tracks"][idx]
    assert uncovered_project(_write(tmp_path, data)).gaps == ((0, 1000),)
    del target["clips"]
    assert uncovered_project(_write(tmp_path, data)).gaps == ()
    target["clips"] = [{"start_ms": 0, "end_ms": 999}]
    assert uncovered_project(_write(tmp_path, data)).gaps == ((999, 1000),)


@pytest.mark.parametrize("frames", [1, 7, 8, 9, 15991, 15992, 16008, 16009])
def test_background_only_uses_the_original_rounded_clock(tmp_path, frames):
    data = _project(tmp_path, rate=16000, frames=frames)
    data["tracks"] = data["tracks"][:2]
    result = uncovered_project(_write(tmp_path, data))
    assert result.frames == frames
    duration = round(frames / 16000 * 1000)
    assert result.gaps == (((0, duration),) if duration else ())


@pytest.mark.parametrize("idx", [2, 4])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [None],
        [{"start_ms": False, "end_ms": 5}],
        [{"start_ms": 1, "end_ms": 2.0}],
        [{"start_ms": -1, "end_ms": 200}],
        [{"start_ms": 1, "end_ms": 1}],
        [{"start_ms": 1, "end_ms": 1001}],
    ],
)
def test_invalid_occupied_intervals_fail_even_when_already_fully_covered(
    tmp_path, idx, bad
):
    data = _project(tmp_path)
    data["tracks"][3].pop("clips")
    data["tracks"][idx]["clips"] = bad
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


@pytest.mark.parametrize(
    "idx,field,value",
    [
        (None, "master_file", "s1.wav"),
        (None, "duration_ms", 1001),
        (None, "channels", True),
        (None, "sample_rate", 44100.0),
        (None, "schema_version", "bvr.timeline.v2"),
        (None, "tracks", []),
        (0, "render_mode", "residual_mix"),
        (0, "channels", 1),
        (1, "kind", "music"),
        (1, "track_id", " "),
        (1, "track_id", "\ud800"),
        (1, "speaker_id", "s2"),
        (1, "sample_rate", 48000),
        (1, "channels", True),
        (1, "duration_ms", 1000.0),
        (1, "render_mode", "region_slice"),
        (2, "track_id", "背景"),
        (2, "kind", "unrecognized_kind"),
        (2, "file", "背景.wav"),
        (3, "duration_ms", 999),
        (4, "file", "s1.wav"),
        (4, "file", "v.wav/"),
        (5, "file", "missing/../music.wav"),
        (5, "file", "timeline.asr.json"),
        (6, "file", "environment.wav\x00bad"),
        (6, "file", "master.wav"),
    ],
)
def test_invalid_roles_and_metadata(tmp_path, idx, field, value):
    data = _project(tmp_path)
    row = data if idx is None else data["tracks"][idx]
    row[field] = value
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


@pytest.mark.parametrize("index", [0, 1])
def test_exactly_one_master_and_background(tmp_path, index):
    data = _project(tmp_path)
    row = data["tracks"].pop(index)
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))
    data["tracks"].append(row)
    shutil.copyfile(tmp_path / row["file"], tmp_path / "copy.wav")
    data["tracks"].append(dict(row, file="copy.wav", track_id="copy"))
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


@pytest.mark.parametrize("index", [0, 1, 3, 4, 6])
@pytest.mark.parametrize("fault", ["frame", "format", "missing"])
def test_actual_wav_headers_and_single_frame_mismatch(tmp_path, index, fault):
    data = _project(tmp_path)
    track = data["tracks"][index]
    path = tmp_path / track["file"]
    path.unlink()
    if fault != "missing":
        sf.write(
            path,
            np.zeros((44100 + (fault == "frame"), track["channels"])),
            44100,
            format="FLAC" if fault == "format" else "WAV",
        )
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


def _symlink(alias, target):
    try:
        alias.symlink_to(target, target_is_directory=target.is_dir())
    except (NotImplementedError, OSError):
        pytest.skip("symlinks unavailable")


def test_background_cannot_alias_any_other_file(tmp_path):
    root = tmp_path / "工程"
    data = _project(root)
    manifest = _write(root, data)
    bg = root / "背景.wav"
    bg.unlink()
    outside = tmp_path / "other.wav"
    shutil.copyfile(root / "s1.wav", outside)
    for target in [root / "s1.wav", root / "music.wav", outside]:
        bg.hardlink_to(target)
        with pytest.raises(BvrError):
            uncovered_project(manifest)
        bg.unlink()
        _symlink(bg, target)
        with pytest.raises(BvrError):
            uncovered_project(manifest)
        bg.unlink()


@pytest.mark.parametrize(
    "file",
    ["master.wav", "背景.wav", "timeline.json", "s2.wav", "v.wav", "environment.wav"],
)
def test_rechecks_inputs_even_for_empty_gaps(tmp_path, file):
    data = _project(tmp_path)
    del data["tracks"][2]["clips"]
    result = uncovered_project(_write(tmp_path, data))
    assert not result.gaps
    path = tmp_path / file
    path.rename(tmp_path / "original")
    shutil.copyfile(tmp_path / "original", path)
    with pytest.raises(BvrError):
        result.check()


def test_real_parent_and_renamed_alias_are_revalidated(tmp_path, monkeypatch):
    root = tmp_path / "project"
    data = _project(root)
    child = root / "child"
    child.mkdir()
    _symlink(tmp_path / "dir", child)
    alias = root / "alias.wav"
    _symlink(alias, root / "背景.wav")
    data["tracks"][1]["file"] = alias.name
    _write(root, data)
    monkeypatch.chdir(tmp_path)
    result = uncovered_project("dir/..")
    monkeypatch.chdir(child)
    assert result.audio == (root / "背景.wav").resolve()
    result.check()
    alias.unlink()
    _symlink(alias, root / "s1.wav")
    with pytest.raises(BvrError):
        result.check()
    alias.unlink()
    _symlink(alias, root / "背景.wav")
    result.check()
    (tmp_path / "dir").unlink()
    _symlink(tmp_path / "dir", root)
    with pytest.raises(BvrError):
        result.check()


def test_review_never_accesses_sidecar_or_writes(tmp_path, monkeypatch):
    data = _project(tmp_path)
    _write(tmp_path, data)
    sidecar = tmp_path / "timeline.asr.json"
    sidecar.write_bytes(b"private")
    original_open, original_stat = Path.open, Path.stat

    def readonly(path, mode="r", *args, **kwargs):
        assert path != sidecar and not set(mode).intersection("awx+")
        return original_open(path, mode, *args, **kwargs)

    def nostat(path, *args, **kwargs):
        assert path != sidecar
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", readonly)
        patch.setattr(Path, "stat", nostat)
        result = uncovered_project(os.fspath(tmp_path))
        result.check()
    assert sidecar.read_bytes() == b"private"


def test_in_place_changes_and_root_replacement_are_detected(tmp_path):
    root = tmp_path / "source"
    data = _project(root)
    manifest = _write(root, data)
    first = uncovered_project(root)
    data["tracks"][4]["clips"] = []
    _write(root, data)
    with pytest.raises(BvrError):
        first.check()
    second = uncovered_project(root)
    moved = tmp_path / "original"
    root.rename(moved)
    root.mkdir()
    for file in moved.iterdir():
        file.rename(root / file.name)
    assert manifest.exists()
    with pytest.raises(BvrError, match="目录"):
        second.check()


def test_background_audio_must_be_mono_or_stereo_regardless_of_master(tmp_path):
    data = _project(tmp_path, stereo=True)
    sf.write(tmp_path / "master.wav", np.zeros(44100), 44100)
    data["channels"] = data["tracks"][0]["channels"] = 1
    assert uncovered_project(_write(tmp_path, data)).channels == 2
    sf.write(tmp_path / "背景.wav", np.zeros((44100, 3)), 44100)
    data["tracks"][1]["channels"] = 3
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


@pytest.mark.parametrize("field", ["track_id", "speaker_id"])
@pytest.mark.parametrize("idx", range(7))
def test_identifiers_must_round_trip_without_nul(tmp_path, field, idx):
    data = _project(tmp_path)
    data["tracks"][idx][field] = "前\0后"
    with pytest.raises(BvrError):
        uncovered_project(_write(tmp_path, data))


@pytest.mark.parametrize(
    "name", ["timeline.asr.json", "TiMeLiNe.ASR.JSON", "other.json"]
)
def test_only_the_current_timeline_supplies_occupied_intervals(tmp_path, name):
    data = _project(tmp_path)
    _write(tmp_path, data)
    for track in data["tracks"]:
        track["clips"] = []
    other = tmp_path / name
    other.write_text(json.dumps(data), encoding="utf-8")
    assert uncovered_project(tmp_path).gaps != ((0, 1000),)
    with pytest.raises(BvrError):
        uncovered_project(other)


@pytest.mark.parametrize("via_alias", [False, True])
def test_rejects_sidecar_case_variants_before_reading_audio(
    tmp_path, via_alias, monkeypatch
):
    data = _project(tmp_path)
    wave = tmp_path / "背景.wav"
    sidecar = tmp_path / "TiMeLiNe.AsR.jSoN"
    wave.rename(sidecar)
    if via_alias:
        _symlink(wave, sidecar)
    else:
        data["tracks"][1]["file"] = sidecar.name
    manifest = _write(tmp_path, data)
    before = sf.info

    def guard(path):
        assert Path(path).name.casefold() != "timeline.asr.json"
        return before(path)

    monkeypatch.setattr(sf, "info", guard)
    with pytest.raises(BvrError):
        uncovered_project(manifest)


def test_invalid_path_types_raise_a_project_error():
    from unittest.mock import Mock

    for invalid in (False, None, Mock(spec=Path), Mock(spec=str)):
        with pytest.raises(BvrError):
            uncovered_project(invalid)
