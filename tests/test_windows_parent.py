"""显式 .. 在 Win32 访问前展开。测试也在 POSIX 上强制执行该路径。"""

import json
import ntpath
import os
import stat
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr import AudioLoadError, BvrError, _paths
from bvr.asr.clip_audio import clip_windows
from bvr.asr.project import write_project_transcript
from bvr.audio import load_audio
from bvr.cli import _output, main
from bvr.cli._output import NewOutput
from bvr.decomposer.publication import _protect_source, prepare_output, publish_project
from bvr.evaluation import wsj0mix
from bvr.evaluation.audio import discover_room_responses, load_room_response
from bvr.evaluation.diarization import parse_rttm
from bvr.evaluation.separation import librimix_manifest, load_separation_manifest
from bvr.evaluation.speaker import load_trial_list


@pytest.fixture
def alias(tmp_path, monkeypatch):
    physical = tmp_path / "真实"
    child = physical / "child"
    child.mkdir(parents=True)
    local = tmp_path / "local"
    local.mkdir()
    link = local / "link"
    link.symlink_to(child, target_is_directory=True)
    monkeypatch.setattr(_paths, "_WINDOWS", True)
    monkeypatch.chdir(local)
    # 模拟 Win32 对传入 stat 的路径先消去 link/..，验证绑定和复查均已展开。
    system_stat = os.stat

    def lexical_stat(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and ".." in Path(path).parts:
            path = os.path.normpath(path)
        return system_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", lexical_stat)
    file_open = Path.open

    def lexical_open(path, *args, **kwargs):
        return file_open(Path(os.path.normpath(path)), *args, **kwargs)

    monkeypatch.setattr(Path, "open", lexical_open)
    return link, physical.resolve(strict=True)


def test_each_parent_step_precedes_the_next_alias(alias, tmp_path):
    link, real = alias
    other = tmp_path / "target"
    (other / "nested" / "child").mkdir(parents=True)
    (real / "next").symlink_to(other / "nested" / "child", target_is_directory=True)
    path = Path("link/../next/../../new/sub")
    target = other.resolve(strict=True) / "new/sub"
    assert _paths.resolve_directory(path) == target
    assert _paths.io_path(link / "..") == real
    assert not target.exists()
    (real / "file").touch()
    (real / "broken").symlink_to(real / "absent", target_is_directory=True)
    for entry in ("file", "missing", "broken"):
        with pytest.raises(OSError):
            _paths.resolve_directory(link / ".." / entry / "../sub")
    assert not (real / "missing").exists()


def test_audio_and_sparse_windows_recheck_the_original_alias(alias):
    link, real = alias
    local = link.parent
    for base, level in [(real, 0.25), (local, -0.25)]:
        sf.write(base / "voice", np.full(96000, level), 16000, format="WAV")
        (base / "录音.WAV").symlink_to(base / "voice")
    requested = Path("link/../录音.WAV")
    binding = _paths.audio_file(requested)
    assert binding.requested == link / "../录音.WAV"
    assert binding.access == real / "录音.WAV"
    assert binding.physical == real / "voice"
    assert np.all(load_audio(requested).samples == 0.25)
    windows, _ = clip_windows(requested, [(0, 1600)])
    assert np.all(windows[0][1][:1600] == 0.25)
    with pytest.raises(BvrError, match="待替换工程"):
        _protect_source(binding.requested, {"recording": binding.physical.stat()})

    def redirect():
        yield 0, 1600
        link.unlink()
        link.symlink_to(real, target_is_directory=True)

    with pytest.raises(AudioLoadError):
        clip_windows(requested, redirect())


def test_project_and_report_never_update_the_lexical_directory(alias, monkeypatch):
    link, real = alias
    for base in (link.parent, real):
        timeline = {
            "schema_version": "bvr.timeline.v1",
            "tracks": [],
            "name": base.name,
        }
        (base / "timeline.json").write_text(json.dumps(timeline), encoding="utf-8")
    private = link.parent / "timeline.asr.json"
    private.write_bytes(b"private")
    engine = SimpleNamespace(language="auto", use_itn=True)
    engine.transcribe_project = lambda path: write_project_transcript(engine, path)
    monkeypatch.setattr("bvr.cli.transcribe.Transcriber", lambda **kw: engine)
    assert main(["transcribe", "link/..", "--offline", "--json"]) == 0
    content = json.loads((real / private.name).read_text(encoding="utf-8"))
    assert content["name"] == real.name and private.read_bytes() == b"private"
    (real / "ref.json").write_text('{"ref":"word"}', encoding="utf-8")
    report = link.parent / "report.json"
    report.write_bytes(b"keep")
    args = [
        "evaluate",
        "asr",
        "--reference",
        "link/../ref.json",
        "--hypothesis",
        "link/..",
        "--out",
        "link/../report.json",
    ]
    for _ in range(2):
        assert main(args) == 0
        assert (real / report.name).is_file() and report.read_bytes() == b"keep"

    pending = NewOutput(link / "../new/report")
    link.unlink()
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="已更改"):
        pending.write_text("never")
    assert not any((root / "new").exists() for root in (link.parent, real, real.parent))


def test_evaluate_stems_reads_one_project(alias, capsys):
    link, real = alias
    for root, name in [(real, "b.wav"), (link.parent, "a.wav")]:
        directory = root / "job"
        directory.mkdir()
        project = {"tracks": [{"kind": "speech", "file": name}]}
        (directory / "timeline.json").write_text(json.dumps(project), encoding="utf-8")
    # 放在真实工程里的同名轨与参考完全不同，排除读错清单而碰巧算对。
    time = np.arange(16000)
    reference = real / "job/master.wav"
    for path in (reference, real / "job/b.wav"):
        sf.write(path, 0.2 * np.sin(0.025 * time), 16000)
    sf.write(real / "job/a.wav", 0.2 * np.cos(0.047 * time), 16000)
    for job in (str(real / "job"), "link/../job"):
        assert main(["evaluate", "stems", job, "--references", str(reference)]) == 0
        assert json.loads(capsys.readouterr().out)["si_sdr_db"][0][0] > 50


def test_rttm_and_timeline_use_the_same_physical_directory(alias, capsys):
    link, real = alias
    for root, end in ((real, 1000), (link.parent, 2000)):
        (root / "ref.rttm").write_text(
            f"SPEAKER name 1 0 {end / 1000} <NA> <NA> ref <NA> <NA>\n", encoding="utf-8"
        )
        track = {
            "kind": "speech",
            "track_id": "x",
            "clips": [{"start_ms": 0, "end_ms": end}],
        }
        (root / "timeline.json").write_text(
            json.dumps({"tracks": [track]}), encoding="utf-8"
        )
    assert parse_rttm("link/../ref.rttm")[0].end == 1.0
    args = ["evaluate", "diarization", "--reference", str(real / "ref.rttm"), "--json"]
    for source in (
        ["--hypothesis", "link/../ref.rttm"],
        ["--timeline", "link/../timeline.json"],
    ):
        assert main(args + source) == 0
        assert json.loads(capsys.readouterr().out)["der"] == 0


def test_evaluation_lists_and_audio_roots_use_the_physical_parent(alias, monkeypatch):
    link, real = alias
    for root, name in ((real, "expected"), (link.parent, "other")):
        case = {"id": name, "mixture": "mix.wav", "references": ["ref.wav"]}
        (root / "cases.jsonl").write_text(json.dumps(case), encoding="utf-8")
        (root / "trials.csv").write_text(f"{name}.wav,b.wav,1\n", encoding="utf-8")
    assert load_separation_manifest("link/../cases.jsonl")[0].case_id == "expected"
    assert load_trial_list("link/../trials.csv")[0].left == Path("expected.wav")
    for directory in ("mix_clean", "s1"):
        folder = real / "test" / directory
        folder.mkdir(parents=True)
        (folder / "one.wav").touch()
    assert librimix_manifest("link/..")[0].mixture == real / "test/mix_clean/one.wav"
    assert librimix_manifest(".", subset="link/../test")[0].case_id == "one"
    folder = real / "responses"
    folder.mkdir()
    impulse = folder / "impulse.wav"
    sf.write(impulse, np.array([0.5, -0.5]), 16000)
    assert discover_room_responses("link/../responses") == (impulse,)
    read = sf.read
    monkeypatch.setattr(
        sf, "read", lambda path, **kw: read(os.path.normpath(path), **kw)
    )
    np.testing.assert_array_equal(
        load_room_response("link/../responses/impulse.wav"), [1, -1]
    )


@pytest.mark.parametrize("existing", [False, True])
def test_wsj0mix_source_checkpoint_and_output_agree(alias, monkeypatch, existing):
    link, real = alias
    (real / "model").mkdir()
    out = link.parent / "out"
    out.mkdir()
    (out / "private").touch()
    if existing:
        (real / "out").mkdir()
        identity = (real / "out").lstat()
    sf.write(real / "mix.wav", np.sin(np.arange(1600)) * 0.2, 16000)

    def model(count, checkpoint):
        assert count == 2 and checkpoint == real / "model"
        return SimpleNamespace(separate=lambda audio: (audio, audio))

    monkeypatch.setattr(wsj0mix, "_separator", model)
    base = Path("link/..")
    wsj0mix.export_wsj0mix(
        base / "mix.wav", base / "out", sources=2, checkpoint=base / "model"
    )
    if existing:
        assert os.path.samestat((real / "out").lstat(), identity)
    assert {path.name for path in (real / "out").iterdir()} == {
        "master.wav",
        "speech.speaker_01.wav",
        "speech.speaker_02.wav",
        "timeline.json",
    }
    assert list(out.iterdir()) == [out / "private"]
    with pytest.raises(ValueError):
        wsj0mix.export_wsj0mix(base / "mix.wav", base, sources=2)


def test_wsj0mix_staging_failure_leaves_neither_orphans_nor_foreign_changes(
    tmp_path, monkeypatch
):
    child = tmp_path / "real/child"
    child.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(child, target_is_directory=True)
    other = tmp_path / "job"
    other.mkdir()
    private = other / "private"
    private.write_bytes(b"keep")
    source = child.parent / "mix.wav"
    sf.write(source, np.sin(np.arange(1600)) * 0.2, 16000)
    model = SimpleNamespace(separate=lambda audio: (audio, audio))
    monkeypatch.setattr(wsj0mix, "_separator", lambda *_: model)
    write = sf.write

    def fail_after_write(path, *args, **kwargs):
        write(path, *args, **kwargs)
        assert path.parents[2].samefile(child.parent)
        raise OSError("disk error")

    monkeypatch.setattr(sf, "write", fail_after_write)
    with pytest.raises(OSError, match="disk error"):
        wsj0mix.export_wsj0mix(source, link / "../job", sources=2)
    assert private.read_bytes() == b"keep"
    assert set(child.parent.iterdir()) == {child, source}
    assert set(tmp_path.iterdir()) == {link, other, child.parent}


@pytest.mark.parametrize(
    "change",
    [
        "missing-parent",
        "replace-parent",
        "replace-output",
        "claim-output",
        "alias",
        "write",
    ],
)
def test_wsj0mix_refuses_foreign_directory_during_inference_or_staging(
    alias, tmp_path, monkeypatch, change
):
    link, real = alias
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "job").mkdir()
    parent = real / "leaf"
    output = parent / "job"
    if change != "missing-parent":
        parent.mkdir()
    if change == "replace-output":
        output.mkdir()
    sf.write(real / "mix.wav", np.sin(np.arange(1600)) * 0.2, 16000)
    originals = {foreign / "job": (foreign / "job").stat()}

    def separate(samples):
        if change == "missing-parent":
            parent.symlink_to(foreign, target_is_directory=True)
        elif change == "replace-parent":
            parent.rename(real / "renamed")
            parent.mkdir()
        elif change in ("replace-output", "claim-output"):
            if change == "replace-output":
                output.rename(parent / "previous")
            output.mkdir()
            originals[output] = output.stat()
        elif change == "alias":
            link.unlink()
            link.symlink_to(foreign, target_is_directory=True)
        return samples, samples

    monkeypatch.setattr(
        wsj0mix, "_separator", lambda *_: SimpleNamespace(separate=separate)
    )
    write = sf.write

    def redirect_during_write(path, *args, **kwargs):
        write(path, *args, **kwargs)
        if change == "write" and link.is_symlink():
            link.unlink()
            (link / "leaf").mkdir(parents=True)

    monkeypatch.setattr(sf, "write", redirect_during_write)
    with pytest.raises((ValueError, BvrError)):
        wsj0mix.export_wsj0mix(real / "mix.wav", link / "../leaf/job", sources=2)
    for folder, identity in originals.items():
        assert os.path.samestat(folder.lstat(), identity) and not list(folder.iterdir())
    assert not (output / "timeline.json").exists()
    assert not list(tmp_path.rglob(".bvr-*"))


@pytest.mark.parametrize("existing", [False, True])
def test_wsj0mix_late_failure_rolls_back(tmp_path, monkeypatch, existing):
    source = tmp_path / "mix.wav"
    output = tmp_path / "project"
    sf.write(source, np.sin(np.arange(1600)) * 0.2, 16000)
    model = SimpleNamespace(separate=lambda audio: (audio, audio))
    monkeypatch.setattr(wsj0mix, "_separator", lambda *_: model)
    if existing:
        output.mkdir()
        identity = output.lstat()
    name = "replace" if existing else "rename"
    move = getattr(Path, name)

    def interrupted(path, target):
        result = move(path, target)
        if target == (output / "timeline.json" if existing else output):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, name, interrupted)
    with pytest.raises(KeyboardInterrupt):
        wsj0mix.export_wsj0mix(source, output, sources=2)
    if existing:
        assert os.path.samestat(output.lstat(), identity) and not list(output.iterdir())
    else:
        assert not output.exists()
    assert not list(tmp_path.rglob(".bvr-*"))


def test_flat_export_must_not_request_overwrite(tmp_path):
    with pytest.raises(ValueError):
        publish_project(
            tmp_path / "job",
            tmp_path / "in.wav",
            overwrite=True,
            flat=True,
            render=lambda _: pytest.fail("render"),
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "root", ["C:/", "//host/share/", "//?/C:/", "//?/UNC/host/share/"]
)
def test_windows_volume_and_share_root_are_not_popped(monkeypatch, root):
    # 不接触真实远程卷。模拟盘符、UNC、扩展长度路径和跨盘目录链接。
    class WindowsPath(PureWindowsPath):
        def expanduser(self):
            return self

        def absolute(self):
            assert self.is_absolute()
            return self

        def stat(self):
            return SimpleNamespace(st_dev=1, st_ino=2, st_mode=stat.S_IFDIR)

        lstat = stat

        def resolve(self, *, strict):
            assert strict and ".." not in self.parts
            return WindowsPath("D:/audio/nested") if self.name == "link" else self

    monkeypatch.setattr(_paths, "_WINDOWS", True)
    monkeypatch.setattr(_paths, "Path", WindowsPath)
    fake_path = SimpleNamespace(
        abspath=lambda drive: drive + "/profiles/alice",
        splitdrive=ntpath.splitdrive,
        samestat=ntpath.samestat,
    )
    monkeypatch.setattr(
        _paths,
        "os",
        SimpleNamespace(
            path=fake_path,
            access=lambda *_: True,
            X_OK=os.X_OK,
        ),
    )
    assert _paths.io_path(WindowsPath(root, "../../file")) == WindowsPath(root, "file")
    path = WindowsPath(root, "link/../out")
    assert _paths.io_path(path) == WindowsPath("D:/audio/out")
    if root == "C:/":
        request = WindowsPath("E:link/../out")
        assert _paths.absolute_path(request) == WindowsPath(
            "E:/profiles/alice/link/../out"
        )
        assert _paths.io_path(request) == WindowsPath("D:/audio/out")
        monkeypatch.setattr(_output, "Path", WindowsPath)
        monkeypatch.setattr(_output, "_directory", _paths.io_path)
        requested, target = _output.output_paths(request)
        assert requested == WindowsPath("E:/profiles/alice/link/../out")
        assert target == WindowsPath("D:/audio/out")
        for name in (
            "C:/host/link/../E:result",
            "link/D:result",
            "E:C:result",
            "./E:result",
            "local/link/../D:out",
        ):
            bad = WindowsPath(name)
            with pytest.raises(ValueError):
                _paths.raw_path(bad)
            with pytest.raises(ValueError):
                _paths.raw_path(name)
            with pytest.raises(ValueError):
                _paths.absolute_path(bad)
            with pytest.raises(ValueError):
                _paths.io_path(bad)
            with pytest.raises(ValueError):
                _output.output_paths(bad)
            with pytest.raises(BvrError):
                prepare_output(bad)
            with pytest.raises(ValueError):
                wsj0mix.export_wsj0mix(None, bad, sources=2)
        with pytest.raises(ValueError):
            _paths.io_path(WindowsPath("E:link/../C:out"))
