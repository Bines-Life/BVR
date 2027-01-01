"""GUI 配置的实际读取、暂存和替换应指向同一父目录。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bvr.gui.config import GuiConfig, load_config, save_config


def _alias(link, target, *, directory=True):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"本机不能创建符号链接：{exc}")
    return link


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("new_child", [True, False])
def test_config_never_mixes_two_physical_parents(
    tmp_path, monkeypatch, default, new_child
):
    real, local = tmp_path / "实际", tmp_path / "本地"
    (real / "child").mkdir(parents=True)
    local.mkdir()
    alias = _alias(local / "alias", real / "child")
    requested = alias / ".."
    if new_child:
        real, local = real / "new", local / "new"
        local.mkdir()
        requested /= "new"
    filename = "gui_config.json"
    other = local / filename
    other.write_bytes(b'{"asr":false}')
    expected = real / filename
    if not new_child:
        expected.write_bytes(b'{"use_itn":false}')
    monkeypatch.setenv("BVR_DATA_DIR", str(requested))
    path = None if default else requested / filename
    assert load_config(path) == GuiConfig(use_itn=new_child)
    config = GuiConfig(use_itn=False, asr=False, single="vocal")
    written = save_config(config, path)
    assert written.samefile(expected)
    assert load_config(path) == load_config(expected) == config
    assert other.read_bytes() == b'{"asr":false}'
    assert not list(real.glob(".gui-config-*"))
    assert list(local.glob(".gui-config-*")) == []


def test_invalid_parent_cannot_be_created_to_make_request_valid(tmp_path):
    present = tmp_path / "prefs.json"
    present.write_bytes(b'{"asr":false}')
    file = tmp_path / "not-dir"
    file.touch()
    missing = tmp_path / "missing"
    for parent in (missing, file):
        request = parent / ".." / present.name
        assert load_config(request) == GuiConfig()
        with pytest.raises(OSError):
            save_config(GuiConfig(), request)
        assert not missing.exists() and present.read_bytes() == b'{"asr":false}'
    assert not list(tmp_path.glob(".gui-config-*"))


def test_config_follows_parent_but_replaces_leaf_link_itself(tmp_path):
    old = tmp_path / "original.json"
    old.write_bytes(b'{"use_itn":false}')
    path = _alias(tmp_path / "alias.json", old, directory=False)
    assert load_config(path) == GuiConfig(use_itn=False)
    save_config(GuiConfig(asr=False), path)
    assert not path.is_symlink() and load_config(path) == GuiConfig(asr=False)
    assert old.read_bytes() == b'{"use_itn":false}'


def test_config_cleanup_on_publish_failure(tmp_path, monkeypatch):
    real = tmp_path / "real"
    child = real / "child"
    child.mkdir(parents=True)
    alias = _alias(tmp_path / "alias", child)
    path = real / "prefs.json"
    path.write_bytes(b'{"asr":false}')
    calls = []

    def fail(source, destination):
        assert Path(source).parent.samefile(real)
        assert Path(destination).samefile(path)
        calls.append(Path(source))
        raise OSError("cannot replace")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        save_config(GuiConfig(), alias / ".." / path.name)
    assert len(calls) == 1 and not calls[0].exists()
    assert path.read_bytes() == b'{"asr":false}'
    assert not list(tmp_path.rglob(".gui-config-*"))


def test_config_invalid_file_specifier_never_writes(tmp_path):
    original = tmp_path / "prefs.json"
    original.write_bytes(b'{"asr":false}')
    for suffix in ("/", "/.", "\0"):
        request = str(original) + suffix
        assert load_config(request) == GuiConfig()
        with pytest.raises(OSError):
            save_config(GuiConfig(), request)
    assert original.read_bytes() == b'{"asr":false}'
    assert list(tmp_path.iterdir()) == [original]


def test_config_relative_paths_and_missing_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("relative") / "settings.json"
    assert save_config(GuiConfig(asr=False), path) == path
    assert load_config(path) == GuiConfig(asr=False)

    def fail():
        raise RuntimeError("home not found")

    monkeypatch.setattr("bvr.gui.config.config_path", fail)
    assert load_config() == GuiConfig()
    with pytest.raises(OSError, match="home not found"):
        save_config(GuiConfig())


def test_config_publish_stops_if_parent_alias_moves(tmp_path, monkeypatch):
    from bvr.gui import config

    original = tmp_path / "original"
    other = tmp_path / "other"
    for path in (original, other):
        path.mkdir()
        (path / "prefs.json").write_bytes(b'{"asr":false}')
    link = _alias(tmp_path / "current", original)
    dump = config.json.dump

    def change_parent(*args, **kwargs):
        dump(*args, **kwargs)
        link.unlink()
        link.symlink_to(other, target_is_directory=True)

    monkeypatch.setattr(config.json, "dump", change_parent)
    with pytest.raises(OSError):
        save_config(GuiConfig(), link / "prefs.json")
    for path in (original, other):
        assert list(path.iterdir()) == [path / "prefs.json"]
        assert (path / "prefs.json").read_bytes() == b'{"asr":false}'
