"""实例、SQLite 连接及延迟加载的声纹库必须指向同一个文件。"""

from __future__ import annotations

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import (
    BVRPipeline,
    DecompositionConfig,
    EngineConfig,
    Gallery,
    GalleryError,
    ModelMismatchError,
    VoiceprintEngine,
)
from bvr.engine import runtime
from bvr.gallery import profile_db_is_locked

VECTOR = np.array([1.0, 0.0, 0.0])


def gallery(path, model="model"):
    return Gallery(path, model_id=model, model_sha256="abc", embedding_dim=3)


def link(path, target):
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


def test_gallery_keeps_database_after_cwd_change(tmp_path, monkeypatch):
    name = "声音 # %2F 数据库" + ("?" if os.name != "nt" else "") + ".sqlite3"
    monkeypatch.chdir(tmp_path)
    a = gallery(name)
    a.upsert_profile("first", VECTOR)
    b = gallery(tmp_path / "other" / name, "different")
    b.upsert_profile("second", VECTOR)
    monkeypatch.chdir(b.path.parent)
    assert a.path == tmp_path.resolve() / name
    assert a.list_profiles()[0].profile_id == "first"
    a.rename_profile("first", "renamed")
    a.upsert_profile("new", VECTOR)
    assert gallery(a.path).get_profile("first")["display_name"] == "renamed"
    assert [p.profile_id for p in b.list_profiles()] == ["second"]
    assert Gallery.stored_model_id(a.path) == "model"
    assert Gallery.stored_model_id(b.path) == "different"


def test_parent_and_final_links_anchored_to_real_database(tmp_path):
    base = tmp_path / "host"
    nested = base / "work"
    nested.mkdir(parents=True)
    first = gallery(base / "first")
    second = gallery(base / "second")
    parent, target = tmp_path / "link", base / "database"
    link(parent, nested)
    link(target, first.path)
    db = gallery(parent / ".." / "database")
    target.unlink()
    link(target, second.path)
    parent.unlink()
    db.upsert_profile("first", VECTOR)
    assert db.path == first.path
    assert first.list_profiles()[0].profile_id == "first"
    assert not second.list_profiles()


@pytest.mark.parametrize("invalid", ["file", "missing", "dangling", "loop", "nul"])
def test_invalid_gallery_path_fails_without_creating_database(tmp_path, invalid):
    bad = tmp_path / invalid
    if invalid == "file":
        bad.touch()
    elif invalid == "dangling":
        link(bad, tmp_path / "absent")
    elif invalid == "loop":
        link(bad, bad)
    paths = (
        [bad / ".." / "db", bad]
        if invalid in {"dangling", "loop"}
        else [bad / ".." / "db"]
    )
    if invalid == "nul":
        paths = ["bad\0"]
    for path in paths:
        with pytest.raises(GalleryError):
            gallery(path)
    assert not (tmp_path / "db").exists()
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("replacement", ["removed", "other", "link", "parent"])
def test_deleted_or_replaced_database_never_reopened(tmp_path, replacement):
    db = gallery(tmp_path / "host" / "voices")
    db.upsert_profile("first", VECTOR)
    snapshot = db.search_snapshot(include_enrollments=True)
    if replacement == "parent":
        db.path.parent.rename(tmp_path / "moved")
        other = gallery(db.path)
    else:
        db.path.rename(tmp_path / "moved")
        other = gallery(tmp_path / "other")
        if replacement == "link":
            link(db.path, other.path)
        if replacement == "other":
            other = gallery(db.path)
    other.upsert_profile("second", VECTOR)
    before = other.path.read_bytes()
    with pytest.raises(GalleryError):
        db.upsert_profile("new", VECTOR)
    with pytest.raises(GalleryError):
        db.list_profiles()
    assert other.path.read_bytes() == before
    assert snapshot.search(VECTOR)[0]["speaker_id"] == "first"
    if replacement == "removed":
        assert not profile_db_is_locked(db.path)
        assert not db.path.exists()


def test_removed_immediately_before_sqlite_connect_not_recreated(tmp_path, monkeypatch):
    db = gallery(tmp_path / "voices")
    original = sqlite3.connect

    def remove_then_connect(*args, **kwargs):
        db.path.unlink()
        return original(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", remove_then_connect)
    with pytest.raises(GalleryError):
        db.upsert_profile("new", VECTOR)
    assert not db.path.exists()


def test_model_metadata_rechecked_before_writing(tmp_path):
    db = gallery(tmp_path / "voices")
    with closing(sqlite3.connect(db.path, isolation_level=None)) as conn:
        conn.execute("UPDATE metadata SET value='new' WHERE key='model_id'")
    with pytest.raises(ModelMismatchError):
        db.upsert_profile("blocked", VECTOR)
    with pytest.raises(ModelMismatchError):
        db.search_snapshot()
    assert gallery(db.path, "new").list_profiles() == []


def test_concurrent_first_use_and_later_wal_checkpoint(tmp_path):
    path = tmp_path / "new" / "profiles.db"
    ready = Barrier(6)

    def write(i):
        ready.wait(timeout=5)
        g = gallery(path)
        g.upsert_profile(f"user{i}", VECTOR)
        assert g.search_snapshot(include_enrollments=True).search(VECTOR)
        return g

    with ThreadPoolExecutor(6) as pool:
        instances = list(pool.map(write, range(6)))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        conn.execute("VACUUM")
    assert all(len(g.list_profiles()) == 6 for g in instances)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(runtime, "SileroSegmenter", Mock())
    speaker = Mock(model_id="model", dim=3)
    monkeypatch.setattr(
        runtime, "load_speaker_embedder", Mock(return_value=(speaker, "abc"))
    )

    def construct(**kwargs):
        config = EngineConfig(
            auto_download=False,
            enable_semantic_filter=False,
            enable_denoiser=False,
            legacy_raw_context=True,
        )
        return VoiceprintEngine(config, **kwargs)

    monkeypatch.setattr(runtime, "ensure_models", Mock())
    return construct


@pytest.mark.parametrize("environment", [True, False])
def test_engine_captures_both_paths_before_loading(
    tmp_path, monkeypatch, engine, environment
):
    nested = tmp_path / "assets" / "nested"
    nested.mkdir(parents=True)
    link(tmp_path / "alias", nested)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    root = Path("alias") / ".."
    monkeypatch.setenv("BVR_MODELS_DIR", str(root))
    monkeypatch.setenv("BVR_DATA_DIR", str(root / "new"))

    def move(*args, **kwargs):
        monkeypatch.chdir(other)
        monkeypatch.setenv("BVR_MODELS_DIR", "missing")
        monkeypatch.setenv("BVR_DATA_DIR", "missing")
        return Mock()

    runtime.ensure_models.side_effect = move
    name = "voices.sqlite3"
    kwargs = (
        {} if environment else {"models_dir": root, "gallery_path": root / "new" / name}
    )
    e = engine(**kwargs)
    assert runtime.ensure_models.call_args.args[0] == nested.parent.resolve()
    assert e.gallery_path == nested.parent.resolve() / "new" / name
    assert not e.gallery_path.parent.exists()
    e.gallery.upsert_profile("first", VECTOR)
    assert gallery(e.gallery_path, e.embedding_recipe_id).get_profile("first")
    assert not list(other.iterdir())


@pytest.mark.parametrize("change", ["remove", "replace", "new-link"])
def test_engine_lazy_access_cannot_switch_gallery(tmp_path, engine, change):
    path = tmp_path / "voices"
    if change != "new-link":
        gallery(path)
    e = engine(gallery_path=path)
    if change == "new-link":
        link(path, gallery(tmp_path / "second").path)
    else:
        path.rename(tmp_path / "moved")
        if change == "replace":
            gallery(path)
    with pytest.raises(GalleryError):
        e.gallery.list_profiles()
    if change == "remove":
        assert not path.exists()


@pytest.mark.parametrize("environment", [True, False])
def test_invalid_gallery_configuration_is_lazy_and_never_rebound(
    tmp_path, monkeypatch, engine, environment
):
    monkeypatch.chdir(tmp_path)
    bad = "not-a-directory"
    (tmp_path / bad).touch()
    monkeypatch.setenv("BVR_DATA_DIR", bad)
    e = engine(gallery_path=None if environment else Path(bad) / "custom")
    good = tmp_path / "good"
    good.mkdir()
    monkeypatch.chdir(good)
    monkeypatch.setenv("BVR_DATA_DIR", ".")
    assert e._gallery is None
    with pytest.raises(GalleryError):
        e.gallery.list_profiles()
    with pytest.raises(GalleryError):
        _ = e.gallery_path
    assert not list(good.iterdir())


def test_swapped_while_connecting_is_detected(tmp_path, monkeypatch):
    a = gallery(tmp_path / "a")
    b = gallery(tmp_path / "b")
    original = sqlite3.connect

    def redirect(*args, **kwargs):
        a.path.rename(tmp_path / "saved")
        b.path.rename(a.path)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", redirect)
        with pytest.raises(GalleryError):
            a.upsert_profile("blocked", VECTOR)
    assert not gallery(tmp_path / "saved").list_profiles()
    assert not gallery(a.path).list_profiles()


@pytest.mark.integration
def test_real_analysis_does_not_depend_on_gallery_access(tmp_path, monkeypatch):
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not os.environ.get(
        "BVR_ASR_TEST_WAV"
    ):
        pytest.skip("requires local voiceprint models and a real speech fixture")
    bad = tmp_path / "not-a-directory"
    bad.touch()
    monkeypatch.setenv("BVR_DATA_DIR", str(bad))
    e = VoiceprintEngine(EngineConfig(auto_download=False, num_threads=2))
    monkeypatch.setenv("BVR_DATA_DIR", str(tmp_path))
    assert e.analyze(os.environ["BVR_ASR_TEST_WAV"]).duration_seconds > 0
    with pytest.raises(GalleryError):
        e.gallery.list_profiles()
    assert not (tmp_path / "voices.sqlite3").exists()


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_READONLY])
def test_wal_setup_only_retries_busy(tmp_path, monkeypatch, code):
    attempts = []
    connect = sqlite3.connect

    class InterruptWAL(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "PRAGMA journal_mode=WAL":
                attempts.append(sql)
                if len(attempts) == 1:
                    problem = sqlite3.OperationalError("journal setup")
                    problem.sqlite_errorcode = code
                    raise problem
            return super().execute(sql, *args)

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: connect(*a, **kw, factory=InterruptWAL),
    )
    if code == sqlite3.SQLITE_BUSY:
        assert not gallery(tmp_path / "new").list_profiles()
        assert len(attempts) == 2
    else:
        with pytest.raises(GalleryError, match="journal setup"):
            gallery(tmp_path / "new")
        assert len(attempts) == 1


def test_wrong_model_does_not_change_journal_mode(tmp_path):
    db = gallery(tmp_path / "voices")
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    before = db.path.read_bytes()
    with pytest.raises(ModelMismatchError):
        gallery(db.path, "incompatible")
    assert before == db.path.read_bytes()


def test_bad_parent_inside_final_symlink_does_not_select_protected_db(tmp_path):
    protected = gallery(tmp_path / "protected")
    ordinary = tmp_path / "ordinary"
    ordinary.touch()
    alias = tmp_path / "alias"
    link(alias, ordinary / ".." / "protected")
    if alias.exists():
        pytest.skip("this platform resolves .. before following links")
    with pytest.raises(GalleryError):
        gallery(alias).upsert_profile("blocked", VECTOR)
    with pytest.raises(GalleryError):
        Gallery.stored_model_id(alias)
    assert not protected.list_profiles()


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM metadata",
        "DROP TABLE metadata",
        "DROP TABLE profiles",
        "DROP TABLE enrollments",
    ],
)
def test_partial_gallery_cannot_be_relabelled(tmp_path, statement):
    path = tmp_path / "voices"
    gallery(path).upsert_profile("first", VECTOR)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE").fetchone()
        conn.execute(statement)
    before = path.read_bytes()
    with pytest.raises(GalleryError):
        gallery(path, "different").upsert_profile("other", VECTOR)
    assert path.read_bytes() == before


def test_empty_database_and_unrelated_database_are_distinct(tmp_path):
    path = tmp_path / "unrelated"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE notes (body TEXT)")
    before = path.read_bytes()
    with pytest.raises(GalleryError):
        gallery(path)
    assert path.read_bytes() == before
    empty = tmp_path / "empty"
    empty.touch()
    assert not gallery(empty).list_profiles()


@pytest.mark.integration
def test_pipeline_consistent_gallery_per_run_and_retry(tmp_path):
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not os.environ.get(
        "BVR_ASR_TEST_WAV"
    ):
        pytest.skip("requires local models and the pinned ASR speech fixture")
    wav = Path(os.environ["BVR_ASR_TEST_WAV"])
    path, other, backup = (tmp_path / n for n in ("voices", "other", "saved"))
    engine = VoiceprintEngine(
        EngineConfig(auto_download=False, num_threads=2), gallery_path=path
    )
    engine.enroll("owner", [wav, wav])
    profiles = engine.gallery
    second = Gallery(
        other,
        model_id=profiles.model_id,
        model_sha256=profiles.model_sha256,
        embedding_dim=profiles.embedding_dim,
    )
    second.upsert_profile("wrong", profiles.get_profile("owner")["embedding"])
    pipe = BVRPipeline(
        DecompositionConfig(
            single="speech",
            num_speakers=1,
            max_speakers=1,
            auto_download=False,
            num_threads=2,
            enable_blind_speaker_separation=False,
            enable_target_extraction=False,
            enable_background_reduction=False,
            identity_review="off",
        ),
        gallery_path=path,
    )

    def swap_after_snapshot(event):
        if event.stage == "speech" and not backup.exists():
            path.rename(backup)
            other.rename(path)

    def run(name, expected, progress=None):
        result = pipe.process(wav, tmp_path / name, progress=progress)
        assert pipe._decomposer._gallery_snapshot is None
        assert [
            track.get("speaker_id")
            for track in result["tracks"]
            if track["kind"] == "speech"
        ] == [expected]
        return result

    run("initial", "owner", swap_after_snapshot)
    unavailable = run("unavailable", None)
    assert any("声纹库不可用" in text for text in unavailable["warnings"])
    assert unavailable["metadata"]["gallery_model"] is None
    path.rename(other)
    backup.rename(path)
    run("restored", "owner")
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("UPDATE profiles SET metadata='{'")
    malformed = run("malformed", None)
    assert any("声纹库不可用" in text for text in malformed["warnings"])
    profiles.delete_profile("owner")
    updated = run("updated", None)
    assert not any("声纹库不可用" in text for text in updated["warnings"])


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE profiles SET embedding=123",
        "UPDATE profiles SET embedding=X'0102'",
        "UPDATE profiles SET embedding=X'0000C07F0000000000000000'",
        "UPDATE profiles SET metadata='{'",
        "UPDATE profiles SET metadata='[]'",
        "UPDATE profiles SET metadata='{\"quality\":1e999}'",
        "UPDATE profiles SET metadata='{\"quality\":NaN}'",
        "UPDATE profiles SET threshold='bad'",
        "UPDATE profiles SET threshold=1e999",
        "UPDATE profiles SET id=X'01'",
        "UPDATE profiles SET display_name=X'01'",
        "UPDATE profiles SET model_id='wrong'",
        "UPDATE profiles SET model_sha256='wrong'",
        "UPDATE profiles SET dim=2",
        "INSERT INTO metadata VALUES('match_threshold','bad')",
        "INSERT INTO metadata VALUES('match_threshold','nan')",
        "INSERT INTO metadata VALUES('match_threshold','1e999')",
    ],
)
def test_malformed_fields_do_not_reach_matching(tmp_path, statement):
    g = gallery(tmp_path / "legacy", "model:gated-enhancement")
    g.upsert_profile("first", VECTOR)
    with closing(sqlite3.connect(g.path, isolation_level=None)) as db:
        db.execute(statement)
    with pytest.raises(GalleryError):
        g.search_snapshot()
    with pytest.raises(GalleryError):
        g.get_profile("first")
