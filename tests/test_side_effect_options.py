"""无意传入配置字符串时，不得下载模型、覆盖声纹或启用其他副作用。"""

from inspect import signature
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import (
    BVRPipeline,
    Decomposer,
    DecompositionConfig,
    EngineConfig,
    Gallery,
    ProfileExistsError,
    VoiceprintEngine,
)
from bvr.asr import Transcriber
from bvr.asr.project import write_project_transcript
from bvr.models import ensure_asr_models, ensure_models
from bvr.models.sync import wideband_checkpoint
from bvr.separation.wideband import WidebandSeparator


class _Trap:
    def __bool__(self):
        raise AssertionError("不应对外部对象执行隐式真值转换")


_BAD = [
    "False",
    "0",
    "",
    0,
    1,
    0.0,
    np.int32(1),
    np.array(False),
    None,
    _Trap(),
    Mock(spec=bool),
]


def _forbidden(*args, **kwargs):
    pytest.fail("应在进度、推理、文件和模型操作之前拒绝")


@pytest.fixture
def no_models(monkeypatch):
    for symbol in (
        "bvr.asr.service.ensure_asr_models",
        "bvr.decomposer.service.ensure_models",
        "bvr.engine.runtime.ensure_models",
        "bvr.models.sync._DownloadLock",
        "bvr.models.sync._ensure_file",
        "bvr.models.sync._ensure_archive",
        "bvr.models.sync._matches",
        "bvr.models.sync._download_asset",
    ):
        monkeypatch.setattr(symbol, _forbidden)


@pytest.mark.parametrize("bad", _BAD)
def test_invalid_models_options_precede_cache_checks_and_download_lock(
    tmp_path, no_models, bad
):
    cache = tmp_path / "models"
    for f in (ensure_models, ensure_asr_models, wideband_checkpoint):
        for name in signature(f).parameters:
            if name != "download" and not name.startswith("include_"):
                continue
            with pytest.raises(TypeError, match=name):
                f(cache, **{name: bad})
    with pytest.raises(TypeError, match="download"):
        WidebandSeparator(cache, download=bad)
    assert not cache.exists()


@pytest.mark.parametrize("bad", _BAD)
def test_transcriber_boolean_options_precede_callbacks_and_native_models(
    tmp_path, no_models, bad
):
    for option in ("auto_download", "stream_semantic", "use_itn"):
        with pytest.raises(TypeError, match=option):
            Transcriber(models_dir=tmp_path, progress=_forbidden, **{option: bad})
    with pytest.raises(TypeError, match="use_itn"):
        BVRPipeline(models_dir=tmp_path, use_itn=bad)
    engine = object.__new__(Transcriber)
    with pytest.raises(TypeError, match="quiet_vad"):
        engine.transcribe(b"invalid", quiet_vad=bad)
    with pytest.raises(TypeError, match="write"):
        engine.transcribe_project(tmp_path, write=bad)
    with pytest.raises(TypeError, match="write"):
        write_project_transcript(engine, tmp_path, write=bad)


@pytest.mark.parametrize(
    "bad", [False, 0, {}, (), "", _Trap(), object(), Mock(spec=EngineConfig)]
)
def test_non_config_never_selects_the_default_online_configuration(
    tmp_path, no_models, bad
):
    for engine in (VoiceprintEngine, Decomposer, BVRPipeline):
        with pytest.raises(TypeError, match="config"):
            engine(config=bad, models_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_config_type_never_starts_loading(no_models):
    with pytest.raises(TypeError, match="config"):
        VoiceprintEngine(DecompositionConfig())
    for engine in (Decomposer, BVRPipeline):
        with pytest.raises(TypeError, match="config"):
            engine(EngineConfig())


@pytest.mark.parametrize("bad", _BAD)
def test_invalid_gallery_options_precede_analysis_and_database_transaction(
    monkeypatch, bad
):
    engine = object.__new__(VoiceprintEngine)
    gallery = object.__new__(Gallery)
    monkeypatch.setattr(engine, "analyze", _forbidden)
    monkeypatch.setattr(gallery, "_connection", _forbidden)
    with pytest.raises(TypeError, match="replace"):
        engine.enroll("voice", [b"sample"], replace=bad)
    with pytest.raises(TypeError, match="replace"):
        gallery.upsert_profile("voice", np.ones(3), replace=bad)
    with pytest.raises(TypeError, match="apply"):
        gallery.calibrate_threshold(minimum=0.2, apply=bad)
    with pytest.raises(TypeError, match="include_enrollments"):
        gallery.search_snapshot(include_enrollments=bad)


def test_persistent_gallery_requires_real_permission_to_replace_and_apply(tmp_path):
    path = tmp_path / "g.sqlite3"
    gallery = Gallery(path, model_id="demo", model_sha256="local", embedding_dim=3)
    x, y, z = np.eye(3, dtype=np.float32)
    gallery.upsert_profile("one", x, metadata={"original": True})
    gallery.upsert_profile("two", y)
    for bad in ("False", 1, np.array(True)):
        with pytest.raises(TypeError, match="replace"):
            gallery.upsert_profile("one", z, replace=bad)
        with pytest.raises(TypeError, match="apply"):
            gallery.calibrate_threshold(minimum=0.7, apply=bad)
    with pytest.raises(ProfileExistsError):
        gallery.upsert_profile("one", z, replace=np.bool_(False))
    reopened = Gallery(path, model_id="demo", model_sha256="local", embedding_dim=3)
    assert reopened.get_profile("one")["metadata"] == {"original": True}
    assert reopened.search(x, top_k=1)[0]["speaker_id"] == "one"
    assert (
        reopened.calibrate_threshold(minimum=0.7, apply=np.bool_(False))["applied"]
        is False
    )
    assert reopened.get_profile("one")["gallery_threshold"] is None
    assert (
        reopened.search_snapshot(include_enrollments=np.bool_(False)).enrollments == ()
    )
    assert reopened.upsert_profile("one", z, replace=np.bool_(True)) is True
    assert (
        reopened.calibrate_threshold(minimum=0.7, apply=np.bool_(True))["applied"]
        is True
    )
    assert gallery.get_profile("two")["gallery_threshold"] == 0.7


def test_falsey_config_subclasses_keep_explicit_offline_policy(monkeypatch, tmp_path):
    class _VoicePolicy(EngineConfig):
        def __bool__(self):
            return False

    class _DecompositionPolicy(DecompositionConfig):
        def __bool__(self):
            return False

    class _Probed(Exception):
        pass

    def check(*args, **kwargs):
        assert kwargs["download"] is False
        raise _Probed

    monkeypatch.setattr("bvr.engine.runtime.ensure_models", check)
    monkeypatch.setattr("bvr.decomposer.service.ensure_models", check)
    with pytest.raises(_Probed):
        VoiceprintEngine(_VoicePolicy(auto_download=False), models_dir=tmp_path)
    for engine in (Decomposer, BVRPipeline):
        with pytest.raises(_Probed):
            engine(_DecompositionPolicy(auto_download=False), models_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_direct_project_writer_checks_permission_before_publishing(tmp_path):
    manifest = tmp_path / "timeline.json"
    manifest.write_text(
        '{"schema_version": "bvr.timeline.v1", "tracks": []}', encoding="utf-8"
    )
    output = tmp_path / "timeline.asr.json"
    engine = object.__new__(Transcriber)
    engine.language = "zh"
    engine.use_itn = True
    engine._tracker = None
    with pytest.raises(TypeError, match="write"):
        write_project_transcript(engine, tmp_path, write=Mock(spec=bool))
    assert not output.exists()
    assert write_project_transcript(engine, tmp_path, write=np.bool_(False))
    assert not output.exists()
    assert write_project_transcript(engine, tmp_path, write=np.bool_(True))
    assert output.is_file()
