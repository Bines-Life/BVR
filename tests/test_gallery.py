from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from bvr.errors import ModelMismatchError, ProfileExistsError, ProfileNotFoundError
from bvr.gallery import Gallery


def make_gallery(path) -> Gallery:
    return Gallery(path, model_id="model-a", model_sha256="abc", embedding_dim=3)


def test_profile_roundtrip_search_and_persistence(tmp_path) -> None:
    path = tmp_path / "voices.sqlite3"
    gallery = make_gallery(path)
    first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    gallery.upsert_profile("alice", first, metadata={"language": "zh"})
    gallery.upsert_profile("bob", second)
    reopened = make_gallery(path)
    assert [item.profile_id for item in reopened.list_profiles()] == ["alice", "bob"]
    found = reopened.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), top_k=2)
    assert found[0]["speaker_id"] == "alice"
    assert found[0]["score"] > 0.9
    assert reopened.get_profile("alice")["metadata"] == {"language": "zh"}


def test_duplicate_requires_explicit_replace(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert gallery.upsert_profile("alice", vector) is False
    with pytest.raises(ProfileExistsError):
        gallery.upsert_profile("alice", vector)
    assert gallery.upsert_profile("alice", vector, replace=True) is True


def test_model_change_is_rejected(tmp_path) -> None:
    path = tmp_path / "voices.sqlite3"
    make_gallery(path)
    with pytest.raises(ModelMismatchError):
        Gallery(path, model_id="model-b", model_sha256="def", embedding_dim=3)


def test_delete_and_missing_profile(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    gallery.upsert_profile("alice", vector)
    gallery.delete_profile("alice")
    with pytest.raises(ProfileNotFoundError):
        gallery.get_profile("alice")
    with pytest.raises(ProfileNotFoundError):
        gallery.delete_profile("alice")


def test_old_context_gallery_reports_compatible_recipe_without_rewriting(
    tmp_path,
) -> None:
    path = tmp_path / "voices.sqlite3"
    old = make_gallery(path)
    old.upsert_profile("alice", np.array([1, 0, 0]))
    with pytest.raises(ModelMismatchError, match="--legacy-raw-context"):
        Gallery(
            path,
            model_id="model-a:gated-enhancement",
            model_sha256="abc",
            embedding_dim=3,
        )
    assert make_gallery(path).list_profiles()[0].profile_id == "alice"


def test_invalid_dimensions_and_ids_are_rejected(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    with pytest.raises(ValueError):
        gallery.upsert_profile("../alice", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        gallery.upsert_profile("alice", np.array([1.0, 0.0], dtype=np.float32))


def test_cosine_search_handles_preexisting_unnormalized_profiles(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    query = np.array([1e38, 0, 0], dtype=np.float32)
    for name in ("aligned", "loud", "zero"):
        gallery.upsert_profile(name, query)
    with sqlite3.connect(gallery.path) as db:
        for name, value in [("loud", [6, 8, 0]), ("zero", [0, 0, 0])]:
            db.execute(
                "UPDATE profiles SET embedding=? WHERE id=?",
                (np.array(value, dtype="<f4").tobytes(), name),
            )
    ranked = gallery.search(query)
    assert [row["speaker_id"] for row in ranked] == ["aligned", "loud"]
    assert [row["score"] for row in ranked] == pytest.approx([1, 0.6])
    with pytest.raises(ValueError):
        gallery.upsert_profile("empty", np.zeros(3))
