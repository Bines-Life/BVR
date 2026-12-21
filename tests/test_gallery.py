from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from bvr.errors import (
    GalleryError,
    ModelMismatchError,
    ProfileExistsError,
    ProfileNotFoundError,
)
from bvr.gallery import Gallery, match_cutoff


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


def test_cohort_threshold_counts_speakers_ties_and_legacy_profiles(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    hard = np.array([0.8, 0.6, 0])
    sample = {"embedding": hard, "quality_score": 0.9, "duration_seconds": 2}
    gallery.upsert_profile("a", np.array([1.0, 0, 0]))
    gallery.upsert_profile(
        "b", np.array([0, 1.0, 0]), threshold=0.6, enrollments=[sample] * 8
    )
    gallery.upsert_profile("c", np.array([0, 0, 1.0]), enrollments=[sample])
    report = gallery.calibrate_threshold(minimum=0.5, target_far=0.4)
    assert report["cohort_speakers"] == 3 and report["cohort_false_accepts"] == 0
    assert gallery.get_profile("a")["gallery_threshold"] is None
    gallery.calibrate_threshold(minimum=0.5, target_far=0.4, apply=True)
    rows = gallery.search(hard)
    assert rows[0]["score"] < match_cutoff(rows[0], 0.5) == report["threshold"]
    assert match_cutoff(gallery.get_profile("b"), 0.5) == 0.6
    assert match_cutoff(rows[0], 0.5, 0.4) == 0.4
    reopened = make_gallery(gallery.path)
    assert reopened.get_profile("a")["gallery_threshold"] == report["threshold"]
    reopened.clear_calibrated_threshold()
    assert gallery.get_profile("a")["gallery_threshold"] is None
    assert gallery.get_profile("b")["threshold"] == 0.6


def test_impossible_cohort_calibration_leaves_threshold_intact(tmp_path) -> None:
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    target = np.array([1.0, 0, 0])
    gallery.upsert_profile("a", target)
    with pytest.raises(GalleryError, match="不同的说话人"):
        gallery.calibrate_threshold(minimum=0.5)
    gallery.upsert_profile("b", target)
    gallery.calibrate_threshold(minimum=0.7, target_far=1, apply=True)
    with pytest.raises(GalleryError, match="相同声纹"):
        gallery.calibrate_threshold(minimum=0.5, apply=True)
    assert gallery.get_profile("a")["gallery_threshold"] == 0.7


def test_search_snapshot_keeps_prototypes_and_thresholds_from_the_same_read(tmp_path):
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    query = np.array([1, 0, 0])
    gallery.upsert_profile("alice", query)
    gallery.set_threshold("alice", 0.7)
    snapshot = gallery.search_snapshot()
    old = gallery.search(query)
    gallery.delete_profile("alice")
    gallery.upsert_profile("bob", query)
    assert snapshot.search(query) == old and old[0]["threshold"] == 0.7
    assert gallery.search(query, top_k=1)[0]["speaker_id"] == "bob"
