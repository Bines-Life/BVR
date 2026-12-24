"""声纹库 `Gallery` 的 SQLite 持久化、搜索与阈值校准测试喵。"""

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
    """用固定的 model-a 和 3 维向量建一个声纹库，省得每个用例重复写参数。"""
    return Gallery(path, model_id="model-a", model_sha256="abc", embedding_dim=3)


def test_profile_roundtrip_search_and_persistence(tmp_path) -> None:
    """验证声纹写入、重开库后仍能按余弦相似度搜到，元数据也原样保存。"""
    path = tmp_path / "voices.sqlite3"
    gallery = make_gallery(path)
    first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    gallery.upsert_profile("alice", first, metadata={"language": "zh"})
    gallery.upsert_profile("bob", second)
    # 重新打开同一个文件，确认数据真的落盘了而不是只在内存里喵。
    reopened = make_gallery(path)
    assert [item.profile_id for item in reopened.list_profiles()] == ["alice", "bob"]
    found = reopened.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), top_k=2)
    assert found[0]["speaker_id"] == "alice"
    assert found[0]["score"] > 0.9
    assert reopened.get_profile("alice")["metadata"] == {"language": "zh"}


def test_duplicate_requires_explicit_replace(tmp_path) -> None:
    """验证同名声纹默认拒绝覆盖，只有显式 replace=True 才会替换。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert gallery.upsert_profile("alice", vector) is False
    with pytest.raises(ProfileExistsError):
        gallery.upsert_profile("alice", vector)
    assert gallery.upsert_profile("alice", vector, replace=True) is True


def test_model_change_is_rejected(tmp_path) -> None:
    """验证用不同模型 id 打开已有声纹库会直接拒绝，避免向量空间对不上。"""
    path = tmp_path / "voices.sqlite3"
    make_gallery(path)
    with pytest.raises(ModelMismatchError):
        Gallery(path, model_id="model-b", model_sha256="def", embedding_dim=3)


def test_delete_and_missing_profile(tmp_path) -> None:
    """验证删除后查询会报不存在，重复删除同样报不存在。"""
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
    """验证旧版上下文声纹库打开时会提示兼容配方，并且不会偷偷改写原文件。"""
    path = tmp_path / "voices.sqlite3"
    old = make_gallery(path)
    # 故意传未归一化的 int 向量，旧库允许这种脏数据落盘喵。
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
    """验证含路径分隔符的 id 和维度不符的向量都会被拒收。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    with pytest.raises(ValueError):
        gallery.upsert_profile("../alice", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        gallery.upsert_profile("alice", np.array([1.0, 0.0], dtype=np.float32))


def test_cosine_search_handles_preexisting_unnormalized_profiles(tmp_path) -> None:
    """验证库里已有的未归一化旧向量（含全零）不会让搜索炸掉或返回零向量。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    query = np.array([1e38, 0, 0], dtype=np.float32)
    for name in ("aligned", "loud", "zero"):
        gallery.upsert_profile(name, query)
    # 绕过 API 直接改数据库，模拟历史遗留的脏向量：loud 长度为 10，zero 全是 0。
    with sqlite3.connect(gallery.path) as db:
        for name, value in [("loud", [6, 8, 0]), ("zero", [0, 0, 0])]:
            db.execute(
                "UPDATE profiles SET embedding=? WHERE id=?",
                (np.array(value, dtype="<f4").tobytes(), name),
            )
    ranked = gallery.search(query)
    # 全零向量必须被过滤掉；aligned 余弦是 1，loud 归一化后是 0.6 喵。
    assert [row["speaker_id"] for row in ranked] == ["aligned", "loud"]
    assert [row["score"] for row in ranked] == pytest.approx([1, 0.6])
    with pytest.raises(ValueError):
        gallery.upsert_profile("empty", np.zeros(3))


def test_cohort_threshold_counts_speakers_ties_and_legacy_profiles(tmp_path) -> None:
    """验证队列校准的说话人计数、阈值来源优先级以及持久化和清除行为。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    hard = np.array([0.8, 0.6, 0])
    sample = {"embedding": hard, "quality_score": 0.9, "duration_seconds": 2}
    gallery.upsert_profile("a", np.array([1.0, 0, 0]))
    # b 有自己的 0.6 注册阈值和 8 条注册记录；c 只有 1 条记录且没设阈值喵。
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
    # 判定阈值优先级：声纹自带阈值 > 数据库校准阈值 > 传入的默认值 0.4 喵。
    assert match_cutoff(gallery.get_profile("b"), 0.5) == 0.6
    assert match_cutoff(rows[0], 0.5, 0.4) == 0.4
    reopened = make_gallery(gallery.path)
    assert reopened.get_profile("a")["gallery_threshold"] == report["threshold"]
    # 清除校准阈值只能清掉数据库里那份，b 自己的 0.6 不受影响。
    reopened.clear_calibrated_threshold()
    assert gallery.get_profile("a")["gallery_threshold"] is None
    assert gallery.get_profile("b")["threshold"] == 0.6


def test_impossible_cohort_calibration_leaves_threshold_intact(tmp_path) -> None:
    """验证队列里只有一个说话人或声纹完全相同时拒绝校准，且原有阈值保持不变。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    target = np.array([1.0, 0, 0])
    gallery.upsert_profile("a", target)
    # 只有一个说话人做队列，校准没有意义，直接报错喵。
    with pytest.raises(GalleryError, match="不同的说话人"):
        gallery.calibrate_threshold(minimum=0.5)
    gallery.upsert_profile("b", target)
    gallery.calibrate_threshold(minimum=0.7, target_far=1, apply=True)
    # 两个人的声纹完全一样时误接受率无法下调，同样得拒绝。
    with pytest.raises(GalleryError, match="相同声纹"):
        gallery.calibrate_threshold(minimum=0.5, apply=True)
    assert gallery.get_profile("a")["gallery_threshold"] == 0.7


def test_search_snapshot_keeps_prototypes_and_thresholds_from_the_same_read(tmp_path):
    """验证快照的搜索固定用同一时刻的向量和阈值，不受之后增删的影响。"""
    gallery = make_gallery(tmp_path / "voices.sqlite3")
    query = np.array([1, 0, 0])
    gallery.upsert_profile("alice", query)
    gallery.set_threshold("alice", 0.7)
    snapshot = gallery.search_snapshot()
    old = gallery.search(query)
    # 快照拍完之后删掉 alice、换成 bob，快照的结果仍应是 alice 且阈值 0.7 喵。
    gallery.delete_profile("alice")
    gallery.upsert_profile("bob", query)
    assert snapshot.search(query) == old and old[0]["threshold"] == 0.7
    assert gallery.search(query, top_k=1)[0]["speaker_id"] == "bob"
