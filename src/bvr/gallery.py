"""SQLite-backed voiceprint profiles with model compatibility checks."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import EngineConfig
from .embedding import l2_normalize
from .errors import (
    GalleryError,
    ModelMismatchError,
    ProfileExistsError,
    ProfileNotFoundError,
)
from .types import ProfileSummary, RecognitionStatus

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True)
class GalleryDecision:
    status: RecognitionStatus
    reason: str
    threshold: float
    margin: float | None


def decide_match(
    ranked: list[dict], config: EngineConfig, threshold: float | None = None
) -> GalleryDecision:
    """Apply the same open-set decision to recordings, regions and tracks."""
    cutoff = config.match_threshold if threshold is None else threshold
    if not ranked:
        return GalleryDecision(RecognitionStatus.UNKNOWN, "gallery_empty", cutoff, None)
    top = ranked[0]
    if threshold is None and top["threshold"] is not None:
        cutoff = top["threshold"]
    margin = float(top["score"] - ranked[1]["score"]) if len(ranked) > 1 else None
    if top["score"] < cutoff:
        return GalleryDecision(
            RecognitionStatus.UNKNOWN, "below_threshold", cutoff, margin
        )
    if margin is not None and margin < config.match_margin:
        return GalleryDecision(
            RecognitionStatus.AMBIGUOUS, "candidate_margin_too_small", cutoff, margin
        )
    return GalleryDecision(RecognitionStatus.IDENTIFIED, "matched", cutoff, margin)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _embedding_to_blob(embedding: np.ndarray, dim: int) -> bytes:
    vector = np.asarray(embedding, dtype="<f4").reshape(-1)
    if vector.shape != (dim,):
        raise ValueError(f"嵌入维度应为 {dim}，实际为 {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("嵌入包含非有限值")
    return l2_normalize(vector).astype("<f4", copy=False).tobytes()


def _blob_to_embedding(blob: bytes, dim: int) -> np.ndarray:
    vector = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if vector.shape != (dim,):
        raise GalleryError(f"声纹库中的向量维度异常：期望 {dim}，实际 {vector.shape}")
    return vector


class Gallery:
    """Persistent speaker gallery bound to one embedding model fingerprint."""

    SCHEMA_VERSION = "1"

    def __init__(
        self,
        path: Path | str,
        *,
        model_id: str,
        model_sha256: str,
        embedding_dim: int,
    ):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self.model_sha256 = model_sha256
        self.embedding_dim = int(embedding_dim)
        self._schema_lock = threading.RLock()
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self._initialize()

    @contextmanager
    def _connection(self, *, write: bool = False):
        connection = sqlite3.connect(
            self.path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            if write:
                connection.execute("COMMIT")
        except BaseException:
            if write:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._schema_lock:
            try:
                with sqlite3.connect(self.path, timeout=30.0) as setup:
                    setup.execute("PRAGMA journal_mode=WAL")
                with self._connection(write=True) as connection:
                    statements = (
                        """
                        CREATE TABLE IF NOT EXISTS metadata (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        )
                        """,
                        """
                        CREATE TABLE IF NOT EXISTS profiles (
                            id TEXT PRIMARY KEY,
                            display_name TEXT NOT NULL,
                            embedding BLOB NOT NULL,
                            dim INTEGER NOT NULL,
                            model_id TEXT NOT NULL,
                            model_sha256 TEXT NOT NULL,
                            threshold REAL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            metadata TEXT NOT NULL DEFAULT '{}'
                        )
                        """,
                        """
                        CREATE TABLE IF NOT EXISTS enrollments (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                            embedding BLOB NOT NULL,
                            duration_seconds REAL NOT NULL,
                            quality_score REAL NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """,
                        """
                        CREATE INDEX IF NOT EXISTS idx_enrollments_profile
                            ON enrollments(profile_id)
                        """,
                    )
                    for statement in statements:
                        connection.execute(statement)
                    expected = {
                        "schema_version": self.SCHEMA_VERSION,
                        "model_id": self.model_id,
                        "model_sha256": self.model_sha256,
                        "embedding_dim": str(self.embedding_dim),
                    }
                    existing = {
                        row["key"]: row["value"]
                        for row in connection.execute("SELECT key, value FROM metadata")
                    }
                    if not existing:
                        connection.executemany(
                            "INSERT INTO metadata(key, value) VALUES(?, ?)",
                            expected.items(),
                        )
                    else:
                        for key, value in expected.items():
                            actual = existing.get(key)
                            if actual != value:
                                if (
                                    key == "model_id"
                                    and value == f"{actual}:gated-enhancement"
                                ):
                                    raise ModelMismatchError(
                                        "此库使用旧版整段原声配方。使用 --legacy-raw-context "
                                        "（Python: legacy_raw_context=True）读取，或在新库重新注册。"
                                    )
                                raise ModelMismatchError(
                                    f"声纹库与当前模型不兼容：{key} 期望 {value!r}，实际 {actual!r}。"
                                    "请使用新声纹库重新注册说话人。"
                                )
            except sqlite3.DatabaseError as exc:
                raise GalleryError(f"无法打开声纹库 {self.path}：{exc}") from exc

    @staticmethod
    def _validate_id(speaker_id: str) -> str:
        if not isinstance(speaker_id, str) or not _ID_RE.fullmatch(speaker_id):
            raise ValueError(
                "speaker_id 须为 1–64 位字母、数字、点、下划线或连字符，且以字母或数字开头"
            )
        return speaker_id

    def upsert_profile(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        *,
        display_name: str | None = None,
        threshold: float | None = None,
        metadata: dict | None = None,
        enrollments: list[dict] | None = None,
        replace: bool = False,
    ) -> bool:
        speaker_id = self._validate_id(speaker_id)
        if threshold is not None:
            threshold = float(threshold)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("threshold 必须在 0 到 1 之间")
        blob = _embedding_to_blob(embedding, self.embedding_dim)
        now = _utc_now()
        name = (display_name or speaker_id).strip() or speaker_id
        safe_metadata = dict(metadata or {})
        encoded_metadata = json.dumps(
            safe_metadata, ensure_ascii=False, separators=(",", ":")
        )
        with self._connection(write=True) as connection:
            previous = connection.execute(
                "SELECT created_at FROM profiles WHERE id=?", (speaker_id,)
            ).fetchone()
            if previous is not None and not replace:
                raise ProfileExistsError(
                    f"说话人 {speaker_id} 已存在；如需覆盖请显式使用 replace"
                )
            replaced = previous is not None
            created_at = previous["created_at"] if previous is not None else now
            if replaced:
                connection.execute(
                    "DELETE FROM enrollments WHERE profile_id=?", (speaker_id,)
                )
                connection.execute(
                    """
                    UPDATE profiles
                    SET display_name=?, embedding=?, dim=?, model_id=?, model_sha256=?,
                        threshold=?, updated_at=?, metadata=?
                    WHERE id=?
                    """,
                    (
                        name,
                        blob,
                        self.embedding_dim,
                        self.model_id,
                        self.model_sha256,
                        threshold,
                        now,
                        encoded_metadata,
                        speaker_id,
                    ),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO profiles(
                        id, display_name, embedding, dim, model_id, model_sha256,
                        threshold, created_at, updated_at, metadata
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        speaker_id,
                        name,
                        blob,
                        self.embedding_dim,
                        self.model_id,
                        self.model_sha256,
                        threshold,
                        created_at,
                        now,
                        encoded_metadata,
                    ),
                )
            for item in enrollments or []:
                item_blob = _embedding_to_blob(item["embedding"], self.embedding_dim)
                connection.execute(
                    """
                    INSERT INTO enrollments(
                        profile_id, embedding, duration_seconds, quality_score, created_at
                    ) VALUES(?, ?, ?, ?, ?)
                    """,
                    (
                        speaker_id,
                        item_blob,
                        float(item["duration_seconds"]),
                        float(item["quality_score"]),
                        now,
                    ),
                )
        return replaced

    def get_profile(self, speaker_id: str) -> dict:
        speaker_id = self._validate_id(speaker_id)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM profiles WHERE id=?", (speaker_id,)
            ).fetchone()
        if row is None:
            raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")
        return {
            "speaker_id": row["id"],
            "display_name": row["display_name"],
            "embedding": _blob_to_embedding(row["embedding"], self.embedding_dim),
            "threshold": row["threshold"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "metadata": json.loads(row["metadata"] or "{}"),
        }

    def list_profiles(self) -> list[ProfileSummary]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT p.*, COUNT(e.id) AS sample_count
                FROM profiles p
                LEFT JOIN enrollments e ON e.profile_id = p.id
                GROUP BY p.id
                ORDER BY p.created_at, p.id
                """
            ).fetchall()
        return [
            ProfileSummary(
                profile_id=row["id"],
                display_name=row["display_name"],
                threshold=float(row["threshold"])
                if row["threshold"] is not None
                else None,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                sample_count=int(row["sample_count"]),
                metadata=json.loads(row["metadata"] or "{}"),
            )
            for row in rows
        ]

    def delete_profile(self, speaker_id: str) -> None:
        speaker_id = self._validate_id(speaker_id)
        with self._connection(write=True) as connection:
            cursor = connection.execute(
                "DELETE FROM profiles WHERE id=?", (speaker_id,)
            )
            if cursor.rowcount == 0:
                raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")

    def rename_profile(self, speaker_id: str, display_name: str) -> None:
        speaker_id = self._validate_id(speaker_id)
        name = display_name.strip()
        if not name:
            raise ValueError("display_name 不能为空")
        with self._connection(write=True) as connection:
            cursor = connection.execute(
                "UPDATE profiles SET display_name=?, updated_at=? WHERE id=?",
                (name, _utc_now(), speaker_id),
            )
            if cursor.rowcount == 0:
                raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")

    def set_threshold(self, speaker_id: str, threshold: float | None) -> None:
        speaker_id = self._validate_id(speaker_id)
        if threshold is not None:
            threshold = float(threshold)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("threshold 必须在 0 到 1 之间")
        with self._connection(write=True) as connection:
            cursor = connection.execute(
                "UPDATE profiles SET threshold=?, updated_at=? WHERE id=?",
                (threshold, _utc_now(), speaker_id),
            )
            if cursor.rowcount == 0:
                raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")

    def search(
        self,
        embedding: np.ndarray,
        *,
        top_k: int | None = None,
    ) -> list[dict]:
        query = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if query.shape != (self.embedding_dim,):
            raise ValueError(f"查询嵌入维度应为 {self.embedding_dim}")
        query = l2_normalize(query)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, display_name, embedding, threshold, metadata FROM profiles"
            ).fetchall()
        scored = []
        for row in rows:
            vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
            # Older galleries also accepted unnormalized and zero prototypes.
            try:
                unit = l2_normalize(vector)
            except ValueError:
                continue
            score = float(np.clip(np.dot(query, unit), -1.0, 1.0))
            scored.append(
                {
                    "speaker_id": row["id"],
                    "display_name": row["display_name"],
                    "score": score,
                    "threshold": row["threshold"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                }
            )
        scored.sort(key=lambda item: (-item["score"], item["speaker_id"]))
        if top_k is not None:
            scored = scored[: max(0, int(top_k))]
        return scored


def profile_db_is_locked(path: Path | str, timeout: float = 0.0) -> bool:
    """Return whether another writer currently holds the gallery transaction lock."""
    end = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            with sqlite3.connect(Path(path), timeout=0.05) as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("ROLLBACK")
            return False
        except sqlite3.OperationalError:
            if time.monotonic() >= end:
                return True
            time.sleep(0.05)
