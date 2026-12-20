"""SQLite-backed voiceprint profiles with model compatibility checks."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path

import numpy as np

from .config import EngineConfig
from .embedding import l2_normalize, mean_cosines_to_others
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


def match_cutoff(profile: dict, default: float, override: float | None = None) -> float:
    if override is not None:
        return override
    if profile.get("threshold") is not None:
        return float(profile["threshold"])
    if profile.get("gallery_threshold") is not None:
        return float(profile["gallery_threshold"])
    return default


def decide_match(
    ranked: list[dict], config: EngineConfig, threshold: float | None = None
) -> GalleryDecision:
    """Apply the same open-set decision to recordings, regions and tracks."""
    cutoff = config.match_threshold if threshold is None else threshold
    if not ranked:
        return GalleryDecision(RecognitionStatus.UNKNOWN, "gallery_empty", cutoff, None)
    top = ranked[0]
    cutoff = match_cutoff(top, config.match_threshold, threshold)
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


@dataclass(frozen=True)
class GallerySearchSnapshot:
    """Prototypes and decision thresholds from one SQLite read."""

    embedding_dim: int
    profiles: tuple[tuple[sqlite3.Row, np.ndarray], ...]
    enrollments: tuple[tuple[str, np.ndarray], ...] = ()

    def __len__(self) -> int:
        return len(self.profiles)

    def enrollment_margin(self, embedding: np.ndarray, owner: str) -> float | None:
        """Compare the best individual registration of the owner and any rival."""
        query = l2_normalize(embedding)
        own = [
            float(sample @ query) for name, sample in self.enrollments if name == owner
        ]
        others = [
            float(sample @ query) for name, sample in self.enrollments if name != owner
        ]
        if len(own) < 2 or not others:
            return None
        return max(own) - max(others)

    def supports_recording(self, embedding: np.ndarray, owner: str) -> bool:
        """Check each registration against same-speaker and background means."""
        if len(self) < 3:
            return True
        samples = [v for name, v in self.enrollments if name == owner]
        if len(samples) < 2:
            return True
        # Repeating the same registration adds no same-speaker observation.
        templates = np.unique(np.stack(samples), axis=0)
        if len(templates) < 2:
            return True
        genuine = mean_cosines_to_others(list(templates))
        rivals = [v for row, v in self.profiles if row["id"] != owner]
        # Each other identity contributes once, independent of its sample count.
        background = templates @ np.mean(rivals, axis=0, dtype=np.float64)
        if np.any(genuine <= background):
            return True
        scores = templates @ l2_normalize(embedding)
        return bool(np.any(scores >= (genuine + background) / 2))

    @cached_property
    def _centered_space(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
        prototypes = np.stack([vector for _, vector in self.profiles])
        mean = prototypes.mean(axis=0)
        centered = prototypes - mean
        centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
        indices = {row["id"]: i for i, (row, _) in enumerate(self.profiles)}
        return prototypes, mean, centered, indices

    def center_embeddings(self, unit_vectors: np.ndarray) -> np.ndarray:
        """Center unit query vectors in this gallery and restore their unit length."""
        delta = unit_vectors - self._centered_space[1]
        return delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-12)

    def supports_centered(
        self, embedding: np.ndarray, owner: str, threshold: float, margin: float
    ) -> bool:
        """Cross-check an accepted raw winner after removing the gallery mean."""
        if len(self) <= 2:
            return True
        prototypes, mean, centered, indices = self._centered_space
        query = l2_normalize(embedding)
        delta = query - mean
        fused = (
            prototypes @ query
            + centered @ delta / max(float(np.linalg.norm(delta)), 1e-12)
        ) / 2
        i = indices[owner]
        return bool(
            fused[i] >= threshold and fused[i] - np.max(np.delete(fused, i)) >= margin
        )

    def search(self, embedding: np.ndarray, *, top_k: int | None = None) -> list[dict]:
        query = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if query.shape != (self.embedding_dim,):
            raise ValueError(f"查询嵌入维度应为 {self.embedding_dim}")
        query = l2_normalize(query)
        ranked = [
            (float(np.clip(np.dot(query, unit), -1.0, 1.0)), row)
            for row, unit in self.profiles
        ]
        ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        if top_k is not None:
            ranked = ranked[: max(0, int(top_k))]
        return [
            {
                "speaker_id": row["id"],
                "display_name": row["display_name"],
                "score": score,
                "threshold": row["threshold"],
                "gallery_threshold": row["gallery_threshold"],
                "metadata": json.loads(row["metadata"] or "{}"),
            }
            for score, row in ranked
        ]


class Gallery:
    """Persistent speaker gallery bound to one embedding model fingerprint."""

    SCHEMA_VERSION = "1"

    @staticmethod
    def stored_model_id(path: Path) -> str | None:
        """Read the recipe before choosing a naming model; an empty DB has none."""
        try:
            uri = path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                if not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
                ).fetchone():
                    return None
                row = db.execute(
                    "SELECT value FROM metadata WHERE key='model_id'"
                ).fetchone()
                if row is not None and not isinstance(row[0], str):
                    raise GalleryError("无效的声纹库模型标识")
                return row[0] if row else None
        except sqlite3.Error as exc:
            raise GalleryError(f"无法读取声纹库的模型信息：{exc}") from exc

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
                """SELECT p.*, (SELECT CAST(value AS REAL) FROM metadata WHERE key='match_threshold')
                   AS gallery_threshold FROM profiles p WHERE id=?""",
                (speaker_id,),
            ).fetchone()
        if row is None:
            raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")
        return {
            "speaker_id": row["id"],
            "display_name": row["display_name"],
            "embedding": _blob_to_embedding(row["embedding"], self.embedding_dim),
            "threshold": row["threshold"],
            "gallery_threshold": row["gallery_threshold"],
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

    def calibrate_threshold(
        self, *, minimum: float, target_far: float = 0.05, apply: bool = False
    ) -> dict:
        """Estimate an open-set cutoff by holding each enrolled identity out.

        Each person counts once at their hardest trial against any other
        profile, regardless of how many enrollment recordings they supplied.
        """
        if not 0 <= minimum <= 1 or not 0 <= target_far <= 1:
            raise ValueError("minimum 与 target_far 必须在 0 到 1 之间")
        with self._connection(write=apply) as db:
            if not apply:
                # Keep prototypes and recordings in the same snapshot.
                db.execute("BEGIN")
            profiles = {}
            for row in db.execute("SELECT id, embedding FROM profiles"):
                vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
                try:
                    profiles[row["id"]] = l2_normalize(vector)
                except ValueError:
                    continue  # Old galleries can contain zero prototypes, as in search().
            if len(profiles) < 2:
                raise GalleryError("开放集校准需要至少两位不同的说话人提供有效声纹")

            def best_impostor(speaker: str, probe: np.ndarray) -> float:
                # Match the precision and inclusive cutoff used by search().
                return min(
                    1.0,
                    max(
                        float(np.dot(probe, vector))
                        for name, vector in profiles.items()
                        if name != speaker
                    ),
                )

            hardest: dict[str, float] = {}
            for row in db.execute("SELECT profile_id, embedding FROM enrollments"):
                speaker = row["profile_id"]
                if speaker not in profiles:
                    continue
                vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
                try:
                    probe = l2_normalize(vector)
                except ValueError:
                    continue
                hardest[speaker] = max(
                    hardest.get(speaker, -1.0), best_impostor(speaker, probe)
                )
            for speaker in profiles.keys() - hardest.keys():
                hardest[speaker] = best_impostor(speaker, profiles[speaker])
            scores = sorted(hardest.values(), reverse=True)
            allowed = math.floor(target_far * len(scores))
            threshold = minimum
            if allowed < len(scores):
                # >= accepts ties, so exclude the first score outside the budget.
                threshold = max(minimum, math.nextafter(scores[allowed], math.inf))
            if threshold > 1:
                raise GalleryError("其他档案中有相同声纹，当前目标误接受率无法达到")
            if apply:
                db.execute(
                    "INSERT OR REPLACE INTO metadata(key, value) VALUES('match_threshold', ?)",
                    (repr(float(threshold)),),
                )
        return {
            "threshold": threshold,
            "target_far": target_far,
            "applied": apply,
            "cohort_speakers": len(scores),
            "cohort_false_accepts": sum(v >= threshold for v in scores),
        }

    def clear_calibrated_threshold(self) -> None:
        with self._connection(write=True) as db:
            db.execute("DELETE FROM metadata WHERE key='match_threshold'")

    def search_snapshot(
        self, *, include_enrollments: bool = False
    ) -> GallerySearchSnapshot:
        with self._connection() as connection:
            if include_enrollments:
                connection.execute("BEGIN")
            rows = connection.execute(
                """SELECT id, display_name, embedding, threshold, metadata,
                       (SELECT CAST(value AS REAL) FROM metadata WHERE key='match_threshold') AS gallery_threshold
                   FROM profiles"""
            ).fetchall()
            examples = (
                connection.execute(
                    "SELECT profile_id, embedding FROM enrollments"
                ).fetchall()
                if include_enrollments
                else []
            )
        profiles = []
        for row in rows:
            vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
            # Older galleries also accepted unnormalized and zero prototypes.
            try:
                unit = l2_normalize(vector)
            except ValueError:
                continue
            profiles.append((row, unit))
        if not examples:
            return GallerySearchSnapshot(self.embedding_dim, tuple(profiles))
        names = {row["id"] for row, _ in profiles}
        enrollments = []
        for name, blob in examples:
            if name in names:
                vector = _blob_to_embedding(blob, self.embedding_dim)
                try:
                    enrollments.append((name, l2_normalize(vector)))
                except ValueError:
                    continue
        return GallerySearchSnapshot(
            self.embedding_dim, tuple(profiles), tuple(enrollments)
        )

    def search(self, embedding: np.ndarray, *, top_k: int | None = None) -> list[dict]:
        return self.search_snapshot().search(embedding, top_k=top_k)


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
