"""基于 SQLite 的声纹档案库，带模型兼容性校验喵。"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import stat
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path

import numpy as np

from ._options import boolean
from ._paths import io_path, raw_path, resolve_directory
from .config import EngineConfig
from .embedding import l2_normalize, mean_cosines_to_others
from .errors import (
    GalleryError,
    ModelMismatchError,
    ProfileExistsError,
    ProfileNotFoundError,
)
from .types import ProfileSummary, RecognitionStatus

# speaker_id 合法性规则：1–64 位字母数字及 ``_.-``，且必须以字母或数字开头。
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True)
class GalleryDecision:
    """一次匹配判定的结果：状态、原因码、所用阈值与候选差距喵。"""

    status: RecognitionStatus
    reason: str
    threshold: float
    margin: float | None


def match_cutoff(profile: dict, default: float, override: float | None = None) -> float:
    """按优先级取判定阈值：显式覆盖 > 档案阈值 > 库校准阈值 > 默认值喵。"""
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
    """对录整段、区域和轨道统一套用同一套开放集判定规则喵。

    排序后的候选为空判 ``UNKNOWN``；最高分低于阈值判 ``UNKNOWN``；与第二名
    的差距小于 ``match_margin`` 判 ``AMBIGUOUS``；否则才是 ``IDENTIFIED``。
    """
    cutoff = config.match_threshold if threshold is None else threshold
    if not ranked:
        return GalleryDecision(RecognitionStatus.UNKNOWN, "gallery_empty", cutoff, None)
    top = ranked[0]
    cutoff = match_cutoff(top, config.match_threshold, threshold)
    # 只有一名候选时没有「第二名」可比较，margin 记为 None，不做差距判罚。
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
    """返回精确到秒的 UTC ISO 时间串，统一各时间戳格式喵。"""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _embedding_to_blob(embedding: np.ndarray, dim: int) -> bytes:
    """校验维度与有限性后，把 embedding 归一化成小端 float32 字节存库喵。"""
    vector = np.asarray(embedding, dtype="<f4").reshape(-1)
    if vector.shape != (dim,):
        raise ValueError(f"嵌入维度应为 {dim}，实际为 {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("嵌入包含非有限值")
    return l2_normalize(vector).astype("<f4", copy=False).tobytes()


def _blob_to_embedding(blob: bytes, dim: int) -> np.ndarray:
    """把库里的二进制向量还原成 float32 数组，并校验维度喵。"""
    if not isinstance(blob, bytes) or len(blob) != 4 * dim:
        raise GalleryError("声纹库中的向量类型或维度异常")
    vector = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(vector)):
        raise GalleryError("声纹库中的向量包含非有限值")
    return vector


def _gallery_threshold(connection: sqlite3.Connection) -> float | None:
    # SQLite 的 CAST('bad' AS REAL) 会得到 0，可能把无效阈值变成接受所有人。
    row = connection.execute(
        "SELECT value FROM metadata WHERE key='match_threshold'"
    ).fetchone()
    if row is None:
        return None
    try:
        if isinstance(row[0], str):
            value = float(row[0])
            if 0 <= value <= 1:
                return value
    except ValueError:
        pass
    raise GalleryError("声纹库的校准阈值无效")


def _metadata_number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("档案元数据含非有限值")
    return value


@dataclass(frozen=True)
class GallerySearchSnapshot:
    """同一次 SQLite 读事务里拿到的原型与判定阈值快照喵。"""

    embedding_dim: int
    profiles: tuple[tuple[sqlite3.Row, np.ndarray], ...]
    enrollments: tuple[tuple[str, np.ndarray], ...] = ()

    def __len__(self) -> int:
        """快照里的档案（原型）数量喵。"""
        return len(self.profiles)

    def enrollment_margin(self, embedding: np.ndarray, owner: str) -> float | None:
        """比较该主人单条注册样本的最佳得分与其他人的最佳得分喵。

        主人样本不足 2 条或没有其他人时返回 ``None``，表示无法比较。
        """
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
        """逐条注册样本检查：是否更贴近同人模板而非背景身份喵。

        条件不满足（档案不足 3 个或主人样本不足 2 条且去重后仍不足 2 条）时
        直接放行返回 ``True``；同人样本自身平均余弦不高于背景时同样放行。
        """
        if len(self) < 3:
            return True
        samples = [v for name, v in self.enrollments if name == owner]
        if len(samples) < 2:
            return True
        # 重复的同一注册样本不会带来新的同人观测，先去重。
        templates = np.unique(np.stack(samples), axis=0)
        if len(templates) < 2:
            return True
        genuine = mean_cosines_to_others(list(templates))
        rivals = [v for row, v in self.profiles if row["id"] != owner]
        # 每个其他身份只算一次，与该身份的样本条数无关。
        background = templates @ np.mean(rivals, axis=0, dtype=np.float64)
        if np.any(genuine <= background):
            return True
        scores = templates @ l2_normalize(embedding)
        # 至少要有一条样本的得分越过同人与背景得分的中点才算支持。
        return bool(np.any(scores >= (genuine + background) / 2))

    @cached_property
    def _centered_space(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
        """惰性计算去均值并重新归一化的原型空间，供中心化复核复用喵。"""
        prototypes = np.stack([vector for _, vector in self.profiles])
        mean = prototypes.mean(axis=0)
        centered = prototypes - mean
        centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
        indices = {row["id"]: i for i, (row, _) in enumerate(self.profiles)}
        return prototypes, mean, centered, indices

    def center_embeddings(self, unit_vectors: np.ndarray) -> np.ndarray:
        """把单位查询向量减去库均值后再恢复单位长度喵。"""
        delta = unit_vectors - self._centered_space[1]
        return delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-12)

    def supports_centered(
        self, embedding: np.ndarray, owner: str, threshold: float, margin: float
    ) -> bool:
        """在原空间与去均值空间的平均分数上，复核已通过原始判定的胜者喵。

        档案不超过 2 个时直接放行；否则要求复核分数过阈值，且与其余最高分
        的差距不小于 ``margin``。
        """
        if len(self) <= 2:
            return True
        prototypes, mean, centered, indices = self._centered_space
        query = l2_normalize(embedding)
        delta = query - mean
        # 一半原始余弦、一半去均值余弦，折中两种空间的偏差。
        fused = (
            prototypes @ query
            + centered @ delta / max(float(np.linalg.norm(delta)), 1e-12)
        ) / 2
        i = indices[owner]
        return bool(
            fused[i] >= threshold and fused[i] - np.max(np.delete(fused, i)) >= margin
        )

    def search(self, embedding: np.ndarray, *, top_k: int | None = None) -> list[dict]:
        """把查询 embedding 与全部原型做余弦相似度并降序返回候选字典喵。

        同分时按 ``speaker_id`` 字典序排，保证结果稳定；``top_k`` 为 ``None``
        时不截断。
        """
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


@dataclass(frozen=True)
class _GalleryFile:
    """固定首次选择的实际库文件，允许新库延迟创建。"""

    path: Path
    identity: os.stat_result | None

    @classmethod
    def bind(cls, path: Path | str) -> _GalleryFile:
        try:
            requested = io_path(raw_path(path).expanduser())
            if not requested.name or requested.name == "..":
                raise IsADirectoryError(requested)
            target = resolve_directory(requested.parent) / requested.name
            try:
                # resolve 可能消掉链接内部不可遍历的 file/..，先由系统打开原路径。
                identity = requested.stat()
            except FileNotFoundError:
                if target.is_symlink():
                    raise
                return cls(target, None)
            target = target.resolve(strict=True)
            if not os.path.samestat(identity, target.lstat()):
                raise GalleryError(f"声纹库路径已更改：{requested}")
            if not stat.S_ISREG(identity.st_mode):
                raise GalleryError(f"声纹库不是普通文件：{target}")
            return cls(target, identity)
        except (OSError, RuntimeError, ValueError) as exc:
            raise GalleryError(f"无法解析声纹库路径：{exc}") from exc

    def checked(self, *, allow_missing: bool = False) -> _GalleryFile:
        if self.identity is None:
            # 另一实例可能已在同一位置建好库，但不能跟随迟来的链接。
            current = self.bind(self.path)
            if current.path == self.path and (
                allow_missing or current.identity is not None
            ):
                return current
        else:
            try:
                if os.path.samestat(self.identity, self.path.lstat()):
                    return self
            except OSError as exc:
                raise GalleryError(f"声纹库不可用：{self.path}") from exc
        raise GalleryError(f"声纹库文件已丢失或更改，请重新打开：{self.path}")


class Gallery:
    """绑定到单个 embedding 模型指纹的持久化说话人声纹库喵。"""

    # metadata 表里的 schema 版本号，格式变更时递增，别乱动呢。
    SCHEMA_VERSION = "1"

    @staticmethod
    def stored_model_id(path: Path) -> str | None:
        """在选择命名模型之前先读出库里的配方标识，空库返回 ``None``喵。

        用只读 URI 打开数据库，所以不会顺手创建或改动文件。
        """
        try:
            uri = _GalleryFile.bind(path).path.as_uri() + "?mode=ro"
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
        """打开或初始化声纹库，并校验其模型指纹与当前配置一致喵。"""
        self._file = _GalleryFile.bind(path)
        self.path = self._file.path
        if self._file.identity is None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise GalleryError(f"无法创建声纹库目录：{self.path.parent}") from exc
        self.model_id = model_id
        self.model_sha256 = model_sha256
        self.embedding_dim = int(embedding_dim)
        self._schema_lock = threading.RLock()
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self._initialize()

    @contextmanager
    def _connection(self, *, write: bool = False, initialize: bool = False):
        """每次打开同一文件，在同一事务里校验模型并访问档案。"""
        target = self._file.checked(allow_missing=initialize)
        mode = "rwc" if target.identity is None else "rw"
        uri = target.path.as_uri() + "?mode=" + mode
        try:
            with (
                closing(
                    sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None)
                ) as connection,
                connection,
            ):
                opened = target.checked()
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys=ON")
                if initialize:
                    self._file = opened
                    self._check_existing_schema(connection)
                    self._enable_wal(connection)
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if write:
                    opened.checked()
                if not initialize:
                    self._check_metadata(connection)
                yield connection
                if write:
                    opened.checked()
        except sqlite3.Error as exc:
            raise GalleryError(f"无法访问声纹库 {target.path}：{exc}") from exc

    def _enable_wal(self, connection: sqlite3.Connection) -> None:
        # 并发首次建库时，SQLite 从读锁升级写锁可能不等待 busy timeout。
        deadline = time.monotonic() + 30
        while True:
            try:
                connection.execute("PRAGMA journal_mode=WAL").fetchone()
                return
            except sqlite3.OperationalError as exc:
                if (
                    getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.01)
                self._file.checked()

    def _check_existing_schema(self, connection: sqlite3.Connection) -> None:
        """只有空数据库允许首次写入模型信息，旧档案不能被贴上另一模型的标识。"""
        objects = dict(connection.execute("SELECT name, type FROM sqlite_master"))
        if not objects:
            return
        for table in ("metadata", "profiles", "enrollments"):
            if objects.get(table) != "table":
                raise GalleryError(f"声纹库缺少必要的数据表：{table}")
        self._check_metadata(connection)

    def _initialize(self) -> None:
        """初始化新库或校验已有库的结构和模型。"""
        with (
            self._schema_lock,
            self._connection(write=True, initialize=True) as connection,
        ):
            # WAL 切换与拿到写锁之间，另一实例可能已经完成了建库。
            self._check_existing_schema(connection)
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
            self._check_metadata(connection, initialize=True)

    def _check_metadata(
        self, connection: sqlite3.Connection, *, initialize: bool = False
    ) -> None:
        # metadata 记录当前库应有的 schema 版本、模型标识、权重摘要和维度。
        expected = {
            "schema_version": self.SCHEMA_VERSION,
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "embedding_dim": str(self.embedding_dim),
        }
        existing = {
            row["key"]: row["value"]
            for row in connection.execute(
                "SELECT key, value FROM metadata WHERE key IN (?, ?, ?, ?)",
                tuple(expected),
            )
        }
        # 全新库（metadata 为空）直接把期望值写进去。
        if initialize and not existing:
            connection.executemany(
                "INSERT INTO metadata(key, value) VALUES(?, ?)",
                expected.items(),
            )
        else:
            for key, value in expected.items():
                actual = existing.get(key)
                if actual != value:
                    # 特判旧版整段原声配方的库，给一句可操作的迁移提示。
                    if key == "model_id" and value == f"{actual}:gated-enhancement":
                        raise ModelMismatchError(
                            "此库使用旧版整段原声配方。使用 --legacy-raw-context "
                            "（Python: legacy_raw_context=True）读取，或在新库重新注册。"
                        )
                    raise ModelMismatchError(
                        f"声纹库与当前模型不兼容：{key} 期望 {value!r}，实际 {actual!r}。"
                        "请使用新声纹库重新注册说话人。"
                    )

    def _check_profile(self, row: sqlite3.Row) -> dict:
        """在读入时检查每条档案，避免把旧库的错误值交给匹配或渲染逻辑。"""
        if (
            row["model_id"] != self.model_id
            or row["model_sha256"] != self.model_sha256
            or row["dim"] != self.embedding_dim
        ):
            raise ModelMismatchError("声纹档案的模型或维度与库不一致")
        if (
            not isinstance(row["id"], str)
            or not _ID_RE.fullmatch(row["id"])
            or not isinstance(row["display_name"], str)
            or not row["display_name"].strip()
        ):
            raise GalleryError("声纹档案的标识或显示名无效")
        threshold = row["threshold"]
        if threshold is not None and (
            not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1
        ):
            raise GalleryError("声纹档案的匹配阈值无效")
        if isinstance(row["metadata"], str):
            try:
                metadata = json.loads(
                    row["metadata"],
                    parse_float=_metadata_number,
                    parse_constant=_metadata_number,
                )
            except (ValueError, RecursionError) as exc:
                raise GalleryError("声纹档案的元数据无效") from exc
            if isinstance(metadata, dict):
                return metadata
        raise GalleryError("声纹档案的元数据应为 JSON 对象")

    @staticmethod
    def _validate_id(speaker_id: str) -> str:
        """校验 ``speaker_id`` 是否符合命名规则，通过后原样返回喵。"""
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
        """插入或替换一条说话人档案，并写入可选的注册样本列表喵。

        返回是否覆盖了已存在的档案；``replace=False`` 且档案已存在时抛
        :class:`ProfileExistsError`。替换时会先清掉旧的 enrollments。
        """
        replace = boolean(replace, "replace")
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
            safe_metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False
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
            # 替换时保留最初的 created_at，只刷新 updated_at，方便追溯。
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
            # 注册样本逐条落库，任何一条向量不合法都会让整笔事务回滚。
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
        """按 id 取一条完整档案字典，不存在时抛 :class:`ProfileNotFoundError`喵。

        ``gallery_threshold`` 是从 metadata 表里带出来的库级校准阈值，可能为 None。
        """
        speaker_id = self._validate_id(speaker_id)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM profiles WHERE id=?", (speaker_id,)
            ).fetchone()
            gallery_threshold = _gallery_threshold(connection)
        if row is None:
            raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")
        return {
            "speaker_id": row["id"],
            "display_name": row["display_name"],
            "embedding": _blob_to_embedding(row["embedding"], self.embedding_dim),
            "threshold": row["threshold"],
            "gallery_threshold": gallery_threshold,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "metadata": self._check_profile(row),
        }

    def list_profiles(self) -> list[ProfileSummary]:
        """列出全部档案摘要（含注册样本条数），按创建时间和 id 排序喵。"""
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
                threshold=row["threshold"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                sample_count=int(row["sample_count"]),
                metadata=self._check_profile(row),
            )
            for row in rows
        ]

    def delete_profile(self, speaker_id: str) -> None:
        """删除指定档案；外键级联会一并清掉它的注册样本，不存在则报错喵。"""
        speaker_id = self._validate_id(speaker_id)
        with self._connection(write=True) as connection:
            cursor = connection.execute(
                "DELETE FROM profiles WHERE id=?", (speaker_id,)
            )
            if cursor.rowcount == 0:
                raise ProfileNotFoundError(f"说话人 {speaker_id} 不存在")

    def rename_profile(self, speaker_id: str, display_name: str) -> None:
        """修改档案显示名，空名称会拒绝，档案不存在则报错喵。"""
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
        """设置或清除单个档案的专属阈值，传 ``None`` 表示回退到库级阈值喵。"""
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
        """用留一法估计开放集判定阈值：每次把某个身份当成冒名者试探喵。

        每个说话人只算一次最难的试探（与其他任意档案的最高相似度），不管他
        注册了多少条录音。``apply=True`` 时把结果写入 metadata 表的
        ``match_threshold``，否则只计算不改库。
        """
        apply = boolean(apply, "apply")
        if not 0 <= minimum <= 1 or not 0 <= target_far <= 1:
            raise ValueError("minimum 与 target_far 必须在 0 到 1 之间")
        with self._connection(write=apply) as db:
            profiles = {}
            for row in db.execute("SELECT * FROM profiles"):
                self._check_profile(row)
                vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
                try:
                    profiles[row["id"]] = l2_normalize(vector)
                except ValueError:
                    continue  # 旧库里可能存着零向量原型，和 search() 一样跳过。
            if len(profiles) < 2:
                raise GalleryError("开放集校准需要至少两位不同的说话人提供有效声纹")

            def best_impostor(speaker: str, probe: np.ndarray) -> float:
                """返回试探向量与其他说话人原型的最高相似度（冒名得分）喵。"""
                # 精度与闭区间截断方式与 search() 保持一致，阈值才对得上。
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
                # 对每个说话人保留最像别人的那一条注册样本作为最难试探。
                hardest[speaker] = max(
                    hardest.get(speaker, -1.0), best_impostor(speaker, probe)
                )
            # 没有注册样本的档案就用它的原型自己当试探向量。
            for speaker in profiles.keys() - hardest.keys():
                hardest[speaker] = best_impostor(speaker, profiles[speaker])
            scores = sorted(hardest.values(), reverse=True)
            allowed = math.floor(target_far * len(scores))
            threshold = minimum
            if allowed < len(scores):
                # 判定用 >=，等于阈值的分数也会被接受，所以阈值要略高于预算外第一名。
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
        """删掉 metadata 里的库级校准阈值，让判定回退到配置默认值喵。"""
        with self._connection(write=True) as db:
            db.execute("DELETE FROM metadata WHERE key='match_threshold'")

    def search_snapshot(
        self, *, include_enrollments: bool = False
    ) -> GallerySearchSnapshot:
        """把当前全部原型与可选注册样本读成一份内存快照喵。

        用快照而不是逐次查库，是为了让一次识别里的多次比较基于同一份数据。
        旧库里未归一化或零向量原型会被跳过。
        """
        include_enrollments = boolean(include_enrollments, "include_enrollments")
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT id, display_name, embedding, threshold, metadata, dim,
                          model_id, model_sha256, ? AS gallery_threshold FROM profiles""",
                (_gallery_threshold(connection),),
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
            self._check_profile(row)
            vector = _blob_to_embedding(row["embedding"], self.embedding_dim)
            # 旧版本声纹库允许存在未归一化或零向量原型，这里逐条容错跳过。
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
            # 只保留仍然存在且向量合法的注册样本，孤儿记录直接忽略。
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
        """直接对当前库做一次相似度搜索，返回排序后的候选字典列表喵。"""
        return self.search_snapshot().search(embedding, top_k=top_k)


def profile_db_is_locked(path: Path | str, timeout: float = 0.0) -> bool:
    """检查是否有别的写入方正占着声纹库的写事务锁喵。

    会最多轮询 ``timeout`` 秒；能拿到并立刻回滚 ``BEGIN IMMEDIATE`` 就说明没锁。
    """
    target = _GalleryFile.bind(path)
    if target.identity is None:
        return False
    uri = target.path.as_uri() + "?mode=rw"
    end = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            target.checked()
            with closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as connection:
                target.checked()
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("ROLLBACK")
            return False
        except sqlite3.OperationalError:
            # 拿不到写锁就等 50 ms 再试，直到超过截止时间才算被占用。
            if time.monotonic() >= end:
                return True
            time.sleep(0.05)
