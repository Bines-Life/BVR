"""说话人聚类与原型匹配返回的结果类型喵。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeakerClusteringResult:
    """未关联注册身份、仅凭 segment embedding 聚类得到的结果喵。

    `labels` 与输入样本一一对应且已重排成 `0..num_speakers-1`；`centroids` 为各簇中心；
    `silhouette` 是最终划分的加权轮廓分，`selection_score` 是加完复杂度惩罚后的选型得分；
    `point_silhouettes` 是逐点分量，`candidate_scores` 记录 `(人数, 选型得分)`；
    `estimated` 表示人数是算法估计的，`method` 记录实际使用的方法名；
    `eigengap`、`alternative_scores`、`candidate_speaker_counts` 只在谱模式下填充。
    """

    labels: tuple[int, ...]
    centroids: tuple[np.ndarray, ...]
    num_speakers: int
    silhouette: float
    selection_score: float
    point_silhouettes: tuple[float, ...]
    candidate_scores: tuple[tuple[int, float], ...]
    estimated: bool
    method: str
    eigengap: float | None = None
    alternative_scores: tuple[tuple[str, float], ...] = ()
    candidate_speaker_counts: tuple[int, ...] = ()

    def summary(self) -> dict[str, object]:
        """把结果整理成可 JSON 序列化的摘要字典喵；浮点数统一四舍五入到 6 位小数。"""
        return {
            "num_speakers": self.num_speakers,
            "silhouette": round(float(self.silhouette), 6),
            "selection_score": round(float(self.selection_score), 6),
            "candidate_scores": [
                {
                    "speakers": int(count),
                    "selection_score": round(float(score), 6),
                }
                for count, score in self.candidate_scores
            ],
            "estimated": self.estimated,
            "method": self.method,
            "eigengap": (
                round(float(self.eigengap), 6) if self.eigengap is not None else None
            ),
            "alternative_scores": [
                {"method": name, "silhouette": round(float(score), 6)}
                for name, score in self.alternative_scores
            ],
            "candidate_speaker_counts": list(self.candidate_speaker_counts),
        }


@dataclass(frozen=True)
class PrototypeMatch:
    """单个 embedding 对匿名原型的匹配结果：最佳原型及亚军相似度喵。

    只有单个原型时 `competitor_index`、`competitor_similarity`、`margin` 为 `None`。
    """

    index: int
    similarity: float
    competitor_index: int | None
    competitor_similarity: float | None
    margin: float | None
