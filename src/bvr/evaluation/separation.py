"""分离质量指标，以及 LibriMix 与分离清单的加载逻辑喵。"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .._paths import io_path, raw_path
from ..audio import load_audio
from .models import (
    SeparationCase,
    SeparationCaseResult,
    SeparationReport,
)


def si_sdr(estimate: np.ndarray, reference: np.ndarray, *, eps: float = 1e-10) -> float:
    """计算一对估计/参考波形的 scale-invariant SDR（dB）喵。

    先把两条信号去均值、补到等长，再把估计投影到参考方向上，比值结果裁剪到 [-60, 60] dB。
    `eps` 是防止除零的数值下限。
    """
    target = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimated = np.asarray(estimate, dtype=np.float64).reshape(-1)
    length = max(len(target), len(estimated))
    # 短的那条尾部补零，长度差不会影响投影结果
    if len(target) < length:
        target = np.pad(target, (0, length - len(target)))
    if len(estimated) < length:
        estimated = np.pad(estimated, (0, length - len(estimated)))
    target = target - np.mean(target)
    estimated = estimated - np.mean(estimated)
    target_energy = float(np.dot(target, target))
    # 参考几乎是静音时无法定义 SI-SDR，按约定返回下限 -60 dB
    if target_energy <= eps:
        return -60.0
    # alpha 是最优缩放系数，projected 是估计在参考方向上的投影
    alpha = float(np.dot(estimated, target) / (target_energy + eps))
    projected = alpha * target
    noise = estimated - projected
    ratio = float(np.dot(projected, projected) / (np.dot(noise, noise) + eps))
    return float(np.clip(10.0 * np.log10(max(ratio, 1e-12)), -60.0, 60.0))


def _optional_audio_metrics(
    estimate: np.ndarray, reference: np.ndarray, sample_rate: int
) -> tuple[float | None, float | None]:
    """尽量计算 PESQ 和 STOI，依赖缺失或条件不满足时对应项返回 None 喵。

    只支持 8000/16000 Hz，且样本不足 0.25 秒时两个指标都不算；波形先裁剪到 [-1, 1]。
    """
    est = np.clip(np.asarray(estimate, dtype=np.float32), -1.0, 1.0)
    ref = np.clip(np.asarray(reference, dtype=np.float32), -1.0, 1.0)
    pesq_value = None
    stoi_value = None
    # 16k 用 wide-band，8k 用 narrow-band；过短信号 PESQ 会直接报错
    if sample_rate in {8000, 16000} and len(est) >= int(sample_rate * 0.25):
        try:
            from pesq import pesq

            mode = "wb" if sample_rate == 16000 else "nb"
            pesq_value = float(pesq(sample_rate, ref, est, mode))
        except Exception:  # noqa: BLE001 - optional metric must not abort evaluation
            pesq_value = None
        try:
            from pystoi import stoi

            stoi_value = float(stoi(ref, est, sample_rate, extended=False))
        except Exception:  # noqa: BLE001 - optional metric must not abort evaluation
            stoi_value = None
    return pesq_value, stoi_value


def permutation_metrics(
    mixture: np.ndarray,
    estimates: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
    *,
    sample_rate: int = 16000,
    compute_audio_metrics: bool = True,
) -> tuple[float, float, float, float | None, float | None, tuple[int, ...]]:
    """返回系统 SI-SDR 均值、混合基线、SI-SDRi、PESQ/STOI 均值以及最优分配 `assignment` 喵。

    估计轨不够时用零信号补足，多了也参与匹配；PESQ/STOI 可用 `compute_audio_metrics` 关掉。
    """
    if not references:
        raise ValueError("至少需要一条参考轨")
    target_count = len(references)
    available = list(estimates)
    # 一个估计都没给：塞一条全零轨，让指标老老实实算成很惨的值
    if not available:
        available = [np.zeros_like(references[0], dtype=np.float32)]
    length = max(
        [len(mixture)]
        + [len(item) for item in references]
        + [len(item) for item in available]
    )

    def padded(item: np.ndarray) -> np.ndarray:
        """把单条波形展平并补齐/截断到统一 `length` 喵。"""
        array = np.asarray(item, dtype=np.float32).reshape(-1)
        if len(array) < length:
            array = np.pad(array, (0, length - len(array)))
        return array[:length]

    mix = padded(mixture)
    refs = [padded(item) for item in references]
    ests = [padded(item) for item in available]
    # 估计轨少于参考轨时补零轨，保证代价矩阵是方匹配问题
    if len(ests) < target_count:
        ests.extend(
            np.zeros(length, dtype=np.float32) for _ in range(target_count - len(ests))
        )
    # 一对的 SI-SDR 与其他配对无关，先算一遍即可；五六人长录音评测就靠这个省时间喵。
    scores = np.array([[si_sdr(est, ref) for est in ests] for ref in refs])
    rows, slots = linear_sum_assignment(scores, maximize=True)
    system_score = float(np.mean(scores[rows, slots]))
    assignment = tuple(map(int, slots))
    # 基线：不分离，直接把混合当估计去和每条参考比
    baseline = float(np.mean([si_sdr(mix, ref) for ref in refs]))
    pesq_values, stoi_values = [], []
    # PESQ/STOI 开销不小，只在需要时对已分配的配对逐条算
    if compute_audio_metrics:
        for index, source in enumerate(assignment):
            pesq_value, stoi_value = _optional_audio_metrics(
                ests[source], refs[index], sample_rate
            )
            if pesq_value is not None:
                pesq_values.append(pesq_value)
            if stoi_value is not None:
                stoi_values.append(stoi_value)
    pesq_mean = float(np.mean(pesq_values)) if pesq_values else None
    stoi_mean = float(np.mean(stoi_values)) if stoi_values else None
    return (
        system_score,
        baseline,
        system_score - baseline,
        pesq_mean,
        stoi_mean,
        tuple(assignment),
    )


def projection_cross_talk_db(
    estimates: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
    assignment: Sequence[int],
    *,
    eps: float = 1e-10,
) -> tuple[float | None, ...]:
    """估计每条已分配轨道里混进了多少其他参考说话人的声音，返回每轨的串音比（dB）喵。

    把分配到的估计投影到所有干净参考轨张成的子空间上：落在自己那条参考轨上的能量算目标，
    落在其他参考方向上的能量算串音。非参考成分故意不计入，所以这个指标衡量的是说话人串音，
    而不是整体分离质量。参考轨不足两条或 `assignment` 为空时对应位置返回 None。
    """
    if len(references) < 2 or not assignment:
        return tuple(None for _ in assignment)
    length = max(
        [len(item) for item in estimates] + [len(item) for item in references] + [0]
    )
    if length == 0:
        return tuple(None for _ in assignment)

    def padded(item: np.ndarray) -> np.ndarray:
        """展平、补零到统一 `length` 并去均值，长度为 0 时返回空数组喵。"""
        vector = np.asarray(item, dtype=np.float64).reshape(-1)
        if len(vector) < length:
            vector = np.pad(vector, (0, length - len(vector)))
        vector = vector[:length]
        return vector - float(np.mean(vector))

    # 每列是一条去均值后的参考轨，后面用最小二乘求投影系数
    reference_matrix = np.stack([padded(item) for item in references], axis=1)
    values: list[float | None] = []
    for reference_index, estimate_index in enumerate(assignment):
        # 下标越界或负数说明这条配对无效，直接记 None
        if (
            reference_index >= len(references)
            or estimate_index < 0
            or estimate_index >= len(estimates)
        ):
            values.append(None)
            continue
        estimate = padded(estimates[estimate_index])
        # 把估计分解到参考子空间：coefficients 是各参考轨的权重
        coefficients, *_ = np.linalg.lstsq(reference_matrix, estimate, rcond=None)
        target_component = (
            coefficients[reference_index] * reference_matrix[:, reference_index]
        )
        # 子空间重构减去目标分量，剩下的就是其他说话人的泄漏
        residual_component = reference_matrix @ coefficients - target_component
        target_energy = float(np.dot(target_component, target_component))
        other_energy = float(np.dot(residual_component, residual_component))
        # 目标和泄漏都近乎为零时比值没有意义，按下限 -60 dB 处理
        if target_energy <= eps and other_energy <= eps:
            values.append(-60.0)
            continue
        ratio = max(other_energy, eps) / max(target_energy, eps)
        values.append(float(np.clip(10.0 * np.log10(ratio), -60.0, 60.0)))
    return tuple(values)


def load_separation_manifest(
    path: Path | str, *, limit: int | None = None
) -> list[SeparationCase]:
    """读取 JSON Lines 格式的分离清单，返回 `SeparationCase` 列表喵。

    空行和 `#` 开头的行跳过；每行至少要带 `mixture` 和非空的 `references`，
    `limit` 限制读取条数，没有有效条目时抛 `ValueError`。
    """
    manifest = io_path(raw_path(path))
    cases: list[SeparationCase] = []
    for line_number, raw in enumerate(
        manifest.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        row = json.loads(raw)
        references = row.get("references") or []
        if not isinstance(references, list) or not references:
            raise ValueError(f"第 {line_number} 行缺少 references")
        cases.append(
            SeparationCase(
                # 没写 id 就用行号兜一个，保证 case_id 非空
                case_id=str(row.get("id") or f"case-{line_number}"),
                mixture=Path(row["mixture"]),
                references=tuple(Path(item) for item in references),
                overlap_ratio=row.get("overlap_ratio"),
                snr_db=row.get("snr_db"),
                metadata=row.get("metadata") or {},
            )
        )
        if limit is not None and len(cases) >= limit:
            break
    if not cases:
        raise ValueError("分离清单没有有效条目")
    return cases


def librimix_manifest(
    root: Path | str,
    *,
    subset: str = "test",
    mode: str = "min",
    sample_rate: int = 16000,
    limit: int | None = None,
) -> list[SeparationCase]:
    """自动识别标准 LibriMix / SparseLibriMix 的目录结构并生成样本列表喵。

    依次尝试几种常见排布（`wav16k/min/test`、`min/test` 等），优先用 `mix_both`，
    其次 `mix_clean`，参考轨取 `s1/s2/s3`。只保留三路参考都齐全的 mixture；
    `limit` 给定时按等间隔抽样而不是取前 N 条。
    """
    root = io_path(raw_path(root))
    # 候选目录按常见程度排序，第一个存在的就采用
    candidates = [
        root / f"wav{sample_rate // 1000}k" / mode / subset,
        root / f"wav{sample_rate // 1000}k" / subset / mode,
        root / mode / subset,
        root / subset / mode,
        root / subset,
    ]
    for candidate in candidates:
        # subset、mode 也可以包含多级目录。只有存在的候选布局才能遍历 ..。
        try:
            directory = io_path(candidate)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if directory.is_dir():
            break
    else:
        raise ValueError(f"未找到 LibriMix 目录：{root}")
    mixture_dir = next(
        (
            directory / name
            for name in ("mix_both", "mix_clean")
            if (directory / name).is_dir()
        ),
        None,
    )
    if mixture_dir is None:
        raise ValueError(f"未找到 mix_both 或 mix_clean：{directory}")
    stem_dirs = [
        directory / name for name in ("s1", "s2", "s3") if (directory / name).is_dir()
    ]
    if not stem_dirs:
        raise ValueError(f"未找到 s1/s2/s3 参考轨：{directory}")
    cases = []
    for mixture in sorted(mixture_dir.glob("*.wav")):
        refs = [
            stem / mixture.name for stem in stem_dirs if (stem / mixture.name).is_file()
        ]
        # 参考轨数量和 stem_dirs 对不上说明有文件缺失，整条样本丢弃
        if len(refs) != len(stem_dirs):
            continue
        cases.append(
            SeparationCase(
                case_id=mixture.stem,
                mixture=mixture,
                references=tuple(refs),
                metadata={"dataset": "LibriMix", "mode": mode, "subset": subset},
            )
        )
    if not cases:
        raise ValueError("LibriMix 目录没有完整 mixture/reference 配对")
    if limit is not None and 0 < limit < len(cases):
        # 等间隔抽样，比只取前 limit 条更能覆盖整个 subset
        indices: np.ndarray = np.linspace(0, len(cases) - 1, num=limit, dtype=int)
        cases = [cases[int(index)] for index in indices]
    return cases


def evaluate_separation(
    cases: Sequence[SeparationCase],
    extractor: Callable[[SeparationCase], Sequence[np.ndarray]],
    *,
    sample_rate: int = 16000,
    compute_audio_metrics: bool = True,
) -> SeparationReport:
    """逐条样本跑 `extractor` 做分离并汇总成 `SeparationReport` 喵。

    音频统一重采样到 `sample_rate`；PESQ/STOI 是可选指标，不可用时均值记 None。
    """
    results = []
    for case in cases:
        mixture = load_audio(case.mixture, target_rate=sample_rate).samples
        references = [
            load_audio(path, target_rate=sample_rate).samples
            for path in case.references
        ]
        estimates = [np.asarray(item, dtype=np.float32) for item in extractor(case)]
        system, baseline, improvement, pesq, stoi, assignment = permutation_metrics(
            mixture,
            estimates,
            references,
            sample_rate=sample_rate,
            compute_audio_metrics=compute_audio_metrics,
        )
        # 串音只和最优分配有关，逐轨算完再取均值与最差值
        cross_talk = projection_cross_talk_db(estimates, references, assignment)
        cross_talk_values = [value for value in cross_talk if value is not None]
        results.append(
            SeparationCaseResult(
                case_id=case.case_id,
                reference_count=len(references),
                estimate_count=len(estimates),
                si_sdr=system,
                baseline_si_sdr=baseline,
                si_sdri=improvement,
                pesq=pesq,
                stoi=stoi,
                assignment=assignment,
                cross_talk_db=(
                    float(np.mean(cross_talk_values)) if cross_talk_values else None
                ),
                max_cross_talk_db=(
                    float(max(cross_talk_values)) if cross_talk_values else None
                ),
            )
        )
    pesq_values = [item.pesq for item in results if item.pesq is not None]
    stoi_values = [item.stoi for item in results if item.stoi is not None]
    cross_talk_means = [
        item.cross_talk_db for item in results if item.cross_talk_db is not None
    ]
    cross_talk_worst = [
        item.max_cross_talk_db for item in results if item.max_cross_talk_db is not None
    ]
    return SeparationReport(
        cases=tuple(results),
        mean_si_sdr=float(np.mean([item.si_sdr for item in results])),
        mean_baseline_si_sdr=float(np.mean([item.baseline_si_sdr for item in results])),
        mean_si_sdri=float(np.mean([item.si_sdri for item in results])),
        mean_pesq=float(np.mean(pesq_values)) if pesq_values else None,
        mean_stoi=float(np.mean(stoi_values)) if stoi_values else None,
        mean_cross_talk_db=(
            float(np.mean(cross_talk_means)) if cross_talk_means else None
        ),
        worst_cross_talk_db=(
            float(max(cross_talk_worst)) if cross_talk_worst else None
        ),
    )
