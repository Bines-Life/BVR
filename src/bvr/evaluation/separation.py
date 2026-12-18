"""Separation quality metrics and LibriMix/manifest loading."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from itertools import permutations
from pathlib import Path

import numpy as np

from ..audio import load_audio
from .models import (
    SeparationCase,
    SeparationCaseResult,
    SeparationReport,
)


def si_sdr(estimate: np.ndarray, reference: np.ndarray, *, eps: float = 1e-10) -> float:
    """Scale-invariant SDR in dB for one estimate/reference pair."""
    target = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimated = np.asarray(estimate, dtype=np.float64).reshape(-1)
    length = max(len(target), len(estimated))
    if len(target) < length:
        target = np.pad(target, (0, length - len(target)))
    if len(estimated) < length:
        estimated = np.pad(estimated, (0, length - len(estimated)))
    target = target - np.mean(target)
    estimated = estimated - np.mean(estimated)
    target_energy = float(np.dot(target, target))
    if target_energy <= eps:
        return -60.0
    alpha = float(np.dot(estimated, target) / (target_energy + eps))
    projected = alpha * target
    noise = estimated - projected
    ratio = float(np.dot(projected, projected) / (np.dot(noise, noise) + eps))
    return float(np.clip(10.0 * np.log10(max(ratio, 1e-12)), -60.0, 60.0))


def _optional_audio_metrics(
    estimate: np.ndarray, reference: np.ndarray, sample_rate: int
) -> tuple[float | None, float | None]:
    est = np.clip(np.asarray(estimate, dtype=np.float32), -1.0, 1.0)
    ref = np.clip(np.asarray(reference, dtype=np.float32), -1.0, 1.0)
    pesq_value = None
    stoi_value = None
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
    """Return system SI-SDR, mixture baseline, SI-SDRi, PESQ/STOI, and assignment."""
    if not references:
        raise ValueError("至少需要一条参考轨")
    target_count = len(references)
    available = list(estimates)
    if not available:
        available = [np.zeros_like(references[0], dtype=np.float32)]
    length = max(
        [len(mixture)]
        + [len(item) for item in references]
        + [len(item) for item in available]
    )

    def padded(item: np.ndarray) -> np.ndarray:
        array = np.asarray(item, dtype=np.float32).reshape(-1)
        if len(array) < length:
            array = np.pad(array, (0, length - len(array)))
        return array[:length]

    mix = padded(mixture)
    refs = [padded(item) for item in references]
    ests = [padded(item) for item in available]
    if len(ests) < target_count:
        ests.extend(
            np.zeros(length, dtype=np.float32) for _ in range(target_count - len(ests))
        )
    assignments = permutations(range(len(ests)), target_count)
    best = None
    for assignment in assignments:
        scores = [
            si_sdr(ests[source], refs[index]) for index, source in enumerate(assignment)
        ]
        mean_score = float(np.mean(scores))
        if best is None or mean_score > best[0]:
            best = (mean_score, assignment)
    assert best is not None
    system_score, assignment = best
    baseline = float(np.mean([si_sdr(mix, ref) for ref in refs]))
    pesq_values, stoi_values = [], []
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
    """Estimate leakage from other reference speakers in each assigned track.

    The assigned estimate is projected onto the subspace spanned by all clean
    reference tracks. Energy on the assigned reference is treated as target
    signal; energy on the remaining reference directions is treated as
    cross-talk. Non-reference artifacts are intentionally excluded so this
    metric measures speaker leakage rather than general separation quality.
    """
    if len(references) < 2 or not assignment:
        return tuple(None for _ in assignment)
    length = max(
        [len(item) for item in estimates] + [len(item) for item in references] + [0]
    )
    if length == 0:
        return tuple(None for _ in assignment)

    def padded(item: np.ndarray) -> np.ndarray:
        vector = np.asarray(item, dtype=np.float64).reshape(-1)
        if len(vector) < length:
            vector = np.pad(vector, (0, length - len(vector)))
        vector = vector[:length]
        return vector - float(np.mean(vector))

    reference_matrix = np.stack([padded(item) for item in references], axis=1)
    values: list[float | None] = []
    for reference_index, estimate_index in enumerate(assignment):
        if (
            reference_index >= len(references)
            or estimate_index < 0
            or estimate_index >= len(estimates)
        ):
            values.append(None)
            continue
        estimate = padded(estimates[estimate_index])
        coefficients, *_ = np.linalg.lstsq(reference_matrix, estimate, rcond=None)
        target_component = (
            coefficients[reference_index] * reference_matrix[:, reference_index]
        )
        residual_component = reference_matrix @ coefficients - target_component
        target_energy = float(np.dot(target_component, target_component))
        other_energy = float(np.dot(residual_component, residual_component))
        if target_energy <= eps and other_energy <= eps:
            values.append(-60.0)
            continue
        ratio = max(other_energy, eps) / max(target_energy, eps)
        values.append(float(np.clip(10.0 * np.log10(ratio), -60.0, 60.0)))
    return tuple(values)


def load_separation_manifest(
    path: Path | str, *, limit: int | None = None
) -> list[SeparationCase]:
    manifest = Path(path)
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
    """Discover standard LibriMix / SparseLibriMix directory layouts."""
    root = Path(root)
    candidates = [
        root / f"wav{sample_rate // 1000}k" / mode / subset,
        root / f"wav{sample_rate // 1000}k" / subset / mode,
        root / mode / subset,
        root / subset / mode,
        root / subset,
    ]
    directory = next((item for item in candidates if item.is_dir()), None)
    if directory is None:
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
