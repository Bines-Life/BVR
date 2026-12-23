"""Offline waveform diagnostics for a rendered project with aligned clean stems."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..audio import load_audio
from ..errors import AudioLoadError
from .separation import si_sdr


def _clear_references(scores: np.ndarray) -> np.ndarray:
    """Return one reference index per export, or -1 if its waveform is unclear."""
    best = scores.argmax(axis=0)
    ordered = np.sort(scores, axis=0)
    clear = ordered[-1] >= 0.0
    if len(ordered) > 1:
        clear &= ordered[-1] - ordered[-2] >= 3.0
    return np.where(clear, best, -1)


def _reference_energy_shares(
    refs: list[np.ndarray], stems: list[np.ndarray], window: int
) -> tuple[np.ndarray, np.ndarray]:
    assigned = np.zeros((len(refs), len(stems)))
    contested = np.zeros(len(refs))
    total = np.zeros(len(refs))
    for start in range(0, len(refs[0]), window):
        block = np.stack([v[start : start + window] for v in (*refs, *stems)]).astype(
            np.float64
        )
        block -= block.mean(axis=1, keepdims=True)
        energy = np.einsum("ij,ij->i", block, block)
        ref_energy, stem_energy = np.split(energy, [len(refs)])
        total += ref_energy
        if not stems:
            continue
        cross = block[: len(refs)] @ block[len(refs) :].T
        projected = cross**2 / np.maximum(ref_energy[:, None], 1e-20)
        error = np.maximum(stem_energy - projected, 0.0)
        scores = 10.0 * np.log10(np.maximum(projected / (error + 1e-10), 1e-12))
        clear = _clear_references(scores)

        # A clean but very quiet copy can outscore the primary output on SI-SDR.
        # Assign a window only once. Two comparable clean projections are contested.
        winners = projected.argmax(axis=1)
        indices = np.arange(len(refs))
        dominant = clear[winners] == indices
        if len(stems) > 1:
            close = projected > projected.max(axis=1, keepdims=True) / 10**0.3
            ties = (close & (clear == indices[:, None])).sum(axis=1) > 1
            contested[dominant & ties] += ref_energy[dominant & ties]
            dominant &= close.sum(axis=1) == 1
        kept = np.flatnonzero(dominant)
        assigned[kept, winners[kept]] += ref_energy[kept]
    if np.any(total <= 1e-10):
        raise ValueError("参考轨在评测窗内没有可用波形能量")
    return assigned / total[:, None], contested / total


def evaluate_project_stems(project: Path, references: list[Path]) -> dict:
    """Compare project speech WAVs to mixture-aligned references by file order."""
    if not references:
        raise ValueError("至少需要一条参考轨")
    timeline = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    if not isinstance(timeline, dict) or not isinstance(timeline.get("tracks"), list):
        raise AudioLoadError("工程的 timeline.json 缺少 tracks 列表")
    rate = 16000
    length = len(
        load_audio(
            project / timeline.get("master_file", "master.wav"), target_rate=rate
        ).samples
    )

    def aligned(path: Path) -> np.ndarray:
        audio = load_audio(path, target_rate=rate).samples
        # Converting durations between two sample rates may round by one sample.
        if abs(len(audio) - length) > 1:
            raise ValueError(f"音轨长度与母带不一致，请提供从零对齐的完整音轨：{path}")
        return np.pad(audio, (0, 1)) if len(audio) < length else audio[:length]

    refs = [aligned(path) for path in references]
    stems = []
    for tr in timeline["tracks"]:
        if not isinstance(tr, dict) or not tr.get("kind"):
            raise AudioLoadError("timeline.json 包含缺少 kind 的轨道")
        if tr["kind"] == "speech":
            if not isinstance(tr.get("file"), str):
                raise AudioLoadError("timeline.json 中的人声轨缺少 file")
            stems.append(aligned(project / tr["file"]))
    scores = np.asarray([[si_sdr(est, ref) for est in stems] for ref in refs])
    whole = _clear_references(scores)
    shares, contested = _reference_energy_shares(refs, stems, rate // 4)
    resolved = shares.sum(axis=1) + contested
    significant = shares >= 0.10
    return {
        "reference_count": len(refs),
        "speech_track_count": len(stems),
        "si_sdr_db": scores.tolist(),
        "whole_track_one_to_one": sorted(whole.tolist()) == list(range(len(refs))),
        "window_ms": 250,
        "reference_energy_share": shares.tolist(),
        "contested_energy_share": contested.tolist(),
        "unresolved_energy_share": np.maximum(0.0, 1.0 - resolved).tolist(),
        "split_references": np.flatnonzero(significant.sum(axis=1) >= 2).tolist(),
        "mixed_tracks": np.flatnonzero(significant.sum(axis=0) >= 2).tolist(),
        "no_clear_track_references": np.flatnonzero(resolved < 0.10).tolist(),
    }
