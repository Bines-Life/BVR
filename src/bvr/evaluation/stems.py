"""对已渲染工程做离线波形诊断，前提是有一组对齐的干净参考轨喵。

按整段 SI-SDR 和 250 ms 滑窗能量归属，判断参考说话人有没有被拆分、某条输出是不是混了多人。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .._paths import io_path
from ..audio import load_audio
from ..errors import AudioLoadError
from .separation import si_sdr


def _clear_references(scores: np.ndarray) -> np.ndarray:
    """按列（每条输出）挑出唯一清晰的参考轨下标，无法明确判定时记 -1 喵。

    `scores` 是 参考轨 × 输出 的分数矩阵；最佳分数至少 0 dB，且与第二名相差 3 dB 以上才算清晰。
    """
    best = scores.argmax(axis=0)
    ordered = np.sort(scores, axis=0)
    # 最佳分数 >= 0 dB 是“清晰”的门槛
    clear = ordered[-1] >= 0.0
    if len(ordered) > 1:
        # 与次佳差距不足 3 dB 视为模糊，避免在两个接近的参考之间瞎猜
        clear &= ordered[-1] - ordered[-2] >= 3.0
    return np.where(clear, best, -1)


def _reference_energy_shares(
    refs: list[np.ndarray], stems: list[np.ndarray], window: int
) -> tuple[np.ndarray, np.ndarray]:
    """按 `window` 大小的块统计每条参考轨的能量分别被哪些输出 track 接住喵。

    返回 `(shares, contested)`：`shares[i, j]` 是参考 i 落在输出 j 的能量占比，
    `contested[i]` 是参考 i 因多个输出势均力敌而无法归属的能量占比。
    """
    assigned = np.zeros((len(refs), len(stems)))
    contested = np.zeros(len(refs))
    total = np.zeros(len(refs))
    for start in range(0, len(refs[0]), window):
        block = np.stack([v[start : start + window] for v in (*refs, *stems)]).astype(
            np.float64
        )
        # 每行单独去均值，避免直流分量干扰能量投影
        block -= block.mean(axis=1, keepdims=True)
        energy = np.einsum("ij,ij->i", block, block)
        ref_energy, stem_energy = np.split(energy, [len(refs)])
        total += ref_energy
        if not stems:
            continue
        cross = block[: len(refs)] @ block[len(refs) :].T
        # projected 是参考轨方向上的投影能量，error 是没被解释的剩余能量
        projected = cross**2 / np.maximum(ref_energy[:, None], 1e-20)
        error = np.maximum(stem_energy - projected, 0.0)
        # 换成 dB 得到每块“投影 vs 残差”的 SI-SDR；1e-20 / 1e-10 / 1e-12 都是防除零下限
        scores = 10.0 * np.log10(np.maximum(projected / (error + 1e-10), 1e-12))
        clear = _clear_references(scores)

        # 安静但干净的副本在 SI-SDR 上可能反超主输出，所以每个块只归属一次；
        # 两个投影能量相当的干净候选就算“有争议”。
        winners = projected.argmax(axis=1)
        indices = np.arange(len(refs))
        dominant = clear[winners] == indices
        if len(stems) > 1:
            # 10**0.3 ≈ 2，投影能量差距不到 3 dB 就当作接近
            close = projected > projected.max(axis=1, keepdims=True) / 10**0.3
            ties = (close & (clear == indices[:, None])).sum(axis=1) > 1
            contested[dominant & ties] += ref_energy[dominant & ties]
            dominant &= close.sum(axis=1) == 1
        kept = np.flatnonzero(dominant)
        assigned[kept, winners[kept]] += ref_energy[kept]
    # 整条参考轨都没有能量说明窗口内压根没波形，无法诊断
    if np.any(total <= 1e-10):
        raise ValueError("参考轨在评测窗内没有可用波形能量")
    return assigned / total[:, None], contested / total


def evaluate_project_stems(project: Path, references: list[Path]) -> dict:
    """按文件顺序把工程里的人声 WAV 与和母带对齐的参考轨逐条对比，返回诊断 dict 喵。

    `project` 是含 `timeline.json` 的工程目录；参考轨必须与母带从零对齐、长度一致。
    返回值包含 SI-SDR 矩阵、整轨一对一是否成立、能量归属占比、被拆分的参考和混轨。
    """
    if not references:
        raise ValueError("至少需要一条参考轨")
    project = io_path(project)
    timeline = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    if not isinstance(timeline, dict) or not isinstance(timeline.get("tracks"), list):
        raise AudioLoadError("工程的 timeline.json 缺少 tracks 列表")
    # 诊断固定按 16 kHz 计算，窗口大小才能统一成 250 ms
    rate = 16000
    length = len(
        load_audio(
            project / timeline.get("master_file", "master.wav"), target_rate=rate
        ).samples
    )

    def aligned(path: Path) -> np.ndarray:
        """加载音轨并裁/补到母带长度，误差超过 1 个样本就报错喵。"""
        audio = load_audio(path, target_rate=rate).samples
        # 两个采样率之间换算时长可能带来一个样本的舍入误差，只容许 1 个样本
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
    # 250 ms 一块，窗口大小是采样率的 1/4
    shares, contested = _reference_energy_shares(refs, stems, rate // 4)
    # resolved 是能明确归属的能量占比，剩下的就是 unresolved
    resolved = shares.sum(axis=1) + contested
    significant = shares >= 0.10
    return {
        "reference_count": len(refs),
        "speech_track_count": len(stems),
        "si_sdr_db": scores.tolist(),
        # 整轨层面每条输出都清晰对应唯一参考，且覆盖了全部参考
        "whole_track_one_to_one": sorted(whole.tolist()) == list(range(len(refs))),
        "window_ms": 250,
        "reference_energy_share": shares.tolist(),
        "contested_energy_share": contested.tolist(),
        "unresolved_energy_share": np.maximum(0.0, 1.0 - resolved).tolist(),
        # 一条参考的能量明显落在 >= 2 条输出上 → 被拆分
        "split_references": np.flatnonzero(significant.sum(axis=1) >= 2).tolist(),
        # 一条输出承接了 >= 2 条参考的能量 → 混轨
        "mixed_tracks": np.flatnonzero(significant.sum(axis=0) >= 2).tolist(),
        # 能明确归属的能量不到 10% → 没有清晰对应轨
        "no_clear_track_references": np.flatnonzero(resolved < 0.10).tolist(),
    }
