"""离线渲染 A/B 候选，完全不碰库里装好的 BVR 默认行为喵。

做法是临时替换 `service.repair_soundtrack`，在正式修复结果上再叠一层残差复制候选来对比。
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from residual_copy_mask import copy_estimate, verify_copy

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import service
from bvr.decomposer.soundtrack_completion import _gaps
from bvr.decomposer.soundtrack_faint import _matched_lane
from bvr.decomposer.soundtrack_gaps import diarized_segments
from bvr.decomposer.soundtrack_repair import repair_soundtrack


def probe(engine, mix, owner, bg, bounds, anchors, index):
    """对指定 anchor 试算复制估计并过一遍 `verify_copy`，不成立就返回 None 喵。"""
    rate = engine.sample_rate
    interval = lambda span: slice(*(round(t * rate) for t in span))
    sl = interval(anchors[index])
    d, b = owner[sl], bg[sl]
    z = copy_estimate(d, b)
    if z is None:
        return None
    a, h = bounds
    # 上下各扩 2.5 秒做上下文，但不许越出给定边界。
    pad = min(2.5, h - a)
    lo, hi = max(0, round((a - pad) * rate)), min(len(mix), round((h + pad) * rate))
    # 扩窗之后 anchor 坐标整体左移 `lo`。
    refs = [slice(interval(t).start - lo, interval(t).stop - lo) for t in anchors]
    lanes = []
    # 两个分离器都得在场，缺一个就放弃这次候选。
    for model in (engine._pair_separator, engine._wideband):
        if model is None:
            return None
        lane = _matched_lane(model.separate(mix[lo:hi]), owner[lo:hi], refs)
        if lane is None:
            return None
        lanes.append(lane[refs[index]])
    # 其余 anchor 的已所有权音频，当作「不是串音」的对照。
    other = np.concatenate(
        [owner[interval(t)] for i, t in enumerate(anchors) if i != index]
    )
    return verify_copy(engine, d, b, z, lanes, other)


def preview(engine, mix, tracks, bg, *, challenge=None):
    """把验证通过的片段从背景搬进说话人轨，返回新音轨、剩余背景和改动列表喵。"""
    state = engine._music_first_state
    edits = []
    # 只有一条轨、状态缺失、关卡没开或没跑 diarizer 时，原样还回去。
    if (
        len(tracks) < 2
        or state is None
        or not state.soundtrack_faint_turns
        or engine._diarizer is None
    ):
        return tracks, bg, edits
    rate = engine.sample_rate
    # 用 `soundtrack_completion._gaps` 找可补的缺口，和线上判定保持一致。
    groups = _gaps(
        tracks,
        state.soundtrack_faint_turns,
        diarized_segments(engine, mix),
        (*state.vocal_music_intervals, *state.unclassified_intervals),
        len(mix) / rate,
    )
    out = list(tracks)
    left = bg
    for i, a, h, anchors, _ in groups:
        for j, (s, e) in enumerate(anchors):
            if any(min(e, q["end"]) > max(s, q["start"]) for q in edits):
                continue
            z = probe(engine, mix, tracks[i].audio, bg, (a, h), anchors, j)
            if challenge is not None:
                challenge(engine, mix, tracks[i].audio, bg, (a, h), anchors, j, z)
            if z is None:
                continue
            sl = slice(round(s * rate), round(e * rate))
            if not edits:
                left = bg.copy()
            if out[i] is tracks[i]:
                out[i] = replace(tracks[i], audio=tracks[i].audio.copy())
            out[i].audio[sl] += z
            left[sl] -= z
            edits.append({"candidate_index": i, "start": s, "end": e})
    return out, left, edits


def main():
    """在真实分解流程里挂上残留拷贝预览，跑完后把被改动的区间写进时间线元数据喵。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--threads", default=3, type=int)
    ap.add_argument(
        "--challenge-sources",
        type=Path,
        help="同时用独立的普通话、歌声与伴奏测试候选（需本地影视对白模型）",
    )
    args = ap.parse_args()
    if args.output.exists():
        ap.error("use a new output directory")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=args.threads),
        models_dir=args.models_dir,
    )
    moves = []
    challenge = None
    if args.challenge_sources:
        from residual_copy_challenges import CopyChallenges

        challenge = CopyChallenges(args.challenge_sources, args.models_dir, probe)

    def hooked(engine, mix, candidates, residual):
        """替换 service.repair_soundtrack：先正常修复，再过一遍实验性拷贝预览并累计改动记录喵。"""
        tracks, bg = repair_soundtrack(engine, mix, candidates, residual)
        out, left, edits = preview(engine, mix, tracks, bg, challenge=challenge)
        moves.extend(edits)
        return out, left

    with patch.object(service, "repair_soundtrack", hooked):
        engine.decompose(args.input, args.output)
    name = "experimental_residual_copy_preview"
    f = args.output / "timeline.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    data["metadata"][name] = {
        "experimental": True,
        "intervals": moves,
        "models_checked": [
            "convtasnet-libri2mix-16k",
            "convtasnet-libri3mix-16k",
            engine.config.voiceprint_model,
        ]
        if moves
        else [],
    }
    f.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(data["metadata"][name], ensure_ascii=False))
    if challenge is not None:
        (args.output / "copy-challenges.json").write_text(
            json.dumps(challenge.rows, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
