"""用一段独立录制的闯入声，回放真实已被接受的话轮结尾，看会不会误处理喵。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from mandarin_fragments import check_sources
from mandarin_soundtracks import _utterance
from mandarin_sung_roles import READERS, SINGERS, media

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import soundtrack_repair
from bvr.decomposer.cinematic_singer import _estimates
from bvr.decomposer.soundtrack_completion import complete_owned_turn
from bvr.models.manifest import CINEMATIC_MODEL
from bvr.separation.cinematic import CinematicSeparator


def intruders(sources):
    """产出可作为“闯入声”的素材：两位预留朗读者、以及歌手的歌声和念白喵。"""
    check_sources(sources, False, READERS)
    for _, reader, _ in READERS[::2]:
        yield reader, _utterance(sources / (reader + ".wav"))
    for singer, sung_hash, spoken_hash in SINGERS:
        yield (
            singer + "-sung",
            media(sources, singer + "_1_01", "Wavfile", sung_hash, False)[:, 1],
        )
        yield (
            singer + "-spoken",
            media(
                sources, singer + "_1_lyrics", "LyricsWav", spoken_hash, False
            ).reshape(-1),
        )


def arrangements(sources):
    """为每个闯入声生成七种放置方式（替换/重叠、早中晚、整段/半段、满幅/一半），再给伴奏床三档增益喵。"""
    for name, wave in intruders(sources):
        # (模式, 起点比例, 终点比例, 相对幅度)：覆盖整段、后半段、前半段、中间段等位置喵。
        for mode, first, last, gain in (
            ("replace", 0, 1, 1),
            ("overlap", 0, 1, 1),
            ("late-overlap", 0.5, 1, 1),
            ("late-quiet-overlap", 0.5, 1, 0.5),
            ("early-overlap", 0, 0.5, 1),
            ("early-quiet-overlap", 0, 0.5, 0.5),
            ("middle-overlap", 0.25, 0.75, 1),
        ):
            yield name, wave, mode, first, last, gain
    for singer, digest, _ in SINGERS:
        wave = media(sources, singer + "_1_01", "Wavfile", digest, False)[:, 0]
        # 伴奏床取 -6/-12/-18 dB 三档幅度，模拟轻声的乐器干扰喵。
        for db in (-6, -12, -18):
            yield singer + "-backing", wave, f"bed{db}", 0, 1, 10 ** (db / 20)


def challenge(engine, state, guide, sources, span, owner, unperturbed=None):
    """在给定区间里逐个注入闯入声，验证能量守恒并回归出目标/闯入/伴奏三个增益喵。"""
    mix, tracks, background, confirmed, segments, blocked = state
    rate = engine.sample_rate
    lo, hi = (round(s * rate) for s in span)
    old = guide[lo:hi]
    # 混音减去电影人声 guide 近似当作伴奏，用来模拟“替换”时的近似扣除喵。
    bed = mix[lo:hi] - old
    report = {}
    for name, utterance, mode, first, last, scale in arrangements(sources):
        interval = slice(int(first * len(old)), int(last * len(old)))
        n = interval.stop - interval.start
        # 混音前先挑出一段最响的连续片段，与后面的提取无关；目标轨和两个参考锚点都保持不动喵。
        clip = max(
            (
                utterance[k : k + n]
                for k in range(0, len(utterance) - n + 1, rate // 20)
            ),
            key=np.linalg.norm,
        )
        src = np.zeros_like(old)
        src[interval] = clip * (
            scale * np.linalg.norm(old[interval]) / max(1e-10, np.linalg.norm(clip))
        )
        # 两侧加 8 ms（不超过半段）淡入淡出；replace 模式下把原来的目标内容衰减淡出喵。
        ramp = min(round(0.008 * rate), n // 2)
        fade = np.ones(n, np.float32)
        fade[:ramp] = np.linspace(0, 1, ramp)
        fade[-ramp:] = fade[:ramp][::-1]
        src[interval] *= fade
        target = old.copy()
        if mode == "replace":
            target[interval] *= 1 - fade
        change = src + (target - old)
        mx, bg = mix.copy(), background.copy()
        mx[lo:hi] += change
        bg[lo:hi] += change
        new, left, edits = complete_owned_turn(
            engine, mx, tracks, bg, confirmed, segments, blocked
        )
        delta = new[owner].audio[lo:hi] - tracks[owner].audio[lo:hi]
        # 补全后主轨的增量必须严格等于背景的减少量，守恒校验不过就该炸喵。
        np.testing.assert_allclose(delta, (bg - left)[lo:hi], atol=2e-7, rtol=0)
        gains = np.linalg.lstsq(
            np.stack((target, src, bed), 1)[interval], delta[interval], rcond=None
        )[0]
        row = {
            "edits": edits,
            "target": float(gains[0]),
            "intruder": float(gains[1]),
            "bed": float(gains[2]),
        }
        if unperturbed is not None and mode.startswith("bed"):
            # 在这种短窗里，连独立插入的轻声乐器都可能和原导出相关，所以额外报告变化量喵。
            diff = delta - unperturbed[lo:hi]
            row["paired_intruder"] = float(
                np.linalg.lstsq(
                    np.stack((target, src, bed), 1)[interval],
                    diff[interval],
                    rcond=None,
                )[0][1]
            )
        report[name + ":" + mode] = row
        print(name, mode, row, flush=True)
    return report


def main():
    """先真实跑一次分解并截获唯一一次话轮补全，再用各组闯入声发起挑战并写报告喵。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original", type=Path)
    ap.add_argument(
        "sources", type=Path, help="verified recordings from mandarin_sung_roles.py"
    )
    ap.add_argument("report", type=Path)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument(
        "--window",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="whole challenge window in seconds, including any rejected suffix",
    )
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    if args.report.exists():
        ap.error("use a new report file")
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False, num_threads=args.threads, recover_dialogue_gaps=True
        ),
        models_dir=args.models_dir,
    )
    snapshots = []

    def record(e, *args):
        """包装 complete_owned_turn，只记录真正发生了编辑的那次调用及其参数快照喵。"""
        results = complete_owned_turn(e, *args)
        if results[2]:
            owners = [
                i for i, (a, b) in enumerate(zip(args[1], results[0])) if a is not b
            ]
            snapshots.append((args, results[2], owners, args[2] - results[1]))
        return results

    with (
        TemporaryDirectory() as tmp,
        patch.object(soundtrack_repair, "complete_owned_turn", record),
    ):
        engine.decompose(args.original, Path(tmp))
    # 只允许恰好发生一次“补全区间 + 主人权”，不然实验前提就不成立喵。
    if len(snapshots) != 1 or any(len(x) != 1 for x in snapshots[0][1:3]):
        ap.error("expected a project with exactly one completed span and owner")
    state, [span], [owner], unperturbed = snapshots[0]
    if args.window is not None:
        if (
            not 0
            <= args.window[0]
            <= span[0]
            < span[1]
            <= args.window[1]
            <= len(state[0]) / engine.sample_rate
        ):
            ap.error("the challenge window must contain the accepted span")
        span = args.window
    # 电影人声模型只提供一个电平参考和“替换”用的近似扣除，它的输出绝不会被当作修复证据喵。
    guide, _ = _estimates(
        CinematicSeparator(args.models_dir / CINEMATIC_MODEL.filename),
        state[0],
        engine.sample_rate,
    )
    report = challenge(engine, state, guide, args.sources, span, owner, unperturbed)
    args.report.write_text(json.dumps(report, indent=2) + chr(10))


if __name__ == "__main__":
    main()
