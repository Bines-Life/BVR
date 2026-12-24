"""普通话话轮结尾的受控场景：接独立语音、竞争人声还是音乐床，结尾该归谁喵。"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mandarin_extra_pairs import EXTRA_PAIRS, EXTRA_SOURCES
from mandarin_fragments import check_sources
from mandarin_soundtracks import PAIRS, RATE, _read, _utterance, active

from bvr.decomposer.soundtrack_completion import complete_owned_turn
from bvr.decomposer.types import _SpeechCandidate


def level(x, rms):
    """把整段 x 的 RMS 缩放到目标 rms，静音段用 1e-8 防止除零喵。"""
    return x * (rms / max(1e-8, np.sqrt(np.mean(x * x))))


def voiced(x, size):
    """从 x 里挑出活跃帧最多、长度恰为 size 的一段；不够长就补零喵。"""
    if len(x) < size:
        return np.pad(x, (0, size - len(x)))
    return max(
        (x[k : k + size] for k in range(0, len(x) - size + 1, RATE // 10)),
        key=lambda z: active(z).sum(),
    )


def scenes(root):
    """为每对素材构造六种结尾：原人续说、认识的人、陌生人、歌声、静音和重叠竞争喵。"""
    check_sources(root / "aishell", False)
    check_sources(root / "aishell", False, EXTRA_SOURCES)
    pairs = PAIRS + EXTRA_PAIRS
    # readers 是真正要考的那句，cues 是前文提示句，两者都只取活跃段喵。
    readers = [_utterance(root / "aishell" / (v[1] + ".wav")) for v in pairs]
    cues = [_utterance(root / "aishell" / (v[2] + ".wav")) for v in pairs]
    r = RATE
    for i, (name, _, _, music, digest) in enumerate(pairs):
        file = root / (music + ".wav")
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("wrong music recording: " + music)
        bed, singer = _read(file).T
        # 先固定此前所有音频。缺掉的 320 ms 是话轮密集短语的结尾，选材只看干净朗读录音，不碰任何分离器喵。
        turn = level(voiced(readers[i], round(1.8 * r)), 0.075)
        size = round(0.32 * r)
        # start/end 是话轮区间，cut 是最后 320 ms 的起点，所有变体只在这段做手脚喵。
        start = 8 * r
        end = start + len(turn)
        cut = end - size
        length = end + 3 * r
        known = readers[(i + 1) % len(pairs)]
        other = readers[(i + 3) % len(pairs)]
        stranger = level(voiced(other, size), 0.075)
        insert = level(voiced(known, size), 0.075)
        sing = level(voiced(singer, size), 0.075)
        zero = np.zeros(size, np.float32)
        # 六种变体全部使用同一前文，只有末尾 320 ms 的 tail/rival 组合不同喵。
        for variant, tail, rival in [
            ("same", turn[-size:], zero),
            ("known", zero, insert),
            ("stranger", zero, stranger),
            ("singing", zero, sing),
            ("silence", zero, zero),
            ("overlap", turn[-size:], 0.8 * stranger),
        ]:
            refs = np.zeros((4, length), "float32")
            refs[0, start:end] = turn
            refs[0, cut:end] = tail
            refs[1, cut:end] = rival
            refs[2] = level(np.resize(bed, length), 0.035)
            for j, at in [(i + 1, r), (i + 2, 4 * r)]:
                refs[3, at : at + 2 * r] = level(
                    voiced(cues[j % len(pairs)], 2 * r), 0.075
                )
            yield name + "-" + variant, refs, start, cut, end


def upstream(refs, start, cut, end):
    """模拟一次已经有两条 clip 的上一轮分离结果；音轨声称拥有的区间里还混着伴奏喵。"""
    r = RATE
    # 两个 clip：开头 0.6 秒和结尾 0.58 秒，中间那段没被分离出来，需要后续补全喵。
    clips = (
        (start / r, (start + round(0.6 * r)) / r),
        ((cut - round(0.58 * r)) / r, cut / r),
    )

    def track(y, regions):
        """只保留 regions 区间内的波形，把其余部分清零后包成候选语音轨喵。"""
        z = np.zeros_like(y)
        for a, b in regions:
            z[round(a * r) : round(b * r)] = y[round(a * r) : round(b * r)]
        return _SpeechCandidate(
            z, tuple((a, b, 0.9) for a, b in regions), np.zeros(1), 0.9, ()
        )

    # 模拟上一轮保留了两个 clip 却丢掉了尾部；主轨音频里还混着一点原伴奏喵。
    tracks = [
        track(0.85 * refs[0] + 0.10 * refs[2], clips),
        track(refs[3], [(1, 3)]),
        track(refs[3], [(4, 6)]),
    ]
    segment = SimpleNamespace(start=start / r, end=end / r, speaker=0)
    return tracks, list(clips), [segment]


def probe(engine, sources, selected=()):
    """逐场景跑话轮补全并校验“背景少掉的量 == 主轨补上的量”，再按参考分解尾部增益喵。"""
    report = {}
    for name, refs, start, cut, end in scenes(sources):
        if selected and name not in selected:
            continue
        mix = refs.sum(0)
        tracks, confirmed, segments = upstream(refs, start, cut, end)
        # 背景 = 混音减去上一轮的所有轨道；补全后两者之差必须完全来自尾部搬动，守恒不能破喵。
        bg = mix - sum(t.audio for t in tracks)
        out, remaining, edits = complete_owned_turn(
            engine, mix, tracks, bg, confirmed, segments
        )
        move = out[0].audio - tracks[0].audio
        sl = slice(cut, end)
        assert np.max(abs((bg - remaining) - move)) < 1e-6
        # 把搬来的尾部投影到前三条参考轨（原句、竞争声、伴奏）上，看它主要来自谁喵。
        gains = np.linalg.lstsq(refs[:3, sl].T, move[sl], rcond=None)[0]
        report[name] = {
            "tail_gains": gains.tolist(),
            "edits": edits,
            "tail_rms": float(np.linalg.norm(move[sl]) / np.sqrt(end - cut)),
        }
        print(name, report[name], flush=True)
    return report


if __name__ == "__main__":
    from bvr import Decomposer, DecompositionConfig

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--models-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("use a new output file")
    engine = Decomposer(
        DecompositionConfig(num_threads=2, auto_download=False),
        models_dir=args.models_dir,
    )
    args.output.write_text(json.dumps(probe(engine, args.sources), indent=2) + "\n")
