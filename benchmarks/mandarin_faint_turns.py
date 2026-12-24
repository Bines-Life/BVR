"""用普通话对白加音乐铺底、再配不完整输入片段，压测本地修复逻辑喵。

每条用例都把同一个词换成「同一个人 / 换人 / 唱腔 / 停顿」四种来源，本喵才不承认这是作弊。
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mandarin_fragments import check_sources
from mandarin_soundtracks import PAIRS, RATE, _read, _utterance

from bvr.decomposer.music_first_activity import _fit_music_stems
from bvr.decomposer.soundtrack_faint import restore_faint_turns
from bvr.decomposer.types import _SpeechCandidate


def cases(root):
    """按变体生成混合用例：yield 用例名、三条参考音轨、词区间和对白区间喵。"""
    check_sources(root / "aishell", False)
    # 先把两句对白拉到同一个 RMS，音量差不能变成分类线索。
    gain = lambda z, amp: z * (amp / max(1.0e-8, np.sqrt(np.mean(z * z))))
    for i, (case, utterance, _, singer, digest) in enumerate(PAIRS):
        a = gain(_utterance(root / "aishell" / (utterance + ".wav")), 0.075)
        other = gain(
            _utterance(root / "aishell" / (PAIRS[(i + 1) % len(PAIRS)][1] + ".wav")),
            0.075,
        )
        # 录音先按 sha256 对一遍，别拿错文件还怪修复逻辑。
        path = root / (singer + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong recording: {path}")
        backing, karaoke = _read(path).T
        # 对白占中间 2.5 秒，前后各空 2 秒；词窗取对白正中 0.44 秒。
        n = min(len(a), round(2.5 * RATE))
        start = 2 * RATE
        length = start + n + 2 * RATE
        middle = n // 2
        word = slice(
            start + middle - round(0.22 * RATE), start + middle + round(0.22 * RATE)
        )
        size = word.stop - word.start
        # 同一个词窗分别塞入：原说话人、换人、唱腔、纯静音。
        for role, insert in [
            ("same", a[middle - size // 2 : middle + size // 2]),
            ("different", other[RATE : RATE + size]),
            ("sung", gain(karaoke[RATE : RATE + size], 0.075)),
            ("pause", np.zeros(size)),
        ]:
            refs = np.zeros((3, length), np.float32)
            refs[0, start : start + n] = a[:n]
            refs[1] = gain(np.resize(backing, length), 0.07)
            # 先挖空词窗，再把替身放到 0 号轨，其余变体一律进 2 号轨，方便逐轨对增益。
            refs[0, word] = 0
            refs[0 if role == "same" else 2, word] = insert
            yield case + "-" + role, refs, word, (start, start + n)
            # 只有原声变体派生出两个更弱的对照，专门探 faint 阈值。
            if role == "same":
                for scale, tag in [(0.1, "soft"), (0.01, "thin")]:
                    quiet = refs.copy()
                    quiet[1] *= scale
                    yield case + "-" + tag, quiet, word, (start, start + n)
                    yield (
                        case + "-" + tag + "-complete",
                        quiet,
                        word,
                        (start, start + n),
                    )


def probe(engine, root, *, selected=None):
    """逐条用例跑一遍 `restore_faint_turns`，返回每个变体的量化指标喵。"""
    rows = {}
    for name, refs, word, (lo, hi) in cases(root):
        if selected is not None and name not in selected:
            continue
        # 引擎只看混合信号，参考轨留着事后算增益。
        mix = refs.sum(0)
        fitted = _fit_music_stems(mix, *engine._music.separate(mix, RATE))
        assert fitted is not None
        voice = fitted[0]
        # 两个 0.44 秒片段夹在对白首尾，中间那段词窗故意不归任何人管。
        clips = [
            ((lo + round(0.15 * RATE)) / RATE, (lo + round(0.59 * RATE)) / RATE, 0.9),
            ((hi - round(0.57 * RATE)) / RATE, (hi - round(0.13 * RATE)) / RATE, 0.9),
        ]
        # `-complete` 对照把词窗原本的对白补回去，其余变体只留分离出的 `voice`。
        old = np.zeros_like(mix)
        for a, b, _ in clips:
            sub = slice(round(a * RATE), round(b * RATE))
            old[sub] = refs[0, sub] if name.endswith("-complete") else 0.65 * voice[sub]
        t = _SpeechCandidate(old, tuple(clips), np.zeros(1), 0.9, ())
        state = SimpleNamespace(vocal_music_intervals=(), unclassified_intervals=())
        raw = [SimpleNamespace(start=lo / RATE, end=hi / RATE, speaker=0)]
        # 上游 diarizer 故意把两段合并成一轮，就算中间被打断也一样；
        # 参考轨里也固定了「本来就完整」的对照，修复阶段拿不到任何说话人线索。
        new, edits = restore_faint_turns(
            engine, state, mix, [t], (raw, raw), np.zeros_like(mix)
        )
        delta = new[0].audio - old
        # 已归属的片段单独打分，故意空着的间隙另算。杂鱼主人别把两件事混在一起算喵。
        owned = old != 0
        fit = lambda sl, data=refs, change=delta: np.linalg.lstsq(
            data[:, sl].T, change[sl], rcond=None
        )[0]
        inside = fit(owned)
        rows[name] = {
            "edited": bool(edits),
            "added_spoken": float(inside[0]),
            "added_backing": float(inside[1]),
            "backing_to_spoken_added_rms": float(
                np.linalg.norm(inside[1] * refs[1, owned])
                / max(1e-10, np.linalg.norm(inside[0] * refs[0, owned]))
            ),
            "gap_intruder": float(fit(word)[2]),
            "unowned_peak": float(np.max(abs(delta[~owned]))),
            "change_relative": float(
                np.linalg.norm(delta) / max(1e-8, np.linalg.norm(old))
            ),
        }
        print(name, rows[name], flush=True)
    return rows


if __name__ == "__main__":
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("use a new output file")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=args.models_dir,
    )
    args.output.write_text(json.dumps(probe(engine, args.sources), indent=2) + "\n")
