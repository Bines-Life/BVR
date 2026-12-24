"""对齐的句尾场景：歌手接着唱、换人回答，或者只剩伴奏喵。"""

from pathlib import Path

import numpy as np
from mandarin_fragments import check_sources
from mandarin_interjections import SOURCES, WORDS, word_cases
from mandarin_soundtracks import RATE, _read


def endings(root: Path):
    """为每个控制用例造四种结尾：歌手续唱、原读者回来、新读者回答、纯伴奏喵。

    产出 (用例名, 参考数组, 起点采样, 终点采样)，常数区间的采样点用来对齐比较喵。
    """
    check_sources(root, False, SOURCES)
    # 从原始录音里把两个预留词的首音节切出来当下一个人要回答的内容喵。
    readers = [
        _read(root / (row[2] + ".wav"))[round(a * RATE) : round(b * RATE)].copy()
        for row, (a, b) in zip(WORDS, [(2.45, 2.72), (0.40, 0.66)], strict=True)
    ]
    for name, refs, _, _ in word_cases(root):
        if not name.endswith("control"):
            continue
        # 名字是否以 innovate 开头决定用哪一位读者的首音节喵。
        who = int(name.startswith("innovate"))
        end = np.flatnonzero(abs(refs[1]) > 0.0001)[-1] + 1
        lo = end - round(0.47 * RATE)
        hi = lo + len(readers[who])
        sl = slice(lo, hi)
        yield name + "-continued", refs, lo, hi
        for label, q in [
            ("return", readers[who]),
            ("new", readers[1 - who]),
            ("band", np.zeros_like(readers[who])),
        ]:
            test = refs.copy()
            # 把原来那轨从 lo 往后清掉，再在 refs[0] 上放新的结尾内容喵。
            test[1, lo:] = 0
            q = q.copy()
            ramp = np.linspace(0, 1, round(0.008 * RATE))
            q[: len(ramp)] *= ramp
            q[-len(ramp) :] *= ramp[::-1]
            # 按原结尾这一段（refs[1] 的 lo~hi）的 RMS 给新内容定增益，保证响度可比喵。
            if np.any(q):
                q *= np.sqrt(np.mean(refs[1, sl] ** 2) / np.mean(q * q))
            test[0, lo : lo + len(q)] = q
            yield name + "-" + label, test, lo, lo + len(q)


def main():
    """逐个结尾场景跑分解并记录打分和唱尾元数据，最后汇总成 scores.json 喵。"""
    import argparse
    import json

    from mandarin_soundtracks import score

    from bvr import Decomposer, DecompositionConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        # 输出目录非空就拒绝，省得覆盖上一次的结果喵。
        parser.error("use an empty output directory")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, refs, start, end in endings(args.sources):
        dest = args.output / name
        tl = engine.decompose((refs.sum(0), RATE), dest)
        rows[name] = score(dest, refs, start, np.arange(end - start))
        # 顺带记下时间线里的句尾处理元数据，方便回查唱尾是怎么判断的喵。
        rows[name]["sung_tails"] = tl.metadata["soundtrack_sung_tails"]
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
