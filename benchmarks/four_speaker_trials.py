"""取材 LibriMix 测试集做独立四人混音，再附一个五人反例喵，人数别被糊弄过去。"""

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def cases(root, fetch=False):
    """三组四人混音（连续与中途插话两种）外加一个五人版本，输出 (名字, 混音, 参考轨) 喵。"""
    rows = {key: refs for key, _, refs in recipes(root, fetch, batch="61-70")}
    # 三个配对各自内部读者不重复：61+62、63+64、65+66；
    # 行号、增益和时间点在给输出打分之前就已经固定，不会按结果调参喵。
    for row in (61, 63, 65):
        refs = rows[f"3mix-{row}"]
        extra = rows[f"3mix-{row + 1}"]
        n = min(4 * 16000, *(len(y) for y in [*refs, *extra]))
        base = [y[:n] for y in refs]
        norm = np.linalg.norm(base[0])
        # 新读者截到同样长度，并缩放到和 base 第一条一样的能量水平喵。
        d, e = [y[:n] * (norm / np.linalg.norm(y[:n])) for y in extra[:2]]
        t = np.arange(n) / 16000
        # 居中的 1 秒插话窗，前后各 20 ms 淡入淡出喵。
        gate = np.clip((0.5 - np.abs(t - n / 32000)) / 0.02, 0, 1).astype("float32")
        for label, other in (
            ("continuous", [0.8 * d]),
            ("interjection", [0.65 * d * gate]),
        ):
            targets = [*base, *other]
            yield f"{row}-{label}", sum(targets), targets
        if row == 65:
            # 只在最后一行加第五个人，作为未知人数下“多出来一个”的反例喵。
            targets = [*base, 0.8 * d, 0.65 * e]
            yield "65-fifth-reader", sum(targets), targets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
