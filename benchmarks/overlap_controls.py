"""只改变“谁在发声”，绝不把答案提前递给 BVR 喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures
from song_sources import prepare
from stereo_dialogue import RATE

from bvr.audio import load_audio


def cases(sources, songs, fetch):
    """以 3mix-09 的三条参考轨为底，造出少一人、轻声、回声、换成歌手和轮流说话等对照喵。"""
    _, _, refs = next(
        row for row in recipes(sources, fetch, batch="next") if row[0] == "3mix-09"
    )
    prepare(songs, download=fetch)
    a, b, c = refs
    n = len(b)
    # 取出独立的干歌声轨，截到混音长度并缩放到 b 的能量水平，用来冒充第二个人喵。
    singer = load_audio(songs / "hdemucs_vocals_segment.wav", target_rate=RATE).samples[
        :n
    ]
    if np.linalg.norm(singer) < 1e-8:
        raise ValueError("Missing isolated singer")
    singer = np.pad(singer, (0, n - len(singer)))
    singer = singer * (np.linalg.norm(b) / np.linalg.norm(singer))
    yield "without-second", a + c, [a, c]
    yield "second-alone", b, [b]
    # 给第二个人加 180 ms、0.30 倍的延迟回声，看会不会误多出一轨喵。
    echoed = b + np.pad(0.30 * b, (round(0.18 * RATE), 0))[:n]
    yield "second-with-echo", echoed, [echoed]
    yield "quieter-second", a + 0.65 * b + c, [a, 0.65 * b, c]
    yield "singer-instead-of-second", a + singer + c, [a, c]
    # 三位朗读者依次各说一段，首尾相接不重叠喵。
    turns = [np.pad(z, (i * n, (2 - i) * n)) for i, z in enumerate(refs)]
    yield "same-three-in-turns", sum(turns), turns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "songs", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--models-dir", type=Path)
    args = parser.parse_args()
    score_mixtures(
        cases(args.sources, args.songs, args.fetch), args.output, args.models_dir
    )
