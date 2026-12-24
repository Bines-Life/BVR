"""对弱伴奏、清唱、短暂音乐和重复对白的配对对照测试喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as libri_cases
from scored_dialogue import score_mixtures
from song_sources import prepare
from stereo_dialogue import RATE

from bvr.audio import load_audio


def cases(sources, songs, fetch=False, *, singing_controls=False):
    """以 3mix-05 为底构造各种弱音乐/清唱/立体声对照；开启 singing_controls 时换成真实歌手喵。"""
    _, _, refs = next(v for v in libri_cases(sources, fetch) if v[0] == "3mix-05")
    prepare(songs, download=fetch)
    n = len(refs[0])

    def stem(name):
        """取 hdemucs 分出来的某个 stem，跳过开头 1 秒后截到混音长度喵。"""
        z = load_audio(songs / f"hdemucs_{name}_segment.wav", target_rate=RATE).samples
        return z[RATE : RATE + n]

    singer = stem("vocals")
    band = stem("drums") + stem("bass") + stem("other")

    def at_level(z, relative, mixture):
        """按混音能量的 relative 倍来缩放 z，使干扰源响度可控喵。"""
        return z * (relative * np.linalg.norm(mixture) / np.linalg.norm(z))

    mix = sum(refs)
    a, b, c = refs
    if singing_controls:
        from song_sources import FALCON
        from sung_dialogue import recorded_stems

        falcon, _ = recorded_stems(songs / FALCON)
        falcon = falcon[:n]
        if len(falcon) != n or np.linalg.norm(falcon) < 1e-8:
            raise ValueError("Missing vocal excerpt")
        result = []
        for song_name, vox in (("nightowl", singer), ("falcon", falcon)):
            # 两位歌手的对照：清唱、加一人朗读、替换三个人中的任意一位、以及三人底下的轻声演唱喵。
            result.append((song_name + "-solo", at_level(vox, 1.0, a), []))
            result.append((song_name + "-one-spoken", a + at_level(vox, 0.70, a), [a]))
            for i, z in enumerate(refs):
                talkers = [y for j, y in enumerate(refs) if i != j]
                result.append(
                    (
                        f"{song_name}-replaces-{i + 1}",
                        sum(talkers) + at_level(vox, 1.0, z),
                        talkers,
                    )
                )
            result.append(
                (song_name + "-under-three", mix + at_level(vox, 0.12, mix), refs)
            )
        return result
    # 默认对照：弱伴奏、短伴奏、宽立体声、不同声像、双单声道、清唱、轻声歌手和重复对话喵。
    weak = at_level(band, 0.05, mix)
    brief = at_level(band, 0.65, mix).copy()
    brief[: n // 2] = 0
    brief[n // 2 + RATE // 3 :] = 0
    return [
        ("three-dry", mix, refs),
        ("two-no-third", a + b, [a, b]),
        ("one-no-partners", c, [c]),
        ("three-faint-band", mix + weak, refs),
        ("three-brief-band", mix + brief, refs),
        ("three-wide-band", np.column_stack([mix + band, mix - band]), refs),
        (
            "three-distinct-positions",
            np.column_stack([1.35 * a + 0.4 * b + c, 0.65 * a + 1.6 * b + c]),
            refs,
        ),
        ("three-dual-mono", np.column_stack([mix, mix]), refs),
        ("one-a-cappella", a + at_level(singer, 0.65, a), [a]),
        ("two-quiet-singer", a + b + at_level(singer, 0.09, a + b), [a, b]),
        ("two-backing-song", a + b + at_level(band + singer, 0.68, a + b), [a, b]),
        ("three-repeat", np.tile(mix, 3), [np.tile(z, 3) for z in refs]),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "songs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--singing-controls",
        action="store_true",
        help="substitute either of two real isolated singers",
    )
    args = p.parse_args()
    score_mixtures(
        cases(
            args.sources, args.songs, args.fetch, singing_controls=args.singing_controls
        ),
        args.output,
        args.models_dir,
    )
