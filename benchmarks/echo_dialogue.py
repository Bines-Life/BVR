"""给未知人数的语音测试加上共享或各自的回声，再补一个真实录制的 VOiCES 房间喵。"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from activity_scenes import activity_cases
from echo_scenes import cases, challenge_cases, unseen_cases
from scored_dialogue import score_mixtures
from stereo_dialogue import RATE
from stereo_sources import verify

from bvr.audio import load_audio

# 固定的一条 torchaudio VOiCES 房间脉冲响应，连同校验值一起钉死，免得换文件喵。
RIR_URL = "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav"
RIR_SHA = "fb3b9f78a7861badba4c4a74dc75398bfc8d4cc0c30cacf4381715a28b0bbcf2"


def room_kernel(path, fetch):
    """读取或下载房间脉冲响应，只保留 1.01~1.30 秒那段主反射并做单位能量归一化喵。"""
    if not path.is_file() and fetch:
        with urlopen(RIR_URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != RIR_SHA:
            raise ValueError("unexpected room fixture checksum")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != RIR_SHA:
        raise ValueError(
            "use --fetch-room to fetch the pinned torchaudio VOiCES fixture"
        )
    # 只截主反射这一段，前面的直达声和末尾拖尾都不要，卷积出来的回声才干净喵。
    rir = load_audio(path).samples[round(1.01 * RATE) : round(1.30 * RATE)]
    return rir / np.linalg.norm(rir)


def main():
    """校验素材、准备房间卷积核，再按开关选择场景集合并跑打分喵。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("room", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch-room", action="store_true")
    p.add_argument("--cases", nargs="+")
    p.add_argument(
        "--challenge",
        action="store_true",
        help="test quiet voices, a changing path and a recorded room plus delay",
    )
    p.add_argument(
        "--unseen",
        action="store_true",
        help="use three reserved speakers on five frozen scenes",
    )
    p.add_argument(
        "--activity-holdout",
        action="store_true",
        help="score short overlap, same-reader double takes and room controls",
    )
    args = p.parse_args()
    # 三种特殊场景互斥，一次只能选一个，免得用户以为能一起跑喵。
    if sum((args.challenge, args.unseen, args.activity_holdout)) > 1:
        p.error("choose one scene set")
    # 用哪套 holdout 集合，其余集合就要放出来当正常候选，别把测试集泄进校准集。
    verify(
        args.sources,
        mono_holdout=not (args.unseen or args.activity_holdout),
        echo_holdout=args.unseen,
        activity_holdout=args.activity_holdout,
    )
    rir = room_kernel(args.room, args.fetch_room)
    # 按优先级依次挑场景函数，没选特殊场景就用默认的 cases 喵。
    scene_set = (
        activity_cases
        if args.activity_holdout
        else unseen_cases
        if args.unseen
        else challenge_cases
        if args.challenge
        else cases
    )
    score_mixtures(
        scene_set(args.sources, rir), args.output, args.models_dir, args.cases
    )


if __name__ == "__main__":
    main()
