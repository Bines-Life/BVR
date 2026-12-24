"""互相独立的读者组：覆盖回声、2~6 人同时说话以及中途换人，专门测未知人数喵。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scored_dialogue import score_mixtures
from stereo_sources import fetch_files

# 两组互不相交的真实读者；fifth_speaker_trials.py 的校准用例既不用这些读者也不用这些句子喵。
GROUPS = {
    "a": (
        "1089-134686-0000",
        "1221-135766-0005",
        "1284-1180-0030",
        "1320-122617-0016",
        "260-123288-0005",
        "4446-2271-0016",
    ),
    "b": (
        "4507-16021-0025",
        "4992-41797-0009",
        "5105-28233-0005",
        "5683-32866-0004",
        "672-122797-0022",
        "6930-75918-0005",
    ),
}


def cases(root: Path, fetch: bool = False):
    """校验并读取两组读者素材，生成单回声、2~6 人同时、短插话、换人和长时等用例喵。

    每个用例产出 (用例名, 混音, 参考轨列表) 供打分函数消费喵。
    """
    specs = {
        key: v
        for f in Path(__file__).parent.glob("librimix*source*.json")
        for key, v in json.loads(f.read_text(encoding="utf-8")).items()
    }
    files = {name + ".flac": specs[name] for names in GROUPS.values() for name in names}
    if fetch:
        fetch_files(root, files)
    for f, (_, digest) in files.items():
        if hashlib.sha256((root / f).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source: {f}")
    rate = 16000
    for group, names in GROUPS.items():
        raw = []
        for k, name in enumerate(names):
            audio, sr = sf.read(root / (name + ".flac"), dtype="float32")
            if sr != rate or audio.ndim != 1 or len(audio) < 9 * rate:
                raise ValueError(
                    f"Expected at least nine seconds of mono 16 kHz speech: {name}"
                )
            # 每条素材至少 9 秒、16 kHz 单声道，截前 9 秒并按序递减增益做 RMS 归一化喵。
            audio = audio[: 9 * rate]
            raw.append(audio * ((0.07 - 0.005 * k) / np.sqrt(np.mean(audio**2))))
        # 下面的场景用 4 秒窗口；brief/switch 是 20 ms 的渐变窗，模拟短插话和中途换人喵。
        short = [v[: 4 * rate] for v in raw]
        t = np.arange(4 * rate) / rate
        brief = np.clip((0.55 - abs(t - 2)) / 0.02, 0, 1).astype("float32")
        switch = np.clip((t - 2) / 0.02, 0, 1).astype("float32")
        delay = round(0.055 * rate)
        # 回声 = 原声加 55 ms 后延迟的 0.45 倍拷贝喵。
        echo = short[0] + 0.45 * np.pad(short[0], (delay, 0))[: len(t)]
        for label, refs in [
            ("single-echo", [echo]),
            *[(f"{n}-full", short[:n]) for n in (2, 3, 4, 5, 6)],
            ("5-brief", [*short[:4], brief * short[4]]),
            ("5-handoff", [*short[:3], (1 - switch) * short[3], switch * short[4]]),
            ("5-long", raw[:5]),
        ]:
            yield f"{group}-{label}", sum(refs), refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--refine-crowded-speech", action="store_true")
    args = parser.parse_args()
    score_mixtures(
        cases(args.sources, args.fetch),
        args.output,
        args.models_dir,
        refine_crowded_speech=args.refine_crowded_speech,
    )
