"""给 Libri2Mix / Libri3Mix 的 clean、min 测试配方里固定行打分喵，每批行号都提前定好。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import soundfile as sf
from scored_dialogue import score_mixtures
from stereo_sources import fetch_files

# 钉死 LibriMix 仓库提交号和配方 CSV 的哈希，防止上游改动让行号错位喵。
REVISION = "b898ca375c03e4039cdb3dbe3dd485aad58ec7d1"
RECIPES = {
    2: "e3d4dc64a03fbbb00ba807a821df2994dbc0c3a9c6fe6a176cfa14949bd8624e",
    3: "83c7e053c6741b2d6268a4b03ca8344c5a23c51ea5560450baeed574fd59cbb8",
}


# 每批 = (起始行下标, 结束行下标, 配套的素材清单文件名)，行号互不重叠方便做 holdout 喵。
_BATCHES = {
    "first": (0, 5, "librimix_sources.json"),
    "next": (5, 15, "librimix_next_sources.json"),
    "holdout": (15, 25, "librimix_holdout_sources.json"),
    "26-35": (25, 35, "librimix_26_35_sources.json"),
    "36-45": (35, 45, "librimix_36_45_sources.json"),
    "46-55": (45, 55, "librimix_46_55_sources.json"),
    "61-70": (60, 70, "librimix_61_70_sources.json"),
    "56-60": (55, 60, "librimix_56_60_sources.json"),
}


def cases(root, fetch, *, batch="first"):
    """按批读取素材和配方，校验哈希后产出 (用例名, 混音, 参考轨) 喵。

    2mix 的前两行还会额外产出一个单人对照用例；所有参考轨按配方里的增益缩放喵。
    """
    start, stop, name = _BATCHES[batch]
    manifest = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    sources = {k + ".flac": v for k, v in manifest.items()}
    if fetch:
        fetch_files(root, sources)
    # 素材逐条校验哈希，没斜杠老板家的文件被动过手脚喵。
    for name, (_, checksum) in sources.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Invalid LibriSpeech sample: {name}")
    for count, digest in RECIPES.items():
        path = root / f"libri{count}mix_test-clean.csv"
        if fetch and not path.exists():
            # 没现成配方就从固定提交的 GitHub Raw 地址拉一份并校验喵。
            url = f"https://raw.githubusercontent.com/JorisCos/LibriMix/{REVISION}/metadata/Libri{count}Mix/{path.name}"
            with urlopen(url, timeout=30) as f:
                payload = f.read()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected recipe: {path.name}")
            path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid manifest: {path}")
        with path.open(newline="") as f:
            # islice 取 [start, stop) 行，起始行号按 1 起计，所以 j 从 start+1 开始编喵。
            for j, row in enumerate(islice(csv.DictReader(f), start, stop), start + 1):
                refs = []
                for i in range(1, count + 1):
                    src = Path(row[f"source_{i}_path"]).name
                    if src not in sources:
                        raise ValueError(f"Unpinned audio: {src}")
                    x, rate = sf.read(root / src, dtype="float32")
                    if rate != 16000 or x.ndim != 1:
                        raise ValueError(f"Expected mono 16 kHz: {src}")
                    refs.append(x * float(row[f"source_{i}_gain"]))
                # 截到最短那条的长度，让混音和参考轨严格等长喵。
                n = min(map(len, refs))
                refs = [z[:n] for z in refs]
                yield f"{count}mix-{j:02}", sum(refs), refs
                # 2mix 的前两行额外给一个单人对照，检验模型不会凭空多拆出人来喵。
                if count == 2 and j in (start + 1, start + 2):
                    yield f"single-{j:02}", refs[0], refs[:1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models-dir", type=Path)
    p.add_argument(
        "--seconds", type=float, help="score a fixed prefix of each recipe in seconds"
    )
    batches = p.add_mutually_exclusive_group()
    batches.add_argument("--batch", choices=tuple(_BATCHES), help="fixed recipe range")
    batches.add_argument(
        "--next-ten",
        action="store_const",
        const="next",
        dest="batch",
        help="use test recipes 6–15 and two single controls",
    )
    batches.add_argument(
        "--holdout",
        action="store_const",
        const="holdout",
        dest="batch",
        help="use test recipes 16–25 and two single controls",
    )
    p.set_defaults(batch="first")
    args = p.parse_args()
    scenes = cases(args.sources, args.fetch, batch=args.batch)
    if args.seconds is not None:
        # --seconds 会把混音和参考轨统一截成固定时长前缀，用来测短音频行为喵。
        if not 0 < args.seconds < float("inf") or round(16000 * args.seconds) < 1:
            p.error("--seconds must cover at least one sample")
        stop = round(16000 * args.seconds)
        scenes = (
            (name, x[:stop], [v[:stop] for v in refs]) for name, x, refs in scenes
        )
    score_mixtures(
        scenes,
        args.output,
        args.models_dir,
    )
