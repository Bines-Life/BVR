"""用未知说话人数跑 BVR，每个用例只把 mix.wav 喂进去喵，杂鱼主人可不许偷看参考轨。"""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def setup(models, threads):
    """工作进程初始化：建一个不联网下载模型的 Decomposer 并限制 torch 线程数喵。"""
    import torch

    from bvr import Decomposer, DecompositionConfig

    global engine
    torch.set_num_threads(threads)
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=threads), models_dir=models
    )


def separate(job):
    """处理一个用例：已有同配置结果就复用缓存，否则在临时目录里运行完后原子改名到目标目录喵。"""
    source, out, settings = job
    stamp = {**settings, "mix_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    if out.exists():
        # 已有输出但配置或输入哈希变了，说明不是同一次实验，直接报错让用户换目录。
        if json.loads((out / "run.json").read_text())["inputs"] != stamp:
            raise ValueError(
                f"Run configuration changed for {out}. Choose a fresh output directory."
            )
        return out.name, "cached"
    started = time.monotonic()
    # 先写到同级临时目录，结束后整个 rename，避免中途失败留下半成品工程。
    with TemporaryDirectory(dir=out.parent, prefix="pending-") as tmp:
        stage = Path(tmp) / "project"
        result = engine.decompose(source, stage)
        seconds = round(time.monotonic() - started, 3)
        (stage / "run.json").write_text(
            json.dumps({"inputs": stamp, "runtime_s": seconds}, indent=2)
        )
        stage.rename(out)
    return out.name, (seconds, sum(t.kind.value == "speech" for t in result.tracks))


if __name__ == "__main__":
    import bvr

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    repo = Path(bvr.__file__).resolve().parents[2]
    # 把当前 git 提交号写进配置指纹，换代码后旧缓存自然失效喵。
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    settings = {
        "commit": revision,
        "models": str(args.models.resolve()),
        "threads": args.threads,
        "speaker_count": "blind",
        "speaker_gallery": None,
    }
    out = args.root / "projects"
    out.mkdir(parents=True, exist_ok=True)
    sources = sorted((args.root / "cases").glob("*/mix.wav"))
    if not sources:
        parser.error("no mixtures found")
    jobs = [(s, out / s.parent.name, settings) for s in sources]
    with ProcessPoolExecutor(
        args.workers, initializer=setup, initargs=(args.models, args.threads)
    ) as pool:
        # chunksize=1 让长音频用例尽早派出去，别都挤在一个 worker 上喵。
        for name, summary in pool.map(separate, jobs, chunksize=1):
            print(name, summary, flush=True)
