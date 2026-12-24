"""下载带原始录音声轨的音乐评测素材，所有文件都按哈希钉死喵。"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

FALCON = "Falcon.stem.mp4"
BASE = "https://download.pytorch.org/torchaudio/tutorial-assets/"
# 每个素材的 (下载地址, 期望 SHA-256)；非下载模式下哈希不匹配会直接报错喵。
SOURCE = {
    FALCON: (
        "https://raw.githubusercontent.com/faroit/stempeg/master/stempeg/data/The%20Easton%20Ellises%20-%20Falcon%2069.stem.mp4",
        "874a2552f4d6e2421789e9816f0db58337e97e20539579e34a6100029e3cde5d",
    )
}
for stem, sha in {
    "vocals": "11bd5e7ae81a3984c8e7e9e56cb3ea9116bb874d9893b040d71657e47ff7d8b8",
    "drums": "c600f7732fb7cb2b08d582156f99886a21ba068c6b397a412c1a9f26613f3de9",
    "bass": "d262ddfd87869f464a1d417f9db66ff409ac60ff71078c885df35f9af4ee7c83",
    "other": "739b76a7c1e0cee3dd34a627ba3cdd98392070088ea7c1c0fb82d407795d0d85",
}.items():
    name = f"hdemucs_{stem}_segment.wav"
    SOURCE[name] = (BASE + name, sha)


def prepare(folder, *, download=False):
    """检查或下载全部素材到 folder；已存在且哈希正确的文件跳过，不然就在 download 时补齐喵。"""
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCE.items():
        p = folder / name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            continue
        if not download:
            raise ValueError(f"run benchmarks/song_sources.py to fetch {name}")
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"unexpected content for {name}")
        # 校验通过后才落盘，避免把坏文件当成缓存喵。
        p.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory, download=True)
