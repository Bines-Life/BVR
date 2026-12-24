"""拉取公开的 stereo 基准音频到指定目录，全程不碰 BVR 自己的模型缓存喵。

清单里的每个文件都按固定 SHA256 校验；`--music` 与三个 holdout 开关按需追加对应子集。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

# librosa 仓库里公开的示例音频，直接拼文件名就能下载喵。
LIBROSA = "https://raw.githubusercontent.com/librosa/data/main/audio/"
# sherpa-onnx 的说话人识别示例音频（中文说话人），同样按基址 + 文件名拼接。
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
# 整数 locator 是 OpenSLR LibriSpeech clean/test 切分里的行号偏移，不是基址喵；
# 值为 (locator, sha256)，locator 要么是字符串基址，要么是 HuggingFace 上的行号。
SOURCES = {
    "198-209-0000.ogg": (
        LIBROSA,
        "0473ba9613befa1026db5e254546f105aeffba8366b5468fc5e8d474d844ca1d",
    ),
    "3436-172162-0000.ogg": (
        LIBROSA,
        "780e482b52f2c8a500356babf60178ce005449cc171a8537eb3ef2961eb3e855",
    ),
    "5703-47212-0000.ogg": (
        LIBROSA,
        "a284612b46af0535f7e1873758c4387bb8369f6dbbe192ffdec1f171108f98dd",
    ),
    "147793__setuniman__sweet-waltz-0i-22mi.ogg": (
        LIBROSA,
        "4baff8ebf1771c33618b58aa12ac3fbac1e0462894ae74247f2fb8e649d1c63b",
    ),
    "6930-75918-0000.flac": (
        0,
        "9ce35224156f071ab58eb7feb8a5ceae600f6f9f353da2a6cbf797b6b1ac8a23",
    ),
    "4446-2275-0005.flac": (
        1200,
        "1a42e9752f8df18ed25054c64be970067491284131a2238a3e8c2682ef932620",
    ),
    "8555-284447-0001.flac": (
        2300,
        "bd8cdbbf4383e7cf10698fcbd2d1fce2c5175b6b75cdae43a002d540be3d54ea",
    ),
    "2094-142345-0042.flac": (
        350,
        "54aee9b141c86e2283993b8ab81be1694d907aa804f3a0806a771c75ea2c8fce",
    ),
    "1089-134686-0017.flac": (
        1750,
        "4f268e938bf51a214ccad50e38bab32117b0a73708669999302a3d61a239a2d6",
    ),
    "237-134493-0012.flac": (
        2400,
        "d415e2e0818179e8d1810656024230c6097fee7ff124ce746634fd23c7e6fc04",
    ),
    "fangjun-sr-1.wav": (
        SHERPA,
        "33c24061180224d2350143ee19e3af031446995c676bd25996325d34bb20a4d5",
    ),
    "leijun-sr-1.wav": (
        SHERPA,
        "160a3d9bf5dd5038da8191b4430e1f3f751461613ae9489401b6b35a61b488ad",
    ),
    "liudehua-sr-1.wav": (
        SHERPA,
        "f39ebb7357d537009a9b7e59a6c9c0199f2204fcffb3c2d9d829a6961813eca1",
    ),
}


# 音乐-对话基准用的两首曲子：一段拉格泰姆钢琴和一首带原唱 stem 的歌喵。
RAGTIME = "442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.ogg"
SONG = "Karissa_Hobbs_-_Lets_Go_Fishin.ogg"
# 只有显式传 `--music` 时才会进来，结构和 `SOURCES` 一模一样。
MUSIC_SOURCES = {
    RAGTIME: (
        LIBROSA,
        "9617c9be55c128177b13c20fbc52178ed482e3545094517efb30a7db2798991e",
    ),
    SONG: (LIBROSA, "27b3667c396c1831511aa3c415fcf582b6e8be560cafb844c5b67b76b72c1cb3"),
}


# 留给单声道 holdout 的 test-clean 新段落，调参时一眼都不许看喵。
MONO_HOLDOUT = {
    "260-123440-0006.flac": (
        185,
        "2f3da7ce72594375ef4aa623e444fe3fa6c04b0b51a1b2acfd9f6a98c3d13392",
    ),
    "4446-2273-0017.flac": (
        1175,
        "990addb923122fdef98a602cc0ad70cd7d37647cb246aba38a3e42e332e92b15",
    ),
    "1580-141083-0051.flac": (
        2000,
        "3f7d90044d1a1ec56c95e9f0ec7a5bd1f1914259b6441148ea2991a341950b77",
    ),
}


# 回声场景 holdout：三段预留的 test-clean 录音，只给回声检测用。
ECHO_HOLDOUT = {
    "3575-170457-0046.flac": (
        415,
        "4d4251568928975a0311b2ebc949db9df08829b3c75389aefbddf6631d857cc8",
    ),
    "4507-16021-0031.flac": (
        1500,
        "c76e682d374b296c709d2c1a9484e4c7176886cb6aab2cd99795d4d9925b7dfa",
    ),
    "5683-32879-0019.flac": (
        2520,
        "0c9375f8c28b1576aaa73e07006a7fc838f49b250df910885e24a16abef0c19f",
    ),
}


# 重叠活动度对照用的 4 个说话人共 5 段，别数错成五个人哦。
ACTIVITY_HOLDOUT = {
    "6930-81414-0005.flac": (
        55,
        "5cb46088fb256ee2f5b8e4f870ae7f15cd4bc6b3511eb07d7cca80b391c16cb5",
    ),
    "6930-81414-0006.flac": (
        56,
        "8502424401d3089430e4808b8c18d8390f83a7e22382068bc50a384d3fc6feac",
    ),
    "7176-92135-0009.flac": (
        670,
        "72954880cda234af0d7dc16baf42e07a0b6bb492cf59a682cea02af6b895869f",
    ),
    "8455-210777-0023.flac": (
        995,
        "cbdd4acc5823a4366816b4509c4aaab2cfc2c17a247e85250b719788bbaf7098",
    ),
    "6829-68769-0002.flac": (
        1860,
        "f5ed704cd2ea08dea3d6205e10c402b0ce2ab3bd69564badf7aac5e855292d24",
    ),
}


def _sources(music, mono_holdout, echo_holdout, activity_holdout):
    """按四个开关把基础清单和各 holdout 子集合并，返回 ``{文件名: (locator, sha256)}`` 喵。

    用字典并集生成新表，不会改动上面的模块级常量。
    """
    return (
        SOURCES
        | (MUSIC_SOURCES if music else {})
        | (MONO_HOLDOUT if mono_holdout else {})
        | (ECHO_HOLDOUT if echo_holdout else {})
        | (ACTIVITY_HOLDOUT if activity_holdout else {})
    )


def verify(
    root, *, music=False, mono_holdout=False, echo_holdout=False, activity_holdout=False
):
    """逐个检查 ``root`` 下所需文件存在且 SHA256 对得上，返回 None 喵。

    文件缺失或内容被换过就抛 ``ValueError``；这里只校验不下载，杂鱼主人别搞混了。
    """
    for name, (_, checksum) in _sources(
        music, mono_holdout, echo_holdout, activity_holdout
    ).items():
        path = root / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != checksum
        ):
            raise ValueError(
                f"Missing or invalid {name}; run benchmarks/stereo_sources.py first"
            )


def fetch(
    root, *, music=False, mono_holdout=False, echo_holdout=False, activity_holdout=False
):
    """按开关下载全部所需音频到 ``root``，已存在且校验通过的文件会被跳过喵。"""
    fetch_files(root, _sources(music, mono_holdout, echo_holdout, activity_holdout))


def fetch_files(root, sources):
    """真正下载的执行者：保证 ``sources`` 里每个文件在 ``root`` 下都有且哈希正确，返回 None 喵。

    坏掉或缺失的文件会重新拉取并校验，哈希不符直接抛 ``ValueError``，不留半成品。
    """
    root.mkdir(parents=True, exist_ok=True)
    for name, (locator, expected) in sources.items():
        path = root / name
        # 已存在而且哈希匹配：跳过，别浪费流量喵。
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        if isinstance(locator, int):
            # 整数 locator 要先过 HuggingFace datasets-server 的 rows 接口，查出一条音频直链。
            query = f"https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=test&offset={locator}&length=1"
            with urlopen(query, timeout=60) as stream:
                row = json.load(stream)["rows"][0]["row"]
            # 行号指向的 id 必须和文件名对得上，否则说明上游切分变了，宁可报错也别存错文件。
            if row["id"] != path.stem:
                raise ValueError(f"LibriSpeech row changed: {name}")
            url = row["audio"][0]["src"]
        else:
            # 字符串 locator 是基址，直接拼文件名就行。
            url = locator + name
        with urlopen(url, timeout=60) as stream:
            payload = stream.read()
        # 写盘前最后把关：哈希不对就抛错，绝不落盘。
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA256: {name}")
        path.write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--music",
        action="store_true",
        help="also download the music-dialogue benchmark sources",
    )
    parser.add_argument(
        "--mono-holdout",
        action="store_true",
        help="include unseen single-channel evaluation utterances",
    )
    parser.add_argument(
        "--echo-holdout",
        action="store_true",
        help="include three reserved test-clean recordings",
    )
    parser.add_argument(
        "--activity-holdout",
        action="store_true",
        help="include four speakers for overlap controls",
    )
    args = parser.parse_args()
    fetch(
        args.directory,
        music=args.music,
        mono_holdout=args.mono_holdout,
        echo_holdout=args.echo_holdout,
        activity_holdout=args.activity_holdout,
    )
