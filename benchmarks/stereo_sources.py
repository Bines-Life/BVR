"""Fetch the public stereo benchmark inputs without touching BVR's model cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

LIBROSA = "https://raw.githubusercontent.com/librosa/data/main/audio/"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
# Integer locators are row offsets in OpenSLR's LibriSpeech clean/test split.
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


RAGTIME = "442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.ogg"
SONG = "Karissa_Hobbs_-_Lets_Go_Fishin.ogg"
MUSIC_SOURCES = {
    RAGTIME: (
        LIBROSA,
        "9617c9be55c128177b13c20fbc52178ed482e3545094517efb30a7db2798991e",
    ),
    SONG: (LIBROSA, "27b3667c396c1831511aa3c415fcf582b6e8be560cafb844c5b67b76b72c1cb3"),
}


# New test-clean passages reserved for the single-channel holdout.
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
    fetch_files(root, _sources(music, mono_holdout, echo_holdout, activity_holdout))


def fetch_files(root, sources):
    root.mkdir(parents=True, exist_ok=True)
    for name, (locator, expected) in sources.items():
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        if isinstance(locator, int):
            query = f"https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=test&offset={locator}&length=1"
            with urlopen(query, timeout=60) as stream:
                row = json.load(stream)["rows"][0]["row"]
            if row["id"] != path.stem:
                raise ValueError(f"LibriSpeech row changed: {name}")
            url = row["audio"][0]["src"]
        else:
            url = locator + name
        with urlopen(url, timeout=60) as stream:
            payload = stream.read()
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
