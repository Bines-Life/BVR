"""对齐的普通话混音：同一位表演者要么唱要么念同一句歌词，看模型分不分得清喵。"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from mandarin_fragments import check_sources
from mandarin_soundtracks import MIR, RATE, _read, _utterance, active

# 两组全新的朗读者/歌手，在任何 BVR 运行之前就选定了；
# 每个元组固定一份立体声 KTV 录音（左伴奏右歌手）和一段朗读录音喵。
READERS = (
    (
        1200,
        "BAC009S0915W0407",
        "fe9902bd6de7167c6d19f11e09babfe55038d1687f6403127648378c7755bee2",
    ),
    (
        1201,
        "BAC009S0915W0361",
        "987ca616d38f3b97cc0e2eabac95d79bf38488e99a501901a0a6dc9b7e9b89b0",
    ),
    (
        6400,
        "BAC009S0769W0329",
        "fc8e1db0e9661d0aec2e26b981c4a628ae12c0142668036bfcbcf9fc598698e9",
    ),
    (
        6401,
        "BAC009S0769W0261",
        "60a9955ff354b6a37aa3f60b28e886848a0e2a5b528948671a1a59ef12034ee5",
    ),
)
SINGERS = (
    (
        "ariel",
        "a14ed064db7d5fd9ea742d0db29c7aafb4e60d9afbf1ec0e7aab92cd4c317613",
        "b2074edd5923eb4b184f180686bad66f6e5f4860783199fff6c7925a75e34b8d",
    ),
    (
        "heycat",
        "890685ba9b86a5e245d744faa67ea6ce98708edb1d0c1123dd7ba1735805b6f0",
        "568cfb7b18f3b6cb6c4230adbef53d192c68c777acc48f0c40b50a126a37fc10",
    ),
)


def media(root, name, folder, digest, fetch):
    """读取素材文件，不存在时按需下载，并且哈希必须匹配清单，不然就报错喵。"""
    path = root / (name + ".wav")
    if not path.exists() and fetch:
        url = MIR.rsplit("Wavfile/", 1)[0] + folder + "/" + path.name
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("changed recording: " + name)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("wrong recording: " + name)
    return _read(path)


def _level(z, mask, target):
    """按 mask 选中的样点把 z 的 RMS 归一到 target 喵。"""
    return z * target / max(1e-8, np.sqrt(np.mean(z[mask] ** 2)))


def _dense(z, length, first=0):
    """从干净的原始录音里挑一段最“密”的 voiced 片段，用它来拼混音喵。"""
    return max(
        range(first, len(z) - length + 1, RATE // 10),
        key=lambda at: active(z[at : at + length]).sum(),
    )


def cases(root, fetch=False):
    """为两位歌手各造唱和念的四种角色组合，产出 (名字, 参考数组, 起点, 重合掩码) 喵。"""
    check_sources(root, fetch, READERS)
    for i, (singer, sung_hash, read_hash) in enumerate(SINGERS):
        song = media(root, singer + "_1_01", "Wavfile", sung_hash, fetch)
        text = media(root, singer + "_1_lyrics", "LyricsWav", read_hash, fetch)
        s, b = song[:, 1], song[:, 0]
        # d 是要考的那位朗读者，cue 是之前的提示句；把对白、歌声、念白都对齐到同一长度 n 喵。
        d = _utterance(root / (READERS[2 * i][1] + ".wav"))
        cue = _utterance(root / (READERS[2 * i + 1][1] + ".wav"))
        n = min(len(d), round(3.8 * RATE))
        n = n // 160 * 160

        # k 挑歌声最密片段起点，sp 挑念白最密片段起点，两者都只基于干净录音喵。
        k = _dense(s, n, round(2.4 * RATE))
        sp = _dense(text, n)
        query = s[k : k + n]
        talk = text[sp : sp + n]
        d = d[:n]
        mask = active(query) & active(d) & active(talk)
        assert mask.sum() > 0.45 * RATE
        lead = len(cue) + round(0.5 * RATE)
        start = lead + k
        g = 0.055
        # 三路信号统一按重合段的 RMS 归一到 ~0.055（伴奏 0.040），响度上不偏袒任何一方喵。
        sung = _level(s, slice(k, k + n), g)
        sung *= g / np.sqrt(np.mean(sung[k : k + n][mask] ** 2))
        spoken = _level(talk, mask, g)
        bed = _level(b[k : k + n], mask, 0.040)
        for role in ("song", "reading", "switch", "reader-only"):
            # 分开的参考声道：朗读人 0、歌声 1、念白 2、伴奏 3 喵。
            ref = np.zeros((4, lead + len(s) + RATE // 2), "float32")
            ref[0, : len(cue)] = _level(cue, slice(None), g)
            ref[0, start : start + n] = _level(d, mask, g)
            ref[1, lead : lead + len(s)] = sung
            ref[3, lead : lead + len(b)] = b * (
                np.linalg.norm(bed) / np.linalg.norm(b[k : k + n])
            )
            # switch 在中点由歌转念，song 全段唱，reader-only 只有朗读没有念白切换喵。
            sw = n // 2 if role == "switch" else (n if role == "song" else 0)
            if sw < n:
                ref[1, start + sw : start + n] = 0
                if role != "reader-only":
                    ref[2, start + sw : start + n] = spoken[sw:]
                # 交接处各加 8 ms 淡出/淡入，避免硬边造成宽带脉冲干扰判断喵。
                fade = round(0.008 * RATE)
                ref[1, start + sw - fade : start + sw] *= np.linspace(1, 0, fade)
                ref[2, start + sw : start + sw + fade] *= np.linspace(0, 1, fade)
            yield f"{singer}-{role}", ref, start, mask


def measure(project, refs, start, mask):
    """把每条输出轨分别整段/前半/后半对参考轨做最小二乘，看串扰来自哪一段喵。"""
    from mandarin_soundtracks import _read

    tl = json.loads((project / "timeline.json").read_text())
    ix = np.flatnonzero(mask)
    # 分整段、前半、后半三组统计增益，方便确认翻车是在切换点前还是后喵。
    groups = {
        "whole": ix,
        "first_half": ix[ix < len(mask) // 2],
        "second_half": ix[ix >= len(mask) // 2],
    }
    out = {
        "tracks": {},
        "speakers_extracted": tl["metadata"]["speakers_extracted"],
        "moved_from_speech": tl["metadata"].get("soundtrack_singing_from_speech", []),
    }
    for t in tl["tracks"]:
        if t["kind"] in ("speech", "music_vocals", "background"):
            wave = _read(project / t["file"])
            out["tracks"][t["track_id"]] = {
                label: np.linalg.lstsq(
                    refs[:, start + offsets].T, wave[start + offsets], rcond=None
                )[0].tolist()
                for label, offsets in groups.items()
                if len(offsets)
            }
    return out


def main():
    """跑完所有演唱/朗读角色组合，把逐轨增益报告写到 scores.json 喵。"""
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cinematic-vocals", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory")
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False, num_threads=2, cinematic_vocals=args.cinematic_vocals
        ),
        models_dir=args.models_dir,
    )
    report = {}
    for name, refs, start, mask in cases(args.sources, args.fetch):
        dest = args.output / name
        engine.decompose((refs.sum(0), RATE), dest)
        report[name] = measure(dest, refs, start, mask)
    (args.output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
