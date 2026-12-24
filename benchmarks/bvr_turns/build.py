"""用互不相交的声纹和台词拼出轮流发言的对照测试集喵，两组共用轮次起点，只换声纹远近。"""

import argparse
import hashlib
import io
import itertools
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.io import wavfile

from bvr.config import EngineConfig
from bvr.embedding import CamPlusEmbedder, l2_normalize

RATE = 16000
PREVIOUS = Path(__file__).resolve().parents[1] / "bvr_dialogue_46" / "manifest.json"
# 每种人数对应的发言顺序字母串，同一字母代表同一说话人，每人恰好在串里出现两次喵。
SEQUENCES = {
    "2": "ABAB",
    "3": "ABCBAC",
    "4": "ABACDBDC",
    "5": "ABCDAECBED",
    "trio": "ABCACB",
}
# 用来做声纹配对距离校准的两个模型文件名喵。
MODELS = {
    "camp": "campplus_zh-cn_16k.onnx",
    "wespeaker": "wespeaker_en_voxceleb_resnet34_LM.onnx",
}


def save(path, value):
    """以 UTF-8、两格缩进写 JSON 并在末尾补换行喵。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10))


@dataclass
class Sentence:
    """数据集里的一句话：句子 id、来源分片、文本、原始音频字节和时长喵。"""

    uid: str
    shard: str
    text: str
    raw: bytes
    seconds: float

    def decode(self):
        """解码成单声道 float32，并按首尾可见部分裁掉静音，返回波形和溯源元数据喵。"""
        signal, _ = sf.read(io.BytesIO(self.raw), dtype="float32")
        audible = np.flatnonzero(np.abs(signal) > 0.012 * np.max(np.abs(signal)))
        # 前后各留 1280 个采样点（80 ms）余量，免得把起音和收尾切秃了。
        lo = max(0, int(audible[0]) - 1280)
        hi = min(len(signal), int(audible[-1]) + 1281)
        x = signal[lo:hi]
        return x, {
            "utterance": self.uid,
            "shard": self.shard,
            "text": self.text,
            "source_sha256": hashlib.sha256(self.raw).hexdigest(),
            "trim_samples": [lo, hi],
        }


def stock(cache, shards, lang, exclude):
    """下载并扫描语料分片，按说话人分组，为每人挑出 4 条 probe 句子和至少 9 条对白句喵。

    候选语料只接受 16 kHz 单声道、时长 2.1~6.8 秒的句子；probe 要 ≥3.1 秒，对白句要 ≤5.8 秒喵。
    """
    groups = defaultdict(list)
    for key, url in shards.items():
        if not key.startswith(lang):
            continue
        f = cache / (key + ".parquet")
        if not f.exists():
            # 先下到 .download 临时文件再改名，半截下载不会污染缓存。
            tmp = f.with_suffix(".download")
            urlretrieve(url, tmp)
            tmp.replace(f)
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                # 英文集用 id / speaker_id 字段，中文集用 name / WavPath 路径倒数第二段。
                uid = row["id"] if lang == "en" else row["name"]
                speaker = (
                    str(row["speaker_id"])
                    if lang == "en"
                    else row["WavPath"].split("/")[-2]
                )
                if uid in exclude:
                    continue
                raw = row["audio"]["bytes"]
                with sf.SoundFile(io.BytesIO(raw)) as a:
                    secs = len(a) / a.samplerate
                    # 只要 16 kHz 单声道、长度落在 2.1~6.8 秒的句子喵。
                    if (
                        a.samplerate != RATE
                        or a.channels != 1
                        or not 2.1 <= secs <= 6.8
                    ):
                        continue
                groups[speaker].append(Sentence(uid, key, row["text"], raw, secs))
    probes = {}
    dialogue = {}
    for sp, items in sorted(groups.items()):
        # 用 uid 的哈希排序，结果与文件遍历顺序无关，保证可复现喵。
        items.sort(
            key=lambda u: hashlib.sha256(("BVR-turns-v1/" + u.uid).encode()).digest()
        )
        selected = [u for u in items if u.seconds >= 3.1][:4]
        ids = {u.uid for u in selected}
        rest = [u for u in items if u.uid not in ids and u.seconds <= 5.8]
        # 一个说话人至少凑齐 4 条 probe 和 9 条对白句才进测试集。
        if len(selected) == 4 and len(rest) >= 9:
            probes[sp] = selected
            dialogue[sp] = rest
    return probes, dialogue


def extract_bank(probes, models):
    """每个 probe 取两条句子在各自模型下求均值得到声纹模板，算模板间余弦矩阵和其百分位排名喵。

    返回的 ranks 是矩阵元素在全体上三角元素中的相对位置，取值 0~1，越大说明越像喵。
    """
    ids = sorted(probes)
    cosine = {}
    ranks = {}
    metadata = {}
    for m, (key, model) in enumerate(models.items()):
        templates = []
        for sp in ids:
            chosen = probes[sp][m * 2 : m * 2 + 2]
            vectors = [model.embed(u.decode()[0]) for u in chosen]
            templates.append(l2_normalize(np.mean(vectors, axis=0)))
            metadata.setdefault(sp, {})[key] = [u.decode()[1] for u in chosen]
        matrix = np.asarray(templates) @ np.asarray(templates).T
        # 只取上三角（不含对角）的相似度排序，再用 searchsorted 换算成百分位。
        upper = np.sort(matrix[np.triu_indices(len(ids), 1)])
        cosine[key] = matrix
        ranks[key] = np.searchsorted(upper, matrix, side="right") / len(upper)
    return ids, cosine, ranks, metadata


def nearest(items, target):
    """从池子里取时长最接近 target 秒的一条句子并把它从池子里弹走喵。"""
    idx = min(range(len(items)), key=lambda i: abs(items[i].seconds - target))
    return items.pop(idx)


def make_family(root, lang, layout, ids, cosine, ranks, pool, used, models):
    """为一个发言顺序布局生成相似声纹和普通声纹两组用例，并写出每个用例的音频与元数据喵。

    两组复用同一套轮次起点和时长，只是把“相似声纹组”的发言人换成声纹最接近的人喵。
    """
    sequence = SEQUENCES[layout]
    k = len(set(sequence))
    close_count = 3 if layout == "trio" else 2
    candidates = [i for i, sp in enumerate(ids) if len(pool[sp]) >= 2]
    # 取两个模型百分位的较小值作为声纹接近程度，越接近 1 越像喵。
    strength = np.minimum(ranks["camp"], ranks["wespeaker"])

    def pair_values(group):
        """列出组内所有两两组合，方便取最小值喵。"""
        return list(itertools.combinations(group, 2))

    # 普通两人对照时每组用全新的锚点和搭档，避免和别的用例撞人；三人组允许复用喵。
    fresh = [i for i in candidates if i not in used] if close_count == 2 else candidates
    related = max(
        itertools.combinations(fresh, close_count),
        key=lambda g: min(strength[a, b] for a, b in pair_values(g)),
    )
    if close_count == 2:
        used.update(related)
    anchor = related[0]
    remaining = [i for i in candidates if i not in related]

    def distance_to_median(g):
        """组内所有配对百分位离 0.5 的最大偏差，用来挑“没那么像也没那么不像”的普通人喵。"""
        return max(
            abs(matrix[a, b] - 0.5)
            for matrix in ranks.values()
            for a, b in pair_values((anchor, *g))
        )

    # 普通组的替身选得尽量靠近中位，避免被模型一眼认出是“刻意找的相似者”喵。
    replace = min(
        itertools.combinations(remaining, close_count - 1), key=distance_to_median
    )
    outsiders = [i for i in remaining if i not in replace]
    # 其余角色优先挑和已选组员最不像的人，把两组声纹距离拉开喵。
    outsiders.sort(key=lambda i: max(strength[i, j] for j in (*related, *replace)))
    others = outsiders[: k - close_count]
    lineups = {"similar": [*related, *others], "ordinary": [anchor, *replace, *others]}
    audio_by_id = {}
    words_by_id = {}
    for role in range(k):
        hard = lineups["similar"][role]
        ctl = lineups["ordinary"][role]
        # 每轮目标时长按角色和轮次错开，相似组和普通组共用同一组时长目标喵。
        targets = [3.05 + 0.20 * ((role + turn + k) % 5) for turn in range(2)]
        hard_lines = [nearest(pool[ids[hard]], d) for d in targets]
        recordings = {hard: hard_lines}
        # 普通组尽量找时长和相似组一致的句子，把时长变量控制住喵。
        if ctl != hard:
            recordings[ctl] = [nearest(pool[ids[ctl]], u.seconds) for u in hard_lines]
        for who, lines in recordings.items():
            audio_by_id[who] = []
            words_by_id[who] = []
            for u in lines:
                x, meta = u.decode()
                amp = np.abs(x)
                active = x[amp > 0.045 * amp.max()]
                # 增益按有声部分 RMS 归一到 0.062，同时限制峰值不超过 0.83 防止削波喵。
                gain = min(
                    0.062 / np.sqrt(np.mean(active.astype(float) ** 2)),
                    0.83 / amp.max(),
                )
                audio_by_id[who].append((x * gain).astype("float32"))
                words_by_id[who].append({**meta, "gain": float(gain)})
    # 两组变体的所有话轮起点完全一致，只是普通组的句子更短，末尾自然留出静音喵。
    pos = 2400
    occurrence = defaultdict(int)
    slots = []
    for t, letter in enumerate(sequence):
        role = ord(letter) - 65
        which = occurrence[role]
        occurrence[role] += 1
        slots.append((role, which, pos))
        longest = max(len(audio_by_id[line[role]][which]) for line in lineups.values())
        # 轮间停顿按位置循环取五个不同长度，避免所有间隔一模一样喵。
        gap = (0.12, 0.32, 0.08, 0.55, 0.18)[t % 5]
        pos += longest + round(gap * RATE)
    assert all(x == 2 for x in occurrence.values())
    # 只用最终选中的真实音频测一遍声纹相近程度，这些分数不参与选样，避免循环论证喵。
    held = {
        key: {
            who: l2_normalize(
                np.mean([model.embed(x) for x in audio_by_id[who]], axis=0)
            )
            for who in {*related, *replace}
        }
        for key, model in models.items()
    }
    family = f"{lang.upper()}-{layout.upper()}"
    result = []
    for condition, line in lineups.items():
        name = f"TURN-{family}-{condition.upper()}"
        folder = root / "cases" / name
        folder.mkdir(parents=True)
        refs = np.zeros((k, pos), dtype="float32")
        turns = []
        per_text = [[] for _ in range(k)]
        for role, which, start in slots:
            who = line[role]
            x = audio_by_id[who][which]
            meta = words_by_id[who][which]
            end = start + len(x)
            refs[role, start:end] = x
            per_text[role].append(meta["text"])
            turns.append(
                {
                    "role": chr(65 + role),
                    "speaker": ids[who],
                    "start": start,
                    "end": end,
                    **meta,
                }
            )
        mix = refs.sum(0)
        wavfile.write(folder / "mix.wav", RATE, mix)
        # 这些用例是纯净叠加，背景轨写全零；两个条件写不同的文件名避免互相覆盖喵。
        wavfile.write(folder / "background.wav", RATE, np.zeros_like(mix))
        sp_meta = []
        for role, (who, audio) in enumerate(zip(line, refs, strict=True)):
            ref = f"ref-{role + 1}.wav"
            wavfile.write(folder / ref, RATE, audio)
            sp_meta.append(
                {
                    "role": chr(65 + role),
                    "speaker": ids[who],
                    "reference": ref,
                    "text": " ".join(per_text[role]),
                }
            )
        pairs = []
        for i, j in pair_values(range(close_count)):
            a, b = line[i], line[j]
            pairs.append(
                {
                    "roles": chr(65 + i) + chr(65 + j),
                    "selection_cosine": {
                        key: float(mat[a, b]) for key, mat in cosine.items()
                    },
                    "selection_percentile": {
                        key: float(mat[a, b]) for key, mat in ranks.items()
                    },
                    "test_cosine": {key: float(v[a] @ v[b]) for key, v in held.items()},
                }
            )
        result.append(
            {
                "id": name,
                "family": family,
                "condition": condition,
                "language": lang,
                "count": k,
                "timing": "turns",
                "background": "clean",
                "snr_db": None,
                "duration_s": len(mix) / RATE,
                "sequence": sequence,
                "pairs": pairs,
                "turns": turns,
                "speakers": sp_meta,
                "mixture_pcm_sha256": hashlib.sha256(
                    mix.astype("<f4").tobytes()
                ).hexdigest(),
            }
        )
    return result


def build(root, cache, modelroot):
    """下载语料、抽声纹模板、为每种人数布局生成用例，并把清单和校准元数据写到输出目录喵。"""
    previous = json.loads(PREVIOUS.read_text())
    shards = previous["source_shards"].copy()
    # 在前一批 46 段对白用的分片基础上补一个中文分片，同时排除已用过的句子避免泄漏喵。
    shards["zh1"] = shards["zh0"].replace("00000-of", "00001-of")
    exclude = {s["utterance"] for c in previous["cases"] for s in c["speakers"]}
    cache.mkdir(parents=True, exist_ok=True)
    models = {
        key: CamPlusEmbedder(modelroot / name, EngineConfig(num_threads=2))
        for key, name in MODELS.items()
    }
    metadata = {}
    cases = []
    for lang in ("zh", "en"):
        probes, pool = stock(cache, shards, lang, exclude)
        ids, cosine, ranks, probe_meta = extract_bank(probes, models)
        used = set()
        metadata[lang] = {
            "speakers": len(ids),
            "pairs": len(ids) * (len(ids) - 1) // 2,
            "probes": probe_meta,
        }
        for layout in SEQUENCES:
            # 同一种语言内各布局共享 used 集合，普通两人组不会重复使用同一个说话人。
            cases.extend(
                make_family(root, lang, layout, ids, cosine, ranks, pool, used, models)
            )
        print(lang, len(ids), "calibration speakers", flush=True)
    save(
        root / "manifest.json",
        {
            "sample_rate": RATE,
            "source_shards": shards,
            # 校准模型连同文件哈希一起记下，方便复现时确认模型版本没换喵。
            "calibration_models": {
                k: {
                    "file": v,
                    "sha256": hashlib.sha256((modelroot / v).read_bytes()).hexdigest(),
                }
                for k, v in MODELS.items()
            },
            "cases": cases,
        },
    )
    save(root / "calibration.json", metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("models", type=Path)
    args = p.parse_args()
    if (args.root / "cases").exists():
        # 输出目录里已经有 cases 就拒绝覆盖，免得把上次跑出来的结果冲掉喵。
        p.error("choose a new output directory")
    build(args.root, args.cache, args.models)
