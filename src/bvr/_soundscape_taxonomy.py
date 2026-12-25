"""AudioSet 标签到 soundscape 大类（family）的映射表喵。

这里只有纯数据和两个查表函数，不碰模型也不碰音频。标签名保持 AudioSet
原始英文写法，别翻译也别改大小写，匹配时会统一 casefold 处理～"""

from __future__ import annotations

# 歌唱类标签：放在最前面优先匹配，免得 "choir" 之类被笼统归进 music。
_SINGING_LABELS = {
    "singing",
    "male singing",
    "female singing",
    "child singing",
    "synthetic singing",
    "choir",
    "rapping",
    "chant",
    "mantra",
    "humming",
    "song",
    "a capella",
    "vocal music",
}

# 乐器与纯音乐标签集合，覆盖常见乐器和曲风。
_MUSIC_LABELS = {
    "music",
    "musical instrument",
    "pop music",
    "hip hop music",
    "rock music",
    "background music",
    "theme music",
    "soundtrack music",
    "classical music",
    "electronic music",
    "folk music",
    "jazz",
    "guitar",
    "electric guitar",
    "bass guitar",
    "acoustic guitar",
    "piano",
    "electric piano",
    "keyboard (musical)",
    "organ",
    "drum kit",
    "drum machine",
    "drum",
    "snare drum",
    "bass drum",
    "violin, fiddle",
    "cello",
    "double bass",
    "flute",
    "saxophone",
    "trumpet",
    "harp",
    "percussion",
    "mallet percussion",
    "vibraphone",
    "harpsichord",
    "brass instrument",
    "bowed string instrument",
    "wind instrument, woodwind instrument",
    "plucked string instrument",
}

# 动物叫声相关标签，从宠物到家禽再到野生动物都在这。
_ANIMAL_LABELS = {
    "animal",
    "domestic animals, pets",
    "livestock, farm animals, working animals",
    "wild animals",
    "dog",
    "bark",
    "bow-wow",
    "yip",
    "howl",
    "growling",
    "whimper (dog)",
    "canidae, dogs, wolves",
    "cat",
    "meow",
    "caterwaul",
    "purr",
    "horse",
    "cattle, bovinae",
    "pig",
    "oink",
    "goat",
    "sheep",
    "chicken, rooster",
    "duck",
    "goose",
    "roaring cats (lions, tigers)",
    "roar",
    "bird",
    "bird vocalization, bird call, bird song",
    "pigeon, dove",
    "bird flight, flapping wings",
    "rodents, rats, mice",
    "mouse",
    "insect",
    "cricket",
    "bee, wasp, etc.",
    "frog",
    "snake",
}

# 环境音标签：风雨水、交通工具、警报、机械噪声都归这一类。
_ENVIRONMENT_LABELS = {
    "wind",
    "wind noise (microphone)",
    "thunderstorm",
    "thunder",
    "water",
    "rain",
    "raindrop",
    "rain on surface",
    "waterfall",
    "stream",
    "gurgling",
    "trickle, dribble",
    "pour",
    "fire",
    "crackle",
    "vehicle",
    "motor vehicle (road)",
    "car",
    "car passing by",
    "truck",
    "motorcycle",
    "train",
    "aircraft",
    "aircraft engine",
    "jet engine",
    "helicopter",
    "boat, water vehicle",
    "engine",
    "traffic noise, roadway noise",
    "vehicle horn, car horn, honking",
    "siren",
    "civil defense siren",
    "police car (siren)",
    "ambulance (siren)",
    "fire engine, fire truck (siren)",
    "alarm",
    "alarm clock",
    "car alarm",
    "fire alarm",
    "smoke detector, smoke alarm",
    "buzzer",
    "beep, bleep",
    "reversing beeps",
    "bell",
    "church bell",
    "doorbell",
    "door",
    "sliding door",
    "knock",
    "glass",
    "explosion",
    "gunshot, gunfire",
    "fireworks",
    "firecracker",
    "sewing machine",
    "noise",
    "environmental noise",
    "white noise",
    "pink noise",
    "hubbub, speech noise, speech babble",
    "sound effect",
}

# 精确标签没命中时的兜底关键词表，按子串匹配，顺序即优先级。
_FAMILY_KEYWORDS = {
    "animal": (
        "animal",
        "dog",
        "bark",
        "cat",
        "meow",
        "bird",
        "horse",
        "cattle",
        "pig",
        "goat",
        "sheep",
        "chicken",
        "rooster",
        "duck",
        "goose",
        "insect",
        "frog",
        "snake",
        "rodent",
        "mouse",
        "howl",
        "growl",
        "roar",
    ),
    "singing": (
        "singing",
        "choir",
        "rapping",
        "chant",
        "mantra",
        "humming",
        "a capella",
        "vocal music",
    ),
    "music": (
        "music",
        "instrument",
        "guitar",
        "piano",
        "drum",
        "violin",
        "cello",
        "flute",
        "saxophone",
        "trumpet",
        "harp",
        "percussion",
        "jazz",
    ),
    "environment": (
        "noise",
        "water",
        "rain",
        "wind",
        "thunder",
        "storm",
        "fire",
        "vehicle",
        "traffic",
        "engine",
        "siren",
        "alarm",
        "bell",
        "door",
        "glass",
        "explosion",
        "gunshot",
        "train",
        "aircraft",
        "boat",
        "machine",
    ),
}


def _family_for_label(label: str) -> str | None:
    """把单个 AudioSet 标签映射到大类名，认不出来就返回 ``None``。

    先查精确标签集合，再退回关键词子串匹配；``singing bowl`` 是法器不是人声，
    所以要在歌唱表之前单独排除掉喵。
    """
    key = label.casefold().strip()
    if key == "singing bowl":
        return None
    if key in _SINGING_LABELS:
        return "singing"
    if key in _ANIMAL_LABELS:
        return "animal"
    if key in _MUSIC_LABELS:
        return "music"
    if key in _ENVIRONMENT_LABELS:
        return "environment"
    # 兜底按子串命中，遍历顺序决定优先级，别随便调换呐。
    for family in ("singing", "animal", "music", "environment"):
        if any(keyword in key for keyword in _FAMILY_KEYWORDS[family]):
            return family
    return None


def family_scores(probabilities: dict[str, float]) -> dict[str, float]:
    """把整段 AudioSet 标签概率聚合成各大类的分数。

    每个大类取属于它的标签里最大的概率；同一标签若命中多个集合也只算先命中的
    那个。返回含 ``speech`` 在内共五个键，缺失的大类记为 0.0 喵。
    """
    scores = {
        "speech": 0.0,
        "singing": 0.0,
        "music": 0.0,
        "animal": 0.0,
        "environment": 0.0,
    }
    # 语音类标签单独列一份，因为后面直接按语音处理，不走 _family_for_label。
    speech_labels = {
        "speech",
        "male speech, man speaking",
        "female speech, woman speaking",
        "child speech, kid speaking",
        "conversation",
        "narration, monologue",
        "whispering",
        "speech synthesizer",
    }
    for label, probability in probabilities.items():
        key = label.casefold().strip()
        # 一个标签只归一个大类，命中语音就先 continue，不再参与后面的大类打分。
        if key in speech_labels:
            scores["speech"] = max(scores["speech"], float(probability))
            continue
        family = _family_for_label(label)
        if family is not None:
            scores[family] = max(scores[family], float(probability))
    return scores
