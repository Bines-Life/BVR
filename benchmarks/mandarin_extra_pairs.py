"""第二轮配乐评测之前就预留好的录音素材喵，别和之前的说话人混用。"""

# 预留素材：(说话人编号, 句子 id, 文件哈希) 三元组喵。
EXTRA_SOURCES = (
    (
        4500,
        "BAC009S0905W0280",
        "998cabc372c143420ca37d16aab73dd572be2c0f3d0429a8aaff59749ebbe4a9",
    ),
    (
        4501,
        "BAC009S0905W0257",
        "ae6b03315b52a8770c67832f316b796b8d15020ef418cf7aeabccefbd184d379",
    ),
    (
        5900,
        "BAC009S0767W0342",
        "0aeed64253e711ea923d5875453b61b7ab9dd15552a2a979a1dc30c77f6e047b",
    ),
    (
        5901,
        "BAC009S0767W0424",
        "2db25686dc7ab1503f55826462eab581fbe2d87bedc0a627c611c374568f0751",
    ),
)
# 额外说话人对：(对照名, 句子 A, 句子 B, 配乐 id, 配乐哈希) 喵。
EXTRA_PAIRS = (
    (
        "fresh-e",
        "BAC009S0905W0280",
        "BAC009S0905W0257",
        "amy_10_01",
        "36dedbb3543d072fe97d1949fa14c227c2eea199c64f8f3cb5fbfc19d5695511",
    ),
    (
        "fresh-f",
        "BAC009S0767W0342",
        "BAC009S0767W0424",
        "geniusturtle_1_06",
        "bc1d456cd7c751c3aa2777029327317abf4c3137376bf00c2f9ec45adaf2922e",
    ),
)
