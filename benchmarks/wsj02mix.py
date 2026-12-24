"""跑 BVR 固定的两源 WSJ0-Mix 基线评测喵。

等价于 ``bvr evaluate wsj0mix --sources 2``，额外参数原样透传给 CLI，别指望它会帮你改源数啦。
"""

import sys

from bvr.cli import main

# 固定走 evaluate wsj0mix --sources 2 这条命令，后面的参数用 *sys.argv[1:] 透传喵。
if __name__ == "__main__":
    raise SystemExit(main(["evaluate", "wsj0mix", "--sources", "2", *sys.argv[1:]]))
