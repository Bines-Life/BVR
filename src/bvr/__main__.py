"""允许用 ``python -m bvr`` 直接启动命令行入口喵。

只是把 :func:`bvr.cli.main` 包一层，真正的参数解析都在 cli 模块里，
杂鱼主人别在这里找逻辑啦～"""

from .cli import main

# 作为脚本运行时把 main 的返回值原样交给解释器当退出码。
if __name__ == "__main__":
    raise SystemExit(main())
