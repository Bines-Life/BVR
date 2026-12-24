"""让 `python -m bvr.cli` 也能直接拉起命令行喵。"""

from . import main

raise SystemExit(main())
