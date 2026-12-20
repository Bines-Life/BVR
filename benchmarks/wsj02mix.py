"""Run BVR's fixed two-source WSJ0-Mix baseline."""

import sys

from bvr.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", "wsj0mix", "--sources", "2", *sys.argv[1:]]))
