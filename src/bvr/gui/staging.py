"""在用户选定的实际目录中交接 GUI 子进程的分轨工程。"""

from __future__ import annotations

import errno
import logging
import os
from pathlib import Path
from tempfile import mkdtemp

from .._paths import absolute_path, existing_path, raw_path
from ..asr.project_io import SIDECAR, Version, check_output, read_json, version
from ..decomposer.publication import StagedProject
from ..errors import BvrError


class ProjectStage:
    def __init__(self, parent: Path):
        self._requested = absolute_path(raw_path(parent))
        self._parent, self._identity = existing_path(self._requested)
        if not self._parent.is_dir():
            raise NotADirectoryError(parent)
        # tempfile 可能会按字面折叠 ..，创建前先给它已经解析过的目录。
        self.name = mkdtemp(prefix=".bvr-", dir=self._parent)
        self._stage = StagedProject(Path(self.name))
        self.project = self._stage.path
        self._versions: dict[str, Version | None] = {}
        try:
            self._stage.mkdir(self.project)
            self._check_parent()
        except BaseException:
            self.cleanup()
            raise

    def _check_parent(self) -> None:
        actual, info = existing_path(self._requested)
        if actual != self._parent or not os.path.samestat(info, self._identity):
            raise BvrError("处理期间工程保存目录已更改")

    def accept_export(self) -> None:
        """只接管成功返回的分轨清单及其中声明的标准文件。"""
        names = self._stage.accept_export()
        self._check_parent()
        self._versions = {
            name: version(self.project / name) for name in ["timeline.json", *names]
        }

    def _check_versions(self) -> None:
        if any(
            version(self.project / name, output=name == SIDECAR) != expected
            for name, expected in self._versions.items()
        ):
            raise BvrError("转写过程中工程文件已更改")

    def accept_transcript(self, *, required: bool = True) -> None:
        """转写进程可能在字幕落盘后才报错，仍须接收已确认的分轨和字幕。"""
        self._check_versions()
        manifest = self.project / "timeline.json"
        original = read_json(manifest)
        output = self.project / SIDECAR
        stamp = check_output(manifest, output, original)
        if stamp is None:
            if required:
                raise BvrError("转写完成后缺少字幕文件")
            return
        # 老工程允许已有占位文件，但新建工程只能交接本次分轨的转写副本。
        original.setdefault("metadata", {})
        result = read_json(output)
        if not result or version(output, output=True) != stamp:
            raise BvrError("转写字幕缺失或在交接时被改写")
        result["metadata"].pop("asr")
        for track in result["tracks"]:
            if track["kind"] == "speech":
                track.pop("utterances")
        if result != original:
            raise BvrError("字幕文件与刚生成的工程不匹配")
        self._versions[SIDECAR] = stamp
        self._stage.accept()

    def publish(self, stem: str) -> Path:
        if not self._versions:
            raise BvrError("尚未确认分轨工程")
        self._check_parent()
        self._stage.verify()
        self._check_versions()
        base = stem + ".bvr"
        suffix = 0
        while True:
            suffix += 1
            target = self._parent / (base if suffix == 1 else f"{base}-{suffix}")
            if target.exists() or target.is_symlink():
                continue
            try:
                self.project.rename(target)
            except OSError as exc:
                if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                    continue
                raise
            self._versions.clear()
            return target

    def cleanup(self) -> None:
        # 处理期间若原位改写了已登记的音频，即使文件身份没变也不能删除。
        try:
            self._check_versions()
        except (OSError, BvrError):
            logging.getLogger(__name__).warning("暂存文件已更改，请检查 %s", self.name)
            return
        self._stage.cleanup()
