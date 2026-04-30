from __future__ import annotations

from pathlib import Path


def assert_paths_exist(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("缺失路径:\n" + "\n".join(missing))
