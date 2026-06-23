from __future__ import annotations

import subprocess
from pathlib import Path


def validate_dot_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    result = subprocess.run(
        ["dot", "-Tsvg", str(path), "-o", "/tmp/pac1-dot-validation.svg"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"invalid DOT file {path}: {result.stderr.strip()}")
