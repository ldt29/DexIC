"""Shared JSON/hash/timestamp helpers for DexIC skill composition."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

from dexic.paths import REPO_ROOT, assets_dir

T = REPO_ROOT
R = REPO_ROOT
A = assets_dir()
PY = sys.executable


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path: str | Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def save(path: str | Path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
