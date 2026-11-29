from __future__ import annotations

import os
import shutil
from pathlib import Path


def prepare_staging_directory(target: Path, *, force: bool, label: str) -> Path:
    target = target.resolve()
    staging = target.with_name(f".{target.name}.staging")
    if target.exists() and not force:
        raise FileExistsError(f"{label} already exists: {target}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def publish_staging_directory(staging: Path, target: Path) -> None:
    staging = staging.resolve()
    target = target.resolve()
    if not staging.is_dir():
        raise FileNotFoundError(f"staging directory not found: {staging}")
    if not target.exists():
        os.replace(staging, target)
        return

    backup = target.with_name(f".{target.name}.previous")
    if backup.exists():
        raise FileExistsError(
            f"refusing replacement while a previous backup exists: {backup}"
        )
    os.replace(target, backup)
    try:
        os.replace(staging, target)
    except BaseException:
        os.replace(backup, target)
        raise
    try:
        shutil.rmtree(backup)
    except OSError:
        pass

