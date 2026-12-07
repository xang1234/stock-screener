"""Reusable atomic publication for generated directory trees."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

ResultT = TypeVar("ResultT")


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


class AtomicDirectoryPublisher:
    """Populate, validate, and atomically replace one destination directory."""

    def publish(
        self,
        destination: Path,
        populate: Callable[[Path], ResultT],
        *,
        validate: Callable[[Path], object] | None = None,
        clean: bool = True,
    ) -> ResultT:
        raw = Path(destination)
        target = (
            raw.resolve()
            if raw.name in ("", "..")
            else raw.parent.resolve() / raw.name
        )
        if Path.cwd().resolve().is_relative_to(target):
            raise ValueError(
                f"Cannot atomically replace {target}: it holds the working directory"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        # Keep the temporary wrapper private while staging, but create the
        # published directory with normal umask permissions so cross-UID
        # readers (such as nginx serving backend-written static data) can
        # traverse it after rename.
        stage_root = Path(
            tempfile.mkdtemp(
                prefix=f".{target.name}.stage-",
                dir=str(target.parent),
            )
        )
        stage = stage_root / target.name
        stage.mkdir()
        backup = Path(
            tempfile.mkdtemp(
                prefix=f".{target.name}.previous-",
                dir=str(target.parent),
            )
        )
        backup.rmdir()
        incumbent_moved = False
        published = False
        try:
            if not clean and (target.exists() or target.is_symlink()):
                shutil.copytree(target, stage, dirs_exist_ok=True)
            result = populate(stage)
            if validate is not None:
                validate(stage)

            if target.exists() or target.is_symlink():
                target.rename(backup)
                incumbent_moved = True
            try:
                stage.rename(target)
                published = True
            except Exception:
                if (
                    incumbent_moved
                    and (backup.exists() or backup.is_symlink())
                    and not (target.exists() or target.is_symlink())
                ):
                    backup.rename(target)
                    incumbent_moved = False
                raise

            if incumbent_moved and (backup.exists() or backup.is_symlink()):
                _remove_path(backup)
                incumbent_moved = False
            return result
        finally:
            if stage_root.exists() or stage_root.is_symlink():
                _remove_path(stage_root)
            # Never delete the only surviving copy of the incumbent if rollback
            # itself failed. A successful publish can safely discard it.
            if (backup.exists() or backup.is_symlink()) and (
                published or target.exists() or target.is_symlink()
            ):
                _remove_path(backup)


__all__ = ["AtomicDirectoryPublisher"]
