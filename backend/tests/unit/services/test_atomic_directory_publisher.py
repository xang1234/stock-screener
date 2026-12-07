from pathlib import Path
import stat

import pytest
from app.services.atomic_directory_publisher import AtomicDirectoryPublisher


def test_atomic_publisher_preserves_destination_when_population_fails(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "value.txt").write_text("previous", encoding="utf-8")

    def fail(stage: Path) -> None:
        (stage / "value.txt").write_text("partial", encoding="utf-8")
        raise RuntimeError("population failed")

    with pytest.raises(RuntimeError, match="population failed"):
        AtomicDirectoryPublisher().publish(destination, fail)

    assert (destination / "value.txt").read_text(encoding="utf-8") == "previous"


def test_atomic_publisher_can_seed_stage_from_existing_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "kept.txt").write_text("kept", encoding="utf-8")

    AtomicDirectoryPublisher().publish(
        destination,
        lambda stage: (stage / "added.txt").write_text("added", encoding="utf-8"),
        clean=False,
    )

    assert (destination / "kept.txt").read_text(encoding="utf-8") == "kept"
    assert (destination / "added.txt").read_text(encoding="utf-8") == "added"


@pytest.mark.parametrize("destination", [".", "nested/.."])
def test_atomic_publisher_rejects_the_working_directory_before_touching_it(
    tmp_path: Path, monkeypatch, destination: str
) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "value.txt").write_text("previous", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="working directory"):
        AtomicDirectoryPublisher().publish(
            Path(destination),
            lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
        )

    assert sorted(path.name for path in tmp_path.iterdir()) == ["nested", "value.txt"]
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == "previous"


def test_atomic_publisher_accepts_a_relative_destination(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    AtomicDirectoryPublisher().publish(
        Path("site"),
        lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
    )

    assert (tmp_path / "site" / "value.txt").read_text(encoding="utf-8") == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["site"]


def test_atomic_publisher_preserves_umask_directory_permissions(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    destination = tmp_path / "published"

    AtomicDirectoryPublisher().publish(
        destination,
        lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
    )

    assert stat.S_IMODE(destination.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["published", "reference"]


def test_atomic_publisher_resolves_parent_symlinks_before_dotdot(
    tmp_path: Path,
) -> None:
    releases = tmp_path / "releases"
    run_dir = releases / "r1"
    run_dir.mkdir(parents=True)
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / "current").symlink_to(run_dir)
    (exports / "site").mkdir()
    (exports / "site" / "sentinel.txt").write_text("keep", encoding="utf-8")

    AtomicDirectoryPublisher().publish(
        exports / "current" / ".." / "site",
        lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
    )

    assert (releases / "site" / "value.txt").read_text(encoding="utf-8") == "new"
    assert (exports / "site" / "sentinel.txt").read_text(encoding="utf-8") == "keep"


def test_atomic_publisher_replaces_final_symlink_without_following_it(
    tmp_path: Path,
) -> None:
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    (real_target / "old.txt").write_text("untouched", encoding="utf-8")
    link = tmp_path / "published"
    link.symlink_to(real_target)

    AtomicDirectoryPublisher().publish(
        link,
        lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
    )

    assert not link.is_symlink()
    assert (link / "value.txt").read_text(encoding="utf-8") == "new"
    assert (real_target / "old.txt").read_text(encoding="utf-8") == "untouched"


def test_atomic_publisher_replaces_broken_symlink_without_leaking_backup(
    tmp_path: Path,
) -> None:
    link = tmp_path / "published"
    link.symlink_to(tmp_path / "missing_target")

    AtomicDirectoryPublisher().publish(
        link,
        lambda stage: (stage / "value.txt").write_text("new", encoding="utf-8"),
    )

    assert not link.is_symlink()
    assert (link / "value.txt").read_text(encoding="utf-8") == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["published"]
