from pathlib import Path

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
