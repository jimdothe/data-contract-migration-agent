"""Reject local state, databases or private configuration in built distributions."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

FORBIDDEN_PARTS = {".data", ".runs", ".venv", ".git", "__pycache__"}
DATABASE_SUFFIXES = {".duckdb", ".sqlite", ".sqlite3", ".db", ".pyc"}


def validate_names(names: list[str]) -> None:
    for name in names:
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or FORBIDDEN_PARTS.intersection(path.parts)
            or path.suffix in DATABASE_SUFFIXES
            or (path.name.startswith(".env") and path.name != ".env.example")
        ):
            raise ValueError("Distribution includes local state or private configuration")
    if not any(PurePosixPath(name).name == "LICENSE" for name in names):
        raise ValueError("Distribution is missing the software license")
    if not any(PurePosixPath(name).name == "NOTICE" for name in names):
        raise ValueError("Distribution is missing third-party notices")


def check(directory: Path) -> int:
    artifacts = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if not artifacts:
        raise ValueError("No built distributions found")
    for artifact in artifacts:
        if artifact.suffix == ".whl":
            with zipfile.ZipFile(artifact) as package:
                validate_names(package.namelist())
        else:
            with tarfile.open(artifact) as package:
                validate_names(package.getnames())
    return len(artifacts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        count = check(args.directory)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Distribution verification failed: {error}\n")
    print(f"Verified {count} built distributions: licenses present, local state excluded")


if __name__ == "__main__":
    main()
