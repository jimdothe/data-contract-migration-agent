"""Distribution path fixtures, not benchmark data."""

import importlib.util
import tarfile
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "distribution_check", Path(__file__).parents[1] / "scripts/check_dist.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
check = _MODULE.check
validate_names = _MODULE.validate_names


@pytest.mark.parametrize(
    "name",
    [
        "package/.runs/snapshot/.env.example",
        "package/.data/source.duckdb",
        "package/.venv/module.py",
        "package/.git/config",
        "package/.env",
        "package/.env.production",
        "package/customer.sqlite3",
        "package/__pycache__/module.pyc",
        "../outside.py",
        "/absolute.py",
    ],
)
def test_local_state_and_private_configuration_are_rejected(name):
    with pytest.raises(ValueError):
        validate_names(["package/LICENSE", "package/NOTICE", name])


@pytest.mark.parametrize("missing", ["LICENSE", "NOTICE"])
def test_license_and_upstream_notices_are_required(missing):
    with pytest.raises(ValueError):
        validate_names([name for name in ("LICENSE", "NOTICE") if name != missing])


def test_public_example_and_package_source_are_allowed():
    validate_names(["package/LICENSE", "package/NOTICE", "package/.env.example", "dcma/api.py"])


def test_both_distribution_formats_are_checked(tmp_path):
    for name in ("LICENSE", "NOTICE"):
        (tmp_path / name).write_text("generic packaging fixture")
    with tarfile.open(tmp_path / "package.tar.gz", "w:gz") as archive:
        for name in ("LICENSE", "NOTICE"):
            archive.add(tmp_path / name, arcname=f"package/{name}")
    with zipfile.ZipFile(tmp_path / "package.whl", "w") as archive:
        for name in ("LICENSE", "NOTICE"):
            archive.writestr(f"package.dist-info/licenses/{name}", "generic fixture")
    assert check(tmp_path) == 2


def test_missing_build_outputs_are_not_success(tmp_path: Path):
    with pytest.raises(ValueError):
        check(tmp_path)
