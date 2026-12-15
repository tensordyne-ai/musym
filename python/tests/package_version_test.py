# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test how python/package_version.py selects the package version at build time."""

import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "package_version.py"
if not MODULE.is_file():
    pytest.skip("package_version.py is missing from the parent directory", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("package_version", MODULE)
assert _spec is not None
assert _spec.loader is not None
package_version = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package_version)


@pytest.fixture
def source_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "CMakeLists.txt").write_text("project(\n    musym\n    VERSION 1.2.3\n    LANGUAGES CXX)\n")
    monkeypatch.delenv(package_version.SUFFIX_VARIABLE, raising=False)
    return tmp_path


def test_package_version_defaults_to_library_version(source_dir: Path) -> None:
    assert package_version.package_version(source_dir) == "1.2.3"


@pytest.mark.parametrize(
    ("suffix", "version"),
    [("rc1", "1.2.3rc1"), ("a2", "1.2.3a2"), (".post1", "1.2.3.post1"), (".dev4", "1.2.3.dev4"), ("", "1.2.3")],
)
def test_package_version_with_optional_suffix(
    source_dir: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, version: str
) -> None:
    monkeypatch.setenv(package_version.SUFFIX_VARIABLE, suffix)
    assert package_version.package_version(source_dir) == version


@pytest.mark.parametrize("suffix", ["+local", ".1", "4", "!", "release"])
def test_rejects_invalid_suffix_local_version_or_changed_base_version(
    source_dir: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.setenv(package_version.SUFFIX_VARIABLE, suffix)
    with pytest.raises(ValueError, match="1\\.2\\.3|Invalid version"):
        package_version.package_version(source_dir)


def test_sdist_version_takes_precedence_over_environment(source_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (source_dir / "PKG-INFO").write_text("Metadata-Version: 2.4\nName: musym\nVersion: 1.2.3rc1\n")
    assert package_version.package_version(source_dir) == "1.2.3rc1"
    monkeypatch.setenv(package_version.SUFFIX_VARIABLE, ".dev9")
    assert package_version.package_version(source_dir) == "1.2.3rc1"
