# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Derive the Python package version from the C++ project version or source distribution metadata.

In a checkout, set MUSYM_VERSION_SUFFIX to build a pre-release (`rc1`), post-release (`.post1`) or
development release (`.dev2`) without changing the C++ project version, the libmusym version or its SONAME.
"""

import os
import re
from collections.abc import Mapping
from pathlib import Path

# scikit-build-core calls this module and depends on packaging.
from packaging.version import Version

SUFFIX_VARIABLE = "MUSYM_VERSION_SUFFIX"


def package_version(source_dir: Path) -> str:
    """Return the version of the package built from `source_dir`."""
    # Installers may build the wheel without the original MUSYM_VERSION_SUFFIX. Always use the version
    # recorded in the source distribution, even if the environment now specifies a different suffix.
    package_info = source_dir / "PKG-INFO"
    if package_info.is_file():
        version_match = re.search(r"^Version: (\S+)$", package_info.read_text(encoding="utf-8"), re.MULTILINE)
        if version_match is None:
            raise RuntimeError(f"Missing or malformed Version field in {package_info}")
        return version_match.group(1)

    project = re.search(
        r"project\(\s*musym\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)",
        (source_dir / "CMakeLists.txt").read_text(encoding="utf-8"),
    )
    if project is None:
        raise RuntimeError("Could not read the musym project version from CMakeLists.txt")
    library_version = project.group(1)

    suffix = os.environ.get(SUFFIX_VARIABLE, "")
    version = Version(library_version + suffix)
    if version.base_version != library_version or version.local is not None:
        raise ValueError(
            f"{SUFFIX_VARIABLE}={suffix!r} must be a pre-release, post-release or development suffix "
            f"for {library_version} (for example rc1, .post1 or .dev2)"
        )
    return str(version)


def dynamic_metadata(settings: Mapping[str, object], project: Mapping[str, object]) -> dict[str, str]:  # noqa: ARG001
    """Provide `version` to scikit-build-core, which runs in the source directory."""
    return {"version": package_version(Path.cwd())}
