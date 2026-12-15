# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Check that a separately built extension can use the installed package's SymInt bindings.

Building against the installed package exercises the same linking and type registration
that a downstream library relies on. Run this file explicitly with pytest after adding
the extension's build directory to PYTHONPATH.
"""

import importlib
import sys
from pathlib import Path

import musym
import pytest

# Only the integration test builds this module. Load it after musym registers SymInt.
extension = importlib.import_module("musym_test_extension")


def test_exchange_symint() -> None:
    x = musym.SymInt.symbol("x")
    assert extension.twice(x) == x + x
    # Both modules share an expression context, so the same name must identify the same symbol.
    assert extension.symbol("x") == x
    assert extension.twice(extension.symbol("y")).free_symbols() == {"y"}


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux /proc/self/maps")
def test_only_package_libmusym_loaded() -> None:
    # Exchanging SymInt objects doesn't tell us which libraries the loader picked up.
    # A second copy of libmusym would have its own expression context and reasoning caches.
    with Path("/proc/self/maps").open() as maps:
        loaded = {Path(line.split(maxsplit=5)[5].rstrip()).resolve() for line in maps if "/libmusym." in line}
    package_dir = Path(musym.__file__).resolve().parent
    assert len(loaded) == 1
    assert {path.parent for path in loaded} == {package_dir}
