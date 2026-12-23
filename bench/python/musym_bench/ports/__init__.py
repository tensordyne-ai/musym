# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""The ports of peer libraries' test suites, by corpus name (bench/CORPORA.md, Ported corpora; `base` defines a port).

Import fails if two ports use the same corpus name or try to install different licence texts at the same path under
corpora/licenses/.
"""

import pathlib

# One port per line.
from musym_bench.ports import (
    halide,
    halide_rule_instances,
    halide_rules,
    jax,
    tinygrad,
    tvm,
    xla,
)
from musym_bench.ports.base import Port, license_path


def registry(ports: list[Port]) -> dict[str, Port]:
    """Index ports by corpus name. Raise ValueError for duplicate names or conflicting licence files."""
    result: dict[str, Port] = {}
    copies: dict[str, str] = {}
    for port in ports:
        if port.name in result:
            raise ValueError(f"two ports write the corpus {port.name}")
        result[port.name] = port
        for upstream in port.provenance.licenses:
            name = license_path(pathlib.Path(), port.provenance, upstream).name
            digest = port.provenance.files[upstream]
            if copies.setdefault(name, digest) != digest:
                raise ValueError(f"two licence files of different bytes would be copied to {name}")
    return result


# One port per line.
PORTS = registry(
    [
        xla.PORT,
        tinygrad.PORT,
        tvm.PORT,
        halide.PORT,
        halide_rules.PORT,
        halide_rule_instances.PORT,
        jax.PORT,
    ]
)
