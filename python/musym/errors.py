# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Python exceptions mirroring the ``std::expected`` error structs of musym.

Each exception carries the error ``kind`` (an enum bound from C++ by name, so it cannot drift from the C++ enumerators)
and the diagnostic ``detail`` string, and all derive from ``SymbolicError`` so a single ``except`` clause can cover the
family. Parse errors are raised as ``ValueError`` instead, because they are not category errors.
"""

import enum

from musym._musym import EvaluationErrorKind, SortErrorKind


class SymbolicError(Exception):
    """Base of the musym error family."""

    kind: enum.Enum
    detail: str

    def __init__(self, kind: enum.Enum, detail: str) -> None:
        # The constructor arguments are the exception args, so pickling (multiprocessing, pytest-xdist) round-trips.
        super().__init__(kind, detail)
        self.kind = kind
        self.detail = detail

    def __str__(self) -> str:
        """Kind name and detail, e.g. ``NotStatic: x``."""
        return f"{self.kind.name}: {self.detail}"


class SortError(SymbolicError):
    """A checked sort conversion failed."""


class EvaluationError(SymbolicError):
    """Exact evaluation of a static expression failed."""


__all__ = [
    "EvaluationError",
    "EvaluationErrorKind",
    "SortError",
    "SortErrorKind",
    "SymbolicError",
]
