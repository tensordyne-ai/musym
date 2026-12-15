# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Python bindings for musym, a library of symbolic integer expressions with reasoning under explicit facts.

Two sorts, ``SymInt`` (integer-valued) and ``SymPredicate`` (relational), each closed under its own operators;
comparison is the one crossing. ``==`` on a ``SymInt`` is structural and returns ``bool``, so values work in containers;
symbolic equality is ``equals()``. Neither sort has a truth value. Reasoning runs under an immutable ``QueryFacts``
snapshot (every free symbol assumed integral) or a mutable ``SymEnv``.

The package ships the shared library libmusym next to its extension module, so every extension module that
links it shares one expression context and one set of reasoning caches.
"""

import atexit
import typing

from musym import _musym
from musym.errors import (
    EvaluationError,
    EvaluationErrorKind,
    SortError,
    SortErrorKind,
    SymbolicError,
)


@atexit.register
def _clear_typing_caches() -> None:
    """Drop the references `typing` holds into user modules, so their symbolic values die before nanobind's leak check.

    `typing._overload_registry` keeps every `@overload` stub and `typing`'s `_tp_cache` keeps every subscripted
    alias such as ``SymInt | Literal[True]``; both pin the defining module's globals, and with them every cache of
    `SymInt` values there. Interpreter shutdown frees that module's globals only after the leak check, which then
    reports those values as leaked. nanobind runs the same cleanup on Python < 3.12 only
    (https://github.com/python/cpython/issues/98253).
    """
    typing.clear_overloads()
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()


QueryFacts = _musym.QueryFacts
ReasoningEffort = _musym.ReasoningEffort
ReasoningPolicy = _musym.ReasoningPolicy
SymEnv = _musym.SymEnv
SymInt = _musym.SymInt
SymPredicate = _musym.SymPredicate
Tribool = _musym.Tribool
clear_reasoning_caches = _musym.clear_reasoning_caches
current_reasoning_policy = _musym.current_reasoning_policy
range_of = _musym.range_of
reasoning_policy = _musym.reasoning_policy
select_default_reasoning_effort = _musym.select_default_reasoning_effort

__all__ = [
    "EvaluationError",
    "EvaluationErrorKind",
    "QueryFacts",
    "ReasoningEffort",
    "ReasoningPolicy",
    "SortError",
    "SortErrorKind",
    "SymEnv",
    "SymInt",
    "SymPredicate",
    "SymbolicError",
    "Tribool",
    "clear_reasoning_caches",
    "current_reasoning_policy",
    "range_of",
    "reasoning_policy",
    "select_default_reasoning_effort",
]
