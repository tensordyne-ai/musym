# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Smoke tests for the native (nanobind) bindings exposed by ``musym``."""

import musym
import pytest


def test_tribool_kleene_logic() -> None:
    t, f, i = musym.Tribool(True), musym.Tribool(False), musym.Tribool()

    assert (t & i).is_indeterminate()
    assert (f & i).is_false()
    assert (t | i).is_true()
    assert (f | i).is_indeterminate()
    assert (~i).is_indeterminate()
    assert (~t).is_false()
    assert i.is_indeterminate()
    assert i == musym.Tribool()
    assert i != t


def test_tribool_value() -> None:
    assert musym.Tribool(True).value() is True
    assert musym.Tribool().value_or(False) is False
    with pytest.raises(RuntimeError):
        musym.Tribool().value()


def test_tribool_does_not_compare_with_bool() -> None:
    true = True
    for value in (musym.Tribool(True), musym.Tribool(False), musym.Tribool()):
        with pytest.raises(TypeError, match="is_true"):
            _ = value == true
        with pytest.raises(TypeError, match="is_true"):
            _ = true != value
        with pytest.raises(TypeError):
            _ = value & true  # ty: ignore[unsupported-operator]
    # Any other type compares unequal.
    assert musym.Tribool(True) != 1
    assert musym.Tribool(True) != "true"


def test_tribool_lookup_among_bools_raises() -> None:
    verdict = musym.Tribool(True)
    with pytest.raises(TypeError, match="is_true"):
        {True: "yes", False: "no"}.get(verdict)
    with pytest.raises(TypeError, match="is_true"):
        _ = verdict in {True, False}
    with pytest.raises(TypeError, match="is_true"):
        _ = verdict in [True, False]
    assert {1: "yes"}.get(verdict) is None


def test_tribool_has_no_truth_value() -> None:
    for value in (musym.Tribool(True), musym.Tribool(False), musym.Tribool()):
        with pytest.raises(TypeError):
            bool(value)
