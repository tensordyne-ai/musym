# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Binding tests for ``musym``: the two sorts, reasoning, errors, and the library's Python contracts."""

import copy
import pickle
import subprocess
import sys
import types
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import musym
import pytest
from musym import (
    QueryFacts,
    ReasoningEffort,
    ReasoningPolicy,
    SymEnv,
    SymInt,
    SymPredicate,
)

POLICIES = [ReasoningPolicy(ReasoningEffort.Medium), ReasoningPolicy(ReasoningEffort.High)]
POLICIES_BY_EFFORT = {effort: ReasoningPolicy(effort) for effort in ReasoningEffort}

X = SymInt.symbol("x")
Y = SymInt.symbol("y")

INT64_MAX = 2**63 - 1


def bounded(symbol: SymInt, low: int, high: int) -> QueryFacts:
    return QueryFacts.from_predicates([symbol >= low, symbol <= high])


@pytest.fixture(autouse=True)
def _reasoning_policy_unchanged() -> Generator[None, None, None]:
    # Catch policy changes before they affect later tests on this thread.
    before = musym.current_reasoning_policy()
    yield
    assert musym.current_reasoning_policy() == before, "the test did not restore the reasoning policy"


# --- parsing and sorts ---------------------------------------------------------------------------------------------


def test_parse_success() -> None:
    assert SymInt.parse("x + 1") == X + 1
    assert SymPredicate.parse("x < 3") == (X < 3)
    # The parser reads rounding functions over divisions and the printer's named division calls alike.
    assert SymInt.parse("floor(x/8)") == SymInt.parse("floordiv(x, 8)") == X.div_floor(8)


def test_parse_syntax_error_is_value_error() -> None:
    with pytest.raises(ValueError, match="cannot parse 'x <'"):
        SymInt.parse("x <")
    with pytest.raises(ValueError, match="expected '\\)'"):
        SymPredicate.parse("(x")
    with pytest.raises(ValueError, match="decimal literals are not supported"):
        SymInt.parse("2.5*x")
    with pytest.raises(ValueError, match="exponent must be an integer literal"):
        SymInt.parse("2**x")
    # Well-formed text whose value leaves int64 is a ValueError too, not a leaked OverflowError or RuntimeError.
    with pytest.raises(ValueError, match="cannot parse '9223372036854775807 \\+ 1'"):
        SymInt.parse("9223372036854775807 + 1")


def test_parse_sort_error_carries_kind_and_detail() -> None:
    with pytest.raises(musym.SortError) as excinfo:
        SymInt.parse("x < 3")
    assert excinfo.value.kind is musym.SortErrorKind.RelationalInIntegerContext
    assert excinfo.value.detail
    assert isinstance(excinfo.value, musym.SymbolicError)

    with pytest.raises(musym.SortError) as excinfo:
        SymPredicate.parse("x + 3")
    assert excinfo.value.kind is musym.SortErrorKind.ArithmeticInPredicateContext


def test_bool_is_rejected_as_symbolic_integer() -> None:
    with pytest.raises(TypeError):
        SymInt(True)
    with pytest.raises(TypeError):
        _ = X + True
    with pytest.raises(TypeError):
        SymInt(1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="^a symbolic integer literal must be an int$"):
        SymInt(X)  # ty: ignore[invalid-argument-type]


def test_exponent_and_exact_divisor_are_checked_like_a_literal() -> None:
    with pytest.raises(TypeError, match="^the exponent must be an int, not a bool$"):
        X.power(True)
    with pytest.raises(TypeError, match="^the exponent must be an int$"):
        X.power(2.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="^the exponent must be non-negative$"):
        X.power(-1)
    with pytest.raises(ValueError, match="^the exponent must be non-negative$"):
        X.power(-(2**70))
    # musym raises OverflowError from 2**63 on, and the binding from 2**64 on.
    with pytest.raises(OverflowError):
        X.power(2**63)
    with pytest.raises(OverflowError, match=r"^the exponent must be below 2\*\*64$"):
        X.power(2**64)
    with pytest.raises(TypeError, match="^the divisor must be an int, not a bool$"):
        X.div_exact(True)
    with pytest.raises(TypeError, match="^the divisor must be an int$"):
        X.div_exact(2.0)  # ty: ignore[invalid-argument-type]
    assert X.power(1) == X
    assert (2 * X).div_exact(2) == X
    assert SymInt(INT64_MAX).div_exact(-INT64_MAX) == -1


# --- equality, hashing, immutability --------------------------------------------------------------------------------


def test_structural_equality_versus_symbolic_equality() -> None:
    assert SymInt.symbol("x") == X
    assert X != Y
    assert X == X + 0  # construction folds the literal
    assert (X + 1 == 1 + X) is True
    assert (X == "x") is False
    # Symbolic equality builds a predicate; it never answers with a bool.
    assert isinstance(X.equals(Y), SymPredicate)
    assert X.equals(Y).prove(QueryFacts()).is_indeterminate()
    assert X.equals(X).prove(QueryFacts()).is_true()
    assert X.not_equals(X).prove(QueryFacts()).is_false()
    with pytest.raises(TypeError):
        bool(X < 3)


def test_sym_int_has_no_truth_value() -> None:
    # Every SymInt would be true otherwise, even SymInt(0).
    for value in (SymInt(0), SymInt(1), X):
        with pytest.raises(TypeError, match="no truth value"):
            bool(value)


@pytest.mark.parametrize(
    "value",
    [
        X,
        SymInt(-7),
        SymInt.parse("floordiv(x + 3, 8) + mod(y, 4)"),
        SymInt.parse("x/2 + y"),
        X.min(Y) * 3,
        X < Y,
        SymPredicate.parse("x + 1 <= 2*y"),
        QueryFacts.from_predicates([X >= 1, X <= Y]),
        musym.Tribool(True),
        musym.Tribool(False),
        musym.Tribool(),
        ReasoningPolicy(ReasoningEffort.High),
    ],
)
def test_values_copy_and_pickle(value: object) -> None:
    assert pickle.loads(pickle.dumps(value)) == value  # noqa: S301 - roundtrip of a value pickled right here
    assert copy.copy(value) == value
    assert copy.deepcopy({"value": value}) == {"value": value}


@pytest.mark.parametrize("name", ["min", "max", "abs", "floor", "ceil", "mod", "pow", "true", "false", "e", "pi"])
def test_symbol_named_like_a_function_or_constant_copies_and_pickles(name: str) -> None:
    # A value travels as its text, so such a name must parse back as the symbol.
    symbol = SymInt.symbol(name)
    for value in (symbol, symbol + 1, X.min(symbol), symbol < 3):
        assert pickle.loads(pickle.dumps(value)) == value  # noqa: S301 - roundtrip of a value pickled right here
        assert copy.deepcopy(value) == value


@pytest.mark.parametrize(("value", "state"), [(X, "y"), (X < Y, "y <= 0")])
def test_setstate_on_a_live_value_is_refused(value: SymInt | SymPredicate, state: str) -> None:
    text = str(value)
    # nanobind warns about the initialized instance and rejects the call.
    with pytest.warns(RuntimeWarning, match="already-initialized"), pytest.raises(TypeError):
        value.__setstate__(state)
    assert str(value) == text


def test_hashing_and_container_keys() -> None:
    assert hash(X) == hash(SymInt.symbol("x"))
    assert {X: 1}[SymInt.symbol("x")] == 1
    assert len({X + 1, 1 + X, X}) == 2
    assert len({X < 3, X < 3, X <= 3}) == 2
    # Strict comparisons are stored as `<=` over the integers.
    assert len({X < 3, X <= 2}) == 1


def test_substitute_accepts_any_mapping() -> None:
    # The annotations matter: a type checker must accept a dict of ints and a dict of expressions.
    ints: dict[SymInt, int] = {X: 3}
    expressions: dict[SymInt, SymInt] = {X: Y + 1}
    assert (X + 1).substitute(ints) == 4
    assert (X + 1).substitute(expressions) == Y + 2
    assert (X < Y).substitute(types.MappingProxyType(ints)) == (SymInt(3) < Y)


@pytest.mark.parametrize("value", [0, -1, -2, 2**61 - 1, 2**61, 2**62, INT64_MAX, -(2**62), -INT64_MAX])
def test_literal_hashes_as_the_equal_int(value: int) -> None:
    # `SymInt(v) == v` holds, so the hashes must agree too.
    literal = SymInt(value)
    assert literal == value
    assert hash(literal) == hash(value)
    by_int: dict[object, str] = {value: "found"}
    by_symint: dict[object, str] = {literal: "found"}
    assert by_int[literal] == "found"
    assert by_symint[value] == "found"


def test_bool_is_not_equal_to_a_literal() -> None:
    assert (SymInt(1) == True) is False  # noqa: E712
    assert (SymInt(0) != False) is True  # noqa: E712


def test_augmented_assignment_leaves_aliases_and_keys_stable() -> None:
    a = SymInt.symbol("a")
    alias = a
    table = {a: "a"}
    a += 1
    assert alias == SymInt.symbol("a")
    assert a == SymInt.symbol("a") + 1
    assert table[alias] == "a"
    assert a not in table


# --- arithmetic ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("lhs", "rhs"), [(7, 2), (-7, 2), (7, -2), (-7, -2)])
def test_floor_and_truncating_division(lhs: int, rhs: int) -> None:
    a, b = SymInt(lhs), SymInt(rhs)
    assert (a // b).evaluate_exact() == lhs // rhs
    assert (a % b).evaluate_exact() == lhs % rhs
    assert a.div_floor(b).evaluate_exact() == lhs // rhs
    assert a.modulo_size(b).evaluate_exact() == lhs % rhs
    truncated = int(lhs / rhs)
    assert a.div_truncate(b).evaluate_exact() == truncated
    assert a.modulo(b).evaluate_exact() == lhs - rhs * truncated
    assert a.div_ceil(b).evaluate_exact() == -((-lhs) // rhs)
    assert (lhs // b).evaluate_exact() == lhs // rhs
    assert (lhs % b).evaluate_exact() == lhs % rhs


def test_division_by_a_literal_zero_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="by zero"):
        _ = X // 0
    with pytest.raises(ValueError, match="by zero"):
        _ = X % 0
    with pytest.raises(ValueError, match="by zero"):
        X.div_ceil(0)
    with pytest.raises(ValueError, match="by zero"):
        X.div_truncate(0)
    with pytest.raises(ValueError, match="by zero"):
        X.modulo(0)


def test_named_operations_and_reflected_operators() -> None:
    assert (3 - X) == -X + 3
    assert (2 * X) == X * 2
    assert abs(SymInt(-4)).evaluate_exact() == 4
    assert SymInt(3).min(SymInt(5)).evaluate_exact() == 3
    assert SymInt(3).max(5).evaluate_exact() == 5
    assert SymInt(2).power(10).evaluate_exact() == 1024
    assert SymInt(13).round_up(4).evaluate_exact() == 16
    assert (-X).free_symbols() == {"x"}
    assert (X + Y).substitute({Y: SymInt(3)}) == X + 3
    assert (X + Y).substitute({Y: 3}) == X + 3
    with pytest.raises(TypeError):
        X.substitute({"x": 3})  # ty: ignore[invalid-argument-type]
    assert not X.is_static()
    assert SymInt(3).is_static()
    assert X.is_symbol()
    assert str(X + 1) == "x + 1"
    assert repr(X) == "SymInt('x')"
    with pytest.raises(TypeError):
        _ = X / 2  # ty: ignore[unsupported-operator]


@pytest.mark.parametrize(
    ("expr", "text"),
    [
        (X.div_floor(8), "floordiv(x, 8)"),
        (X.div_ceil(8), "ceildiv(x, 8)"),
        (X.div_truncate(8), "truncdiv(x, 8)"),
        (X % 8, "mod(x, 8)"),
        (X.div_exact(2), "exactdiv(x, 2)"),
        (X.min(Y), "min(x, y)"),
        (X.max(Y), "max(x, y)"),
        (abs(X), "abs(x)"),
        (X.power(2), "x**2"),
        (2 * X * Y, "2*x*y"),
    ],
)
def test_printed_form_parses_back(expr: SymInt, text: str) -> None:
    assert str(expr) == text
    assert SymInt.parse(text) == expr


BEYOND_INT64 = [INT64_MAX + 1, -(INT64_MAX + 1), 2**200, -(2**200)]


@pytest.mark.parametrize("value", BEYOND_INT64)
def test_literal_beyond_int64_is_an_overflow_error(value: int) -> None:
    with pytest.raises(OverflowError):
        SymInt(value)


@pytest.mark.parametrize("value", BEYOND_INT64)
def test_int_operand_beyond_int64_is_not_a_symbolic_integer(value: int) -> None:
    with pytest.raises(TypeError):
        _ = X + value


@pytest.mark.parametrize("value", BEYOND_INT64)
def test_exact_divisor_beyond_int64_is_an_overflow_error(value: int) -> None:
    with pytest.raises(OverflowError, match=r"^the divisor must lie in \[-\(2\*\*63 - 1\), 2\*\*63 - 1\]$"):
        X.div_exact(value)


def test_result_beyond_int64_is_an_overflow_error() -> None:
    big = SymInt(2**62)
    with pytest.raises(OverflowError):
        _ = big * big
    with pytest.raises(OverflowError):
        _ = SymInt(INT64_MAX) + 1
    with pytest.raises(OverflowError):
        _ = X * 2**62 * 4
    assert SymInt(-INT64_MAX).evaluate_exact() == -INT64_MAX
    # A range endpoint beyond int64 is no finite bound.
    assert musym.range_of(X * X, bounded(X, 0, 2**31)) == (0, 2**62)
    assert musym.range_of(X * X, bounded(X, 0, 2**62)) == (0, None)


def test_int_subclass_converts_by_value() -> None:
    class Named(int):
        def __str__(self) -> str:
            return "Named.BIG"

    assert SymInt(Named(2**40)).evaluate_exact() == 2**40
    with pytest.raises(OverflowError):
        SymInt(Named(2**70))


def test_evaluate_exact_errors() -> None:
    with pytest.raises(musym.EvaluationError) as excinfo:
        X.evaluate_exact()
    assert excinfo.value.kind is musym.EvaluationErrorKind.NotStatic
    # Errors survive a process boundary (multiprocessing, pytest-xdist) with kind and detail intact.
    restored = pickle.loads(pickle.dumps(excinfo.value))  # noqa: S301 - roundtrip of a value pickled right here
    assert type(restored) is musym.EvaluationError
    assert restored.kind is musym.EvaluationErrorKind.NotStatic
    assert str(restored) == str(excinfo.value)
    # A division by zero parses and is undefined when evaluated.
    with pytest.raises(musym.EvaluationError) as undefined:
        SymInt.parse("floor(1/0)").evaluate_exact()
    assert undefined.value.kind is musym.EvaluationErrorKind.Undefined


def test_relation_reports_the_normalized_comparison() -> None:
    # Every comparison is stored as one expression compared with 0: `<`, `>` and `>=` become `<=` over the integers.
    assert (X < Y).relation() == ("<=", X - Y + 1, SymInt(0))
    assert (X <= Y).relation() == ("<=", X - Y, SymInt(0))
    assert (X > Y).relation() == ("<=", Y - X + 1, SymInt(0))
    assert (X >= Y).relation() == ("<=", Y - X, SymInt(0))
    assert X.equals(Y).relation() == ("==", X - Y, SymInt(0))
    assert X.not_equals(Y).relation() == ("!=", X - Y, SymInt(0))
    # `==` and `!=` are stored with a positive first coefficient, not as written.
    assert Y.equals(X).relation() == ("==", X - Y, SymInt(0))
    assert (-X).equals(Y).relation() == ("==", X + Y, SymInt(0))
    assert X.equals(3).relation() == ("==", X - 3, SymInt(0))
    # Coefficients are divided by their gcd, with the constant rounded over the integers.
    assert (2 * X <= 3).relation() == ("<=", X - 1, SymInt(0))
    # The printed form keeps both sides nonnegative.
    assert [str(X < Y), str(X >= 0), str(X.equals(Y)), str(~(X < Y))] == ["x + 1 <= y", "0 <= x", "x == y", "y <= x"]

    # A boolean constant is not a comparison.
    assert SymPredicate.always_true().relation() is None
    assert (2 * X).equals(3) == SymPredicate.always_false()
    # A predicate is one relation: there are no connectives.
    with pytest.raises(TypeError):
        _ = (X < Y) & (Y < X)  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        _ = (X < Y) | (Y < X)  # ty: ignore[unsupported-operator]


# --- proofs and ranges -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", POLICIES)
def test_prove_true_false_indeterminate(policy: ReasoningPolicy) -> None:
    facts = bounded(X, 0, 10)
    assert (X >= 0).prove(facts, policy).is_true()
    assert (X > 10).prove(facts, policy).is_false()
    assert (X >= 5).prove(facts, policy).is_indeterminate()
    assert (X >= 5).prove(facts, policy).value_or(False) is False
    with pytest.raises(RuntimeError):
        (X >= 5).prove(facts, policy).value()


@pytest.mark.parametrize("policy", POLICIES)
def test_range_endpoints(policy: ReasoningPolicy) -> None:
    facts = bounded(X, -3, 10)
    assert musym.range_of(2 * X + 1, facts, policy) == (-5, 21)
    assert musym.range_of(X // 4, facts, policy) == (-1, 2)
    assert (X + 1).simplify(facts, policy) == X + 1
    assert (X - X).simplify(facts, policy) == 0
    assert X.equivalent_to(X + 0, facts, policy).is_true()
    assert X.equivalent_to(Y, facts, policy).is_indeterminate()


def test_range_leaves_out_a_side_without_a_finite_bound() -> None:
    assert musym.range_of(X, QueryFacts()) == (None, None)
    assert musym.range_of(X, QueryFacts.from_predicates([X >= 0])) == (0, None)
    assert musym.range_of(X, QueryFacts.from_predicates([X <= 0])) == (None, 0)


# --- SymEnv and QueryFacts -------------------------------------------------------------------------------------------


def test_snapshot_of_a_symbol_without_facts_has_no_predicates() -> None:
    env = SymEnv()
    assert env.snapshot(["x"]) == QueryFacts()

    # A constant true predicate states nothing and is ignored; a constant false one is rejected.
    env.add_predicate(SymPredicate.always_true())
    assert env.snapshot(["x"]).predicates() == []
    with pytest.raises(ValueError, match="free symbol"):
        env.add_predicate(SymPredicate.always_false())


def test_snapshot_is_independent_of_later_mutation() -> None:
    env = SymEnv()
    env.add_predicate(X >= 0)
    env.add_predicate(X <= 10)
    facts = env.snapshot(["x"])
    env.clear()
    env.add_predicate(X >= 100)
    assert musym.range_of(X, facts) == (0, 10)
    assert (X >= 100).prove(env).is_true()
    assert (X >= 100).prove(facts).is_false()


def test_snapshot_rejects_a_bare_str() -> None:
    with pytest.raises(TypeError):
        SymEnv().snapshot("xy")


def test_wrong_element_type_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        QueryFacts.from_predicates([X < 1, 3])  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        SymEnv().snapshot([1])  # ty: ignore[invalid-argument-type]


def test_queryfacts_canonical_equality_and_hash() -> None:
    a = QueryFacts.from_predicates([X >= 0, X <= 10, X >= 0])
    b = QueryFacts.from_predicates([X <= 10, X >= 0])
    assert a == b
    assert hash(a) == hash(b)
    assert len(a.predicates()) == 2
    assert a != QueryFacts.from_predicates([X >= 1, X <= 10])
    assert QueryFacts() == QueryFacts.from_predicates([])
    assert set(a.predicates()) == {X >= 0, X <= 10}

    env = SymEnv()
    env.add_predicate(X >= 0)
    env.add_predicate(X <= 10)
    assert env.snapshot(["x", "y"]) == a
    assert hash(env.snapshot(["x", "z"])) == hash(a)


def test_concurrent_reasoning_on_snapshots() -> None:
    facts = bounded(X, 0, 1000)

    def work(i: int) -> tuple[tuple[int | None, int | None], bool]:
        expr = X * i + i
        return musym.range_of(expr, facts), (expr >= 0).prove(facts).is_true()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(1, 65)))
    assert results == [((i, 1000 * i + i), True) for i in range(1, 65)]


# --- policies --------------------------------------------------------------------------------------------------------


def test_reasoning_policy_value_semantics() -> None:
    high = ReasoningPolicy(ReasoningEffort.High)
    assert high.effort is ReasoningEffort.High
    assert high == ReasoningPolicy(ReasoningEffort.High)
    assert high != ReasoningPolicy(ReasoningEffort.Medium)
    assert len({high, ReasoningPolicy(ReasoningEffort.High)}) == 1
    assert repr(high) == "ReasoningPolicy(ReasoningEffort.High)"


def test_reasoning_policy_blocks_nest_and_restore() -> None:
    default = musym.current_reasoning_policy()
    low, medium = POLICIES_BY_EFFORT[ReasoningEffort.Low], POLICIES_BY_EFFORT[ReasoningEffort.Medium]
    with musym.reasoning_policy(low) as entered:
        assert entered == low
        assert musym.current_reasoning_policy() == low
        with musym.reasoning_policy(medium):
            assert musym.current_reasoning_policy() == medium
        assert musym.current_reasoning_policy() == low
    assert musym.current_reasoning_policy() == default

    with pytest.raises(ValueError, match="leave"), musym.reasoning_policy(low):
        raise ValueError("leave the block")
    assert musym.current_reasoning_policy() == default


def test_explicit_policy_overrides_the_scoped_policy() -> None:
    facts = QueryFacts.from_predicates([X >= 0, Y >= 0, X + Y <= 8, X <= Y])
    with musym.reasoning_policy(POLICIES_BY_EFFORT[ReasoningEffort.Low]):
        assert musym.range_of(X, facts) == (0, 8)
        assert musym.range_of(X, facts, POLICIES_BY_EFFORT[ReasoningEffort.Medium]) == (0, 4)


def test_reasoning_policy_block_is_per_thread() -> None:
    default = musym.current_reasoning_policy()
    with musym.reasoning_policy(POLICIES_BY_EFFORT[ReasoningEffort.Low]), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(musym.current_reasoning_policy).result() == default

    block = musym.reasoning_policy(POLICIES_BY_EFFORT[ReasoningEffort.Low])
    block.__enter__()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError, match="thread that entered"):
            pool.submit(block.__exit__, None, None, None).result()
        assert musym.current_reasoning_policy() == POLICIES_BY_EFFORT[ReasoningEffort.Low]
    finally:
        block.__exit__(None, None, None)
    assert musym.current_reasoning_policy() == default


def test_reasoning_policy_block_rejects_misuse() -> None:
    low = POLICIES_BY_EFFORT[ReasoningEffort.Low]
    block = musym.reasoning_policy(low)

    def hold() -> Generator[None, None, None]:
        with block:
            yield

    with pytest.raises(RuntimeError, match="not entered"):
        block.__exit__(None, None, None)
    # Restore the policy even if re-entry unexpectedly succeeds.
    with musym.reasoning_policy(musym.current_reasoning_policy()):
        with block, pytest.raises(RuntimeError, match="already been entered"):
            block.__enter__()
        # Exiting the outer block removes the guard, but the generator is still inside its with statement.
        suspended = hold()
        with musym.reasoning_policy(POLICIES_BY_EFFORT[ReasoningEffort.Medium]):
            next(suspended)
        with pytest.raises(RuntimeError, match="already been entered"):
            block.__enter__()
        suspended.close()
        # The context manager can now be reused.
        with block:
            assert musym.current_reasoning_policy() == low


def test_reasoning_policy_block_rejects_entry_on_another_thread() -> None:
    default, low = musym.current_reasoning_policy(), POLICIES_BY_EFFORT[ReasoningEffort.Low]
    block = musym.reasoning_policy(low)
    # Restore the policy even if re-entry on the worker unexpectedly succeeds.
    with musym.reasoning_policy(default), ThreadPoolExecutor(max_workers=1) as pool:
        with block:
            with pytest.raises(RuntimeError, match="already been entered"):
                pool.submit(block.__enter__).result()
            assert musym.current_reasoning_policy() == low
        assert musym.current_reasoning_policy() == default


def test_stale_block_cannot_restore_another_threads_policy() -> None:
    medium = POLICIES_BY_EFFORT[ReasoningEffort.Medium]
    stale = musym.reasoning_policy(POLICIES_BY_EFFORT[ReasoningEffort.Low])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(stale.__enter__).result()

    def leave_stale_block() -> ReasoningPolicy:
        with musym.reasoning_policy(medium):
            # The new worker may have the same thread ID as the one that entered the block.
            with pytest.raises(RuntimeError, match="thread that entered"):
                stale.__exit__(None, None, None)
            return musym.current_reasoning_policy()

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(leave_stale_block).result() == medium


def test_leaving_a_reasoning_policy_block_ends_the_blocks_entered_after_it() -> None:
    default = musym.current_reasoning_policy()

    def hold(policy: ReasoningPolicy) -> Generator[None, None, None]:
        with musym.reasoning_policy(policy):
            yield

    # Two generators suspended inside their blocks can leave them in the order they were entered.
    low, medium = POLICIES_BY_EFFORT[ReasoningEffort.Low], POLICIES_BY_EFFORT[ReasoningEffort.Medium]
    outer, inner = hold(low), hold(medium)
    next(outer)
    next(inner)
    assert musym.current_reasoning_policy() == medium
    outer.close()
    assert musym.current_reasoning_policy() == default
    # A new guard at the same depth must survive the delayed exit of the old one.
    with musym.reasoning_policy(low), musym.reasoning_policy(medium):
        inner.close()
        assert musym.current_reasoning_policy() == medium
    assert musym.current_reasoning_policy() == default


def test_clear_reasoning_caches_keeps_values_and_answers() -> None:
    facts = bounded(X, 1, 8)
    relation = X.div_floor(4) <= 2
    before = relation.prove(facts)
    musym.clear_reasoning_caches()
    assert relation.prove(facts) == before
    assert before.is_true()
    assert bounded(X, 1, 8) == facts


def test_import_does_not_freeze_the_process_default_effort(tmp_path: Path) -> None:
    # Omitted policies resolve at call time, so a fresh process may still select High after importing and even after
    # reasoning with explicit policies; only a call that omits the policy fixes the default.
    script = """
import musym
x = musym.SymInt.symbol("x")
facts = musym.QueryFacts.from_predicates([x >= 0, x <= 3])
assert musym.range_of(x, facts, musym.ReasoningPolicy(musym.ReasoningEffort.Medium)) == (0, 3)
musym.select_default_reasoning_effort(musym.ReasoningEffort.High)
assert musym.current_reasoning_policy().effort is musym.ReasoningEffort.High
assert musym.range_of(x, facts) == (0, 3)
try:
    musym.select_default_reasoning_effort(musym.ReasoningEffort.Medium)
except RuntimeError:
    pass
else:
    raise AssertionError("re-selecting a different default must fail once the default is fixed")
"""
    # A neutral cwd: from the package directory the source tree would shadow the installed wheel on sys.path.
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60, cwd=tmp_path)  # noqa: S603


# --- rounding and substitution --------------------------------------------------------------------------------------


def test_rounding_folds_at_construction_or_under_facts() -> None:
    half = SymInt.parse("(1/2)*x")
    # Every symbol is an integer, so construction removes rounding of an exact quotient.
    assert (X + 1).div_floor(1) == X + 1
    assert (2 * X + 2).div_floor(2) == X + 1
    assert SymInt.parse("floor(x + 1)") == X + 1
    # Rounding of an inexact quotient folds only under facts.
    assert X.div_floor(8).simplify(QueryFacts()) == X.div_floor(8)
    assert X.div_floor(8).simplify(bounded(X, 0, 7)) == 0
    assert (X % 8).simplify(bounded(X, 0, 7)) == X
    with pytest.raises(musym.EvaluationError) as excinfo:
        SymInt.parse("7/2").evaluate_exact()
    assert excinfo.value.kind is musym.EvaluationErrorKind.NotInteger
    assert SymInt(3).is_integer_literal()
    assert not X.is_integer_literal()
    # Range analysis bounds an exact quotient over the values where it is defined: `x/2` needs an even `x`.
    assert musym.range_of(half, bounded(X, 0, 10)) == (0, 5)
    assert musym.range_of(half, bounded(X, 0, 9)) == (0, 4)
    assert musym.range_of(X.div_floor(2), bounded(X, 0, 9)) == (0, 4)


def test_div_exact_checks_static_operands() -> None:
    assert SymInt(12).div_exact(4) == 3
    assert SymInt(2**62).div_exact(2) == 2**61
    half = X.div_exact(2)
    assert str(half) == "exactdiv(x, 2)"
    assert not half.is_integer_valued()
    assert (2 * X).div_exact(2) == X
    with pytest.raises(musym.EvaluationError, match="not divisible") as uneven:
        SymInt(7).div_exact(2)
    assert uneven.value.kind is musym.EvaluationErrorKind.NotInteger
    with pytest.raises(musym.EvaluationError, match="divided by zero") as zero:
        X.div_exact(0)
    assert zero.value.kind is musym.EvaluationErrorKind.Undefined


@pytest.mark.parametrize(
    ("text", "coefficients"),
    [
        ("(1/2)*s + 3", (Fraction(1, 2), Fraction(3))),
        ("s", (Fraction(1), Fraction(0))),
        ("7", (Fraction(0), Fraction(7))),
        ("(1/2)*(s + 4)", (Fraction(1, 2), Fraction(2))),
        ("floor((1/2)*s)", None),
        ("s*s", None),
        ("s + t", None),
    ],
)
def test_affine_coefficients(text: str, coefficients: tuple[Fraction, Fraction] | None) -> None:
    assert SymInt.parse(text).affine_coefficients(SymInt.symbol("s")) == coefficients


def test_substituting_a_zero_divisor_is_undefined() -> None:
    with pytest.raises(musym.EvaluationError) as floored:
        SymInt(64).div_floor(X).substitute({X: 0})
    assert floored.value.kind is musym.EvaluationErrorKind.Undefined


def test_predicate_substitution() -> None:
    predicate = (X + Y) <= 10
    assert predicate.substitute({Y: SymInt(3)}) == (X + 3 <= 10)
    assert predicate.substitute({X: SymInt(1), Y: SymInt(2)}).prove(QueryFacts()).is_true()
    assert predicate.substitute({X: 1, Y: 2}).prove(QueryFacts()).is_true()


@pytest.mark.parametrize(
    ("text", "integer_valued"),
    [
        ("x", True),
        ("x + 1", True),
        ("x*y - 3", True),
        ("x**2", True),
        ("floor((1/2)*x)", True),
        ("max(0, x - 1) + abs(y)", True),
        ("(1/2)*x", False),
        ("(5/2)*x", False),
        ("x**(-1)", False),
    ],
)
def test_is_integer_valued_is_syntactic(text: str, integer_valued: bool) -> None:
    assert SymInt.parse(text).is_integer_valued() is integer_valued
