# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""TVM answerer tests require the `tvm` extra."""

import itertools
import multiprocessing
import pathlib
import subprocess
import sys
import time
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("tvm")

from musym_bench import tvm_answers  # after the skip: the module imports TVM

RELATIONS = {
    "<=": lambda value: value <= 0,
    "<": lambda value: value < 0,
    ">=": lambda value: value >= 0,
    ">": lambda value: value > 0,
    "==": lambda value: value == 0,
}


def relation(text: str) -> tuple:
    parsed = tvm_answers.Parser().relation(text)
    assert isinstance(parsed, tuple)
    return parsed


def answers(queries: list[tuple[str, str]], facts: list[str], *, z3: bool = False) -> list[str]:
    limits = tvm_answers.Limits() if z3 else None
    group = (facts, [(index, kind, text) for index, (kind, text) in enumerate(queries)], 1, limits)
    results, _setup, changed = tvm_answers.answer_group(group)
    assert changed == 0
    return [result.text for _index, result in results]


def test_linear_bounds_match_enumeration() -> None:
    domain = range(-40, 41)
    for scale, offset, operator in itertools.product(range(-4, 5), range(-9, 10), RELATIONS):
        if scale == 0:
            continue
        holds = [x for x in domain if RELATIONS[operator](scale * x + offset)]
        try:
            bound = tvm_answers.bound((operator, ("+", ("*", scale, "x"), offset), 0))
        except tvm_answers.UnsupportedError:
            assert not holds, (scale, offset, operator)
            continue
        assert bound is not None
        name, low, high = bound
        within = [x for x in domain if (low is None or x >= low) and (high is None or x <= high)]
        assert (name, within) == ("x", holds), (scale, offset, operator)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("7 >= x", ("x", None, 7), id="a literal on the left"),
        pytest.param("1 + x <= 8", ("x", None, 7), id="a sum with a literal"),
        pytest.param("-2*x >= -8", ("x", None, 4), id="a negative coefficient"),
        pytest.param("x*(-2) >= 3", ("x", None, -2), id="a negative coefficient on the right"),
        pytest.param("x <= 2*y", None, id="two symbols"),
        pytest.param("mod(x, 4) <= 2", None, id="a function of the symbol"),
        pytest.param("x != 3", None, id="a disequality"),
    ],
)
def test_bound(text: str, expected: tuple | None) -> None:
    assert tvm_answers.bound(relation(text)) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("2*n == s + t", ("s", ("-", ("*", 2, "n"), "t")), id="first eligible symbol by name"),
        pytest.param("s9 == s0*s1", ("s9", ("*", "s0", "s1")), id="a product on the other side"),
        pytest.param("2*x == 4*y", None, id="no unit coefficient"),
        pytest.param("x == x*y + 1", None, id="the symbol occurs twice"),
    ],
)
def test_solve(text: str, expected: tuple | None) -> None:
    assert tvm_answers.solve(relation(text)) == expected


def test_encode_keeps_the_facts_of_a_bound_symbol() -> None:
    facts = tvm_answers.parse_facts(
        tvm_answers.Parser(), ["0 <= s", "s <= 128", "2*n == s + t", "Contains(n, Integers)"]
    )
    constraints, bindings = tvm_answers.encode(facts)
    value = ("-", ("*", 2, "n"), "t")
    assert bindings == {"s": value}
    assert (">=", "s", 0) in constraints
    assert ("<=", "s", 128) in constraints
    assert ("<=", value, 128) in constraints


@pytest.mark.parametrize("z3", [False, True])
def test_binds_a_symbol_with_a_residue(*, z3: bool) -> None:
    facts = ["mod(x, 128) == 0", "0 <= x", "x <= 0", "y <= 3"]
    assert answers([("canon", "x"), ("prove", "y <= 3")], facts, z3=z3) == ["0", "True"]
    facts = ["mod(b, 4) == 3", "b == 4 - c", "0 <= c", "c <= 1"]
    assert answers([("range", "b"), ("prove", "b + c == 4")], facts, z3=z3) == ["3,4", "True"]


def test_encode_binds_a_symbol_whose_bounds_meet() -> None:
    parser = tvm_answers.Parser()
    assert tvm_answers.encode(tvm_answers.parse_facts(parser, ["0 <= x", "x <= 0"]))[1] == {"x": 0}
    with pytest.raises(tvm_answers.UnsupportedError):
        tvm_answers.encode(tvm_answers.parse_facts(parser, ["1 <= x", "x <= 0"]))


@pytest.mark.parametrize("facts_for_x", [["x == 3"], ["3 <= x", "x <= 3"], ["2*x == 6"], ["-x >= -3", "x > 2"]])
def test_substitute_known_value_in_other_facts(facts_for_x: list[str]) -> None:
    queries = [("prove", "y <= 4"), ("range", "y"), ("canon", "mod(t, 3)")]
    assert answers(queries, [*facts_for_x, "x*y <= 12", "mod(t, x) == 0"]) == ["True", "-inf,4", "0"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("floor((1/2)*x)", "x // T.int64(2)", id="a literal denominator"),
        pytest.param("ceiling(x/y)", "x * T.int64(-1) // y * T.int64(-1)", id="a ceiling as a negated floor"),
        pytest.param("truncdiv(x, 4)", "T.Div(x, T.int64(4))", id="a truncating division"),
        pytest.param("ceildiv(-7, 2)", "T.int64(-3)", id="a ceiling of literals"),
        pytest.param("truncdiv(-7, 2)", "T.int64(-3)", id="a truncation of literals"),
        pytest.param("(1/2)*x + (1/3)*y", "(T.int64(3) * x + T.int64(2) * y) // T.int64(6)", id="a common denominator"),
        pytest.param("x**(-1)*y", "y // x", id="a negative exponent"),
    ],
)
def test_expression(text: str, expected: str) -> None:
    assert str(tvm_answers.Translator().expression(tvm_answers.Parser().expression(text))) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("(1/2)*x <= 3", "x <= T.int64(6)", id="multiplied through by the denominator"),
        pytest.param("0 == mod(t, 64)", "t % T.int64(64) == T.int64(0)", id="the literal moves to the right"),
        pytest.param("5 < x", "x > T.int64(5)", id="the relation is mirrored"),
        pytest.param("3 <= 4", "True", id="two literals"),
    ],
)
def test_relation(text: str, expected: str) -> None:
    assert str(tvm_answers.Translator().relation(relation(text))) == expected


def test_unsupported_queries() -> None:
    queries = [("canon", "x + 9223372036854775808"), ("canon", "x**65"), ("canon", "floor(x/0)"), ("canon", "x +")]
    assert answers(queries, []) == ["!unsupported", "!unsupported", "!unsupported", "!unparsed"]


@pytest.mark.parametrize(
    ("kind", "text", "facts"),
    [
        pytest.param("prove", "1/x == 0", ["x == 2"], id="a comparison of a symbolic quotient"),
        pytest.param("prove", "y <= 1", ["x == 5", "1 <= y", "x/y > 2"], id="a symbolic quotient in a fact"),
        pytest.param("canon", "2*abs(1/2)", [], id="abs"),
        pytest.param("canon", "2*mod(x/2, 2)", [], id="mod"),
        pytest.param("range", "2*min(x/2, 5)", ["x == 1"], id="min"),
        pytest.param("prove", "max(x/2, 0) == 0", ["x == 1"], id="max"),
    ],
)
def test_rational_operands_are_unsupported(kind: str, text: str, facts: list[str]) -> None:
    # Rounding the fractional operand would change the answer in each case.
    assert answers([(kind, text)], facts) == ["!unsupported"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("max(9223372036854775807, 1)*2", "!unsupported", id="max"),
        pytest.param("min(9223372036854775807, 5) + 9223372036854775807", "!unsupported", id="min"),
        pytest.param("mod(7, 4)*9223372036854775807", "!unsupported", id="mod"),
        pytest.param("0*x + 9223372036854775807 + 9223372036854775807", "!unsupported", id="a product with zero"),
        pytest.param("max(9223372036854775807, 1)*2 - 9223372036854775807", "9223372036854775807", id="back in range"),
    ],
)
def test_literal_arithmetic_stays_exact_after_tvm_folding(text: str, expected: str) -> None:
    assert answers([("canon", text)], []) == [expected]


def test_exact_quotients_are_integers() -> None:
    queries = [("prove", "exactdiv(x, y) >= 2"), ("prove", "mod(exactdiv(x, 4), 2) == 0"), ("canon", "abs(4/2)")]
    assert answers(queries, ["x == 8", "y == 2"]) == ["True", "True", "2"]
    # Since x is an integer, substituting y/2 for x inside max is exact.
    assert answers([("prove", "y <= 6")], ["x == y/2", "max(x, 0) <= 3", "x <= 3"]) == ["True"]


def test_all_query_kinds_with_shared_facts() -> None:
    facts = ["1 <= x", "x <= 3", "0 == mod(t, 64)"]
    queries = [
        ("prove", "x >= 1"),
        ("prove", "x > 3"),
        ("prove", "x >= 2"),
        ("range", "floor((1/2)*x)"),
        ("sign", "x"),
        ("canon", "floordiv(4*x, 2)"),
        ("canon", "mod(t, 32)"),
        ("range", "y"),
    ]
    assert answers(queries, facts) == ["True", "False", "Indeterminate", "0,1", "Positive", "(x*2)", "0", "-inf,inf"]


def test_a_binding_keeps_the_bounds_of_its_symbol() -> None:
    facts = ["0 <= s", "s <= 128", "2*n == s + t"]
    assert answers([("prove", "s <= 128"), ("prove", "2*n - t <= 128"), ("prove", "s >= 0")], facts) == ["True"] * 3


def test_contradictory_facts_leave_the_queries_unanswered() -> None:
    assert answers([("prove", "x >= 0"), ("range", "x")], ["1 <= x", "x <= 0"]) == ["!unsupported", "!unsupported"]


def test_z3_decides_a_bound_through_another_symbol() -> None:
    facts = ["x < y", "y <= 10"]
    assert answers([("prove", "x <= 9")], facts) == ["Indeterminate"]
    assert answers([("prove", "x <= 9")], facts, z3=True) == ["True"]


def test_z3_retries_each_open_proof_on_a_fresh_analyzer() -> None:
    facts = tvm_answers.parse_facts(tvm_answers.Parser(), ["x < y", "y <= 10"])
    prepared = tvm_answers.prepare(facts, tvm_answers.Limits())
    queries = [("prove", "y <= 10"), ("prove", "x <= 8"), ("prove", "x <= 7"), ("range", "y")]
    with prepared.scopes, patch.object(tvm_answers, "prepare", wraps=tvm_answers.prepare) as prepare:
        results = [tvm_answers.ask(prepared, kind, text).text for kind, text in queries]
    assert results == ["True", "Indeterminate", "Indeterminate", "-inf,10"]
    # Only `x <= 8` and `x <= 7` ask z3.
    assert len(prepare.mock_calls) == results.count("Indeterminate")


def test_proof_times_cover_only_analyzer_calls_and_the_setup_for_z3() -> None:
    prepared = tvm_answers.prepare([], tvm_answers.Limits(rlimit=10_000))
    with prepared.scopes, patch.object(tvm_answers, "time") as clock:
        # The calls take 1, 2, 3 and 4 ns, the setup between them 50 ns, and 100 ns pass between measurements.
        clock.perf_counter_ns.side_effect = [0, 1, 101, 103, 203, 253, 353, 356, 456, 460]
        assert tvm_answers.ask(prepared, "prove", "x <= y") == tvm_answers.TimedAnswer("Indeterminate", 1, 60)


def test_timeout_skips_retries_and_continues_with_next_query(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = multiprocessing.get_context("fork").Value("i", 0)
    ask = tvm_answers.ask

    def slow(prepared: tvm_answers.Prepared, kind: str, text: str) -> tvm_answers.TimedAnswer:
        if text == "x >= 1":
            asked.value += 1
            time.sleep(60)
        return ask(prepared, kind, text)

    monkeypatch.setattr(tvm_answers, "ask", slow)
    monkeypatch.setattr(tvm_answers, "CHILD", tvm_answers.Child())
    queries = [(0, "range", "x"), (1, "prove", "x >= 1"), (2, "prove", "x <= 3")]
    group = (["1 <= x", "x <= 3"], queries, 2, tvm_answers.Limits(deadline=0.5))
    results, setup, changed = tvm_answers.answer_group(group)
    assert [result.text for _index, result in results] == ["1,3", "!timeout", "True"]
    assert (results[1][1].call_ns, results[1][1].full_ns) == (500_000_000, 500_000_000)
    assert (asked.value, changed) == (1, 0)
    assert setup is not None


def test_tvm_z3_resumes_after_a_crash() -> None:
    queries = [("canon", "x"), ("canon", "((x**64)**64)**16"), ("prove", "x <= x")]
    assert answers(queries, [], z3=True) == ["x", "!unsupported", "True"]


def test_tvm_exits_on_worker_crash(tmp_path: pathlib.Path) -> None:
    corpus = tmp_path / "c.tsv"
    corpus.write_text("canon\t1\t((x**64)**64)**16\t\n")
    command = [sys.executable, "-m", "musym_bench.tvm_answers", str(corpus), str(tmp_path / "answers")]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=60)  # noqa: S603  # this package
    assert result.returncode != 0
    assert "BrokenProcessPool" in result.stderr


def test_repeated_passes_keep_the_fastest_times_and_count_changed_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    passes = iter([[("True", 5), ("True", 5)], [("True", 2), ("Indeterminate", 2)]])

    def one_pass(*_args: Any) -> list[Any]:
        return [None, *(tvm_answers.TimedAnswer(text, ns, ns) for text, ns in next(passes))]

    monkeypatch.setattr(tvm_answers, "ordered_answers", one_pass)
    queries = [(0, "prove", "x <= 1"), (1, "prove", "x <= 2")]
    results, _setup, changed = tvm_answers.answer_group(([], queries, 2, None))
    expected = [tvm_answers.TimedAnswer("True", 2, 2), tvm_answers.TimedAnswer("True", 5, 5)]
    assert ([result for _index, result in results], changed) == (expected, 1)


def test_full_time_covers_the_fact_encoding() -> None:
    queries = [(0, "prove", "x +"), (1, "prove", "x >= 1"), (2, "range", "x")]
    answered, setup, _changed = tvm_answers.answer_group((["1 <= x", "x <= 3"], queries, 2, None))
    results = [result for _index, result in answered]
    assert [result.text for result in results] == ["!unparsed", "True", "1,3"]
    assert (results[0].call_ns, results[0].full_ns) == (0, 0)
    assert all(0 < result.call_ns <= result.full_ns for result in results[1:])
    assert setup is not None
    assert (setup.kind, setup.payer) == ("prepare", 2)
    assert 0 < setup.nanoseconds <= results[1].full_ns - results[1].call_ns
