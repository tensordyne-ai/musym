# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests referee claim selection, verdicts on planted answers and exit status."""

import itertools
import math
import pathlib
import re
import subprocess
import sys
import time
from fractions import Fraction

import pytest
import z3
from musym_bench import referee
from musym_bench.answers import Answer
from musym_bench.referee import selected, verdict, verdict_within

RLIMIT = 10_000_000
MIXED = "range: tighter at one end, looser at the other"
TIGHTER, FORM, DECIDES = "other: range: tighter", "other: canon form: differs", "other: prove: only other decides"


@pytest.mark.parametrize(
    ("kind", "query", "facts", "baseline", "other", "expected"),
    [
        pytest.param(
            "range",
            "x",
            ["5 <= x", "x <= 12"],
            "0,10",
            "5,15",
            [(f"other: {MIXED}", "valid"), (f"baseline: {MIXED}", "invalid")],
            id="x can be 12, above the baseline's upper end",
        ),
        pytest.param("range", "x", ["5 <= x", "x <= 12"], "0,15", "5,12", [(TIGHTER, "valid")], id="tighter range"),
        pytest.param(
            "canon", "floor((1/2)*x)", [], "floor((1/2)*x)", "x - floor((1/2)*x)", [(FORM, "invalid")], id="wrong form"
        ),
        pytest.param(
            "canon",
            "floor((1/2)*x)",
            ["0 == mod(x, 2)"],
            "floor((1/2)*x)",
            "exactdiv(x, 2)",
            [(FORM, "valid")],
            id="exact division under a divisibility fact",
        ),
        # A remainder has the sign of its divisor, and floor rounds a negative quotient down, not toward zero.
        pytest.param(
            "prove", "mod(x, -3) <= 0", [], "Indeterminate", "True", [(DECIDES, "valid")], id="remainder sign"
        ),
        pytest.param(
            "prove", "mod(x, -3) >= 0", [], "Indeterminate", "True", [(DECIDES, "invalid")], id="wrong remainder sign"
        ),
        pytest.param(
            "range",
            "floor(-(1/2)*x)",
            ["0 <= x", "x <= 5"],
            "-inf,inf",
            "-3,0",
            [(TIGHTER, "valid")],
            id="floor of a negative quotient",
        ),
        pytest.param(
            "range",
            "floor(-(1/2)*x)",
            ["0 <= x", "x <= 5"],
            "-inf,inf",
            "-2,0",
            [(TIGHTER, "invalid")],
            id="floor rounded toward zero",
        ),
        pytest.param(
            "sign",
            "floor(-(1/2)*x)",
            ["0 <= x"],
            "Indeterminate",
            "NonPositive",
            [("other: sign: tighter", "valid")],
            id="tighter sign",
        ),
        pytest.param("range", "x", ["0 <= x", "x <= 3"], "0,3", "0,3", [], id="equal ranges select nothing"),
        pytest.param(
            "prove",
            "0 <= x",
            ["1 <= x"],
            "!error",
            "True",
            [("other: prove: unanswered by baseline", "valid")],
            id="a proof the baseline does not answer",
        ),
        pytest.param(
            "canon",
            "x - x",
            [],
            "!unrepresentable",
            "1",
            [("other: canon: unanswered by baseline", "invalid")],
            id="a wrong fold the baseline does not answer",
        ),
        pytest.param("prove", "0 <= x", [], "!error", "Indeterminate", [], id="nothing claimed selects nothing"),
        pytest.param("range", "x", [], "!error", "-inf,inf", [], id="an unbounded range selects nothing"),
        # z3 decides this over integer sorts; with every symbol wrapped in ToReal it runs out of its resource limit.
        pytest.param(
            "range", "x - y", ["x > y"], "-inf,inf", "1,inf", [(TIGHTER, "valid")], id="a strict inequality of integers"
        ),
        pytest.param("range", "x - y", ["x > y"], "-inf,inf", "2,inf", [(TIGHTER, "invalid")], id="too tight by one"),
        # z3 finds a = b = -2, c = -9 over real terms; over integer terms it runs out of its resource limit.
        pytest.param(
            "canon",
            "min(floor(floor(c/b)/a), floor((a + a*b)/b))",
            [],
            "min(floordiv(floordiv(c, b), a), floordiv(a + a*b, b))",
            "min(floordiv(c, b*a), floordiv(a + b*a, b))",
            [(FORM, "invalid")],
            id="nested floor divisions merged for a negative divisor",
        ),
        # Ranges cover integer values only, so exclude 1/2 and 3/2 and keep 1.
        pytest.param(
            "range",
            "(1/2)*x",
            ["1 <= x", "x <= 3"],
            "-inf,inf",
            "1,1",
            [(TIGHTER, "valid")],
            id="the integers a quotient takes",
        ),
        pytest.param(
            "range",
            "(1/2)*x",
            ["1 <= x", "x <= 5"],
            "-inf,inf",
            "1,1",
            [(TIGHTER, "invalid")],
            id="the quotient can be 2",
        ),
        pytest.param(
            "sign",
            "(1/2)*x",
            ["1 <= x"],
            "Indeterminate",
            "Positive",
            [("other: sign: tighter", "valid")],
            id="the sign of a quotient",
        ),
    ],
)
def test_referee_selects_and_judges(
    kind: str, query: str, facts: list[str], baseline: str, other: str, expected: list[tuple[str, str]]
) -> None:
    """The referee selects the expected claims of one query and gives each the expected verdict."""
    labels, jobs = selected(
        [(kind, query, facts)],
        ([Answer(kind, 0, baseline)], [Answer(kind, 0, other)]),
        ([baseline], [other]),
        every=0,
    )
    assert [(label, verdict(job, RLIMIT)) for (_line, label), job in zip(labels, jobs, strict=True)] == expected


def exact(a: Fraction, b: Fraction) -> Fraction:
    """`exactdiv`, which is undefined for an inexact quotient, as a division by zero is."""
    if (a / b).denominator != 1:
        raise ZeroDivisionError
    return a / b


FUNCTIONS = {
    "F": Fraction,
    "floor": math.floor,
    "ceiling": math.ceil,
    "truncate": math.trunc,
    "mod": lambda a, b: a - b * math.floor(a / b),
    "floordiv": lambda a, b: math.floor(a / b),
    "ceildiv": lambda a, b: math.ceil(a / b),
    "truncdiv": lambda a, b: math.trunc(a / b),
    "exactdiv": exact,
}


@pytest.mark.parametrize("real_terms", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "floor((1/2)*x) + ceiling(x/3) - truncate(-(1/2)*x + y/3)",
        "mod(x, -3) + mod(x, y)",
        "floor(x/y) - ceiling(x/(-y))",
        "floordiv(floordiv(x, y), -2) + ceildiv(x, y) + truncdiv(x, y)",
        "exactdiv(x, y) + exactdiv(4*x, -2)",
        "min((1/2)*x, y/3, 1) + max(x/y, 1/2)",
        "abs((1/2)*x - y) + abs(x)/y",
        "(x/y)**2 + y**(-1) - (x/2)/(y/3)",
    ],
)
def test_encodings_agree_with_exact_arithmetic(text: str, real_terms: bool) -> None:
    """Both encodings give the exact value on a grid with negative divisors, and are undefined where it is."""
    encoder = referee.Encoder(real_terms=real_terms)
    value, is_integer = encoder.expression(text)
    below = encoder.relation(f"{text} < (1/2)*y")
    source = re.sub(r"\d+", r"F(\g<0>)", text)
    for x, y in itertools.product(range(-4, 5), repeat=2):
        point = [
            (z3.Int(name, encoder.context), z3.IntVal(number, encoder.context)) for name, number in (("x", x), ("y", y))
        ]

        def at(term: z3.ExprRef, point: list = point) -> z3.ExprRef:
            return z3.simplify(z3.substitute(term, *point))

        try:
            expected = Fraction(eval(source, {**FUNCTIONS, "x": Fraction(x), "y": Fraction(y)}))  # noqa: S307  # the texts above
        except ZeroDivisionError:
            assert any(z3.is_false(at(condition)) for condition in encoder.defined)
            continue
        assert all(z3.is_true(at(condition)) for condition in encoder.defined)
        assert z3.is_true(at(value == math.floor(expected)))
        assert z3.is_true(at(is_integer)) == (expected.denominator == 1)
        assert z3.is_true(at(below)) == (expected < Fraction(y, 2))


@pytest.mark.parametrize("real_terms", [False, True])
@pytest.mark.parametrize("operator", list(referee.COMPARISONS))
@pytest.mark.parametrize(
    ("left", "right"), [("x/y", "(1/2)*x"), ("x/y", "y/x"), ("(x + 1)/y", "x/y"), ("x/(2*y)", "1")]
)
def test_comparisons_with_symbolic_denominators(left: str, operator: str, right: str, real_terms: bool) -> None:
    """A denominator of unknown sign cannot be cleared. Both encodings compare the exact quotients instead."""
    encoder = referee.Encoder(real_terms=real_terms)
    relation = encoder.relation(f"{left} {operator} {right}")
    source = [re.sub(r"\d+", r"F(\g<0>)", side) for side in (left, right)]
    for x, y in itertools.product([-3, -2, -1, 1, 2, 3], repeat=2):
        a, b = (eval(side, {"F": Fraction, "x": Fraction(x), "y": Fraction(y)}) for side in source)  # noqa: S307  # the texts above
        point = [(z3.Int(name, encoder.context), z3.IntVal(n, encoder.context)) for name, n in (("x", x), ("y", y))]
        assert z3.is_true(z3.simplify(z3.substitute(relation, *point))) == referee.COMPARISONS[operator](a, b)


@pytest.mark.parametrize("real_terms", [False, True])
@pytest.mark.parametrize(
    ("facts", "answer", "expected"),
    [
        ([], "(1/2)*x", "invalid"),
        (["0 == mod(x, 2)"], "(1/2)*x", "valid"),
        (["1 == mod(x, 2)"], "(1/2)*x", "invalid"),
        (["1 == mod(x, 2)"], "(1/2)*x - 1/2", "valid"),
    ],
)
def test_a_fractional_form_never_equals_an_integer(
    facts: list[str], answer: str, expected: str, real_terms: bool
) -> None:
    """`expression` rounds a form down, so a claim also needs the form to be an integer."""
    job = ("canon", "floor((1/2)*x)", facts, answer)
    assert referee.encoded_verdict(referee.Encoder(real_terms=real_terms), job, RLIMIT) == expected


def test_integer_division_settles_a_floor_identity() -> None:
    """z3 leaves this claim open when both divisions go through real terms."""
    job = ("prove", "floordiv(x, 2) + mod(x, 2) == floordiv(x + 1, 2)", [], "True")
    assert referee.encoded_verdict(referee.Encoder(), job, RLIMIT) == "valid"


PROOF = ("prove", "x <= x + 1", [], "True")


def test_verdict_within_deadline() -> None:
    """A claim z3 decides within the deadline gets the verdict of `verdict`."""
    assert verdict_within(PROOF, RLIMIT, 30) == verdict(PROOF, RLIMIT) == "valid"


def test_verdict_past_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A claim still running at the deadline is killed and timed out."""
    monkeypatch.setattr(referee, "verdict", lambda _job, _rlimit: time.sleep(60) or "valid")
    start = time.monotonic()
    assert verdict_within(PROOF, RLIMIT, 0.2) == "timed out"
    assert time.monotonic() - start < 10


def test_verdict_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A claim whose check raises makes `verdict_within` raise."""
    monkeypatch.setattr(referee, "verdict", lambda _job, _rlimit: 1 / 0)
    with pytest.raises(RuntimeError, match="without a verdict"):
        verdict_within(PROOF, RLIMIT, 30)


@pytest.mark.parametrize(
    ("kind", "query", "answer"),
    [("prove", "0 <= x", "Maybe"), ("range", "x", "nonsense"), ("sign", "x", "Unknown")],
)
def test_unreadable_answer(kind: str, query: str, answer: str) -> None:
    """The referee reports an unreadable answer as unsupported."""
    assert verdict((kind, query, ["0 <= x"], answer), RLIMIT) == "unsupported"


@pytest.mark.parametrize(
    ("relations", "returncode"),
    [(["mod(x, -3) <= 0"], 0), (["mod(x, -3) <= 0", "mod(x, -3) >= 0"], 1)],
    ids=["a valid claim", "an invalid claim"],
)
def test_referee_exit_status(tmp_path: pathlib.Path, relations: list[str], returncode: int) -> None:
    """`referee` prints each invalid claim and exits with 1 when there is one."""
    corpus, baseline, other = tmp_path / "corpus.tsv", tmp_path / "baseline.answers", tmp_path / "other.answers"
    corpus.write_text("".join(f"prove\t1\t{relation}\t\n" for relation in relations))
    baseline.write_text("".join(f"{line}\tprove\t0\tIndeterminate\n" for line in range(1, len(relations) + 1)))
    other.write_text("".join(f"{line}\tprove\t0\tTrue\n" for line in range(1, len(relations) + 1)))
    command = [sys.executable, "-m", "musym_bench", "referee", corpus, baseline, other, "--jobs", "1"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603  # a fixed command line
    assert result.returncode == returncode, result.stderr
    assert ("INVALID line 2: other: prove: only other decides" in result.stdout) == bool(returncode)
    assert result.stderr == ("invalid claims: 1\n" if returncode else "")
