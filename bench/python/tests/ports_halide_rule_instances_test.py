# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test how the Halide port selects literal constants and instantiates rewrite rules.

The rules were written for these tests in the format of Halide's `src/Simplify_*.cpp` at `ac9f247`.
"""

import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, halide, halide_rule_instances, halide_rules
from musym_bench.ports.base import Op

PLANTED = r"""Expr Simplify::visit(const Div *op, ExprInfo *info) {
    auto rewrite = IRMatcher::rewriter(IRMatcher::div(a, b), op->type);
    if (rewrite((x * c0) / c0, x, c0 > 0) ||
        rewrite((c0 + y) / c1, fold(c0 / c1) + y / c1, c0 % c1 == 0) ||
        rewrite((x * c0 + y) / c0, x, in_range(y, 0, c0, this) && c0 > 0) ||
        rewrite((x * c1 + c0) % c1, 1, c0 % c1 == 1 && c1 < 0) ||
        rewrite(((y + c0) / c1) * c1 <= y, c0 <= (y + c0) % c1, c1 > 0) ||
        rewrite(x + c0, x, c0 > 100) ||
        rewrite(x + 0, x) ||
        rewrite(c1 * c0, fold(c1 * c0)) ||
        rewrite(min(x, c0), min(x, c1), c0 >= c1 && x <= c1) ||
        rewrite(max(y, c1) < max(y, c0), false, c0 <= c1) ||
        rewrite(y < c0 && y >= c1, false, c0 <= c1) ||
        rewrite(y >= c0 || y < c1, true, c0 <= c1) ||
        rewrite((c0 * y) * z, c0 * (y * z)) ||
        rewrite(select(y, c1, c0) / c2, fold(c0 / c2))) {
        return rewrite.result;
    }
    return op;
}
"""
FILE = "src/Simplify_Div.cpp"
# Each rule of the planted file: line, queries as (text, facts, answer), skip reason.
EXPECTED = [
    (3, [("floordiv(x*2, 2) == x", (), "True"), ("floordiv(x*3, 3) == x", (), "True")], ""),
    (
        4,
        [
            ("floordiv(2 + y, 2) == 1 + floordiv(y, 2)", (), "True"),
            ("-floordiv(2 + y, 2) == -1 + (-floordiv(y, 2))", (), "True"),
        ],
        "",
    ),
    (
        5,
        [
            ("floordiv(x*2 + y, 2) == x", ("0 <= y", "y < 2"), "True"),
            ("floordiv(x*3 + y, 3) == x", ("0 <= y", "y < 3"), "True"),
        ],
        "",
    ),
    # 3 % -2 is 1 in Halide, where a remainder is nonnegative: the first assignment of the search that fits.
    (6, [("mod(x*(-2) + 3, 2) == 1", (), "True"), ("mod(x*(-2) + (-3), 2) == 1", (), "True")], ""),
    # Skip c0 = c1 = 2 because both sides are always false, so both implications are vacuous.
    (
        7,
        [
            ("-2 <= mod(y + (-2), 2)", ("floordiv(y + (-2), 2)*2 <= y",), "True"),
            ("floordiv(y + (-2), 2)*2 <= y", ("-2 <= mod(y + (-2), 2)",), "True"),
            ("2 <= mod(y + 2, 3)", ("floordiv(y + 2, 3)*3 <= y",), "True"),
            ("floordiv(y + 2, 3)*3 <= y", ("2 <= mod(y + 2, 3)",), "True"),
        ],
        "",
    ),
    (8, [], "no instance"),
    (9, [], "no constant"),
    (10, [], "constant fold"),
    # With c0 = c1 = 2 the two sides print alike: that assignment does not fit, the next ones do.
    (11, [("min(x, 2) == min(x, -2)", ("x <= -2",), "True"), ("min(x, 3) == min(x, 2)", ("x <= 2",), "True")], ""),
    # Skip c0 = c1 = 2 because max(y, 2) < max(y, 2) compares identical expressions.
    (12, [("max(y, 2) < max(y, -2)", (), "False"), ("max(y, 3) < max(y, 2)", (), "False")], ""),
    # Skip c0 = c1 = 2 because the claim y >= 2 negates the fact y < 2.
    (13, [("y >= 2", ("y < -2",), "False"), ("y >= 3", ("y < 2",), "False")], ""),
    # Skip c0 = c1 = 2 because the claim repeats the fact y < 2.
    (14, [("y < 2", ("y < -2",), "True"), ("y < 3", ("y < 2",), "True")], ""),
    # Both sides print alike for every assignment.
    (15, [], "no instance"),
    (16, [], "select"),
]


def test_assignments_prefer_small_literals_of_two_or_more() -> None:
    """The search tries assignments in order of the sum of the candidates' positions, then lexicographically."""
    first = list(halide_rule_instances.assignments(["c0"]))
    assert [env["c0"] for env in first[:5]] == [2, -2, 3, -3, 4]
    assert len(first) == len(halide_rule_instances.CANDIDATES)
    pairs = [(env["c0"], env["c1"]) for env in halide_rule_instances.assignments(["c0", "c1"])]
    assert pairs[:6] == [(2, 2), (2, -2), (-2, 2), (2, 3), (-2, -2), (3, 2)]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [(Op("ediv", (-7, 2)), -4), (Op("emod", (-7, 2)), 1), (Op("ediv", (7, -2)), -3), (Op("emod", (7, -2)), 1)],
)
def test_halide_division(expr: base.Expr, expected: int) -> None:
    """Halide's division and remainder are Euclidean: the remainder is nonnegative."""
    assert halide_rule_instances.value(expr, {}) == expected


def test_zero_divisor() -> None:
    """A division by zero rejects an assignment."""
    with pytest.raises(halide_rule_instances.ZeroDivisorError):
        halide_rule_instances.substituted(Op("ediv", ("x", "c0")), {"c0": 0})


@pytest.mark.parametrize(
    ("text", "facts", "expected"),
    [
        ("min(x, 2) < min(x, 2)", (), True),
        ("x + (-2) == x + (-2)", ("0 <= x",), True),
        ("2 < x", ("x <= 2",), True),
        ("2 < x", ("2 >= x",), True),
        ("2 < x", ("x > 2",), True),
        ("x < 2", ("0 <= x", "2 > x"), True),
        ("2 < x", ("x < 2",), False),
        ("2 < x", ("x <= -2",), False),
        ("x <= 2", ("2 > x",), False),
        ("min(x, 3) < min(x, 2)", (), False),
    ],
)
def test_claims_nothing(text: str, facts: tuple[str, ...], expected: bool) -> None:
    """A query claims nothing when its relation's sides print alike, or it prints as a fact or a fact's negation."""
    query = base.Query("prove", text, facts, "True")
    assert halide_rule_instances.claims_nothing(query) == expected


def test_relation_needs_one_operator() -> None:
    """`relation` rejects a text without exactly one relation operator."""
    with pytest.raises(base.PortError):
        halide_rule_instances.relation("x + 1")


def test_instances(tmp_path: pathlib.Path) -> None:
    """The first two fitting assignments of each planted rule, and the reason of each rule without an instance."""
    (tmp_path / "src").mkdir()
    (tmp_path / FILE).write_text(PLANTED)
    cases = halide_rules.file_cases(tmp_path, FILE, halide_rule_instances.instantiated)
    found = [(case.line, [(q.text, q.facts, q.answer) for q in case.queries], case.skipped) for case in cases]
    assert found == EXPECTED


def checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted checkout: the planted rules in src/Simplify_Div.cpp, the other rule files empty."""
    for file in halide_rules.RULE_FILES:
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PLANTED if file == FILE else "")
    (directory / halide.LICENSE).write_text("planted licence\n")
    return directory


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, halide_rule_instances as port
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in port.PORT.provenance.files}
provenance = dataclasses.replace(port.PORT.provenance, files=files)
base.write_port(dataclasses.replace(port.PORT, provenance=provenance), checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(halide_rule_instances.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("halide-rule-instances.tsv", "halide-rule-instances.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "halide-rule-instances.tsv").read_text().splitlines()
    assert corpus[0] == "prove\t1\tfloordiv(x*2, 2) == x\t"
