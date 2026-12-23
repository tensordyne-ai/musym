# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test how the Halide port translates rewrite rules, their predicates and enclosing conditions.

The rules were written for these tests in the format of Halide's `src/Simplify_*.cpp` at `ac9f247`.
The translator recognises the `Simplify::visit` signatures, `IRMatcher::rewriter` declarations,
conditions and returns, so those lines can also occur upstream.
"""

import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, cpp, halide, halide_rules

PLANTED = r"""
namespace Halide {
namespace Internal {

Expr Simplify::visit(const Div *op, ExprInfo *info) {
    bool denominator_non_zero = (no_overflow_int(op->type) && !b_info.bounds.contains(0));
    auto rewrite = IRMatcher::rewriter(IRMatcher::div(a, b), op->type);
    if (rewrite(y / 1, a) ||
        rewrite(IRMatcher::Overflow() / y, b) ||
        (!op->type.is_float() && rewrite(y / 0, 0))) {
        return rewrite.result;
    }
    // rewrite(y / y, 1) in a comment is no rule
    if (EVAL_IN_LAMBDA  //
        (rewrite(c2 / c0, fold(c2 / c0)) ||
         (no_overflow(op->type) &&
          (rewrite((x * c0) / c0, x, c0 > 0) ||
           rewrite((x + c0) / c1, x / c1 + fold(c0 / c1), c1 < 0 && c0 % c1 == 0) ||
           rewrite((x * c0 + y) / c0, x, in_range(y, 0, c0, this) && c0 > 0 && !overflows(c0 * 2)) ||
           (denominator_non_zero && rewrite((y * z) / y, z)) ||
           rewrite(select(y, c1, c0) / c2, fold(c0 / c2)))) ||
         (op->type.is_float() && rewrite(y / c1, y * fold(2 / c1))) ||
         (!no_overflow(op->type) && rewrite(x * c0 / c0, x)))) {
        return mutate(rewrite.result, info);
    }
    return op;
}

Expr Simplify::visit(const LT *op, ExprInfo *info) {
    Type ty = a.type();
    auto rewrite = IRMatcher::rewriter(IRMatcher::lt(a, b), op->type, ty);
    if (rewrite(y < y, false) ||
        rewrite(y < ty.min(), false) ||
        (no_overflow(ty) && (rewrite(y - c1 < z, y + fold(-c1) < z) ||
                             rewrite(min(x, c0) < c1, x < c1 || fold(c0 < c1)) ||
                             rewrite(x * c0 < c1, x < fold((c1 + c0 - 1) / c0), c0 > 0 && (c1 >= 0 || c1 < -4)) ||
                             rewrite(max(x, y) < z, x < z, linear_max_diff(y, 1, z, 1, this) < 0) ||
                             rewrite(x < y, !(y <= x), is_const(x, 3))))) {
        return rewrite.result;
    }
    return op;
}

Expr Simplify::visit(const And *op, ExprInfo *info) {
    auto rewrite = IRMatcher::rewriter(IRMatcher::and_op(a, b), op->type);
    if (rewrite(y && false, false) ||
        rewrite(y < c0 && y <= c1, a, c0 <= c1) ||
        rewrite(y < c1 && c0 <= y, false, !is_float(y) && c1 <= c0)) {
        return rewrite.result;
    }
    if (a.type().is_bool()) {
        if (rewrite(y == y, true)) {
            return rewrite.result;
        }
    }
    return op;
}

Expr Simplify::visit(const Min *op, ExprInfo *info) {
    auto rewrite = IRMatcher::rewriter(IRMatcher::min(a, b), op->type);
    if (rewrite(min(broadcast(y, c1), x), broadcast(x, c1)) ||
        rewrite(min(cast(op->type, x), y), y) ||
        rewrite(min(likely(y), c0), a) ||
        rewrite(min(x + a_rem, y), y) ||
        rewrite(min(x, c0), x, linear_min_diff(x, 1, c0, 1, this) <= 0) ||
        rewrite(min(c1, c2), fold(min(c1, c2))) ||
        rewrite(min(x, y), x, false) ||
        rewrite(min(y, y), a)) {
        return rewrite.result;
    }
    return op;
}

}  // namespace Internal
}  // namespace Halide
"""
FILE = "src/Simplify_Div.cpp"
NONNEGATIVE = ("0 <= y", "y < c0", "c0 > 0")
# Each rule of the planted file: line, test, queries as (text, facts, answer), skip reason.
EXPECTED = [
    (8, "visit(Div)", [("floordiv(y, 1) == y", (), "True")], ""),
    (9, "visit(Div)", [], "overflow"),
    (10, "visit(Div)", [], "zero divisor"),
    (15, "visit(Div)", [], "same text"),
    (17, "visit(Div)", [("floordiv(x*c0, c0) == x", ("c0 > 0",), "True")], ""),
    (
        18,
        "visit(Div)",
        [
            (
                "-floordiv(x + c0, -c1) == -floordiv(x, -c1) + (-floordiv(c0, -c1))",
                ("c1 < 0", "mod(c0, -c1) == 0"),
                "True",
            )
        ],
        "",
    ),
    (19, "visit(Div)", [("floordiv(x*c0 + y, c0) == x", NONNEGATIVE, "True")], ""),
    (
        20,
        "visit(Div)",
        [
            ("floordiv(y*z, y) == z", ("y != 0", "y > 0"), "True"),
            ("-floordiv(y*z, -y) == z", ("y != 0", "y < 0"), "True"),
        ],
        "",
    ),
    (21, "visit(Div)", [], "select"),
    (22, "visit(Div)", [], "other type"),
    (23, "visit(Div)", [], "other type"),
    (32, "visit(LT)", [("y < y", (), "False")], ""),
    (33, "visit(LT)", [], "type limit"),
    (
        34,
        "visit(LT)",
        [("y + (-c1) < z", ("y - c1 < z",), "True"), ("y - c1 < z", ("y + (-c1) < z",), "True")],
        "",
    ),
    (
        35,
        "visit(LT)",
        [
            ("x >= c1", ("min(x, c0) >= c1",), "True"),
            ("c0 >= c1", ("min(x, c0) >= c1",), "True"),
            ("min(x, c0) >= c1", ("x >= c1", "c0 >= c1"), "True"),
        ],
        "",
    ),
    (
        36,
        "visit(LT)",
        [
            ("x < floordiv(c1 + c0 - 1, c0)", ("c0 > 0", "c1 >= 0", "x*c0 < c1"), "True"),
            ("x*c0 < c1", ("c0 > 0", "c1 >= 0", "x < floordiv(c1 + c0 - 1, c0)"), "True"),
            ("x < floordiv(c1 + c0 - 1, c0)", ("c0 > 0", "c1 < -4", "x*c0 < c1"), "True"),
            ("x*c0 < c1", ("c0 > 0", "c1 < -4", "x < floordiv(c1 + c0 - 1, c0)"), "True"),
        ],
        "",
    ),
    (
        37,
        "visit(LT)",
        [("x < z", ("y - z < 0", "max(x, y) < z"), "True"), ("max(x, y) < z", ("y - z < 0", "x < z"), "True")],
        "",
    ),
    (38, "visit(LT)", [("y > x", ("x == 3", "x < y"), "True"), ("x < y", ("x == 3", "y > x"), "True")], ""),
    (46, "visit(And)", [], "boolean"),
    (47, "visit(And)", [("y <= c1", ("c0 <= c1", "y < c0"), "True")], ""),
    (48, "visit(And)", [("c0 <= y", ("c1 <= c0", "y < c1"), "False")], ""),
    (52, "visit(And)", [], "other type"),
    (61, "visit(Min)", [], "vector"),
    (62, "visit(Min)", [], "cast"),
    (63, "visit(Min)", [], "call"),
    (64, "visit(Min)", [], "context value"),
    (65, "visit(Min)", [], "predicate"),
    (66, "visit(Min)", [], "same text"),
    (67, "visit(Min)", [], "never applies"),
    (68, "visit(Min)", [("min(y, y) == y", (), "True")], ""),
]


def test_rules(tmp_path: pathlib.Path) -> None:
    """Each rule of the planted file, with the conditions around it, its predicate and `a` and `b`."""
    (tmp_path / "src").mkdir()
    (tmp_path / FILE).write_text(PLANTED)
    cases = halide_rules.file_cases(tmp_path, FILE)
    found = [
        (case.line, case.test, [(q.text, q.facts, q.answer) for q in case.queries], case.skipped) for case in cases
    ]
    assert found == EXPECTED
    assert {query.kind for case in cases for query in case.queries} == {"prove"}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("(no_overflow(op->type) && (rewrite(x, y) || false))", ["no_overflow ( op -> type )"]),
        ("(a && b || (c && rewrite(x, y)))", ["c"]),
        ("(a && (b || rewrite(x, y)))", ["a"]),
        ("if (a && b) { if (rewrite(x, y)) { return; } }", ["a", "b"]),
    ],
)
def test_conditions(source: str, expected: list[str]) -> None:
    """The `&&` operands before a rule in its own expression and the `if` conditions around its block."""
    tokens = cpp.tokens_with_operators(source, halide.OPERATORS)
    position = next(index for index, token in enumerate(tokens) if token.text == "rewrite")
    assert halide_rules.conditions(tokens, position, halide_rules.matching(tokens)) == expected


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("rewrite(x + q, x);", "no pattern name 'q'"),
        ('rewrite(x + "s", x);', "no pattern string"),
        ("rewrite(foo(x), x);", "no pattern function 'foo'"),
        ("(denominator_non_zero && rewrite(x, x));", "divides by nothing"),
        ("(unknown_flag && rewrite(x + 0, x));", "no condition 'unknown_flag'"),
        ("if (a) { } else { rewrite(x + 0, x); }", "else branch"),
        ("if (a) { } else if (b) { rewrite(x + 0, x); }", "else branch"),
    ],
)
def test_rule_errors(tmp_path: pathlib.Path, body: str, message: str) -> None:
    """A rule the translator cannot read, or a condition it does not know, is a PortError."""
    (tmp_path / "src").mkdir()
    (tmp_path / FILE).write_text(f"Expr Simplify::visit(const Div *op) {{\n    {body}\n}}\n")
    with pytest.raises(base.PortError, match=message):
        halide_rules.file_cases(tmp_path, FILE)


def rules_checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted checkout: the planted rules in src/Simplify_Div.cpp, the other rule files empty."""
    for file in halide_rules.RULE_FILES:
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PLANTED if file == FILE else "")
    (directory / halide.LICENSE).write_text("planted licence\n")
    return directory


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, halide_rules
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in halide_rules.PROVENANCE.files}
port = dataclasses.replace(halide_rules.PORT, provenance=dataclasses.replace(halide_rules.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes."""
    upstream = rules_checkout(tmp_path / "upstream")
    package = pathlib.Path(halide_rules.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("halide-rules.tsv", "halide-rules.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "halide-rules.tsv").read_text().splitlines()
    assert corpus[0] == "prove\t1\tfloordiv(y, 1) == y\t"
