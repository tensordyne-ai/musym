# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test the C++ expression parser and the translation of Halide simplification and bounds checks.

The fixtures follow Halide's `test/correctness/simplify.cpp` and `test/correctness/bounds_internal.cpp`.
Only the API calls the translator recognises overlap with upstream. We wrote the expressions for these
tests, including deliberately false claims marked `made up, false`. The port must preserve what a test
claims even when the claim is false.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, cpp, halide
from musym_bench.ports.base import Op

SIMPLIFY = r"""void check(const Expr &a, const Expr &b, const Scope<ModulusRemainder> &alignment) {
    check(a, b);  // a helper's body holds no case
}

void check_planted() {
    Expr v = Var("v"), w = Var("w"), x = Var("x"), y = Var("y"), z = Var("z");
    Expr real = cast<float>(x);
    Expr yes = const_true(), no = const_false();
    Expr u = Variable::make(UInt(8), "u");
    Expr b = Variable::make(Bool(), "b");
    check(Expr(-17) / -5, Expr(4));
    check((x + 5) % -9 == 2, x % -9 == 6);
    check(y - (y / 6) * 6, y % 6);
    check(min(x, 5) + clamp(y, 0, 3), clamp(y, 0, 3) + min(x, 5));
    check(x * 2 < y, yes);  // made up, false
    check(x / y, x / y + 0);
    check(real + 1.0f, real + 1.0f);
    check(max(x, 7), max(x, 7));
    check(Block::make(not_no_op(x), not_no_op(y)), not_no_op(y));
    check(min(x + 2, 4), simplify(min(x, 2) + 2));
    check(ramp(x, 1, 4) + 0, ramp(x, 1, 4));
    check(u + 0, u);
    check(cast<int16_t>(x), x);
    check(select(x < y, x, y), min(x, y));
    check(b && yes, b);
    check(x & 1, x % 2);
    check(likely(x), x);
    check(Let::make("z", x, x), x);
    check(x <= Int(32).max(), yes);
    check(x / y + x / z + x / w + x / v, x);
    check(x / 0, 0);
    check(y[0], y[0]);
    check_with_assumptions(x + y, unreachable(), {x < 0, x > 0});
    if (true) {
        check(w + 0, w);
    }
    {
        Scope<Interval> bounds;
        bounds.push("y", Interval(0, 2));
        check_in_bounds((x * 3 + y) / 3, x, bounds);
        bounds.pop("y");
        bounds.push("y", Interval(Interval::neg_inf(), -1));
        check_in_bounds(x / y, x / y + 1, bounds);  // made up, false
    }
    Scope<ModulusRemainder> alignment;
    alignment.push("x", ModulusRemainder(6, 1));
    check((x + 3) / 6, x / 6, alignment);
    check_with_assumptions(max(x, y), y, {x < y, !(y < 0)});
    check_with_assumptions(x < y || y < 0, yes, {x < 0});
    check_with_assumptions(x + 1 <= y && 0 <= x, no, {y < 1});
    for (Type ty : {Int(32), UInt(8)}) {
        Expr a = Variable::make(ty, "a");
        check(a + cast(ty, 0), a);
    }
    for (int i = 0; i < 3; i++) {
        y = y + i;
        check(y, y);
    }
    check(y - y, 0);
}
"""
BOUNDS = r"""namespace {
void check(const Scope<Interval> &scope, const Expr &planted, const Expr &low, const Expr &high) {
}
void bounds_planted() {
    {
        Param<int> y("y"), x("x");
        x.set_range(1, 6);
        check_constant_bound(x * 2 - y, 2, Interval::pos_inf());  // made up, false
    }
}
}  // namespace

int main() {
    Scope<Interval> scope;
    Var y("y"), x("x");
    scope.push("x", Interval(Expr(0), Expr(12)));
    check(scope, x - y, -y, 12 - y);
    check(scope, x > 12, make_bool(false), make_bool(false));
    check(scope, x < 7, make_bool(false), make_bool(true));
    {
        ScopedBinding<Interval> yb(scope, "y", Interval(2, 2));
        check(scope, x / y, 0, 6);
    }
    check(scope, 3 / y, -3, 3);
    check(scope, abs(x - 4), u32(0), u32(8));
    check(scope, x * y, Interval::neg_inf(), Interval::pos_inf());
    check_box(boxes, "f", 0, 1);
}
"""
INTERVAL = ("0 <= x", "x <= 12")
SIMPLIFY_FACTS = ("0 <= y", "y <= 2")
# Each case of the planted simplify.cpp: line, queries as (kind, text, facts, answer), skip reason.
EXPECTED_SIMPLIFY = [
    (11, [("prove", "-floordiv(-17, 5) == 4", (), "True"), ("canon", "-floordiv(-17, 5)", (), "4")], ""),
    (
        12,
        [
            ("prove", "mod(x, 9) == 6", ("mod(x + 5, 9) == 2",), "True"),
            ("prove", "mod(x + 5, 9) == 2", ("mod(x, 9) == 6",), "True"),
        ],
        "",
    ),
    (
        13,
        [
            ("prove", "y - floordiv(y, 6)*6 == mod(y, 6)", (), "True"),
            ("canon", "y - floordiv(y, 6)*6", (), "mod(y, 6)"),
        ],
        "",
    ),
    (
        14,
        [
            ("prove", "min(x, 5) + max(min(y, 3), 0) == max(min(y, 3), 0) + min(x, 5)", (), "True"),
            ("canon", "min(x, 5) + max(min(y, 3), 0)", (), "max(min(y, 3), 0) + min(x, 5)"),
        ],
        "",
    ),
    (15, [("prove", "x*2 < y", (), "True")], ""),
    (
        16,
        [
            ("prove", "floordiv(x, y) == floordiv(x, y) + 0", ("y > 0",), "True"),
            ("canon", "floordiv(x, y)", ("y > 0",), "floordiv(x, y) + 0"),
            ("prove", "-floordiv(x, -y) == -floordiv(x, -y) + 0", ("y < 0",), "True"),
            ("canon", "-floordiv(x, -y)", ("y < 0",), "-floordiv(x, -y) + 0"),
        ],
        "",
    ),
    (17, [], "float"),
    (18, [], "unchanged"),
    (19, [], "statement"),
    (20, [("prove", "min(x + 2, 4) == min(x, 2) + 2", (), "True")], ""),
    (21, [], "vector"),
    (22, [], "other type"),
    (23, [], "cast"),
    (24, [], "select"),
    (25, [], "boolean"),
    (26, [], "bitwise"),
    (27, [], "call"),
    (28, [], "let"),
    (29, [], "type limit"),
    (30, [], "divisor sign"),
    (31, [], "zero divisor"),
    (32, [], "other construct"),
    (33, [], "unreachable"),
    (35, [], "other construct"),
    (
        40,
        [
            ("prove", "floordiv(x*3 + y, 3) == x", SIMPLIFY_FACTS, "True"),
            ("canon", "floordiv(x*3 + y, 3)", SIMPLIFY_FACTS, "x"),
        ],
        "",
    ),
    (
        43,
        [
            ("prove", "-floordiv(x, -y) == -floordiv(x, -y) + 1", ("y <= -1",), "True"),
            ("canon", "-floordiv(x, -y)", ("y <= -1",), "-floordiv(x, -y) + 1"),
        ],
        "",
    ),
    (
        47,
        [
            ("prove", "floordiv(x + 3, 6) == floordiv(x, 6)", ("mod(x, 6) == 1",), "True"),
            ("canon", "floordiv(x + 3, 6)", ("mod(x, 6) == 1",), "floordiv(x, 6)"),
        ],
        "",
    ),
    (
        48,
        [("prove", "max(x, y) == y", ("x < y", "y >= 0"), "True"), ("canon", "max(x, y)", ("x < y", "y >= 0"), "y")],
        "",
    ),
    (49, [("prove", "y < 0", ("x < 0", "x >= y"), "True")], ""),
    (50, [("prove", "0 <= x", ("y < 1", "x + 1 <= y"), "False")], ""),
    (53, [("prove", "a + 0 == a", (), "True"), ("canon", "a + 0", (), "a")], ""),
    (53, [], "other type"),
    (57, [], "loop"),
    (59, [], "loop"),
]
EXPECTED_BOUNDS = [
    (8, [("range", "x*2 - y", ("1 <= x", "x <= 6"), "2,inf")], ""),
    (17, [("prove", "-y <= x - y", INTERVAL, "True"), ("prove", "x - y <= 12 - y", INTERVAL, "True")], ""),
    (18, [("prove", "x > 12", INTERVAL, "False")], ""),
    (19, [], "no claim"),
    (22, [("range", "floordiv(x, y)", (*INTERVAL, "y == 2"), "0,6")], ""),
    (24, [("range", "floordiv(3, y)", ("y > 0",), "-3,3"), ("range", "-floordiv(3, -y)", ("y < 0",), "-3,3")], ""),
    (25, [("range", "abs(x - 4)", INTERVAL, "0,8")], ""),
    (26, [], "no claim"),
    (27, [], "statement"),
]


def checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted Halide checkout in `directory`."""
    for file, source in ((halide.SIMPLIFY_FILE, SIMPLIFY), (halide.BOUNDS_FILE, BOUNDS)):
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    (directory / halide.LICENSE).write_text("planted licence\n")
    return directory


def expression(source: str) -> halide.Node:
    """The parsed C++ expression `source`."""
    return halide.parse(cpp.tokens_with_operators(source, halide.OPERATORS))


def summary(cases: list[base.Case]) -> list[tuple[int, list[tuple[str, str, tuple[str, ...], str]], str]]:
    """Each case as (line, queries as (kind, text, facts, answer), skip reason)."""
    return [(case.line, [(q.kind, q.text, q.facts, q.answer) for q in case.queries], case.skipped) for case in cases]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x + y * 2 <= 3 && !b", "&&"),
        ("Expr(7) / 3", "/"),
        ("(int32_t)0x80000000", "cast"),
        ("cast<float>(x) + 2.5f", "+"),
        ("Interval::pos_inf()", "Interval::pos_inf"),
        ("std::numeric_limits<int64_t>::lowest()", "std::numeric_limits::lowest"),
        ("1e5", "float"),
        ("x.as<Variable>()->name", "name"),
    ],
)
def test_parser(source: str, expected: str) -> None:
    """The root of each parsed expression: C++'s precedence, casts, templates, exponents and qualified names."""
    node = expression(source)
    assert expected in (node.text, node.kind)


def test_parser_precedence() -> None:
    """`<=` binds tighter than `&&`, `*` tighter than `+`; a unary minus binds tightest."""
    node = expression("-x + y * 2 <= 3 && b")
    assert node.text == "&&"
    relation = node.args[0]
    assert relation.text == "<="
    assert relation.args[0].text == "+"
    assert relation.args[0].args[0].kind == "unary"
    assert relation.args[0].args[1].text == "*"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("f(x", "unexpected end"),
        ("(x + 1 ]", r"expected '\)', not ']'"),
        ("x y", "trailing 'y'"),
        ("x + )", r"unexpected '\)'"),
        ("cast<int>>(x)", "unbalanced template"),
    ],
)
def test_parser_errors(source: str, message: str) -> None:
    """The parser raises a PortError on text that is not a C++ expression it can read."""
    with pytest.raises(base.PortError, match=message):
        expression(source)


def test_integer_literal() -> None:
    """Decimal and hexadecimal literals with suffixes; anything else is a PortError."""
    assert halide.integer_literal("0x7fffffffLL") == 0x7FFFFFFF
    assert halide.integer_literal("10u") == 10
    with pytest.raises(base.PortError, match="not an integer literal"):
        halide.integer_literal("0xZZ")


def test_tokens_with_operators() -> None:
    """Touching punctuation that spells an operator is one token; apart, or in a string, it is not."""
    tokens = cpp.tokens_with_operators('a <= b && c < = d; "<="', ("<=", "&&"))
    assert [t.text for t in tokens] == ["a", "<=", "b", "&&", "c", "<", "=", "d", ";", "<="]
    assert tokens[-1].kind == "string"


def test_tokens_with_operators_needs_one_span_per_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The merge fails when `tokens` and the token pattern disagree on the tokens of a source."""
    monkeypatch.setattr(cpp, "tokens", lambda _source: [])
    with pytest.raises(base.PortError, match="0 tokens, 4 spans"):
        cpp.tokens_with_operators("a <= b", ("<=",))


def value(source: str, environment: halide.Environment | None = None) -> object:
    """The Halide value of a C++ expression."""
    return halide.Evaluator(environment or halide.Environment()).value(expression(source))


def test_cpp_and_halide_arithmetic() -> None:
    """C++ integers fold as C++ does; `Expr(...)` makes a Halide literal on which `/` is Euclidean."""
    assert value("1 << 24") == halide.CppInt(1 << 24)
    assert value("-7 / 2") == halide.CppInt(-3)
    assert value("(int32_t)0x80000000") == halide.CppInt(-(1 << 31))
    assert value("Expr(-7) / 2") == halide.Int(Op("ediv", (-7, 2)))
    assert value("(uint8_t)3 + Expr(1)") == halide.Other("other type")
    assert value("u32(5)") == halide.Unsigned("cast", 5)
    assert value("u32(5) + 1") == halide.Other("cast")
    with pytest.raises(base.PortError, match="C\\+\\+ division by zero"):
        value("1 / 0")


@pytest.mark.parametrize(
    ("expr", "bounds", "expected"),
    [
        (Op("ediv", ("x", 4)), {}, "floordiv(x, 4)"),
        (Op("ediv", ("x", -4)), {}, "-floordiv(x, 4)"),
        (Op("emod", ("x", -4)), {}, "mod(x, 4)"),
        (Op("ediv", ("x", Op("max", ("y", 1)))), {}, "floordiv(x, max(y, 1))"),
        (Op("emod", ("x", Op("-", ("y", 3)))), {"y": (None, 2)}, "mod(x, -(y - 3))"),
        (Op("ediv", ("x", Op("+", ("y", "z")))), {Op("+", ("y", "z")): (1, None)}, "floordiv(x, y + z)"),
    ],
)
def test_lowered(expr: base.Expr, bounds: halide.Bounds, expected: str) -> None:
    """Euclidean division by a divisor of known sign; a negative divisor is negated."""
    assert base.text(halide.lowered(expr, bounds)) == expected


@pytest.mark.parametrize(
    ("expr", "reason"), [(Op("ediv", ("x", "y")), "divisor sign"), (Op("emod", ("x", 0)), "zero divisor")]
)
def test_lowered_skips(expr: base.Expr, reason: str) -> None:
    """A divisor of unknown sign, or zero, is a skipped case."""
    with pytest.raises(halide.SkipError, match=reason):
        halide.lowered(expr, {})


def test_sign_splits() -> None:
    """A divisor of unknown sign splits a case in two; a divisor the facts keep nonnegative has one sign left."""
    positive, negative = ("rel", ">", "y", 0), ("rel", "<", "y", 0)
    assert halide.sign_splits([Op("ediv", ("x", "y"))], []) == [[positive], [negative]]
    assert halide.sign_splits([Op("ediv", ("x", "y"))], [("rel", ">=", "y", 0)]) == [[positive]]
    # Under c0 > 0, the sign of c1 fixes the sign of c1 / c0.
    inner = Op("ediv", ("c1", "c0"))
    splits = halide.sign_splits([Op("ediv", ("x", "c1")), Op("ediv", ("x", inner))], [("rel", ">", "c0", 0)])
    assert splits == [[("rel", ">", "c1", 0), ("rel", ">", inner, 0)], [("rel", "<", "c1", 0)]]
    with pytest.raises(halide.SkipError, match="zero divisor"):
        halide.sign_splits([Op("ediv", ("x", "y"))], [("rel", "==", "y", 0)])


def test_simplify_cases(tmp_path: pathlib.Path) -> None:
    """Each check of the planted simplify.cpp, in the order it runs; a loop over types runs its body per type."""
    cases = halide.file_cases(checkout(tmp_path), halide.SIMPLIFY_FILE, halide.SIMPLIFY_CHECKS)
    assert summary(cases) == EXPECTED_SIMPLIFY
    assert {case.test for case in cases} == {"check_planted"}


def test_bounds_cases(tmp_path: pathlib.Path) -> None:
    """Each check of the planted bounds_internal.cpp: param ranges, scopes, scoped bindings and boolean bounds."""
    cases = halide.file_cases(checkout(tmp_path), halide.BOUNDS_FILE, halide.BOUNDS_CHECKS)
    assert summary(cases) == EXPECTED_BOUNDS


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ('Scope<Interval> s; s.pop("q");', "pop of 'q'"),
        ('Expr e = Var("e"); e.push("q", 1);', "unknown e.push"),
        ('Scope<Interval> s; ScopedBinding<Interval> b(t, "x", Interval(0, 1));', "unknown scope"),
    ],
)
def test_statement_errors(tmp_path: pathlib.Path, statement: str, message: str) -> None:
    """Scope operations raise PortError on a non-scope object or a pop from an empty scope."""
    path = tmp_path / halide.SIMPLIFY_FILE
    path.parent.mkdir(parents=True)
    path.write_text(f"void planted() {{\n    {statement}\n}}\n")
    with pytest.raises(base.PortError, match=message):
        halide.file_cases(tmp_path, halide.SIMPLIFY_FILE, halide.SIMPLIFY_CHECKS)


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, halide
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in halide.PROVENANCE.files}
port = dataclasses.replace(halide.PORT, provenance=dataclasses.replace(halide.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes, one upstream answer per distinct query."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(halide.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("halide-tests.tsv", "halide-tests.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "halide-tests.tsv").read_text().splitlines()
    assert corpus[0] == "prove\t1\t-floordiv(-17, 5) == 4\t"


def test_port_rejects_another_revision(tmp_path: pathlib.Path) -> None:
    """A checkout whose test file is not the pinned one fails before anything is written."""
    upstream = checkout(tmp_path / "upstream")
    files = {path: base.sha256(upstream / path) for path in halide.PROVENANCE.files}
    port = dataclasses.replace(halide.PORT, provenance=dataclasses.replace(halide.PROVENANCE, files=files))
    (upstream / halide.SIMPLIFY_FILE).write_text(SIMPLIFY + "\n")
    with pytest.raises(base.PortError, match="is not the pinned"):
        base.write_port(port, upstream, tmp_path / "out")
