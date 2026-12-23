# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test how the TVM port interprets constructors, selects cases and writes the output files byte for byte.

The fixtures use the `TestCase` classes, checkers and constraint contexts of TVM-TIRx's
`tests/python/sym/test_*.py` as models. The cases and expressions were written for these tests.
Only imports, signatures and TVM API calls that the translator recognises overlap with upstream.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, tvm

HEADER = """
import pytest
from typing import ClassVar

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx import tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.sym import Analyzer, ConstIntBound, ProofStrength
from tvm_tirx.tirx import floordiv as fld
from tvm_tirx.tirx import floormod as flm
from tvm_tirx.tirx import truncdiv as tdiv
from tvm_tirx.tirx import truncmod as tmod

NEG_INF = ConstIntBound.NEG_INF
POS_INF = ConstIntBound.POS_INF
SB = ProofStrength.SYMBOLIC_BOUND


class BaseCompare:
    def test_simplify(self, test_case):
        assert test_case
"""
REWRITE = (
    HEADER
    + """
class TestCase:
    def __init__(self, before, expected, preconditions=None):
        self.before = before


class TestPlanted(BaseCompare):
    x, y = tirx.Var("x", "int32"), tirx.Var("y", "int64")
    v = tirx.Var("v", "int32x4")
    positive: ClassVar[list] = [x > 0, y >= 0]

    _test_case_params = (
        TestCase(fld(x * 6 + 4, 3), x * 2 + 1),
        TestCase(tmod(x, -4) + -y, tmod(x, 4) - y, positive),
        TestCase(T.int32(3) + 4, 7),
        TestCase(x * 0 + 5, 5),
        TestCase(x * 1 + y - 0, y + x),
        TestCase(tirx.min(x, x), x),
        TestCase(x // 4 % 3 < 5, tirx.const(True, "bool")),
        TestCase(tirx.all(x < 2, 3 < x), tirx.const(False, "bool")),
        TestCase(tirx.Or(x < 1, 0 < x), tirx.const(1, "bool")),
        TestCase(tirx.Or(x != 1, x != 2), tirx.const(1, "bool")),
        TestCase(x - 1 < y, x <= y, x < 18 - 40),
        TestCase((x * y).equal(0), tirx.Or(x.equal(0), y.equal(0))),
        TestCase(tirx.EQ(T.int32(5), T.int32(5)), tirx.const(True, "bool")),
        TestCase(tvm_tirx.ir.prim.vector_expr.Ramp(x, 1, 4), v),
        TestCase(x + y < 3, x + y < 3),
        TestCase(fld(x, 3), fld(x, 3)),
        TestCase(tirx.Var("w", "uint8") - 1, 0),
        TestCase(tirx.Var("floor", "int32") + 1, 1),
        TestCase(x + 0.5, x),
        TestCase(tirx.Let(x, 1, x + 1), 2),
        TestCase(tirx.vscale() + x, x),
        TestCase(tvm_tirx.ir.TensorLoad(x, [0]), 0),
        TestCase(x + y, tvm_tirx.sym.Analyzer().rewrite_simplify(x + y)),
        TestCase(tvm_tirx.tirx.FloorDiv(x, 1), x),
    )

    @pytest.fixture(params=_test_case_params)
    def test_case(self, request):
        return request.param


class TestPlantedGenerated(BaseCompare):
    def _generate_tests():
        x = tirx.Var("x", "int32")
        for dtype in ["int32", "int8"]:
            yield TestCase(tirx.Cast(dtype, x - x), 0)

    @pytest.fixture(params=[*_generate_tests()])
    def test_case(self, request):
        return request.param
"""
)
BOUND = (
    HEADER
    + """
class TestCase:
    def __init__(self, expr, expected_bounds, known_bounds=None, constraint=None):
        self.expr = expr


class TestPlantedBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int32")

    @pytest.fixture(
        params=[
            TestCase(x * 2 - y, (-12, None), {x: (-3, POS_INF), y: (0, 6)}),
            TestCase(x % 5, (0, 4), {x: (NEG_INF, POS_INF)}, constraint=tvm_tirx.tirx.all(x < 9, 0 <= x)),
            TestCase(y - x * 2, (NEG_INF, POS_INF)),
            TestCase(y, (-(2**31), 2**31 - 1)),
        ]
    )
    def test_case(self, request):
        return request.param


@pytest.mark.xfail
class TestPlantedXfail(BaseCompare):
    x = tvm_tirx.tirx.Var("x", "int64")
    _test_case_params = (TestCase(x, (0, 1)),)


def test_planted_context():
    x = tvm_tirx.tirx.Var("x", "int64")
    analyzer = tvm_tirx.sym.Analyzer()
    context = tvm_tirx.sym.ConstraintContext()
    inner = context.snapshot()
    inner.append(tvm_tirx.sym.PredicateConstraint(x * 2 + 1 == 9))
    analyzer.sync_constraint_context(inner)
    try:
        bound = analyzer.const_int_bound(x)
        assert (bound.min_value, bound.max_value) == (4, 4)
    finally:
        analyzer.sync_constraint_context(context)
    assert analyzer.const_int_bound(x).max_value == POS_INF
"""
)
CANONICAL = (
    HEADER
    + """
class CanonicalChecker:
    def verify(self, data, expected):
        assert data == expected


def test_planted_canonical():
    ck = CanonicalChecker()
    y, x = tvm_tirx.tirx.Var("y", "int32"), tvm_tirx.tirx.Var("x", "int32")
    z = tvm_tirx.tirx.Var("x", "int32")
    ck.verify(x * 2 + x, x * 3)
    ck.constraints.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range(0, 8)))
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(tvm_tirx.tirx.floordiv(x, 8), 0)
    ck.constraints = tvm_tirx.sym.ConstraintContext()
    ck.constraints.append(tvm_tirx.sym.RangeConstraint(y, tvm_tirx.ir.Range.from_min_extent(2, 1)))
    ck.verify(y - z, z - y)
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(x - 1 < y, x <= 2)
    ck.verify(tvm_tirx.tirx.Select(x > 0, x, y), x)
"""
)
MODULAR = (
    HEADER
    + """
def test_planted_modular():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    m = analyzer.modular_set(x * 6 + 4)
    assert m.coeff == 6
    assert m.base == 4
    m = analyzer.modular_set(x * 0 + 5)
    assert m.coeff == 0
    assert m.base == 5
    m = analyzer.modular_set(tvm_tirx.tirx.truncdiv(x, 3))
    assert m.coeff == 1
    assert m.base == 0
    m = analyzer.modular_set(x << 2)
    assert m.coeff == 4
    assert m.base == 0
    xs = [tvm_tirx.tirx.Var(f"x{i}", "int32") for i in range(3)]
    m = analyzer.modular_set(xs[0] * 2)
    assert m.coeff == 2
    assert m.base == 0
"""
)
INTSET = (
    HEADER
    + """
class IntSetChecker:
    def verify(self, data, dmap, expected):
        assert data


def check_region_bound(expect_region, var_dom, mode):
    assert expect_region


def test_planted_int_set():
    ck = IntSetChecker()
    y, x = tvm_tirx.tirx.Var("y", "int32"), tvm_tirx.tirx.Var("x", "int32")
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(y >= 3))
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(x <= 100))
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(x * 2, {x: tvm_tirx.sym.IntervalSet(0, 5)}, (0, 10))
    ck.verify(x + y, {x: tvm_tirx.sym.IntervalSet(0, 5)}, (y, y + 5))
    ck.verify(y, {}, (y, y))
    check_region_bound({x: (0, 1)}, {x: tvm_tirx.ir.Range(0, 2)}, mode="upperbound")
    for e in [x, y]:
        assert ck.analyzer.int_set(e, {}) is not None


def test_planted_object():
    s = tvm_tirx.sym.IntervalSet(1, 2)
    assert s.min_value.value == 1
"""
)
SIMPLIFY = (
    HEADER
    + """
def test_planted_simplify():
    ana = tvm_tirx.sym.Analyzer()
    ctx = tvm_tirx.sym.ConstraintContext()
    i = tirx.Var("i", "int64")
    bound = tvm_tirx.sym.ConstIntBound(0, tvm_tirx.sym.ConstIntBound.POS_INF)
    if bound.min_value != tvm_tirx.sym.ConstIntBound.NEG_INF:
        ctx.append(tvm_tirx.sym.PredicateConstraint(i >= bound.min_value))
    if bound.max_value != tvm_tirx.sym.ConstIntBound.POS_INF:
        ctx.append(tvm_tirx.sym.PredicateConstraint(i <= bound.max_value))
    ana.sync_constraint_context(ctx)
    tvm_tirx.ir.assert_structural_equal(ana.simplify(i // 8 * 8 + i % 8), i)
    assert ana.can_prove(i * 2 >= i - 1)
    assert ana.can_prove_equal(tirx.floormod(i * 6, 3), 0)
    assert not ana.can_prove(i < 5)
    with pytest.raises(ValueError):
        ana.sync_constraint_context(ctx)
        assert ana.can_prove(i < 0)
    assert ana.can_prove(i >= 0)
"""
)
Z3 = (
    HEADER
    + """
def _require_z3(analyzer):
    if not analyzer.is_z3_enabled:
        pytest.skip("planted")


def implies(premise, claim):
    return tirx.Or(tirx.Not(premise), claim)


def test_planted_z3():
    analyzer = Analyzer()
    _require_z3(analyzer)
    b, a = tirx.Var("b", "int32"), tirx.Var("a", "int32")
    analyzer.set_z3_rlimit(0)
    w = tirx.Var("w", "int8")
    w.astype("int32")
    del w
    pass
    assert analyzer.can_prove(implies(tirx.all(a <= b, b <= 3), a <= 3), SB)
    if analyzer.is_z3_enabled:
        assert analyzer.can_prove(b * b * 2 >= 0)

    def worker():
        assert analyzer.can_prove(a == a)

    assert analyzer.can_prove(b < 4) == analyzer.is_z3_enabled
"""
)
SOURCES = {
    tvm.REWRITE: REWRITE,
    tvm.BOUND: BOUND,
    tvm.CANONICAL: CANONICAL,
    tvm.MODULAR: MODULAR,
    tvm.INTSET: INTSET,
    tvm.SIMPLIFY: SIMPLIFY,
    tvm.Z3: Z3,
}
# Each case of the planted files: file, line, queries as (kind, text, facts, answer), and the skip reason.
EXPECTED: list[tuple[str, int, list[tuple[str, str, tuple[str, ...], str]], str]] = [
    (
        tvm.REWRITE,
        35,
        [("prove", "floordiv(x*6 + 4, 3) == x*2 + 1", (), "True"), ("canon", "floordiv(x*6 + 4, 3)", (), "x*2 + 1")],
        "",
    ),
    (
        tvm.REWRITE,
        36,
        [
            ("prove", "x - (-4)*truncdiv(x, -4) + y*(-1) == x - 4*truncdiv(x, 4) - y", ("x > 0", "y >= 0"), "True"),
            ("canon", "x - (-4)*truncdiv(x, -4) + y*(-1)", ("x > 0", "y >= 0"), "x - 4*truncdiv(x, 4) - y"),
        ],
        "",
    ),
    (tvm.REWRITE, 37, [], "literal before"),
    (tvm.REWRITE, 38, [], "literal before"),
    (tvm.REWRITE, 39, [("prove", "x + y == y + x", (), "True"), ("canon", "x + y", (), "y + x")], ""),
    (tvm.REWRITE, 40, [], "unchanged"),
    (tvm.REWRITE, 41, [("prove", "mod(floordiv(x, 4), 3) < 5", (), "True")], ""),
    (tvm.REWRITE, 42, [("prove", "3 < x", ("x < 2",), "False")], ""),
    (tvm.REWRITE, 43, [], "tautology"),
    (tvm.REWRITE, 44, [("prove", "x != 2", ("x == 1",), "True")], ""),
    (
        tvm.REWRITE,
        45,
        [("prove", "x <= y", ("x < -22", "x - 1 < y"), "True"), ("prove", "x - 1 < y", ("x < -22", "x <= y"), "True")],
        "",
    ),
    (tvm.REWRITE, 46, [], "disjunction"),
    (tvm.REWRITE, 47, [], "literal relation"),
    (tvm.REWRITE, 48, [], "vector"),
    (tvm.REWRITE, 49, [], "unchanged"),
    (tvm.REWRITE, 50, [], "unchanged"),
    (tvm.REWRITE, 51, [], "non-index type"),
    (tvm.REWRITE, 52, [], "reserved name"),
    (tvm.REWRITE, 53, [], "float"),
    (tvm.REWRITE, 54, [], "let"),
    (tvm.REWRITE, 55, [], "call"),
    (tvm.REWRITE, 56, [], "tensor"),
    (tvm.REWRITE, 57, [], "expected from the analyzer"),
    (tvm.REWRITE, 58, [("prove", "floordiv(x, 1) == x", (), "True"), ("canon", "floordiv(x, 1)", (), "x")], ""),
    (tvm.REWRITE, 70, [], "cast"),
    (tvm.BOUND, 34, [("range", "x*2 - y", ("x >= -3", "y >= 0", "y <= 6"), "-12,inf")], ""),
    (tvm.BOUND, 35, [("range", "mod(x, 5)", ("x < 9", "0 <= x"), "0,4")], ""),
    (tvm.BOUND, 36, [], "no bound"),
    (tvm.BOUND, 37, [], "type limit"),
    (tvm.BOUND, 47, [], "expected failure"),
    (tvm.BOUND, 59, [("range", "x", ("x*2 + 1 == 9",), "4,4")], ""),
    (tvm.BOUND, 62, [], "no bound"),
    (tvm.CANONICAL, 33, [("prove", "x*2 + x == x*3", (), "True"), ("canon", "x*2 + x", (), "x*3")], ""),
    (
        tvm.CANONICAL,
        36,
        [
            ("prove", "floordiv(x, 8) == 0", ("0 <= x", "x <= 7"), "True"),
            ("canon", "floordiv(x, 8)", ("0 <= x", "x <= 7"), "0"),
        ],
        "",
    ),
    (
        tvm.CANONICAL,
        39,
        [
            ("prove", "y - x_1 == x_1 - y", ("0 <= x", "x <= 7"), "True"),
            ("canon", "y - x_1", ("0 <= x", "x <= 7"), "x_1 - y"),
        ],
        "",
    ),
    (
        tvm.CANONICAL,
        41,
        [("prove", "x <= 2", ("y == 2", "x - 1 < y"), "True"), ("prove", "x - 1 < y", ("y == 2", "x <= 2"), "True")],
        "",
    ),
    (tvm.CANONICAL, 42, [], "select"),
    (tvm.MODULAR, 27, [("prove", "mod(x*6 + 4, 6) == 4", (), "True")], ""),
    (tvm.MODULAR, 30, [], "literal before"),
    (tvm.MODULAR, 33, [], "no congruence"),
    (tvm.MODULAR, 36, [], "bit operation"),
    (tvm.MODULAR, 40, [], "comprehension"),
    (tvm.INTSET, 39, [("range", "x*2", ("y >= 3", "0 <= x", "x <= 5"), "0,10")], ""),
    (
        tvm.INTSET,
        40,
        [
            ("prove", "y <= x + y", ("y >= 3", "0 <= x", "x <= 5"), "True"),
            ("prove", "x + y <= y + 5", ("y >= 3", "0 <= x", "x <= 5"), "True"),
        ],
        "",
    ),
    (tvm.INTSET, 41, [], "bound is the expression"),
    (tvm.INTSET, 42, [], "region bound"),
    (tvm.INTSET, 44, [], "loop"),
    (tvm.INTSET, 49, [], "interval set object"),
    (
        tvm.SIMPLIFY,
        34,
        [
            ("prove", "floordiv(i, 8)*8 + mod(i, 8) == i", ("i >= 0",), "True"),
            ("canon", "floordiv(i, 8)*8 + mod(i, 8)", ("i >= 0",), "i"),
        ],
        "",
    ),
    (tvm.SIMPLIFY, 35, [("prove", "i*2 >= i - 1", ("i >= 0",), "True")], ""),
    (tvm.SIMPLIFY, 36, [("prove", "mod(i*6, 3) == 0", ("i >= 0",), "True")], ""),
    (tvm.SIMPLIFY, 37, [], "not provable"),
    (tvm.SIMPLIFY, 40, [], "other operation"),
    (tvm.SIMPLIFY, 41, [], "other operation"),
    (tvm.Z3, 42, [("prove", "a <= 3", ("a <= b", "b <= 3"), "True")], ""),
    (tvm.Z3, 44, [], "other operation"),
    (tvm.Z3, 47, [], "other operation"),
    (tvm.Z3, 49, [], "other operation"),
]


def checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted TVM-TIRx checkout in `directory`: the seven test files, a licence and a NOTICE."""
    for path, source in (*SOURCES.items(), ("LICENSE", "planted\n"), ("NOTICE", "planted\n")):
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(source)
    return directory


def planted_port(directory: pathlib.Path) -> base.Port:
    """The TVM port with the digests of the planted files pinned in place of the upstream ones."""
    files = {path: base.sha256(directory / path) for path in tvm.PROVENANCE.files}
    return dataclasses.replace(tvm.PORT, provenance=dataclasses.replace(tvm.PROVENANCE, files=files))


def test_cases(tmp_path: pathlib.Path) -> None:
    """Each claim and skipped case of the planted files, with its queries, facts and TVM's answers."""
    found = [
        (case.file, case.line, [(q.kind, q.text, q.facts, q.answer) for q in case.queries], case.skipped)
        for case in tvm.cases(checkout(tmp_path))
    ]
    assert found == EXPECTED


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, tvm
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in tvm.PROVENANCE.files}
port = dataclasses.replace(tvm.PORT, provenance=dataclasses.replace(tvm.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes, one upstream answer per distinct query."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(tvm.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("tvm-tests.tsv", "tvm-tests.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "tvm-tests.tsv").read_text().splitlines()
    assert len(corpus) == len({(k, t, f) for _f, _l, queries, _s in EXPECTED for k, t, f, _a in queries})
    assert corpus[0] == "prove\t1\tfloordiv(x*6 + 4, 3) == x*2 + 1\t"


def test_port_rejects_another_revision(tmp_path: pathlib.Path) -> None:
    """A checkout whose test file is not the pinned one fails before anything is written."""
    upstream = checkout(tmp_path / "upstream")
    port = planted_port(upstream)
    (upstream / tvm.Z3).write_text(Z3 + "\n")
    with pytest.raises(base.PortError, match="is not the pinned"):
        base.write_port(port, upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("try:\n        pass\n    except ValueError:\n        pass", "a try with except or else"),
        ("assert m.coeff == 3", "of no modular set"),
        ("m = analyzer.modular_set(x)", "without coeff and base"),
        ("m = analyzer.modular_set(x)\n    assert m.coeff == x", r"m\.coeff == "),
        (
            "b1 = analyzer.const_int_bound(x)\n    b2 = analyzer.const_int_bound(x + 1)\n"
            "    assert (b1.min_value, b2.max_value) == (0, 1)",
            "the ends of two bounds",
        ),
        ("assert unknown", "unknown name unknown"),
        ("while x:\n        pass", "statement while"),
        ("context.append(x)", "append of"),
        ("analyzer.facts = 1", "assignment to analyzer.facts"),
        ("y = tirx.Var('1y', 'int32')", r"Var\('1y'"),
        ("bound = tvm_tirx.sym.ConstIntBound(0, x)", r"ConstIntBound\(0, "),
        ("analyzer.frobnicate(x)", "Analyzer.frobnicate"),
    ],
)
def test_parser_errors(tmp_path: pathlib.Path, body: str, error: str) -> None:
    """A test the model cannot read fails with a PortError that says why, instead of losing a claim."""
    source = (
        HEADER
        + "\n\ndef test_planted():\n    analyzer = tvm_tirx.sym.Analyzer()\n"
        + "    context = tvm_tirx.sym.ConstraintContext()\n    x = tirx.Var('x', 'int32')\n    "
        + body
        + "\n"
    )
    (tmp_path / tvm.Z3).parent.mkdir(parents=True)
    (tmp_path / tvm.Z3).write_text(source)
    with pytest.raises(base.PortError, match=error):
        tvm.read_file(tmp_path, tvm.Z3)


def test_parser_errors_outside_functions(tmp_path: pathlib.Path) -> None:
    """A `TestCase` class without `__init__`, and a canonical check of a literal to another literal, fail."""
    (tmp_path / tvm.REWRITE).parent.mkdir(parents=True)
    (tmp_path / tvm.REWRITE).write_text(HEADER + "\n\nclass TestCase:\n    pass\n")
    with pytest.raises(base.PortError, match="TestCase without __init__"):
        tvm.read_file(tmp_path, tvm.REWRITE)
    checker = (
        "\n\nclass CanonicalChecker:\n    pass\n\n\ndef test_planted():\n    CanonicalChecker().verify(T.int32(3), 4)\n"
    )
    (tmp_path / tvm.CANONICAL).write_text(HEADER + checker)
    with pytest.raises(base.PortError, match="the literal 3 simplified to 4"):
        tvm.read_file(tmp_path, tvm.CANONICAL)


@pytest.mark.parametrize(
    ("name", "a", "b", "result"),
    [
        ("+", "x", 0, "x"),
        ("+", 0, "x", "x"),
        ("-", "x", 0, "x"),
        ("-", 0, "x", "0 - x"),
        ("*", "x", 1, "x"),
        ("*", 1, "x", "x"),
        ("*", "x", 0, "0"),
        ("*", 0, "x", "0"),
        ("floordiv", 0, "x", "0"),
        ("floordiv", "x", 1, "x"),
        ("truncdiv", "x", 1, "x"),
        ("mod", "x", 1, "0"),
        ("truncmod", "x", 1, "0"),
        ("truncmod", 0, "x", "0"),
        ("mod", "x", 2, "mod(x, 2)"),
        ("truncmod", "x", -2, "x - (-2)*truncdiv(x, -2)"),
        ("min", 3, 5, "3"),
    ],
)
def test_construction_folds(name: str, a: base.Expr, b: base.Expr, result: str) -> None:
    """`TryConstFold`: the operands 0 and 1 and two literals fold when TVM builds an operation."""
    assert base.text(tvm.operation(name, a, b)) == result


def test_node_constructors_do_not_fold() -> None:
    """`FloorDiv(x, 1)` and `EQ(5, 5)` stay as built; the operator `5 == 5` folds."""
    assert base.text(tvm.operation("floordiv", "x", 1, fold=False)) == "floordiv(x, 1)"
    assert tvm.relation("==", 5, 5, fold=False) == tvm.Relation("==", 5, 5)
    assert tvm.relation("==", 5, 5) == tvm.Truth(value=True)


@pytest.mark.parametrize(
    ("claim", "fact", "tautology"),
    [
        (tvm.Relation("<", 0, "x"), tvm.Relation(">=", "x", 1), True),
        (tvm.Relation("<", "y", "x"), tvm.Relation(">", "x", "y"), True),
        (tvm.Relation("<=", "x", 1), tvm.Relation(">", "x", 1), True),
        (tvm.Relation("==", "x", "y"), tvm.Relation("!=", "y", "x"), True),
        (tvm.Relation("<", base.Op("-", ("x", 1)), "y"), tvm.Relation("<=", "x", "y"), True),
        (tvm.Relation("<", 1, "x"), tvm.Relation("<", "x", 0), False),
        (tvm.Relation("!=", "x", 2), tvm.Relation("==", "x", 1), False),
        (tvm.Relation("<", "x", 8), tvm.Relation("<=", "x", base.Op("-", ("n", 1))), False),
    ],
)
def test_tautology(claim: tvm.Relation, fact: tvm.Relation, tautology: bool) -> None:
    """A claim is a tautology when it is its fact or the fact's negation as a linear comparison over integers."""
    assert tvm.tautological(claim, [fact]) == tautology


@pytest.mark.parametrize(
    ("a", "b", "truncdiv", "truncmod"),
    [(7, 2, 3, 1), (-7, 2, -3, -1), (7, -2, -3, 1), (-7, -2, 3, -1), (-6, 3, -2, 0)],
)
def test_truncated_division(a: int, b: int, truncdiv: int, truncmod: int) -> None:
    """Literal folding: C's `/` and `%` round toward zero, the remainder has the sign of the dividend."""
    assert tvm.folded("truncdiv", a, b) == truncdiv
    assert tvm.folded("truncmod", a, b) == truncmod


def test_negated_relations() -> None:
    """`Not` of a relation is the opposite relation; `Not` of a conjunction is a disjunction."""
    less = tvm.Relation("<", "x", 3)
    assert tvm.conjuncts(tvm.Logic("not", (less,))) == [tvm.Relation(">=", "x", 3)]
    with pytest.raises(tvm.SkipError, match="disjunction"):
        tvm.conjuncts(tvm.Logic("not", (tvm.Logic("and", (less, less)),)))
