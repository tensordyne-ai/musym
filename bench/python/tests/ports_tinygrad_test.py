# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Test the tinygrad translator with expressions written for these fixtures.

The fixtures follow tinygrad's `test/null/test_uop_symbolic.py`, `test_uop_vmin_vmax.py` and
`test_simplify_valid_idx.py`. They use the helper names `Variable`, `uconst`, `usum`, `Special`
and `Range` from commit `5db89dc`.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
from musym_bench.ports import base, tinygrad

PLANTED_SYMBOLIC = """
import functools
from tinygrad.uop.ops import UOp, graph_rewrite
from tinygrad.uop.symbolic import sym

def Variable(symbol, low, high, kind=dtypes.weakint):
  return UOp.variable(symbol, low, high, kind)
def uconst(number): return UOp.const(number)
def usum(terms): return functools.reduce(lambda total, term: total + term, terms)

class TestPlanted(unittest.TestCase):
  def helper_test_variable(self, v, n, m, s): pass

  def test_simplify(self):
    a = Variable("a", 0, 9)
    self.helper_test_variable((a*6+5)//3, 1, 19, "(a*2+1)")
    self.helper_test_variable(usum([a, uconst(4), a]) % -3, -2, 0, f"((a*2+{1})%-3)")
    self.helper_test_variable(-a//4, -3, 0, "(a*-1//4)")
    self.helper_test_variable(a.maximum(3).minimum(7), 3, 7, "a.maximum(3).minimum(7)")
    self.helper_test_variable(usum([a]), 0, 9, "a")

  def test_relations(self):
    b = Variable("b", 2, 6)
    self.helper_test_variable(b >= 7, 0, 0, "False")
    self.helper_test_variable((b < 1).ne(True), 1, 1, "True")
    self.helper_test_variable(b < 4, 0, 1, "(b<4)")

  def test_skips(self):
    c = Variable("c", -3, 3)
    self.helper_test_variable(Variable("i", 0, 3, dtypes.int) + 1, 1, 4, "(i+1)")
    self.helper_test_variable((c < 0).where(c, 0), -3, 0, "(c<0).where(c, 0)")
    self.helper_test_variable(5 // c, -5, 5, "(5//c)")
    self.helper_test_variable(c & 1, 0, 1, "(c&1)")

  @unittest.expectedFailure
  def test_known_failure(self):
    self.helper_test_variable(Variable("d", 0, 4)//5, 0, 0, "0")

  def test_loops(self):
    for k in (2, 3):
      n = UOp.variable("n", 1, k)
      for m in (n, n.bind(1)):
        with self.subTest(k=k):
          self.assertEqual((m*k//m).ssimplify(), k)

  def test_rewrite_and_render(self):
    x = UOp.variable("x", 0, 7)
    self.assertIs(graph_rewrite((x+1)+2, sym), x+3)
    r = UOp.range(x+2, 1)
    idx: UOp = graph_rewrite(r % (x+2), sym)
    self.assertIn(idx.render(), ("r1",))

  def test_other_assertion(self):
    self.assertTrue(Variable("e", 0, 1) is not None)

  def test_no_claim(self):
    e = Variable("e", 0, 1)
"""

PLANTED_VMIN_VMAX = """
from tinygrad.uop.ops import UOp, Ops

class TestBoundsPlanted(unittest.TestCase):
  def test_pairs(self):
    x = UOp.variable('x', -4, 6)
    uop = x * -2
    self.assertEqual(uop.vmin, -12)
    self.assertEqual(uop.vmax, 8)
    self.assertEqual((x.alu(Ops.MOD, UOp.const(4)).vmin, x.alu(Ops.MOD, UOp.const(4)).vmax), (0, 3))
    self.assertEqual((x//3)._min_max, (-2, 2))
    assert (x+1).vmin == -3 and (x+1).vmax == 7
    self.assertEqual((x+5).vmin, 1)

  def test_relations(self):
    x = UOp.variable('x', 0, 5)
    for y, ends in [(9, (False, False)), (3, (False, True))]:
      same = x.eq(y)
      self.assertEqual((same.vmin, same.vmax), ends)
"""

PLANTED_VALID = """
from tinygrad.uop.ops import UOp
def Special(name, size): return UOp.special(size, name)
def Range(axis, size): return UOp.range(size, axis)

class TestValidIdxSimplification(unittest.TestCase):
  def check(self, load, sidx, svalid): pass

  def test_gated(self):
    g = Special("g", 8)
    r = Range(0, 3)
    valid = (g*3+r < 2).ne(True) & (g < 4)
    load = get_gated_load_uop(valid, g*3+r-2)
    self.check(load, "(g*3+r0+-2)", "(...)")

class TestImageSimplification(unittest.TestCase):
  def check(self, load, svalid, sidx0, sidx1): pass

  def test_image(self):
    g = Special("g", 64)
    load = get_load_image_uop((1, 16, 4), (g < 40).ne(True) & (g < 48), ((g+8)%16, (g+8)//16-3))
    self.check(load, None, "(g+-40)", "0")
    try:
      self.check(load, None, "(g+-40)", "0")
    except AssertionError:
      self.check(load, "(g<48)", "(g+-40)", "0")
"""

FILES = {
    tinygrad.SYMBOLIC_FILE: PLANTED_SYMBOLIC,
    tinygrad.VMIN_VMAX_FILE: PLANTED_VMIN_VMAX,
    tinygrad.VALID_FILE: PLANTED_VALID,
}
A = ("0 <= a", "a <= 9")
X = ("-4 <= x", "x <= 6")
GATED = ("0 <= g", "g <= 7", "0 <= r0", "r0 <= 2", "g*3 + r0 >= 2", "g < 4")
IMAGE = ("0 <= g", "g <= 63", "g >= 40", "g < 48")
N2, N3 = ("1 <= n", "n <= 2"), ("1 <= n", "n <= 3")
R1 = ("0 <= x", "x <= 7", "0 <= r1", "r1 < x + 2")
# Each case: file, line, test, queries as (kind, text, facts, answer), and the skip reason with its detail.
EXPECTED = [
    (
        tinygrad.SYMBOLIC_FILE,
        16,
        "TestPlanted.test_simplify",
        [
            ("range", "floordiv(a*6 + 5, 3)", A, "1,19"),
            ("prove", "floordiv(a*6 + 5, 3) == a*2 + 1", A, "True"),
            ("canon", "floordiv(a*6 + 5, 3)", A, "a*2 + 1"),
        ],
        "",
    ),
    (
        tinygrad.SYMBOLIC_FILE,
        17,
        "TestPlanted.test_simplify",
        [
            ("range", "mod(a + 4 + a, -3)", A, "-2,0"),
            ("prove", "mod(a + 4 + a, -3) == mod(a*2 + 1, -3)", A, "True"),
            ("canon", "mod(a + 4 + a, -3)", A, "mod(a*2 + 1, -3)"),
        ],
        "",
    ),
    (
        tinygrad.SYMBOLIC_FILE,
        18,
        "TestPlanted.test_simplify",
        [
            ("range", "floordiv(-a, 4)", A, "-3,0"),
            ("prove", "floordiv(-a, 4) == floordiv(a*(-1), 4)", A, "True"),
            ("canon", "floordiv(-a, 4)", A, "floordiv(a*(-1), 4)"),
        ],
        "",
    ),
    # An expected form that prints as the expression claims no simplification; the range claim stays.
    (tinygrad.SYMBOLIC_FILE, 19, "TestPlanted.test_simplify", [("range", "min(max(a, 3), 7)", A, "3,7")], ""),
    (tinygrad.SYMBOLIC_FILE, 20, "TestPlanted.test_simplify", [("range", "a", A, "0,9")], ""),
    (
        tinygrad.SYMBOLIC_FILE,
        24,
        "TestPlanted.test_relations",
        [("prove", "b >= 7", ("2 <= b", "b <= 6"), "False")],
        "",
    ),
    (tinygrad.SYMBOLIC_FILE, 25, "TestPlanted.test_relations", [("prove", "b >= 1", ("2 <= b", "b <= 6"), "True")], ""),
    (tinygrad.SYMBOLIC_FILE, 26, "TestPlanted.test_relations", [], "boolean result"),
    (tinygrad.SYMBOLIC_FILE, 30, "TestPlanted.test_skips", [], "fixed-width dtype"),
    (tinygrad.SYMBOLIC_FILE, 31, "TestPlanted.test_skips", [], "where"),
    (tinygrad.SYMBOLIC_FILE, 32, "TestPlanted.test_skips", [], "divisor may be zero c"),
    (tinygrad.SYMBOLIC_FILE, 33, "TestPlanted.test_skips", [], "bit operation"),
    (tinygrad.SYMBOLIC_FILE, 37, "TestPlanted.test_known_failure", [], "expected failure"),
    (
        tinygrad.SYMBOLIC_FILE,
        44,
        "TestPlanted.test_loops",
        [("prove", "floordiv(n*2, n) == 2", N2, "True"), ("canon", "floordiv(n*2, n)", N2, "2")],
        "",
    ),
    (tinygrad.SYMBOLIC_FILE, 44, "TestPlanted.test_loops", [], "other operation bind"),
    (
        tinygrad.SYMBOLIC_FILE,
        44,
        "TestPlanted.test_loops",
        [("prove", "floordiv(n*3, n) == 3", N3, "True"), ("canon", "floordiv(n*3, n)", N3, "3")],
        "",
    ),
    (tinygrad.SYMBOLIC_FILE, 44, "TestPlanted.test_loops", [], "other operation bind"),
    (
        tinygrad.SYMBOLIC_FILE,
        48,
        "TestPlanted.test_rewrite_and_render",
        [
            ("prove", "x + 1 + 2 == x + 3", ("0 <= x", "x <= 7"), "True"),
            ("canon", "x + 1 + 2", ("0 <= x", "x <= 7"), "x + 3"),
        ],
        "",
    ),
    (
        tinygrad.SYMBOLIC_FILE,
        51,
        "TestPlanted.test_rewrite_and_render",
        [("prove", "mod(r1, x + 2) == r1", R1, "True"), ("canon", "mod(r1, x + 2)", R1, "r1")],
        "",
    ),
    (tinygrad.SYMBOLIC_FILE, 54, "TestPlanted.test_other_assertion", [], "other assertion assertTrue"),
    (tinygrad.SYMBOLIC_FILE, 56, "TestPlanted.test_no_claim", [], "no claim"),
    (tinygrad.VMIN_VMAX_FILE, 8, "TestBoundsPlanted.test_pairs", [("range", "x*(-2)", X, "-12,8")], ""),
    (tinygrad.VMIN_VMAX_FILE, 10, "TestBoundsPlanted.test_pairs", [("range", "mod(x, 4)", X, "0,3")], ""),
    (tinygrad.VMIN_VMAX_FILE, 11, "TestBoundsPlanted.test_pairs", [("range", "floordiv(x, 3)", X, "-2,2")], ""),
    (tinygrad.VMIN_VMAX_FILE, 12, "TestBoundsPlanted.test_pairs", [("range", "x + 1", X, "-3,7")], ""),
    # A lone vmin is stated when the test ends.
    (tinygrad.VMIN_VMAX_FILE, 13, "TestBoundsPlanted.test_pairs", [("range", "x + 5", X, "1,inf")], ""),
    (
        tinygrad.VMIN_VMAX_FILE,
        19,
        "TestBoundsPlanted.test_relations",
        [("prove", "x == 9", ("0 <= x", "x <= 5"), "False")],
        "",
    ),
    (tinygrad.VMIN_VMAX_FILE, 19, "TestBoundsPlanted.test_relations", [], "undecided relation"),
    (
        tinygrad.VALID_FILE,
        14,
        "TestValidIdxSimplification.test_gated",
        [
            ("prove", "g*3 + r0 - 2 == g*3 + r0 + (-2)", GATED, "True"),
            ("canon", "g*3 + r0 - 2", GATED, "g*3 + r0 + (-2)"),
        ],
        "",
    ),
    (tinygrad.VALID_FILE, 14, "TestValidIdxSimplification.test_gated", [], "gate claim"),
    (
        tinygrad.VALID_FILE,
        22,
        "TestImageSimplification.test_image",
        [
            ("prove", "mod(g + 8, 16) == g + (-40)", IMAGE, "True"),
            ("canon", "mod(g + 8, 16)", IMAGE, "g + (-40)"),
        ],
        "",
    ),
    (
        tinygrad.VALID_FILE,
        22,
        "TestImageSimplification.test_image",
        [
            ("prove", "floordiv(g + 8, 16) - 3 == 0", IMAGE, "True"),
            ("canon", "floordiv(g + 8, 16) - 3", IMAGE, "0"),
        ],
        "",
    ),
    (tinygrad.VALID_FILE, 22, "TestImageSimplification.test_image", [], "gate claim"),
    *[(tinygrad.VALID_FILE, 24, "TestImageSimplification.test_image", [], "alternative expectations")] * 3,
    *[(tinygrad.VALID_FILE, 26, "TestImageSimplification.test_image", [], "alternative expectations")] * 3,
]

# The module header of a planted test of one method; `evaluate` appends the body of `test_one`.
HEADER = """
import functools
def Variable(symbol, low, high, kind=dtypes.weakint):
  return UOp.variable(symbol, low, high, kind)
def usum(terms): return functools.reduce(lambda total, term: total + term, terms)

class TestPlanted(unittest.TestCase):
  def test_one(self):
"""
# The line of the first statement of `test_one`.
FIRST_LINE = HEADER.count("\n") + 1
D = ("0 <= a", "a <= 3")


def checkout(directory: pathlib.Path) -> pathlib.Path:
    """A planted tinygrad checkout in `directory`."""
    for file, source in FILES.items():
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    (directory / "LICENSE").write_text("planted licence\n")
    return directory


type Summary = tuple[str, int, str, list[tuple[str, str, tuple[str, ...], str]], str]


def found(cases: list[base.Case]) -> list[Summary]:
    """Each case as (file, line, test, queries, skip reason with its detail)."""
    return [
        (
            case.file,
            case.line,
            case.test,
            [(query.kind, query.text, query.facts, query.answer) for query in case.queries],
            f"{case.skipped} {case.detail}".strip(),
        )
        for case in cases
    ]


def evaluate(body: str, decorator: str = "") -> list[tuple[list[tuple[str, str, str]], str]]:
    """The cases of a planted test method with `body`: queries as (kind, text, answer), and the skip reason."""
    header = HEADER.replace("  def test_one", f"  {decorator}\n  def test_one") if decorator else HEADER
    source = header + textwrap.indent(textwrap.dedent(body).strip("\n") + "\n", "    ")
    cases = tinygrad.FileReader(tinygrad.SYMBOLIC_FILE, source).cases()
    return [
        ([(q.kind, q.text, q.answer) for q in case.queries], f"{case.skipped} {case.detail}".strip()) for case in cases
    ]


def test_cases(tmp_path: pathlib.Path) -> None:
    """Each assertion site of the planted tests, its queries and facts, or its skip reason, in the order they run."""
    assert found(tinygrad.cases(checkout(tmp_path))) == EXPECTED


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # assertEqual of a simplified UOp; `msg` is accepted.
        (
            'a = Variable("a", 0, 3)\nself.assertEqual((a*2//2).simplify(), a, msg="m")',
            [([("prove", "floordiv(a*2, 2) == a", "True"), ("canon", "floordiv(a*2, 2)", "a")], "")],
        ),
        # assertIs of the value of a simplified relation.
        ('self.assertIs((Variable("a", 0, 3) < 9).simplify().arg, True)', [([("prove", "a < 9", "True")], "")]),
        # logical_not and .eq(False) negate a relation.
        (
            'self.helper_test_variable((Variable("a", 0, 3)<5).logical_not(), 0, 0, "False")',
            [([("prove", "a >= 5", "False")], "")],
        ),
        (
            'self.helper_test_variable((Variable("a", 0, 3)<1).eq(False), 0, 1, "(a<1).eq(False)")',
            [([], "boolean result")],
        ),
        # A conjunction cannot serve as an integer expression.
        (
            'a = Variable("a", 0, 3)\nself.helper_test_variable((a<1) & (a<2), 0, 1, "(a<1)")',
            [([], "boolean operation")],
        ),
        # cast to weakint keeps the integer; ufix and const_like make constants.
        (
            'a = Variable("a", 0, 3)\n'
            'self.helper_test_variable(a.cast(dtypes.weakint) + a.ufix(2) + a.const_like(1), 3, 6, "(a+3)")',
            [
                (
                    [
                        ("range", "a + 2 + 1", "3,6"),
                        ("prove", "a + 2 + 1 == a + 3", "True"),
                        ("canon", "a + 2 + 1", "a + 3"),
                    ],
                    "",
                )
            ],
        ),
        (
            'a = Variable("a", 0, 3)\nself.helper_test_variable(a.alu(Ops.XOR, a), 0, 3, "a")',
            [([], "other operation XOR")],
        ),
        # `if` on a Python value runs one branch; a list comprehension, `:=` and a starred argument are evaluated.
        (
            'if 1 < 2:\n  self.helper_test_variable(Variable("a", 0, 3), 0, 3, "a")\nelse:\n  self.assertTrue(False)',
            [([("range", "a", "0,3")], "")],
        ),
        (
            'self.helper_test_variable(usum([Variable("a", 0, 3)*k for k in (1, 2) if k > 0]), 0, 9, "(a*3)")',
            [
                (
                    [
                        ("range", "a*1 + a*2", "0,9"),
                        ("prove", "a*1 + a*2 == a*3", "True"),
                        ("canon", "a*1 + a*2", "a*3"),
                    ],
                    "",
                )
            ],
        ),
        (
            'self.helper_test_variable((a:=Variable("a", 0, 3))*2 - a, 0, 3, "a")',
            [([("range", "a*2 - a", "0,3"), ("prove", "a*2 - a == a", "True"), ("canon", "a*2 - a", "a")], "")],
        ),
        ('args = (Variable("a", 0, 3), 0, 3, "a")\nself.helper_test_variable(*args)', [([("range", "a", "0,3")], "")]),
        # `and` and `or` return the deciding operand and short-circuit: the second helper call never runs.
        (
            'k = 0 or 5\nk = 1 or self.helper_test_variable(Variable("a", 0, 3), 0, 3, "a")\nj = 3 and 0\n'
            'self.helper_test_variable(Variable("a", 0, 3) + k + j, 1, 4, "(a+1)")',
            [
                (
                    [
                        ("range", "a + 1 + 0", "1,4"),
                        ("prove", "a + 1 + 0 == a + 1", "True"),
                        ("canon", "a + 1 + 0", "a + 1"),
                    ],
                    "",
                )
            ],
        ),
        # The skip reasons of a variable.
        ('self.helper_test_variable(Variable("e", 3, 2), 0, 0, "e")', [([], "empty domain e")]),
        ('self.helper_test_variable(Variable("floor", 0, 1), 0, 1, "floor")', [([], "reserved name floor")]),
        ('self.helper_test_variable(Variable("v", 0, Variable("n", 1, 3)), 0, 3, "v")', [([], "symbolic bound")]),
        ('self.helper_test_variable(UOp.range(4, 0, dtype=dtypes.int32), 0, 3, "r0")', [([], "fixed-width dtype")]),
        # Python's builtin max of UOps compares through tinygrad's simplifier, in the test and in an `eval` text.
        ('self.helper_test_variable(max(Variable("a", 0, 3), 2), 2, 3, "a")', [([], "python builtin max")]),
        ('check_uop_against_string(self, Variable("a", 0, 3).simplify(), "max(a, 2)")', [([], "python builtin max")]),
        # In a text of render(), `max` is Ops.MAX.
        (
            'self.assertIn((Variable("a", 0, 3).maximum(2) + 0).render(), ("max(a, 2)",))',
            [([("prove", "max(a, 2) + 0 == max(a, 2)", "True"), ("canon", "max(a, 2) + 0", "max(a, 2)")], "")],
        ),
        ('self.assertIn(Variable("a", 0, 3).render(), ("a", "(a)"))', [([], "alternative renderings")]),
        # A bound of a UOp the model does not have is skipped under that UOp's reason.
        (
            'u = Variable("i", 0, 3, dtypes.int) + 1\nself.assertEqual(u.vmin, 1)\nself.assertEqual(u.vmax, 4)',
            [([], "fixed-width dtype")],
        ),
        # Other assertions and helpers are one case each; a `with self.assertRaises` body does not run.
        (
            "self.assertTrue(1)\nassert 1 == 1\nself.other_helper(2)\nwith self.assertRaises(ValueError):\n"
            '  self.helper_test_variable(Variable("a", 0, 3), 0, 3, "a")',
            [
                ([], "other assertion assertTrue"),
                ([], "other assertion assert"),
                ([], "other helper other_helper"),
                ([], "other assertion assertRaises"),
            ],
        ),
    ],
)
def test_constructs(body: str, expected: list[tuple[list[tuple[str, str, str]], str]]) -> None:
    """The model of each supported construct and claim form, and each skip reason of a claim."""
    assert evaluate(body) == expected


def test_skipped_test() -> None:
    """A test under `unittest.skip` has its claims skipped as `skipped test`."""
    body = 'self.helper_test_variable(Variable("a", 0, 3), 0, 3, "a")'
    assert evaluate(body, '@unittest.skip("broken")') == [([], "skipped test")]


@pytest.mark.parametrize(
    ("body", "construct"),
    [
        ("for k in (1, 2):\n  continue", "continue statement"),
        ("for k in (1, 2):\n  break", "break statement"),
        ('raise unittest.SkipTest("no")', "raise statement"),
        ("while False:\n  pass", "while statement"),
        ("for k in (1, 2):\n  pass\nelse:\n  pass", "for ... else"),
        ("try:\n  pass\nexcept AssertionError:\n  pass\nfinally:\n  pass", "try with else or finally"),
        ("try:\n  pass\nexcept AssertionError:\n  pass\nelse:\n  pass", "try with else or finally"),
        ("try:\n  pass\nexcept ValueError:\n  pass", "except other than AssertionError"),
        ("k = 1\ndel k", "delete statement"),
        ("a, *b = (1, 2, 3)", "assignment to starred"),
        ("self.k = 1", "assignment to attribute"),
        ("a, b = (1, 2, 3)", "unpacking of tuple"),
        ('if Variable("a", 0, 3) < 2:\n  pass', "if on Sym"),
        ('for k in Variable("a", 0, 3):\n  pass', "loop over Sym"),
        ("with open('f') as f:\n  pass", "with ... as"),
        ("with open('f'):\n  pass", "with open"),
        ("def f(x):\n  return x\nf(1, 2)", "call that does not fit the parameters"),
        ("def f(x):\n  return x\nf(1, x=2)", "call that does not fit the parameters"),
        ("def f(*x):\n  return x\nf(1)", "parameters other than positional ones"),
        ("print(**{})", "** argument"),
        ('print(*Variable("a", 0, 3))', "starred argument of Sym"),
    ],
)
def test_refused_constructs(body: str, construct: str) -> None:
    """A construct the evaluator does not model makes the whole test one `unsupported construct` case."""
    claim = 'self.helper_test_variable(Variable("a", 0, 3), 0, 3, "a")\n'
    assert evaluate(claim + body + "\n" + claim) == [([], f"unsupported construct {construct}")]


def test_claim_in_a_nested_function_has_the_call_line() -> None:
    """A claim inside a function that the test defines gets the line where the test calls that function."""
    body = "def inner(u, low):\n  self.assertEqual(u.vmin, low)\n  self.assertEqual(u.vmax, 3)\n"
    body += 'inner(Variable("a", 0, 3), 0)'
    source = HEADER + textwrap.indent(body + "\n", "    ")
    cases = tinygrad.FileReader(tinygrad.SYMBOLIC_FILE, source).cases()
    assert [(case.line, case.queries) for case in cases] == [(FIRST_LINE + 3, (base.Query("range", "a", D, "0,3"),))]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("self.assertEqual(1, 1, foo=1)", "assertEqual with the keyword arguments"),
        ("def f(x):\n  return f(x)\nf(1)", "recurses too deeply"),
        ('UOp.variable("a b", 0, 1)', "a variable named"),
        ('check_uop_against_string(self, Variable("a", 0, 3).simplify(), "(a+b)")', "names b"),
        ("UOp.variable(0, 1)", "UOp.variable of"),
    ],
)
def test_port_errors(body: str, error: str) -> None:
    """A claim call or a model function the translator cannot read fails the port."""
    with pytest.raises(base.PortError, match=error):
        evaluate(body)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Python's precedence: `*`, `//` and `%` from the left, then `+`; a unary minus on a literal is the literal.
        ("(a*-1//4+5)", "floordiv(a*(-1), 4) + 5"),
        ("(b+a%2*4+2)", "b + mod(a, 2)*4 + 2"),
        ("((a+b)//-6+-1)", "floordiv(a + b, -6) + (-1)"),
        ("a.maximum(b).minimum(-a)", "min(max(a, b), -a)"),
    ],
)
def test_rendered(source: str, expected: str) -> None:
    """A rendered text is Python over the claim's variables, as `check_uop_against_string` evaluates it."""
    a, b = (tinygrad.make_variable(name, 0, 3) for name in "ab")
    value = tinygrad.rendered(source, tinygrad.combine("+", a, b))
    assert isinstance(value, tinygrad.Sym)
    assert base.text(value.expression) == expected


@pytest.mark.parametrize(
    ("low", "high", "divisor", "skipped"),
    [(1, 4, "y", False), (-4, -1, "y", False), (-1, 4, "y", True), (0, 4, "y + 1", False), (0, 4, "y - 2", True)],
)
def test_divisor_check(low: int, high: int, divisor: str, skipped: bool) -> None:
    """A divisor is accepted when interval arithmetic over the domains excludes zero from it."""
    y = tinygrad.make_variable("y", low, high)
    shifted = {"y": y, "y + 1": tinygrad.combine("+", y, 1), "y - 2": tinygrad.combine("-", y, 2)}[divisor]
    quotient = tinygrad.combine("floordiv", 12, shifted)
    assert isinstance(quotient, tinygrad.Sym)
    facts = tinygrad.given(quotient)
    if skipped:
        with pytest.raises(tinygrad.SkipError, match="divisor may be zero"):
            facts.check(quotient.node)
    else:
        facts.check(quotient.node)


def test_name_clash() -> None:
    """Skip a claim if two variables with the same name have different domains."""
    first, second = tinygrad.make_variable("v", 0, 1), tinygrad.make_variable("v", 0, 2)
    assert tinygrad.combine("+", first, second) == tinygrad.Unsupported("name clash", "v")


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, tinygrad
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in tinygrad.PROVENANCE.files}
port = dataclasses.replace(tinygrad.PORT, provenance=dataclasses.replace(tinygrad.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes, one upstream answer per distinct query."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(tinygrad.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("tinygrad-tests.tsv", "tinygrad-tests.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "tinygrad-tests.tsv").read_text().splitlines()
    queries = {(kind, text, facts) for _f, _l, _t, case, _s in EXPECTED for kind, text, facts, _a in case}
    assert len(corpus) == len(queries)
    assert corpus[0] == "range\t1\tfloordiv(a*6 + 5, 3)\t" + "\x1f".join(A)


def test_port_rejects_another_revision(tmp_path: pathlib.Path) -> None:
    """A checkout whose test file is not the pinned one fails before anything is written."""
    upstream = checkout(tmp_path / "upstream")
    files = {path: base.sha256(upstream / path) for path in tinygrad.PROVENANCE.files}
    port = dataclasses.replace(tinygrad.PORT, provenance=dataclasses.replace(tinygrad.PROVENANCE, files=files))
    (upstream / tinygrad.SYMBOLIC_FILE).write_text(PLANTED_SYMBOLIC + "\n")
    with pytest.raises(base.PortError, match="is not the pinned"):
        base.write_port(port, upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()
