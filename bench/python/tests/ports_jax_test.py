# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Tests the JAX port on a planted upstream file: JAX's string syntax, the interpreter of the tests and the cases.

The planted tests imitate the form of JAX's tests/shape_poly_test.py: they call its API and assertions, with
expressions, constraints and values made up for these tests, not copied from JAX. Lines that also occur upstream are
the forms the translator keys on: the class `DimExprTest`, `shape_poly.symbolic_shape("a, b")`, an
`assertRaises(core.InconclusiveDimensionOperation)` block, the `jtu.parameterized_filterable(kwargs=[...])` decorator
and the test name `test_constraints_ge_term`.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys

import pytest
from musym_bench.ports import base, jax

PLANTED = """
class OtherTest(jtu.JaxTestCase):

  def test_not_read(self):
    self.assertEqual(1, 2)


class DimExprTest(jtu.JaxTestCase):

  a, b = shape_poly.symbolic_shape("a, b")

  def test_bounds(self):
    a, b = shape_poly.symbolic_shape("a, b")
    c = core.max_dim(a, 3) // 2
    self.assertEqual(_bounds(c + b), (2, np.inf))
    self.assertEqual((-np.inf, 5), _bounds(-a % 7 - b))
    self.assertEqual(_bounds(core.min_dim(a, b)),
                     _expect(best=(1, 9), current=(1, np.inf)))
    self.assertEqual(_bounds(3 + 4), (7, 7))
    with self.assertRaisesRegex(core.InconclusiveDimensionOperation, "Possible division by 0"):
      _bounds(a // (b - 2))

  def test_relations(self):
    a, b = shape_poly.symbolic_shape("a, b", constraints=("a >= 2*b + c", "c <= 4"))
    self.assertGreaterEqual(a, b + 1)
    self.assertLess(-a, 0)
    self.assertTrue(a * b >= b)
    self.assertFalse(b - a >= 0)
    with self.assertRaises(core.InconclusiveDimensionOperation):
      _ = a >= 7
    with self.assertRaisesRegex(core.InconclusiveDimensionOperation, "b >= 2"):
      self.assertGreaterEqual(b, 2)
    with self.assertRaisesRegex(ValueError, "Unsatisfiable"):
      shape_poly.symbolic_shape("a", constraints=("a <= a - 2",))
    with self.assertRaisesRegex(ValueError, "Invalid mixing of symbolic scopes"):
      a + shape_poly.symbolic_shape("a")[0]
    self.assertTrue(1 <= a <= 9)

  def test_equalities(self):
    a, b = shape_poly.symbolic_shape("a, b")
    self.assertEqual(a * 3 - a - 2 * a, 0)
    self.assertEqual(b, core.max_dim(b, b - 4))
    self.assertEqual((a + b) * 2, 2 * b + 2 * a)
    self.assertEqual(str(a % 6), "mod(a, 6)")
    self.assertEqual("floordiv(b, 2) + a^2", str(b // 2 + a ** 2))
    self.assertEqual(str(b // 3 * 2), "2*floordiv(b, 3)")
    self.assertTrue(core.definitely_equal(a + 1, 1 + a))
    self.assertTrue((a - b)._eq(-(b - a)))
    self.assertEqual(True, b == b)
    self.assertEqual(5, (a * b - 1)._evaluate(dict(a=2, b=3)))
    self.assertNotEqual(b + 2, a)
    self.assertFalse(core.definitely_equal(a, 2))
    self.assertGreater((a * b)._size, b._size)
    self.assertIn(b, [b, a + 1])
    self.sampled_assertion(a + 1, lambda x: x, (2 * a + 3) // 2)
    self.sampled_assertion(core.max_dim(a, 2), core.max_dim, a, 2)
    self.sampled_assertion(3 * a - 2, core.dilate_dim, a, 3)
    self.sampled_assertion(b, core.stride_dim, b, 1, 1)
    self.sampled_assertion(3, core.dilate_dim, 2, 2)
    self.assertEqual(math.prod([a, 2, b]), 2 * a * b)
    q, r = divmod(4 * a + 1, -4)
    self.assertEqual(r, -3)
    self.assertTrue(core.definitely_equal_one_of_dim(a, [1, a]))

  def test_scope(self):
    scope = shape_poly.SymbolicScope(["c >= 2*d", "d == 3"])
    c, d = shape_poly.symbolic_shape("c, d", scope=scope)
    self.assertEqual(_bounds(c - d), (3, np.inf))
    self.assertEqual(export.symbolic_dim_bounds(c + 1), (7, np.inf))
    self.assertEqual(d, 3)
    with self.assertRaisesRegex(core.InconclusiveDimensionOperation, re.escape("Possible division by 0 in")):
      _bounds(c // (c - 6))
    with self.assertRaisesRegex(ValueError, re.compile("Unsatisfiable.*")):
      shape_poly.symbolic_shape("c", constraints=("c >= c + 1",))
    x, = shape_poly.symbolic_shape("abs")
    self.assertGreaterEqual(x, 1)

  @jtu.parameterized_filterable(
    kwargs=[
      dict(testcase_name=f"_{spec}", spec=spec, expected=expected)
      for spec, expected in [
        ("- b + 2*a", 2 * a - b),
        ("max(b, a) - min(b, a)", "build_inside"),
      ]])
  def test_parameters(self, spec, expected):
    if isinstance(expected, str):
      expected = core.max_dim(DimExprTest.a, DimExprTest.b) - core.min_dim(DimExprTest.a, DimExprTest.b)
    self.assertEqual((expected,), shape_poly.symbolic_shape(spec, scope=DimExprTest.a.scope))

  @jtu.parameterized_filterable(
    kwargs=[
      dict(constraint="a + b <= 10", bounds=(1, 9)),
      dict(constraint="-2*a >= -8", bounds=(1, 4)),
  ])
  def test_constraint_bounds(self, constraint, bounds):
    a, b = shape_poly.symbolic_shape("a, b", constraints=(constraint,))
    self.assertEqual(bounds, _bounds(a))

  def test_constraints_ge_term(self):
    a, = shape_poly.symbolic_shape("a", constraints=("a >= 3",))
    self.assertGreaterEqual(a, 3)

  def test_loop(self):
    a, = shape_poly.symbolic_shape("a")
    for k in (1, 2):
      self.assertGreaterEqual(a + k, k)
      with self.assertRaisesRegex(ValueError, "Unsatisfiable"):
        shape_poly.symbolic_shape("a", constraints=("a <= 0",))

  def test_arrays(self):
    a, = shape_poly.symbolic_shape("a")
    self.assertEqual((a, 2), shape_poly.symbolic_shape("a, _", like=(None, 2)))
    self.assertTrue(core.definitely_equal(2, jnp.add(1, 1)))

  def test_no_assertion(self):
    jax.eval_shape(lambda x: x, jax.ShapeDtypeStruct((2,), jnp.float32))
"""
FILE = jax.TEST_FILE
A, B = ("1 <= a",), ("1 <= a", "1 <= b")
C = ("1 <= a", "1 <= b", "1 <= c", "a >= 2*b + c", "c <= 4")  # `c` occurs in the constraints only
AT = (*B, "a == 2", "b == 3")
SCOPE = ("1 <= c", "1 <= d", "c >= 2*d", "d == 3")
# Each case of the planted file: line, test, queries as (kind, text, facts, answer), and the skip reason or detail.
EXPECTED = [
    (15, "test_bounds", [("range", "floordiv(max(a, 3), 2) + b", B, "2,inf")], ""),
    (16, "test_bounds", [("range", "mod(-a, 7) - b", B, "-inf,5")], ""),
    (17, "test_bounds", [("range", "min(a, b)", B, "1,inf")], "best 1,9"),
    (19, "test_bounds", [], "integers only"),
    (20, "test_bounds", [], "division by 0"),
    (25, "test_relations", [("prove", "a >= b + 1", C, "True")], ""),
    (26, "test_relations", [("prove", "-a < 0", C, "True")], ""),
    (27, "test_relations", [("prove", "a*b >= b", C, "True")], ""),
    (28, "test_relations", [("prove", "b - a >= 0", C, "False")], ""),
    (29, "test_relations", [("prove", "a >= 7", C, "Indeterminate")], ""),
    (31, "test_relations", [("prove", "b >= 2", C, "Indeterminate")], ""),
    (33, "test_relations", [], "unsatisfiable"),
    (35, "test_relations", [], "error"),
    (37, "test_relations", [], "other construct"),
    (41, "test_equalities", [("prove", "a*3 - a - 2*a == 0", A, "True"), ("canon", "a*3 - a - 2*a", A, "0")], ""),
    (
        42,
        "test_equalities",
        [("prove", "max(b, b - 4) == b", ("1 <= b",), "True"), ("canon", "max(b, b - 4)", ("1 <= b",), "b")],
        "",
    ),
    (43, "test_equalities", [("prove", "(a + b)*2 == 2*b + 2*a", B, "True")], ""),
    # A print round trip claims no simplification.
    (44, "test_equalities", [], "unchanged"),
    (45, "test_equalities", [], "unchanged"),
    (
        46,
        "test_equalities",
        [
            ("prove", "floordiv(b, 3)*2 == 2*floordiv(b, 3)", ("1 <= b",), "True"),
            ("canon", "floordiv(b, 3)*2", ("1 <= b",), "2*floordiv(b, 3)"),
        ],
        "",
    ),
    (47, "test_equalities", [("prove", "a + 1 == 1 + a", A, "True")], ""),
    (48, "test_equalities", [("prove", "a - b == -(b - a)", B, "True")], ""),
    (49, "test_equalities", [], "unchanged"),
    (50, "test_equalities", [("prove", "a*b - 1 == 5", AT, "True"), ("canon", "a*b - 1", AT, "5")], ""),
    (51, "test_equalities", [], "not equal"),
    (52, "test_equalities", [], "not equal"),
    (53, "test_equalities", [], "internals"),
    (54, "test_equalities", [], "internals"),
    (
        55,
        "test_equalities",
        [("prove", "floordiv(2*a + 3, 2) == a + 1", A, "True"), ("canon", "floordiv(2*a + 3, 2)", A, "a + 1")],
        "",
    ),
    (56, "test_equalities", [], "unchanged"),
    (
        57,
        "test_equalities",
        [("prove", "max(1 + 3*(a - 1), 0) == 3*a - 2", A, "True"), ("canon", "max(1 + 3*(a - 1), 0)", A, "3*a - 2")],
        "",
    ),
    (
        58,
        "test_equalities",
        [
            ("prove", "max(floordiv(b - 1, 1) + 1, 0) == b", ("1 <= b",), "True"),
            ("canon", "max(floordiv(b - 1, 1) + 1, 0)", ("1 <= b",), "b"),
        ],
        "",
    ),
    (59, "test_equalities", [], "integers only"),
    (60, "test_equalities", [("prove", "a*2*b == 2*a*b", B, "True")], ""),
    (
        62,
        "test_equalities",
        [("prove", "mod(4*a + 1, -4) == -3", A, "True"), ("canon", "mod(4*a + 1, -4)", A, "-3")],
        "",
    ),
    (63, "test_equalities", [], "disjunction"),
    (68, "test_scope", [("range", "c - d", SCOPE, "3,inf")], ""),
    (69, "test_scope", [("range", "c + 1", SCOPE, "7,inf")], ""),
    # A bare symbol whose expected form differs keeps both queries.
    (70, "test_scope", [("prove", "d == 3", SCOPE, "True"), ("canon", "d", SCOPE, "3")], ""),
    (71, "test_scope", [], "division by 0"),
    (73, "test_scope", [], "unsatisfiable"),
    (76, "test_scope", [], "reserved name"),
    # A parameterized case has the line of its parameter set.
    (82, "test_parameters", [("prove", "2*a - b == -b + 2*a", B, "True")], ""),
    (83, "test_parameters", [("prove", "max(a, b) - min(a, b) == max(b, a) - min(b, a)", B, "True")], ""),
    (92, "test_constraint_bounds", [("range", "a", (*B, "a + b <= 10"), "1,9")], ""),
    (93, "test_constraint_bounds", [("range", "a", (*A, "-(2*a) >= -8"), "1,4")], ""),
    (101, "test_constraints_ge_term", [], "contradictory constraints"),
    (106, "test_loop", [], "loop"),
    (107, "test_loop", [], "unsatisfiable"),
    (112, "test_arrays", [], "arrays"),
    (113, "test_arrays", [], "arrays"),
    (115, "test_no_assertion", [], "no assertion"),
]
# A test file with one test whose body is the statement `{statement}`, and the decorator `{decorator}`.
SINGLE_TEST = """
class DimExprTest(jtu.JaxTestCase):

  {decorator}
  def test_one(self, x=None):
    a, = shape_poly.symbolic_shape("a")
    {statement}
"""


def checkout(directory: pathlib.Path, source: str = PLANTED) -> pathlib.Path:
    """A planted JAX checkout in `directory` with `source` as its test file, and a licence."""
    for path, text in ((FILE, source), ("LICENSE", "planted licence\n")):
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(text)
    return directory


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("- 2*a^2*b + b^2", "-(2*a*a*b) + b*b"),
        ("2*a + -3*b - 1", "2*a + (-3)*b - 1"),
        ("-1*a + 2*b", "-(1*a) + 2*b"),
        ("+ a - b - c", "a - b - c"),
        ("floordiv(a + 2, b) * 3", "floordiv(a + 2, b)*3"),
        ("mod(- a, 4) + max(2, 3) + min(a, 5)", "mod(-a, 4) + 3 + min(a, 5)"),
        ("a^0 + 2 * 3", "7"),  # integers fold, as in JAX's parser
        ("2^3 + a", "8 + a"),
        ("- 5", "-5"),
    ],
)
def test_dimension_syntax(source: str, expected: str) -> None:
    """JAX's `_Parser`: a leading minus negates the first term, `-k` is a literal, `^` repeats a factor."""
    assert base.text(jax.parse_dimension(source)) == expected


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("a, _", jax.ARRAYS),
        ("a + ", jax.ERROR),
        ("max(a)", jax.ERROR),
        ("a ^ b", jax.ERROR),
        ("2a", jax.ERROR),
        ("a; b", jax.ERROR),
        ("(a, b", jax.ERROR),
        ("floor + 1", jax.RESERVED_NAME),
    ],
)
def test_dimension_syntax_errors(source: str, reason: str) -> None:
    """A text JAX rejects, a placeholder and a reserved variable name skip their case under a named reason."""
    with pytest.raises(jax.SkipError, match=reason):
        jax.DimParser(source).shape()


def test_shapes_and_constraints() -> None:
    """A shape is comma-separated, optionally parenthesized; a constraint splits at `==`, then `>=`, then `<=`."""
    assert [base.text(e) for e in jax.DimParser(" ( a, b + 1, 2 ,) ").shape()] == ["a", "b + 1", "2"]
    assert jax.make_scope(("a >= 2*b", "max(b, a) <= c", "a <= b + 1")).facts == (
        "a >= 2*b",
        "max(b, a) <= c",
        "a <= b + 1",
    )
    for constraints in [("a != 0",), "a >= 1", ("a >= 1, b",)]:
        with pytest.raises(jax.SkipError, match=jax.ERROR):
            jax.make_scope(constraints)


def summary(cases: list[base.Case]) -> list[tuple[int, str, list[tuple[str, str, tuple[str, ...], str]], str]]:
    """Each case as (line, test, queries as (kind, text, facts, answer), and the skip reason or detail)."""
    return [
        (
            case.line,
            case.test,
            [(q.kind, q.text, q.facts, q.answer) for q in case.queries],
            case.detail if case.queries else case.skipped,
        )
        for case in cases
    ]


def test_cases(tmp_path: pathlib.Path) -> None:
    """Each case of the planted tests in order: queries, facts, upstream answers and skip reasons."""
    assert summary(jax.cases(checkout(tmp_path))) == EXPECTED


@pytest.mark.parametrize(
    ("decorator", "statement", "error"),
    [
        ("", "while a:\n      pass", "unexpected While statement"),
        ("", "if a >= 2:\n      pass", "a condition the interpreter does not decide"),
        ("", "self.assertEqual(_bounds(a), _expect(**x))", "a call with \\*\\*kwargs"),
        ("", "self.assertEqual(core.max_dim(a, 1, 2), a)", "a call the interpreter does not model"),
        ("", "self.assertEqual(_bounds(a), _expect(current=(1, 2)))", "a call the interpreter does not model"),
        ("@jtu.parameterized_filterable(kwargs=[(1, 2)])", "pass", "a parameter set other than dict"),
        ("@jtu.parameterized_filterable(kwargs=[dict(**y)])", "pass", "a parameter set with \\*\\*kwargs"),
        ("@jtu.parameterized_filterable(kwargs=x)", "pass", "parameters other than a list or a list comprehension"),
        (
            "@jtu.parameterized_filterable(kwargs=[dict(x=x) for x in range(2)])",
            "pass",
            "parameters from something other than a list literal",
        ),
        ("@jtu.parameterized_filterable(dict(x=1))", "pass", "parameters other than one kwargs"),
    ],
)
def test_interpreter_errors(tmp_path: pathlib.Path, decorator: str, statement: str, error: str) -> None:
    """A test form the interpreter does not model fails the port, naming its line."""
    source = SINGLE_TEST.format(decorator=decorator, statement=statement)
    with pytest.raises(base.PortError, match=error):
        jax.cases(checkout(tmp_path, source))


def test_no_test_class(tmp_path: pathlib.Path) -> None:
    """A test file without `DimExprTest` fails the port."""
    with pytest.raises(base.PortError, match="no class DimExprTest"):
        jax.cases(checkout(tmp_path, "class OtherTest:\n  pass\n"))


def planted_port(directory: pathlib.Path) -> base.Port:
    """The JAX port with the digests of the planted files pinned in place of the upstream ones."""
    files = {path: base.sha256(directory / path) for path in jax.PROVENANCE.files}
    return dataclasses.replace(jax.PORT, provenance=dataclasses.replace(jax.PROVENANCE, files=files))


SCRIPT = """
import dataclasses, pathlib, sys
from musym_bench.ports import base, jax
checkout = pathlib.Path(sys.argv[1])
files = {path: base.sha256(checkout / path) for path in jax.PROVENANCE.files}
port = dataclasses.replace(jax.PORT, provenance=dataclasses.replace(jax.PROVENANCE, files=files))
base.write_port(port, checkout, pathlib.Path(sys.argv[2]))
"""


def test_port_files_are_deterministic(tmp_path: pathlib.Path) -> None:
    """Processes with different hash seeds write the same bytes, one upstream answer per distinct query."""
    upstream = checkout(tmp_path / "upstream")
    package = pathlib.Path(jax.__file__).resolve().parents[2]
    for seed in ("0", "1", "4242"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(package)}
        command = [sys.executable, "-c", SCRIPT, str(upstream), str(tmp_path / seed)]
        subprocess.run(command, check=True, env=environment)  # noqa: S603  # this interpreter on a fixed script
    for name in ("jax-tests.tsv", "jax-tests.upstream"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "4242" / name).read_bytes()
    corpus = (tmp_path / "0" / "jax-tests.tsv").read_text().splitlines()
    answers = (tmp_path / "0" / "jax-tests.upstream").read_text().splitlines()
    assert len(corpus) == len(answers) == sum(len(queries) for _line, _test, queries, _skip in EXPECTED)
    assert corpus[0] == "range\t1\tfloordiv(max(a, 3), 2) + b\t1 <= a\x1f1 <= b"
    assert answers[0] == "2,inf"


def test_port_rejects_another_revision(tmp_path: pathlib.Path) -> None:
    """A checkout whose test file is not the pinned one fails before anything is written."""
    upstream = checkout(tmp_path / "upstream")
    port = planted_port(upstream)
    (upstream / FILE).write_text(PLANTED + "\n")
    with pytest.raises(base.PortError, match="is not the pinned"):
        base.write_port(port, upstream, tmp_path / "out")
    assert not (tmp_path / "out").exists()
