# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

"""Translates JAX's shape-polymorphism tests into the corpus `jax-tests` and JAX's answers.

See bench/CORPORA.md, jax-tests.

The translator reads `tests/shape_poly_test.py` with Python's `ast` and never runs it. It interprets each test method of
`DimExprTest`, once per parameter set of `jtu.parameterized_filterable`, over expression trees. A dimension comes from
`symbolic_shape("a, b")` or from a string that JAX parses; the tests combine dimensions with Python's `+`, `-`, `*`,
`//`, `%` and `**`, `core.max_dim`, `core.min_dim`, `core.dilate_dim`, `core.stride_dim`, `divmod` and `math.prod`.
Operations on two integers are folded, as Python and JAX's parser do (`2^2` is 4). A case is one assertion statement
for one parameter set. For parameterized cases, record the line number of the parameter set.
- `assertEqual(_bounds(e), (lo, hi))`, or `export.symbolic_dim_bounds(e)`: `range e` with `lo,hi`. With
  `_expect(best=..., current=...)`, the upstream answer is `current`, and the case's detail names `best`.
- A relation JAX decides: `assertGreaterEqual(x, y)`, `assertGreater`, `assertLessEqual`, `assertLess`, or
  `assertTrue` and `assertFalse` of a comparison: `prove x >= y` with `True` or `False`.
- A comparison in `assertRaises(InconclusiveDimensionOperation)`: `prove` with `Indeterminate`.
- An equality: `assertEqual(x, y)`, `assertTrue(x == y)`, `core.definitely_equal(x, y)`, `x._eq(y)`, and
  `sampled_assertion(e, f, *args)`, whose symbolic half asserts `e == f(*args)`. When the test names the expected
  side, it is a simplification of the input side to it (`base.simplification`): `prove input == expected` with `True`
  and `canon input` with the expected side. The expected side is a literal, the `e` of `sampled_assertion`, the string
  that `str(x)` is compared with, or the operand that a `max` or `min` on the other side selects. Two other spellings
  give `prove x == y` only. When the two texts are equal, there is no query.
- `assertEqual(k, x._evaluate(dict(a=2)))`: the simplification of `x` to `k` under the facts `a == 2`.

Facts: `1 <= v` for each dimension variable of the query and of the scope's constraints, then each constraint of the
`SymbolicScope` as written: `a >= 4*d + m`, `max(a, b) == c`.

Semantics, from JAX at 32e8ad8 (jax/_src/export/shape_poly.py, shape_poly_decision.py and jax/_src/core.py):
- A dimension variable is an integer >= 1: `_DecisionByElimination.add_implicit_constraints_term` adds `v >= 1` for
  each variable of a query and of the constraints.
- Width: JAX builds, normalizes and bounds dimension expressions on Python's unbounded integers (the coefficients of
  `_DimExpr`, `_DimExpr._divmod`, the bounds of `_DecisionByElimination`), so the claims of the tests have no width and
  no overflow, as in the corpus syntax. Only `_DimExpr._evaluate` multiplies by `core.dim_constant`, an int32 or int64;
  the three `_evaluate` cases have values below 100.
- `//` and `floordiv(a, b)`: `floordiv`. `%` and `mod(a, b)`: `mod`. `_DimFactor` documents Python's floor division
  and a remainder with the sign of the divisor, `_DimFactor.evaluate` and `_DimExpr._divmod` compute them with
  Python's `divmod`. musym's `floordiv` and `mod` mean the same for every nonzero divisor.
- Division by 0: `add_implicit_constraints_term` raises `InconclusiveDimensionOperation` ("Possible division by 0") for
  a `floordiv` whose divisor's bounds hold 0; a test that expects this error is skipped.
- `_bounds(e)` is `_bounds_decision(e, BoundsPrecision.BEST)` and `symbolic_dim_bounds` the same: an end of `np.inf` or
  `-np.inf` means that JAX established no finite bound there (`symbolic_dim_bounds`), written `inf` or `-inf`.
- `x >= y`, `x > y`, `x <= y` and `x < y` (`_geq_decision`) return a decided truth value, or raise
  `InconclusiveDimensionOperation`. `x == y` (`__eq__`, `_eq`) is True when `x - y` normalizes to the integer 0, and
  False otherwise, also when JAX cannot decide: only a True equality is a claim.
- `max`, `min`, `+`, `-` and `*` are the same; `x**n` for a literal `n >= 0` is the product of `n` factors `x`.
- `core.dilate_dim(d, k)` is `d` for a literal `k == 1`, else `max(1 + k*(d - 1), 0)`; `core.stride_dim(d, w, s)` is
  `max(floordiv(d - w, s) + 1, 0)`.
- JAX's string syntax (`_Parser`): `expr = [+|-] term ((+|-) term)*`, where a leading `-` negates the first term;
  `term = factor [^ n] (* factor [^ n])*`; `factor = mod|floordiv|max|min(expr, expr) | name | [-]integer`. A
  constraint splits at its first `==`, else `>=`, else `<=` (`SymbolicScope._parse_and_process_explicit_constraint`).

Skipped cases, by reason:
- `not equal`: `assertNotEqual`, or `assertFalse` of an equality: JAX's `==` is False also when it cannot decide.
- `internals`: an assertion on JAX's data structures: term order, sizes, hashing, identity, Python types, scopes and the
  state of the decision procedure.
- `unchanged`: an equality whose two sides print alike, such as a print round trip; it claims no simplification.
- `integers only`: a claim without a dimension variable.
- `error`: an expected exception other than the two below, such as a syntax error or mixed scopes.
- `unsatisfiable`: the test expects JAX to reject its constraints as unsatisfiable.
- `contradictory constraints`: the constraints admit no values and JAX does not detect it, so every claim under them
  holds. In test_constraints_ge_term, `floordiv(a, 4) >= 2` gives `a >= 8` and `mod(a, b) >= 2` gives `b >= 3`, so
  `min(a, b) <= 2` fails.
- `division by 0`: the test expects "Possible division by 0" from `_bounds` or `symbolic_dim_bounds`.
- `arrays`: array shapes (`like=`), `jnp`, `jax.jit`, dtypes or exported functions.
- `loop`: an assertion in a `for` loop; test_bounds_floordiv_against_concrete_evaluation compares JAX's bounds with
  values at sample points and states no bounds.
- `disjunction`: `core.definitely_equal_one_of_dim`, a disjunction of equalities.
- `no assertion`: a test that only checks that no error is raised.
- `reserved name`: a dimension variable named like a function of the corpus syntax.
- `other construct`: an expression the interpreter does not read.
"""

import ast
import dataclasses
import math
import operator
import pathlib
import re
from collections.abc import Callable, Iterator, Sequence
from typing import TypeGuard

from musym_bench.ports.base import (
    RESERVED,
    UNCHANGED,
    Case,
    Expr,
    Op,
    Port,
    PortError,
    Provenance,
    Query,
    simplification,
    text,
)

TEST_FILE = "tests/shape_poly_test.py"
TEST_CLASS = "DimExprTest"
PROVENANCE = Provenance(
    project="JAX",
    repository="https://github.com/jax-ml/jax",
    commit="32e8ad87647d9863d1c1ebf1ab23674bafc2213b",
    files={
        TEST_FILE: "36cb0d08ddf4fab626b6df08455ee302ef70d71b9aca1bff69e540d78cef4935",
        "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    },
    spdx="Apache-2.0",
    copyright="Copyright 2020 The JAX Authors.",
    licenses=("LICENSE",),
)

NOT_EQUAL = "not equal"
INTERNALS = "internals"
INTEGERS_ONLY = "integers only"
ERROR = "error"
UNSATISFIABLE = "unsatisfiable"
DIVISION_BY_ZERO = "division by 0"
ARRAYS = "arrays"
LOOP = "loop"
DISJUNCTION = "disjunction"
NO_ASSERTION = "no assertion"
OTHER = "other construct"
RESERVED_NAME = "reserved name"
CONTRADICTORY = "contradictory constraints"

# The tests whose scope's constraints admit no values, which JAX does not detect: every claim under them holds.
# test_constraints_ge_term: `floordiv(a, 4) >= 2` gives `a >= 8` and `mod(a, b) >= 2` gives `b >= 3`, so
# `min(a, b) <= 2` fails.
CONTRADICTORY_TESTS = {"test_constraints_ge_term"}

# The assertions on the relation each one states between its two arguments.
RELATIONS = {"assertGreaterEqual": ">=", "assertGreater": ">", "assertLessEqual": "<=", "assertLess": "<"}
# The assertions on JAX's data structures rather than on the values of dimensions.
INTERNAL_ASSERTIONS = {
    "assertIn",
    "assertIs",
    "assertIsInstance",
    "assertIsNot",
    "assertLen",
    "assertSequenceEqual",
    "assertSetEqual",
}
# The private methods of `_DimExpr` whose result is a value: an equality and an evaluation at a point.
VALUE_METHODS = {"_eq", "_evaluate"}
# The modules whose calls build arrays, trace or export.
ARRAY_MODULES = {"jnp", "jax", "lax_utils", "dtypes"}
COMPARISONS = {ast.Eq: "==", ast.NotEq: "!=", ast.GtE: ">=", ast.Gt: ">", ast.LtE: "<=", ast.Lt: "<"}
PYTHON_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
}
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "**"}
PYTHON_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "floordiv": operator.floordiv,
    "mod": operator.mod,
}


class SkipError(Exception):
    """A case that the corpus cannot state; its message is the reason."""


@dataclasses.dataclass(frozen=True, eq=False)
class Scope:
    """A `SymbolicScope`: its constraints as facts, and the expressions they relate. Two scopes are never equal."""

    facts: tuple[str, ...]
    exprs: tuple[Expr, ...]


@dataclasses.dataclass(frozen=True)
class Dim:
    """A symbolic dimension of a scope; `given` holds the facts of an evaluation at a point (`_evaluate`)."""

    expr: Expr
    scope: Scope
    given: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Relation:
    """A comparison with a dimension on one side, which the assertion around it claims or denies."""

    op: str
    left: object
    right: object


@dataclasses.dataclass(frozen=True)
class Bounds:
    """`_bounds(value)` or `symbolic_dim_bounds(value)`."""

    value: object


@dataclasses.dataclass(frozen=True)
class Expect:
    """`_expect(best=..., current=...)`: the bounds JAX computes, and the bounds the test names as the best ones."""

    current: object
    best: object


@dataclasses.dataclass(frozen=True)
class Printed:
    """`str(value)`."""

    value: object


@dataclasses.dataclass(frozen=True)
class Function:
    """A function the tests call: a JAX or Python function the interpreter knows, or a lambda of the test."""

    call: Callable[..., object]


@dataclasses.dataclass(frozen=True)
class Unknown:
    """A value the interpreter could not compute; a use of it skips the case for `reason`."""

    reason: str


def is_int(value: object) -> TypeGuard[int]:
    """Whether `value` is a Python integer and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def expression(value: object) -> Expr:
    """The expression tree of a dimension or an integer."""
    if isinstance(value, Dim):
        return value.expr
    if is_int(value):
        return value
    raise SkipError(OTHER)


def scope_of(*values: object) -> Scope:
    """Find the common scope of the dimensions in `values`. JAX raises ValueError if they belong to different scopes."""
    scopes = {id(value.scope): value.scope for value in values if isinstance(value, Dim)}
    if not scopes:
        raise SkipError(INTEGERS_ONLY)
    if len(scopes) > 1:
        raise SkipError(ERROR)
    return next(iter(scopes.values()))


def given(*values: object) -> tuple[str, ...]:
    """The facts of the evaluations among `values`, in order."""
    return tuple(dict.fromkeys(fact for value in values if isinstance(value, Dim) for fact in value.given))


def make(expr: Expr, scope: Scope) -> object:
    """`expr` as a value: an integer stays an integer, as JAX normalizes a constant dimension to a Python int."""
    return expr if isinstance(expr, int) else Dim(expr, scope)


def fold(name: str, left: int, right: int) -> int:
    """An operation on two integers, as Python computes it before JAX sees it."""
    if name in ("floordiv", "mod") and right == 0:
        raise SkipError(DIVISION_BY_ZERO)
    return PYTHON_OPERATORS[name](left, right)


def power(base: Expr, exponent: int) -> Expr:
    """`base**exponent`: Python's power of an integer, else a product, `x*x` for 2 and 1 for 0, as `_DimExpr.__pow__`.

    A negative exponent is an error: JAX raises a ValueError for a dimension.
    """
    if exponent < 0:
        raise SkipError(ERROR)
    if isinstance(base, int):
        return base**exponent
    if exponent == 0:
        return 1
    result = base
    for _ in range(exponent - 1):
        result = Op("*", (result, base))
    return result


def combine(name: str, left: Expr, right: Expr) -> Expr:
    """`left name right`, folded when both are integers."""
    if isinstance(left, int) and isinstance(right, int):
        return fold(name, left, right)
    return Op(name, (left, right))


def negate(expr: Expr) -> Expr:
    """`-expr`, folded for an integer."""
    return -expr if isinstance(expr, int) else Op("neg", (expr,))


def arithmetic(name: str, left: object, right: object) -> object:
    """A binary operation of Python on two values: integers, dimensions or, for `+`, strings."""
    if name == "+" and isinstance(left, str) and isinstance(right, str):
        return left + right
    if name == "**":
        if not is_int(right):
            raise SkipError(OTHER)
        result = power(expression(left), right)
        return result if isinstance(result, int) else Dim(result, scope_of(left), given(left))
    result = combine(name, expression(left), expression(right))
    return result if isinstance(result, int) else Dim(result, scope_of(left, right), given(left, right))


def extremum(name: str, left: object, right: object) -> object:
    """`core.max_dim` or `core.min_dim`: Python's `max` or `min` of two integers, else a `max` or `min` dimension."""
    if is_int(left) and is_int(right):
        return (max if name == "max" else min)(left, right)
    return Dim(Op(name, (expression(left), expression(right))), scope_of(left, right), given(left, right))


DIM_TOKEN = re.compile(r"\s*([A-Za-z_]\w*|\d+|\.\.\.|[-+*^(),])")
DIM_FUNCTIONS = ("mod", "floordiv", "max", "min")


class DimParser:
    """Parses JAX's dimension-expression syntax as `_Parser` (shape_poly.py) does, into expression trees."""

    def __init__(self, source: str) -> None:
        self.tokens: list[str] = []
        position = 0
        while position < len(source.rstrip()):
            match = DIM_TOKEN.match(source, position)
            if not match:
                raise SkipError(ERROR)  # JAX raises a syntax error
            self.tokens.append(match[1])
            position = match.end()
        self.position = 0

    def peek(self) -> str:
        """The next token, or an empty string at the end."""
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def next(self) -> str:
        """Consumes the next token."""
        word = self.peek()
        self.position += 1
        return word

    def expect(self, word: str) -> None:
        """Consumes `word`; a syntax error otherwise."""
        if self.next() != word:
            raise SkipError(ERROR)

    def shape(self) -> list[Expr]:
        """A whole shape: comma-separated expressions, optionally in parentheses and with a trailing comma."""
        if self.peek() == "(":
            self.next()
            result = self.dimensions()
            self.expect(")")
        else:
            result = self.dimensions()
        if self.peek():
            raise SkipError(ERROR)
        return result

    def dimensions(self) -> list[Expr]:
        """The comma-separated expressions of a shape, up to its end or a closing parenthesis."""
        result: list[Expr] = []
        while self.peek() not in ("", ")"):
            if self.peek() in ("_", "..."):
                raise SkipError(ARRAYS)  # a placeholder, filled from the shape given with `like=`
            result.append(self.expression())
            if self.peek() in ("", ")"):
                break
            self.expect(",")
        return result

    def expression(self) -> Expr:
        """A sum: `[+|-] term ((+|-) term)*`; a leading minus negates the first term."""
        negated = self.peek() == "-"
        if self.peek() in ("-", "+"):
            self.next()
        result = negate(self.term()) if negated else self.term()
        while self.peek() in ("+", "-"):
            name = self.next()
            result = combine(name, result, self.term())
        return result

    def term(self) -> Expr:
        """A product: `factor [^ n] (* factor [^ n])*`."""
        result: Expr | None = None
        while True:
            factor = self.factor()
            if self.peek() == "^":
                self.next()
                exponent = self.next()
                if not exponent.isdigit():
                    raise SkipError(ERROR)
                factor = power(factor, int(exponent))
            result = factor if result is None else combine("*", result, factor)
            if self.peek() != "*":
                return result
            self.next()

    def factor(self) -> Expr:
        """`mod`, `floordiv`, `max` or `min` of two expressions, a variable, or an integer with an optional minus."""
        word = self.next()
        if word in DIM_FUNCTIONS:
            self.expect("(")
            first = self.expression()
            self.expect(",")
            second = self.expression()
            self.expect(")")
            if word in ("max", "min") and isinstance(first, int) and isinstance(second, int):
                return (max if word == "max" else min)(first, second)
            return Op(word, (first, second))
        if re.fullmatch(r"[A-Za-z_]\w*", word):
            if word in RESERVED:
                raise SkipError(RESERVED_NAME)
            return word
        sign = 1
        if word == "-":
            sign, word = -1, self.next()
        if not word.isdigit():
            raise SkipError(ERROR)
        return sign * int(word)


def parse_dimension(source: str) -> Expr:
    """The one dimension expression of `source`."""
    dimensions = DimParser(source).shape()
    if len(dimensions) != 1:
        raise SkipError(ERROR)
    return dimensions[0]


def parse_constraint(source: str) -> tuple[Expr, str, Expr]:
    """A constraint string split at its first `==`, else `>=`, else `<=`, as JAX splits it."""
    for comparison in ("==", ">=", "<="):
        position = source.find(comparison)
        if position >= 0:
            return parse_dimension(source[:position]), comparison, parse_dimension(source[position + 2 :])
    raise SkipError(ERROR)


def make_scope(constraints: object) -> Scope:
    """A `SymbolicScope` with constraint strings."""
    if isinstance(constraints, str) or not isinstance(constraints, tuple):
        raise SkipError(ERROR)
    facts, exprs = [], []
    for constraint in constraints:
        if not isinstance(constraint, str):
            raise SkipError(ERROR)
        left, comparison, right = parse_constraint(constraint)
        facts.append(f"{text(left)} {comparison} {text(right)}")
        exprs += [left, right]
    return Scope(tuple(facts), tuple(exprs))


def symbolic_shape(
    spec: object, *, constraints: object = (), scope: object = None, like: object = None
) -> tuple[object, ...]:
    """`symbolic_shape(spec, constraints=..., scope=...)`: a dimension or an integer per comma-separated expression."""
    if like is not None or not isinstance(spec, str):
        raise SkipError(ARRAYS)
    if scope is None:
        scope = make_scope(constraints)
    elif constraints != () or not isinstance(scope, Scope):
        raise SkipError(ERROR)
    return tuple(make(expr, scope) for expr in DimParser(spec).shape())


def dilate_dim(dimension: object, dilation: object) -> object:
    """`core.dilate_dim`: `d` for a dilation of 1, else `max(1 + dilation*(d - 1), 0)`."""
    if is_int(dilation) and dilation == 1:
        return dimension
    return extremum("max", arithmetic("+", 1, arithmetic("*", dilation, arithmetic("-", dimension, 1))), 0)


def stride_dim(dimension: object, window: object, stride: object) -> object:
    """`core.stride_dim`: `max(floordiv(d - window, stride) + 1, 0)`."""
    return extremum("max", arithmetic("+", arithmetic("floordiv", arithmetic("-", dimension, window), stride), 1), 0)


def divmod_(dividend: object, divisor: object) -> tuple[object, object]:
    """`divmod`: Python's for two integers, else `floordiv` and `mod`, which `_DimExpr._divmod` computes."""
    return arithmetic("floordiv", dividend, divisor), arithmetic("mod", dividend, divisor)


def product(values: object) -> object:
    """`math.prod`: the product from the first factor on, since `1 * x` is `x` for a dimension."""
    if not isinstance(values, tuple):
        raise SkipError(OTHER)
    result: object = 1
    for index, value in enumerate(values):
        result = value if index == 0 else arithmetic("*", result, value)
    return result


def definitely_equal_one_of(*_args: object) -> object:
    """`core.definitely_equal_one_of_dim`: a disjunction, which no query states."""
    raise SkipError(DISJUNCTION)


def internal(*_args: object, **_kwargs: object) -> object:
    """A function on JAX's data structures."""
    raise SkipError(INTERNALS)


def array(value: object, *_args: object) -> object:
    """`np.array(k, dtype)` or `np.int32(k)` of an integer `k`: the integer."""
    if not is_int(value):
        raise SkipError(ARRAYS)
    return value


STR = Function(Printed)
# The functions the tests call by name or by dotted name, and the constants they read.
BUILTINS: dict[str, object] = {
    "_bounds": Function(Bounds),
    "_expect": Function(lambda *, current, best: Expect(current, best)),
    "divmod": Function(divmod_),
    "str": STR,
    "dict": Function(dict),
    "hash": Function(internal),
    "isinstance": Function(lambda value, kind: kind is STR and isinstance(value, str)),
    "math.prod": Function(product),
    "np.inf": math.inf,
    "np.array": Function(array),
    "np.int32": Function(array),
    "np.int64": Function(array),
    "core.max_dim": Function(lambda left, right: extremum("max", left, right)),
    "core.min_dim": Function(lambda left, right: extremum("min", left, right)),
    "core.dilate_dim": Function(dilate_dim),
    "core.stride_dim": Function(stride_dim),
    "core.definitely_equal": Function(lambda left, right: Relation("==", left, right)),
    "core.definitely_equal_one_of_dim": Function(definitely_equal_one_of),
    "shape_poly.SymbolicScope": Function(make_scope),
    "shape_poly.symbolic_shape": Function(symbolic_shape),
    "export.symbolic_shape": Function(symbolic_shape),
    "jax.export.symbolic_shape": Function(symbolic_shape),
    "export.symbolic_dim_bounds": Function(Bounds),
}


def dotted(node: ast.expr) -> str | None:
    """The dotted name `a.b.c` of a chain of attributes on a name, or None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def symbols(expr: Expr) -> Iterator[str]:
    """The symbols of `expr`, left to right, with repetitions."""
    if isinstance(expr, str):
        yield expr
    elif isinstance(expr, Op):
        for arg in expr.args:
            yield from symbols(arg)


def facts(scope: Scope, exprs: Sequence[Expr], evaluation: tuple[str, ...] = ()) -> tuple[str, ...]:
    """`1 <= v` for each variable of the constraints and of `exprs`, the constraints, then an evaluation's facts."""
    names = dict.fromkeys(name for expr in (*scope.exprs, *exprs) for name in symbols(expr))
    return (*(f"1 <= {name}" for name in names), *scope.facts, *evaluation)


def bound_text(end: object) -> str:
    """An end of JAX's bounds in an answer: an integer, or `inf` or `-inf` for `np.inf` and `-np.inf`."""
    if is_int(end):
        return str(end)
    if isinstance(end, float) and math.isinf(end):
        return "inf" if end > 0 else "-inf"
    raise SkipError(OTHER)


def range_queries(bounds: Bounds, answer: object) -> tuple[list[Query], str]:
    """`range e` with JAX's bounds, and the detail of the case: the best bounds of an `_expect`."""
    detail = ""
    if isinstance(answer, Expect):
        best = answer.best
        if not isinstance(best, tuple) or len(best) != 2:
            raise SkipError(OTHER)
        detail = f"best {bound_text(best[0])},{bound_text(best[1])}"
        answer = answer.current
    if not isinstance(answer, tuple) or len(answer) != 2:
        raise SkipError(OTHER)
    value = bounds.value
    scope = scope_of(value)
    expr = expression(value)
    bounds_text = f"{bound_text(answer[0])},{bound_text(answer[1])}"
    return [Query("range", text(expr), facts(scope, [expr], given(value)), bounds_text)], detail


def relation_queries(relation: Relation, answer: str) -> list[Query]:
    """`prove left op right` with `answer`."""
    scope = scope_of(relation.left, relation.right)
    left, right = expression(relation.left), expression(relation.right)
    return [
        Query(
            "prove",
            f"{text(left)} {relation.op} {text(right)}",
            facts(scope, [left, right], given(relation.left, relation.right)),
            answer,
        )
    ]


def selected(sides: tuple[object, object]) -> int | None:
    """The side that a `max` or `min` on the other side selects: one of its operands."""
    for index, side in enumerate(sides):
        expr = side.expr if isinstance(side, Dim) else None
        if not (isinstance(expr, Op) and expr.name in ("max", "min")):
            continue
        if text(expression(sides[1 - index])) in {text(arg) for arg in expr.args}:
            return 1 - index
    return None


def equality_queries(first: object, second: object, expected: int | None = None) -> list[Query]:
    """The simplification of the input side to the expected side when the test names it, else `prove first == second`.

    `expected` is the index of the side the test states as the expected form; a literal side is always expected. Two
    sides that print alike give no query: an `UNCHANGED` SkipError.
    """
    sides = (first, second)
    scope = scope_of(*sides)
    exprs = [expression(side) for side in sides]
    literals = [index for index, side in enumerate(sides) if is_int(side)]
    if literals:
        expected = literals[0]
    elif expected is None:
        expected = selected(sides)
    given_facts = facts(scope, exprs, given(*sides))
    texts = [text(expr) for expr in exprs]
    if expected is not None:
        queries = list(simplification(texts[1 - expected], texts[expected], given_facts))
    else:
        queries = [Query("prove", f"{texts[0]} == {texts[1]}", given_facts, "True")] if texts[0] != texts[1] else []
    if not queries:
        raise SkipError(UNCHANGED)
    return queries


def claim_queries(value: object, truth: bool) -> list[Query]:
    """The queries of `assertTrue(value)` or `assertFalse(value)`."""
    if not isinstance(value, Relation):
        raise SkipError(INTEGERS_ONLY if isinstance(value, bool) else OTHER)
    if value.op in ("==", "!="):
        if (value.op == "==") != truth:
            raise SkipError(NOT_EQUAL)
        return equality_queries(value.left, value.right)
    return relation_queries(value, str(truth))


def equal_queries(first: object, second: object) -> tuple[list[Query], str]:
    """The queries of `assertEqual(first, second)`, and the detail of the case."""
    if isinstance(first, Bounds):
        return range_queries(first, second)
    if isinstance(second, Bounds):
        return range_queries(second, first)
    if isinstance(first, tuple) and isinstance(second, tuple):
        return pairwise_queries(first, second), ""
    if isinstance(first, bool) or isinstance(second, bool):
        truth, value = (first, second) if isinstance(first, bool) else (second, first)
        return claim_queries(value, bool(truth)), ""
    for index, (printed, spelled) in enumerate([(first, second), (second, first)]):
        if isinstance(printed, Printed) and isinstance(spelled, str):
            # The string is JAX's printed form of the value: the expected side.
            sides = (make(parse_dimension(spelled), scope_of(printed.value)), printed.value)
            return equality_queries(*(sides if index else sides[::-1]), expected=1 - index), ""
    return equality_queries(first, second), ""


def pairwise_queries(first: tuple[object, ...], second: tuple[object, ...]) -> list[Query]:
    """The queries of `assertEqual` on each pair of elements of two tuples; the first skip reason when none has any."""
    if len(first) != len(second):
        raise SkipError(OTHER)
    queries, reasons = [], []
    for pair in zip(first, second, strict=True):
        try:
            queries += equal_queries(*pair)[0]
        except SkipError as error:
            reasons.append(str(error))
    if not queries:
        raise SkipError(reasons[0] if reasons else UNCHANGED)
    return queries


def internal_attributes(node: ast.AST) -> bool:
    """Whether `node` reads a private attribute of JAX other than `_eq` and `_evaluate`, or hashes."""
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and child.attr.startswith("_") and child.attr not in VALUE_METHODS:
            return True
        if isinstance(child, ast.Name) and child.id == "hash":
            return True
    return False


def self_call(node: ast.stmt) -> tuple[str, ast.Call] | None:
    """The method and call of a statement `self.method(...)`."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        func = node.value.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
            return func.attr, node.value
    return None


def is_assertion(node: ast.stmt) -> bool:
    """Whether `node` is `self.assert...(...)` or `self.sampled_assertion(...)`."""
    call = self_call(node)
    return call is not None and (call[0].startswith("assert") or call[0] == "sampled_assertion")


def raises_call(node: ast.stmt) -> ast.Call | None:
    """The `self.assertRaises(...)` or `self.assertRaisesRegex(...)` call of a `with` statement."""
    if isinstance(node, ast.With) and len(node.items) == 1:
        call = node.items[0].context_expr
        if isinstance(call, ast.Call) and dotted(call.func) in ("self.assertRaises", "self.assertRaisesRegex"):
            return call
    return None


def assertion_statements(body: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """The assertion statements and expected-exception blocks of `body`, also inside `for`, `if` and `with`."""
    for node in body:
        if is_assertion(node) or raises_call(node):
            yield node
        elif isinstance(node, ast.For | ast.If | ast.With):
            yield from assertion_statements([*node.body, *getattr(node, "orelse", [])])


def pattern_text(node: ast.expr) -> str:
    """The pattern of `assertRaisesRegex`: a string, or the string in `re.escape` or `re.compile`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call) and dotted(node.func) in ("re.escape", "re.compile") and node.args:
        return pattern_text(node.args[0])
    return ""


def error_reason(call: ast.Call) -> str:
    """The skip reason of an expected exception other than an inconclusive comparison."""
    exception = dotted(call.args[0]) or ""
    pattern = pattern_text(call.args[1]) if len(call.args) > 1 else ""
    if exception.endswith("InconclusiveDimensionOperation") and "division by 0" in pattern:
        return DIVISION_BY_ZERO
    if exception == "ValueError" and "Unsatisfiable" in pattern:
        return UNSATISFIABLE
    return ERROR


def evaluated(dimension: Dim, env: object) -> Dim:
    """`dimension._evaluate(dict(a=2))`: the dimension under the facts `a == 2`."""
    if not isinstance(env, dict) or not all(is_int(value) for value in env.values()):
        raise SkipError(OTHER)
    return dataclasses.replace(dimension, given=tuple(f"{name} == {value}" for name, value in env.items()))


def member(dimension: Dim, name: str) -> object:
    """`x.scope`, `x._eq` or `x._evaluate` of a dimension `x`."""
    if name == "scope":
        return dimension.scope
    if name == "_eq":
        return Function(lambda other: Relation("==", dimension, other))
    if name == "_evaluate":
        return Function(lambda env: evaluated(dimension, env))
    raise SkipError(OTHER)


class Interpreter:
    """Evaluates the expressions of a test over dimensions, integers, strings and tuples."""

    def __init__(self, env: dict[str, object]) -> None:
        self.env = env

    def attempt(self, node: ast.expr) -> object:
        """The value of `node`, or an Unknown with the reason it cannot be computed."""
        try:
            return self.value(node)
        except SkipError as error:
            return Unknown(str(error))

    def value(self, node: ast.expr) -> object:  # noqa: C901, PLR0911, PLR0912  # one branch per syntax node
        """The value of `node`; a SkipError when the interpreter cannot compute it."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.name(node.id)
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.UnaryOp):
            operand = self.value(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                if is_int(operand) or isinstance(operand, float):
                    return -operand
                return Dim(negate(expression(operand)), scope_of(operand), given(operand))
            raise SkipError(OTHER)
        if isinstance(node, ast.BinOp):
            name = OPERATORS.get(type(node.op))
            if name is None:
                raise SkipError(OTHER)
            return arithmetic(name, self.value(node.left), self.value(node.right))
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            return tuple(self.value(element) for element in node.elts)
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        if isinstance(node, ast.Compare):
            return self.compare(node)
        if isinstance(node, ast.Lambda):
            return self.function(node)
        raise SkipError(OTHER)

    def name(self, name: str) -> object:
        """A local variable, a parameter or a builtin."""
        if name in self.env:
            found = self.env[name]
        elif name in BUILTINS:
            found = BUILTINS[name]
        else:
            raise SkipError(OTHER)
        if isinstance(found, Unknown):
            raise SkipError(found.reason)
        return found

    def attribute(self, node: ast.Attribute) -> object:
        """`np.inf`, a function of a JAX module, `x.scope`, `x._eq`, `x._evaluate` or a class attribute."""
        if node.attr.startswith("_") and node.attr not in VALUE_METHODS:
            raise SkipError(INTERNALS)
        path = dotted(node)
        if path is not None and path.split(".")[0] not in self.env:
            if path in BUILTINS:
                return BUILTINS[path]
            raise SkipError(ARRAYS if path.split(".")[0] in ARRAY_MODULES else OTHER)
        owner = self.value(node.value)
        if isinstance(owner, dict) and node.attr in owner:
            found = owner[node.attr]
            if isinstance(found, Unknown):
                raise SkipError(found.reason)
            return found
        if isinstance(owner, Dim):
            return member(owner, node.attr)
        raise SkipError(OTHER)

    def call(self, node: ast.Call) -> object:
        """A call of a known function or a lambda, with `*args` and keyword arguments."""
        function = self.value(node.func)
        if not isinstance(function, Function):
            raise SkipError(OTHER)
        positional: list[object] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                spread = self.value(arg.value)
                if not isinstance(spread, tuple):
                    raise SkipError(OTHER)
                positional += spread
            else:
                positional.append(self.value(arg))
        if any(keyword.arg is None for keyword in node.keywords):
            raise PortError(f"line {node.lineno}: a call with **kwargs")
        named = {k.arg: self.value(k.value) for k in node.keywords if k.arg is not None}
        try:
            return function.call(*positional, **named)
        except TypeError as error:
            raise PortError(f"line {node.lineno}: a call the interpreter does not model: {error}") from error

    def subscript(self, node: ast.Subscript) -> object:
        """`t[i]` of a tuple, or `np.array(k)[()]`."""
        container, index = self.value(node.value), self.value(node.slice)
        if isinstance(container, tuple) and is_int(index):
            return container[index]
        if is_int(container) and index == ():
            return container
        raise SkipError(OTHER)

    def compare(self, node: ast.Compare) -> object:
        """A comparison: a Relation when a side is a dimension, else Python's truth value."""
        if len(node.ops) != 1:
            raise SkipError(OTHER)
        op = COMPARISONS.get(type(node.ops[0]))
        if op is None:
            raise SkipError(OTHER)
        left, right = self.value(node.left), self.value(node.comparators[0])
        if isinstance(left, Dim) or isinstance(right, Dim):
            return Relation(op, left, right)
        if all(isinstance(side, int | str) for side in (left, right)):
            return PYTHON_COMPARISONS[op](left, right)  # ty: ignore[invalid-argument-type]
        raise SkipError(OTHER)

    def function(self, node: ast.Lambda) -> Function:
        """A lambda of the test, with positional parameters and `*args`."""
        parameters = [arg.arg for arg in node.args.args]
        rest = node.args.vararg.arg if node.args.vararg else None
        env = self.env

        def call(*args: object) -> object:
            if len(args) < len(parameters) or (rest is None and len(args) > len(parameters)):
                raise SkipError(OTHER)
            local = {**env, **dict(zip(parameters, args, strict=False))}
            if rest is not None:
                local[rest] = tuple(args[len(parameters) :])
            return Interpreter(local).value(node.body)

        return Function(call)


def bind(env: dict[str, object], target: ast.expr, value: object) -> None:
    """Assigns `value` to a name or unpacks it into a tuple of names, with one starred name."""
    if isinstance(target, ast.Name):
        env[target.id] = value
        return
    if not isinstance(target, ast.Tuple | ast.List):
        return
    names = target.elts
    starred = [index for index, name in enumerate(names) if isinstance(name, ast.Starred)]
    if not isinstance(value, tuple) or (not starred and len(value) != len(names)):
        unknown = value if isinstance(value, Unknown) else Unknown(OTHER)
        for name in ast.walk(target):
            if isinstance(name, ast.Name):
                env[name.id] = unknown
        return
    if starred:
        split = starred[0]
        after = len(names) - split - 1
        parts = [*value[:split], value[split : len(value) - after], *value[len(value) - after :]]
    else:
        parts = list(value)
    for name, part in zip(names, parts, strict=True):
        bind(env, name.value if isinstance(name, ast.Starred) else name, part)


class TestReader:
    """Interprets the statements of one test method for one parameter set and collects its cases."""

    def __init__(self, test: str, line: int | None, env: dict[str, object]) -> None:
        self.test = test
        self.line = line  # the line of the parameter set, for a parameterized test
        self.interpreter = Interpreter(env)
        self.cases: list[Case] = []

    def case_line(self, node: ast.stmt) -> int:
        """Use the parameter set's line number for a parameterized case and the statement's line number otherwise."""
        return self.line if self.line is not None else node.lineno

    def stated(self, node: ast.stmt, build: Callable[[], tuple[list[Query], str]]) -> None:
        """Adds the case whose queries and detail `build()` returns, or a skipped case when it raises a SkipError."""
        try:
            queries, detail = build()
        except SkipError as error:
            self.skip(node, str(error))
            return
        if self.test in CONTRADICTORY_TESTS:
            self.skip(node, CONTRADICTORY)
            return
        self.cases.append(Case(TEST_FILE, self.case_line(node), self.test, tuple(queries), detail=detail))

    def skip(self, node: ast.stmt, reason: str) -> None:
        """Adds a skipped case."""
        self.cases.append(Case(TEST_FILE, self.case_line(node), self.test, skipped=reason))

    def run(self, body: Sequence[ast.stmt]) -> None:
        """Interprets `body` in order."""
        for node in body:
            self.statement(node)

    def statement(self, node: ast.stmt) -> None:
        """One statement: an assignment, an assertion, an expected-exception block, `if`, `for` or `with subTest`."""
        env = self.interpreter.env
        found = self_call(node)
        expected_error = raises_call(node)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            bind(env, node.targets[0], self.interpreter.attempt(node.value))
        elif found is not None and is_assertion(node):
            self.stated(node, lambda: self.assertion(*found))
        elif isinstance(node, ast.With) and expected_error is not None:
            self.stated(node, lambda: (self.raises(expected_error, node.body), ""))
        elif isinstance(node, ast.With):
            self.run(node.body)  # `with self.subTest(...)`
        elif isinstance(node, ast.If):
            self.branch(node)
        elif isinstance(node, ast.For):
            for inner in assertion_statements(node.body):
                call = raises_call(inner)
                self.skip(inner, error_reason(call) if call is not None else LOOP)
        elif isinstance(node, ast.FunctionDef):
            env[node.name] = Unknown(INTERNALS)
        elif not isinstance(node, ast.Expr):
            raise PortError(f"line {node.lineno}: unexpected {type(node).__name__} statement")

    def branch(self, node: ast.If) -> None:
        """The branch of an `if` that its condition selects."""
        condition = self.interpreter.attempt(node.test)
        if not isinstance(condition, bool):
            raise PortError(f"line {node.lineno}: a condition the interpreter does not decide")
        self.run(node.body if condition else node.orelse)

    def assertion(self, method: str, call: ast.Call) -> tuple[list[Query], str]:
        """The queries and detail of `self.method(...)`."""
        if method in INTERNAL_ASSERTIONS or internal_attributes(call):
            raise SkipError(INTERNALS)
        if method == "assertNotEqual":
            raise SkipError(NOT_EQUAL)
        if any(keyword.arg != "msg" for keyword in call.keywords) or any(
            isinstance(arg, ast.Starred) for arg in call.args
        ):
            raise SkipError(OTHER)
        args = [self.interpreter.value(arg) for arg in call.args]
        if method in RELATIONS:
            return relation_queries(Relation(RELATIONS[method], args[0], args[1]), "True"), ""
        if method == "assertEqual":
            return equal_queries(args[0], args[1])
        if method in ("assertTrue", "assertFalse"):
            return claim_queries(args[0], method == "assertTrue"), ""
        if method == "sampled_assertion":
            expected, function, *operands = args
            if not isinstance(function, Function):
                raise SkipError(OTHER)
            return equality_queries(expected, function.call(*operands), expected=0), ""
        raise SkipError(OTHER)

    def raises(self, call: ast.Call, body: list[ast.stmt]) -> list[Query]:
        """The queries of an expected-exception block: `prove` with `Indeterminate` for an inconclusive comparison."""
        reason = error_reason(call)
        exception = dotted(call.args[0]) or ""
        if reason != ERROR or not exception.endswith("InconclusiveDimensionOperation") or len(body) != 1:
            raise SkipError(reason)
        node = body[0]
        relation: object = None
        if isinstance(node, ast.Expr | ast.Assign) and isinstance(node.value, ast.Compare):
            relation = self.interpreter.value(node.value)
        elif (found := self_call(node)) is not None and found[0] in RELATIONS:
            left, right = (self.interpreter.value(arg) for arg in found[1].args)
            relation = Relation(RELATIONS[found[0]], left, right)
        if not isinstance(relation, Relation):
            raise SkipError(reason)
        return relation_queries(relation, "Indeterminate")


def parameters(node: ast.expr, env: dict[str, object]) -> dict[str, object]:
    """The keyword arguments of one `dict(...)` parameter set; each one an Unknown when it cannot be computed."""
    if not (isinstance(node, ast.Call) and dotted(node.func) == "dict"):
        raise PortError(f"line {node.lineno}: a parameter set other than dict(...)")
    if any(keyword.arg is None for keyword in node.keywords):
        raise PortError(f"line {node.lineno}: a parameter set with **kwargs")
    interpreter = Interpreter(env)
    return {k.arg: interpreter.attempt(k.value) for k in node.keywords if k.arg not in (None, "testcase_name")}


def parameter_sets(
    function: ast.FunctionDef, class_env: dict[str, object]
) -> list[tuple[int | None, dict[str, object]]]:
    """The parameter sets of `jtu.parameterized_filterable(kwargs=[...])`, each with its line; one empty set without."""
    for decorator in function.decorator_list:
        if not (isinstance(decorator, ast.Call) and dotted(decorator.func) == "jtu.parameterized_filterable"):
            continue
        found = [keyword.value for keyword in decorator.keywords if keyword.arg == "kwargs"]
        if len(found) != 1 or decorator.args:
            raise PortError(f"line {decorator.lineno}: parameters other than one kwargs=[...]")
        kwargs = found[0]
        if isinstance(kwargs, ast.List):
            return [(element.lineno, parameters(element, class_env)) for element in kwargs.elts]
        if not (isinstance(kwargs, ast.ListComp) and len(kwargs.generators) == 1):
            raise PortError(f"line {decorator.lineno}: parameters other than a list or a list comprehension")
        generator = kwargs.generators[0]
        if not isinstance(generator.iter, ast.List) or generator.ifs:
            raise PortError(f"line {kwargs.lineno}: parameters from something other than a list literal")
        result: list[tuple[int | None, dict[str, object]]] = []
        for element in generator.iter.elts:
            local = dict(class_env)
            bind(local, generator.target, Interpreter(class_env).attempt(element))
            result.append((element.lineno, parameters(kwargs.elt, local)))
        return result
    return [(None, {})]


def test_class(module: ast.Module) -> ast.ClassDef:
    """The class `DimExprTest`."""
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == TEST_CLASS:
            return node
    raise PortError(f"no class {TEST_CLASS}")


def cases(checkout: pathlib.Path) -> list[Case]:
    """The cases of JAX's `DimExprTest` in `checkout`, in file order."""
    cls = test_class(ast.parse((checkout / TEST_FILE).read_text()))
    class_env: dict[str, object] = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            bind(class_env, node.targets[0], Interpreter(class_env).attempt(node.value))
    result: list[Case] = []
    for node in cls.body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test")):
            continue
        found: list[Case] = []
        for line, params in parameter_sets(node, class_env):
            reader = TestReader(node.name, line, {TEST_CLASS: class_env, **params})
            reader.run(node.body)
            found += reader.cases
        result += found or [Case(TEST_FILE, node.lineno, node.name, skipped=NO_ASSERTION)]
    return result


PORT = Port(name="jax-tests", provenance=PROVENANCE, cases=cases)
